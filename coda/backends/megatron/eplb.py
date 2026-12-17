"""Rollout-driven EPLB: static expert re-placement for Megatron MoE training.

Experimental implementation following MiniMax-M4's Forge idea in its simplest
form: derive per-layer expert load from the current rollout batch's recorded
routing (``rollout_routed_experts``), then permute each layer's logical experts
onto the EP ranks so that a batch-aggregated run is balanced.

A pure permutation: router rows and routed-expert weights are moved by the same
mapping, and R3 replay expert ids are remapped through it, so the math of the
model is unchanged.  Layout is fixed for the whole batch; no redundant experts.
"""

from __future__ import annotations

import json
import logging
import os

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

# Current logical->slot mapping, keyed by global decoder layer id (0-based).
# Read by ``setup_routing_replay`` to remap replay expert ids.
_ACTIVE_MAPPING: dict[int, torch.Tensor] | None = None

# Optional load monitor: per-layer local expert token counts recorded during a
# forward pass (only filled when ``install_monitor`` was called).
_MONITOR_COUNTS: dict[int, int] | None = None


def get_active_mapping() -> dict[int, torch.Tensor] | None:
    return _ACTIVE_MAPPING


def clear_active_mapping() -> None:
    global _ACTIVE_MAPPING
    _ACTIVE_MAPPING = None


def set_active_mapping(mapping: dict[int, torch.Tensor]) -> None:
    global _ACTIVE_MAPPING
    _ACTIVE_MAPPING = mapping


# ────────────────────────────────────────────────────────────────────────
# Load statistics & placement
# ────────────────────────────────────────────────────────────────────────

def count_expert_load(
    rollout_routed_experts,
    num_layers: int,
    num_experts: int,
    topk: int,
    device=None,
    chunk_size: int = 16,
) -> torch.Tensor:
    """Aggregate per-layer per-expert selection counts over the DP shard rows.

    ``rollout_routed_experts`` is a list of arrays shaped ``[seq, num_layers * topk]``
    (or already reshaped), as stored in the rollout batch.  Kept in the recorded
    uint8 dtype: casting the full batch to int64 first is ~8x slower.

    When ``device`` is given (CUDA), count in small chunks on device: on a
    2.5M-token batch the CPU path costs ~2.8s under OMP_NUM_THREADS=1, while
    chunked GPU bincount costs ~0.14s.
    """
    if device is not None:
        device = torch.device(device)
        counts = torch.zeros(num_layers * num_experts, dtype=torch.long, device=device)
        offsets = (
            torch.arange(num_layers, dtype=torch.int32, device=device) * num_experts
        ).view(1, num_layers, 1)
        buf: list[torch.Tensor] = []

        def flush() -> None:
            nonlocal counts, buf
            if not buf:
                return
            ids = torch.cat(buf, dim=0).to(device=device)
            idx = (ids.to(torch.int32) + offsets).reshape(-1)
            counts += torch.bincount(idx, minlength=num_layers * num_experts)
            buf = []

        for seq in rollout_routed_experts:
            buf.append(torch.as_tensor(seq).reshape(-1, num_layers, topk))
            if len(buf) >= chunk_size:
                flush()
        flush()
        return counts.view(num_layers, num_experts).cpu()

    counts = torch.zeros(num_layers, num_experts, dtype=torch.long)
    if not len(rollout_routed_experts):
        return counts
    all_ids = torch.cat(
        [
            torch.as_tensor(seq).reshape(-1, num_layers, topk)
            for seq in rollout_routed_experts
        ],
        dim=0,
    )
    for layer in range(num_layers):
        counts[layer] = torch.bincount(all_ids[:, layer, :].reshape(-1), minlength=num_experts)
    return counts


def greedy_placement(layer_counts: torch.Tensor, ep_size: int) -> torch.Tensor:
    """Greedy balanced placement of one layer's experts.

    Returns ``perm`` of shape [num_experts]: logical expert id -> physical slot id.
    Physical slot ``r * (E // ep_size) + j`` lives on EP rank ``r``; every rank
    receives exactly ``E // ep_size`` experts.
    """
    num_experts = layer_counts.numel()
    slots_per_rank = num_experts // ep_size
    perm = torch.empty(num_experts, dtype=torch.long)
    rank_load = [0] * ep_size
    rank_next = [0] * ep_size
    order = torch.argsort(layer_counts, descending=True).tolist()
    for expert in order:
        # least-loaded rank that still has a free slot (capacity = slots_per_rank)
        rank = min(
            (r for r in range(ep_size) if rank_next[r] < slots_per_rank),
            key=lambda r: (rank_load[r], r),
        )
        perm[expert] = rank * slots_per_rank + rank_next[rank]
        rank_next[rank] += 1
        rank_load[rank] += int(layer_counts[expert])
    return perm


def build_layer_mappings(load_counts: torch.Tensor, ep_size: int) -> dict[int, torch.Tensor]:
    """Per-layer logical->slot mapping from aggregated routing counts."""
    return {layer: greedy_placement(load_counts[layer], ep_size) for layer in range(load_counts.shape[0])}


def layer_load_ratios(counts: torch.Tensor, ep_size: int) -> list[float]:
    """Per-layer max/mean card load ratio under default contiguous placement."""
    num_experts = counts.shape[1]
    per_card = counts.reshape(counts.shape[0], ep_size, num_experts // ep_size).sum(-1).float()
    mean = per_card.mean(dim=1).clamp_min(1.0)
    return (per_card.max(dim=1).values / mean).tolist()


# ────────────────────────────────────────────────────────────────────────
# Model traversal & weight permutation
# ────────────────────────────────────────────────────────────────────────

def _router_and_experts(model_chunk):
    """Yield ``(global_layer_id, mlp)`` for every MoE decoder layer in ``model_chunk``."""
    from megatron.core.transformer.transformer_layer import TransformerLayer

    for module in model_chunk.modules():
        if not isinstance(module, TransformerLayer):
            continue
        if getattr(module, "is_mtp_layer", False):
            continue
        mlp = getattr(module, "mlp", None)
        if mlp is None or getattr(mlp, "router", None) is None:
            continue
        yield module.layer_number - 1, mlp


@torch.no_grad()
def apply_permutation_to_model(
    model, delta: dict[int, torch.Tensor], ep_rank: int, ep_size: int, ep_group=None
) -> bool:
    """Apply a physical-slot permutation to every MoE layer in ``model``.

    ``delta[layer]`` maps old physical slot -> new physical slot.  Router rows
    and routed-expert weights (``linear_fc1``/``linear_fc2``) are moved by the
    same mapping.  Returns True if any layer was changed.
    """
    changed = False
    for model_chunk in model:
        for layer_id, mlp in _router_and_experts(model_chunk):
            if layer_id not in delta:
                continue
            d = delta[layer_id]
            if torch.equal(d, torch.arange(d.numel(), dtype=d.dtype)):
                continue  # layout unchanged: skip the weight exchange
            changed = True

            router_weight = mlp.router.weight
            new_weight = torch.empty_like(router_weight)
            dev_d = d.to(router_weight.device)
            new_weight[dev_d] = router_weight.detach()
            router_weight.data.copy_(new_weight)

            _permute_local_experts(mlp, dev_d, ep_rank, ep_size, ep_group)
    return changed


@torch.no_grad()
def _permute_local_experts(mlp, delta: torch.Tensor, ep_rank: int, ep_size: int, ep_group) -> None:
    """Move expert weights across EP ranks according to physical delta (old slot -> new slot)."""
    num_local = mlp.num_local_experts
    num_experts = num_local * ep_size
    this_rank_slots = torch.arange(ep_rank * num_local, (ep_rank + 1) * num_local)
    # old slot -> new slot: inverse to find which old slot lands in each new slot
    inv = torch.empty(num_experts, dtype=torch.long)
    inv[delta.cpu()] = torch.arange(num_experts)
    src_slots = inv[this_rank_slots]  # new local slot j <- old slot src_slots[j]

    for name in ("linear_fc1", "linear_fc2"):
        linear = getattr(mlp.experts, name, None)
        if linear is None:
            continue
        local = torch.stack([getattr(linear, f"weight{i}").detach() for i in range(num_local)]).contiguous()
        if ep_size > 1 and ep_group is not None:
            gathered = torch.empty(
                (num_experts, *local.shape[1:]), dtype=local.dtype, device=local.device
            )
            dist.all_gather_into_tensor(gathered, local, group=ep_group)
        else:
            gathered = local
        selected = gathered[src_slots.to(gathered.device)].clone()
        for j in range(num_local):
            getattr(linear, f"weight{j}").data.copy_(selected[j])


def compute_delta(old_perm: torch.Tensor | None, target_perm: torch.Tensor) -> torch.Tensor:
    """Physical-slot delta taking layout ``old_perm`` (logical->slot) to ``target_perm``."""
    num_experts = target_perm.numel()
    if old_perm is None:
        old_perm = torch.arange(num_experts)
    delta = torch.empty(num_experts, dtype=torch.long)
    delta[old_perm] = target_perm
    return delta


# ────────────────────────────────────────────────────────────────────────
# Load monitor (per-rank per-layer token counts during forward)
# ────────────────────────────────────────────────────────────────────────

def install_monitor(model) -> None:
    """Register forward pre-hooks on each MoE layer's experts to record token counts."""
    global _MONITOR_COUNTS
    _MONITOR_COUNTS = {}

    def make_hook(layer_id):
        def _hook(module, args):
            tokens_per_expert = args[1] if len(args) > 1 else None
            if tokens_per_expert is None:
                return
            try:
                n = int(tokens_per_expert.sum().item())
            except Exception:
                return
            _MONITOR_COUNTS[layer_id] = _MONITOR_COUNTS.get(layer_id, 0) + n
        return _hook

    for model_chunk in model:
        for layer_id, mlp in _router_and_experts(model_chunk):
            mlp.experts.register_forward_pre_hook(make_hook(layer_id))


def reset_monitor() -> None:
    if _MONITOR_COUNTS is not None:
        _MONITOR_COUNTS.clear()


def flush_monitor(rank: int, step: int, out_dir: str, meta: dict | None = None) -> None:
    """Append one JSON line with this rank's per-layer token counts."""
    if _MONITOR_COUNTS is None:
        return
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"rank{rank}.jsonl")
    record = {"step": step, "rank": rank, "counts": {str(k): v for k, v in sorted(_MONITOR_COUNTS.items())}}
    if meta:
        record.update(meta)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
