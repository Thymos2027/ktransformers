# SPDX-License-Identifier: Apache-2.0
"""Strata-style online time-cost admission policy for generic MoE expert residency.

Operates strictly on live per-request routing counts (consumed from kt-kernel's
native C++ counters). Uses zero offline profiles and allows 0-swap windows once
the resident set converges.
"""
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple


@dataclass(frozen=True)
class Promotion:
    layer: int
    slot: int
    old: int
    new: int
    net_gain_us: float
    delta_hits: float
    was_cached: bool


class StrataPolicy:
    """Bounded online hot-expert residency policy with time-cost admission."""

    def __init__(
        self,
        num_experts: int = 256,
        budget: int = 16,
        max_per_layer: int = 3,
        decay: float = 0.85,
        horizon_steps: float = 180.0,
        miss_us: float = 62.0,
        cost_cached_us: float = 150.0,
        cost_cold_us: float = 550.0,
        margin: float = 1.5,
        hysteresis_ratio: float = 1.25,
        min_score: float = 2.0,
        min_dwell: int = 2,
        cooldown: int = 2,
        allow_cold: bool = True,
    ):
        if num_experts < 1 or budget < 1 or max_per_layer < 1:
            raise ValueError('Invalid expert/budget geometry')
        if not (0.0 <= decay < 1.0) or horizon_steps <= 0 or miss_us <= 0:
            raise ValueError('Invalid EWMA/cost parameters')
        if cost_cached_us < 0 or cost_cold_us < 0 or margin < 1.0 or hysteresis_ratio < 1.0:
            raise ValueError('Invalid admission thresholds')
        if min_dwell < 0 or cooldown < 0:
            raise ValueError('Invalid dwell/cooldown')

        self.num_experts = num_experts
        self.budget = budget
        self.max_per_layer = max_per_layer
        self.decay = decay
        self.horizon_steps = horizon_steps
        self.miss_us = miss_us
        self.cost_cached_us = cost_cached_us
        self.cost_cold_us = cost_cold_us
        self.margin = margin
        self.hysteresis_ratio = hysteresis_ratio
        self.min_score = min_score
        self.min_dwell = min_dwell
        self.cooldown_windows = cooldown
        self.allow_cold = allow_cold

        self.slots: Dict[int, List[int]] = {}
        self.resident_sets: Dict[int, Set[int]] = {}
        self.ewma: Dict[int, List[float]] = {}
        self.ewma_weight: float = 0.0
        self.dwell: Dict[int, List[int]] = {}
        self.cooldown: Dict[int, List[int]] = {}
        self.windows_evaluated: int = 0
        self.zero_swap_windows: int = 0
        self.total_promotions: int = 0

    def reset(self, initial_slots: Dict[int, Sequence[int]]) -> None:
        if not initial_slots:
            raise ValueError('initial_slots cannot be empty')
        self.slots = {}
        self.resident_sets = {}
        self.ewma = {}
        self.dwell = {}
        self.cooldown = {}
        for layer, ids in initial_slots.items():
            ids_list = [int(x) for x in ids]
            if not ids_list or len(set(ids_list)) != len(ids_list):
                raise ValueError(f'Duplicate or empty resident slots on layer {layer}')
            if any(not (0 <= e < self.num_experts) for e in ids_list):
                raise ValueError(f'Out-of-range expert id on layer {layer}')
            self.slots[layer] = ids_list
            self.resident_sets[layer] = set(ids_list)
            self.ewma[layer] = [0.0] * self.num_experts
            # Start prefill-seeded slots eligible immediately so dead prefill-only slots can swap out fast.
            self.dwell[layer] = [self.min_dwell] * len(ids_list)
            self.cooldown[layer] = [0] * self.num_experts
        self.ewma_weight = 0.0
        self.windows_evaluated = 0
        self.zero_swap_windows = 0
        self.total_promotions = 0

    def plan(
        self,
        layer_counts: Dict[int, Sequence[int]],
        window_steps: int,
        is_cached: Callable[[int, int], bool],
        inflight_slots: Optional[Set[Tuple[int, int]]] = None,
        inflight_experts: Optional[Set[Tuple[int, int]]] = None,
    ) -> List[Promotion]:
        if window_steps <= 0 or not self.slots:
            return []
        locked_slots = inflight_slots or set()
        locked_experts = inflight_experts or set()

        self.windows_evaluated += 1
        self.ewma_weight = self.decay * self.ewma_weight + float(window_steps)
        inv_weight = 1.0 / max(self.ewma_weight, 1e-9)

        candidates: List[Promotion] = []
        for layer, slots in self.slots.items():
            counts = layer_counts.get(layer)
            ew = self.ewma[layer]
            cd = self.cooldown[layer]
            dw = self.dwell[layer]
            rset = self.resident_sets[layer]

            if counts is not None:
                if len(counts) != self.num_experts:
                    raise ValueError(f'Layer {layer} counts length {len(counts)} != {self.num_experts}')
                d = self.decay
                for e in range(self.num_experts):
                    ew[e] = d * ew[e] + float(counts[e])
                    if cd[e] > 0:
                        cd[e] -= 1
            else:
                d = self.decay
                for e in range(self.num_experts):
                    ew[e] *= d
                    if cd[e] > 0:
                        cd[e] -= 1

            for sl in range(len(slots)):
                dw[sl] += 1

            elig_slots = [
                sl for sl in range(len(slots))
                if dw[sl] >= self.min_dwell and (layer, sl) not in locked_slots
            ]
            if not elig_slots:
                continue
            elig_slots.sort(key=lambda sl: (ew[slots[sl]], sl))

            hots = [
                e for e in range(self.num_experts)
                if e not in rset
                and cd[e] == 0
                and (layer, e) not in locked_experts
                and ew[e] >= self.min_score
            ]
            if not hots:
                continue
            hots.sort(key=lambda e: (-ew[e], e))

            pair_limit = min(self.max_per_layer, len(elig_slots), len(hots))
            for i in range(pair_limit):
                sl = elig_slots[i]
                cold = slots[sl]
                hot = hots[i]
                rate_hot = ew[hot] * inv_weight
                rate_cold = ew[cold] * inv_weight
                if rate_hot <= self.hysteresis_ratio * rate_cold:
                    continue
                was_cached = bool(is_cached(layer, hot))
                if not was_cached and not self.allow_cold:
                    continue
                delta_hits = (rate_hot - rate_cold) * self.horizon_steps
                cost_us = self.cost_cached_us if was_cached else self.cost_cold_us
                net_gain_us = delta_hits * self.miss_us - cost_us * self.margin
                if net_gain_us > 0.0:
                    candidates.append(
                        Promotion(
                            layer=layer,
                            slot=sl,
                            old=cold,
                            new=hot,
                            net_gain_us=net_gain_us,
                            delta_hits=delta_hits,
                            was_cached=was_cached,
                        )
                    )

        candidates.sort(key=lambda p: (-p.net_gain_us, p.layer, p.slot))
        chosen = candidates[: self.budget]
        if not chosen:
            self.zero_swap_windows += 1
        return chosen

    def commit(self, items: Iterable[Promotion]) -> Set[int]:
        items_list = list(items)
        for item in items_list:
            if self.slots[item.layer][item.slot] != item.old:
                raise RuntimeError(
                    f'Slot drift on L{item.layer} slot {item.slot}: expected {item.old}, got {self.slots[item.layer][item.slot]}'
                )
            if item.new in self.resident_sets[item.layer]:
                raise RuntimeError(f'Duplicate resident expert E{item.new} on L{item.layer}')
        affected: Set[int] = set()
        for item in items_list:
            self.resident_sets[item.layer].remove(item.old)
            self.resident_sets[item.layer].add(item.new)
            self.slots[item.layer][item.slot] = item.new
            self.dwell[item.layer][item.slot] = 0
            self.cooldown[item.layer][item.old] = self.cooldown_windows
            affected.add(item.layer)
        self.total_promotions += len(items_list)
        return affected
