"""
Generator dopuszczalnych alokacji początkowych oraz 4 operatory sąsiedztwa dla problemu
Joint Facility Location & Staffing (zachowujące budżet i ograniczenia fizyczne stacji GOPR).
"""

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.core.base import RescueBase, RescueBaseCatalog
from src.core.config import SimulationConfig
from src.optimization.models import (
    AllocationDict,
    canonical_allocation_key,
    normalize_allocation_dict,
)


class FeasibleNeighborhoodExplorer:
    """
    Generator dopuszczalnych punktów startowych i sąsiadów dla problemu
    Joint Facility Location & Staffing.

    Gwarantuje zachowanie niezmienników w każdym kroku:
    1. Liczba aktywnych baz K należy do [min_active_bases, max_active_bases].
    2. Dokładne wykorzystanie budżetu: sum(pro) == B_pro, sum(vol) == B_vol, sum(quads) == B_quads.
    3. Poszanowanie ograniczeń każdej lokalizacji: allow_volunteers, allow_quads, max_staff, max_quads.
    4. Zakaz pozostawiania quadów w pustej bazie bez obsady ludzkiej (gdy budżet kadrowy > 0).
    """

    def __init__(
        self,
        catalog: RescueBaseCatalog,
        config: SimulationConfig,
        min_active_bases: int = 2,
        prefer_pair_transfers: bool = True,
        operator_weights: Tuple[float, float, float, float] = (0.35, 0.20, 0.30, 0.15),
        patrol_profile: Optional[str] = None,
    ):
        self.catalog = catalog
        self.config = config
        self.candidates: List[RescueBase] = catalog.all_candidates()
        if not self.candidates:
            raise ValueError("Katalog baz kandydujących jest pusty.")

        self.base_map: Dict[str, RescueBase] = {b.base_id: b for b in self.candidates}
        self.all_base_ids: List[str] = [b.base_id for b in self.candidates]

        self.pro_budget: int = int(config.staffing.professionals)
        self.vol_budget: int = int(config.staffing.volunteers)
        self.quad_budget: int = int(config.staffing.quads)
        self.total_staff_budget: int = self.pro_budget + self.vol_budget

        max_possible_k = len(self.candidates)
        if self.total_staff_budget > 0:
            max_possible_k = min(max_possible_k, self.total_staff_budget)

        self.max_active_bases: int = min(int(config.staffing.max_active_bases), max_possible_k)
        if self.max_active_bases < 1:
            raise ValueError("Brak możliwości otwarcia choćby 1 bazy przy zadanym budżecie.")
        self.min_active_bases: int = min(max(1, int(min_active_bases)), self.max_active_bases)

        self.prefer_pair_transfers: bool = bool(prefer_pair_transfers)
        policy = config.get_patrol_policy(patrol_profile)
        self.min_patrol_size: int = max(1, int(policy.min_patrol_size))
        self.preferred_min_base_staff: int = (
            2
            if (
                self.prefer_pair_transfers
                and self.min_patrol_size >= 2
                and self.total_staff_budget >= 2 * self.min_active_bases
            )
            else 1
        )

        w_arr = np.asarray(operator_weights, dtype=float)
        self.operator_probs: np.ndarray = w_arr / float(np.sum(w_arr))
        self.operator_names: Tuple[str, ...] = (
            "transfer_resource",
            "swap_staff_roles",
            "relocate_base",
            "split_or_merge_base",
        )

    # ------------------------------------------------------------------
    # Walidacja niezmienników
    # ------------------------------------------------------------------

    def validate_allocation_dict(self, alloc: AllocationDict) -> List[str]:
        """Sprawdza pełny zestaw więzów budżetowych, pojemnościowych i domenowych."""
        norm = normalize_allocation_dict(alloc)
        violations: List[str] = []

        if not (self.min_active_bases <= len(norm) <= self.max_active_bases):
            violations.append(
                f"Liczba aktywnych baz ({len(norm)}) poza zakresem "
                f"[{self.min_active_bases}, {self.max_active_bases}]."
            )

        sum_pro = sum(s["professionals"] for s in norm.values())
        sum_vol = sum(s["volunteers"] for s in norm.values())
        sum_quads = sum(s["quads"] for s in norm.values())

        if sum_pro != self.pro_budget:
            violations.append(f"Niezachowany budżet zawodowców ({sum_pro} != {self.pro_budget}).")
        if sum_vol != self.vol_budget:
            violations.append(f"Niezachowany budżet ochotników ({sum_vol} != {self.vol_budget}).")
        if sum_quads != self.quad_budget:
            violations.append(f"Niezachowany budżet quadów ({sum_quads} != {self.quad_budget}).")

        for bid, spec in norm.items():
            if bid not in self.base_map:
                violations.append(f"Nieznana baza '{bid}'.")
                continue
            if self.total_staff_budget > 0 and (spec["professionals"] + spec["volunteers"] == 0) and spec["quads"] > 0:
                violations.append(f"[{bid}] Quady przypisane do bazy bez obsady ludzkiej.")

        if not violations:
            try:
                bases = self.catalog.build_configuration(
                    staffing_by_base=norm,
                    max_active_bases=self.config.staffing.max_active_bases,
                    clamp=False,
                )
                violations.extend(self.config.validate_staffing_against_budget(bases))
            except (KeyError, ValueError) as exc:
                violations.append(str(exc))

        return violations

    def _subset_can_fit_budget(self, subset_ids: Sequence[str]) -> bool:
        subset = [self.base_map[bid] for bid in subset_ids]
        if sum(b.max_staff for b in subset) < self.total_staff_budget:
            return False
        if sum(b.max_staff for b in subset if b.allow_volunteers) < self.vol_budget:
            return False
        if sum(b.max_quads for b in subset if b.allow_quads) < self.quad_budget:
            return False
        if self.total_staff_budget > 0 and len(subset) > self.total_staff_budget:
            return False
        mountain_count = sum(1 for b in subset if not b.allow_volunteers)
        if self.total_staff_budget > 0 and mountain_count > self.pro_budget:
            return False
        return True

    # ------------------------------------------------------------------
    # Losowanie dopuszczalnego rozwiązania początkowego
    # ------------------------------------------------------------------

    def random_feasible_allocation(
        self,
        rng: np.random.Generator,
        max_attempts: int = 300,
    ) -> AllocationDict:
        """Losuje w pełni dopuszczalną alokację wykorzystującą dokładnie cały budżet."""
        max_k_for_pairs = (
            max(self.min_active_bases, min(self.max_active_bases, self.total_staff_budget // 2))
            if (self.prefer_pair_transfers and self.total_staff_budget >= 2 * self.min_active_bases)
            else self.max_active_bases
        )

        for attempt in range(max_attempts):
            upper_k = max_k_for_pairs if attempt < (max_attempts // 2) else self.max_active_bases
            k = int(rng.integers(self.min_active_bases, upper_k + 1))
            chosen_idxs = rng.choice(len(self.all_base_ids), size=k, replace=False)
            chosen_ids = [self.all_base_ids[int(i)] for i in chosen_idxs]
            if not self._subset_can_fit_budget(chosen_ids):
                continue

            alloc = self._distribute_budget_over_subset(chosen_ids, rng)
            if alloc is not None and not self.validate_allocation_dict(alloc):
                return alloc

        sorted_ids = [
            b.base_id
            for b in sorted(
                self.candidates,
                key=lambda b: (int(b.allow_volunteers), int(b.allow_quads), b.max_staff, b.max_quads),
                reverse=True,
            )
        ]
        for k in range(self.max_active_bases, self.min_active_bases - 1, -1):
            subset_ids = sorted_ids[:k]
            if self._subset_can_fit_budget(subset_ids):
                for _ in range(50):
                    alloc = self._distribute_budget_over_subset(subset_ids, rng)
                    if alloc is not None and not self.validate_allocation_dict(alloc):
                        return alloc

        raise ValueError(
            "Nie udało się wygenerować dopuszczalnej alokacji baz dla zadanego budżetu i katalogu."
        )

    def _distribute_budget_over_subset(
        self,
        subset_ids: Sequence[str],
        rng: np.random.Generator,
    ) -> Optional[AllocationDict]:
        alloc: AllocationDict = {
            bid: {"professionals": 0, "volunteers": 0, "quads": 0} for bid in subset_ids
        }
        rem_pro = self.pro_budget
        rem_vol = self.vol_budget
        rem_quads = self.quad_budget

        if self.total_staff_budget > 0:
            mountain_ids = [bid for bid in subset_ids if not self.base_map[bid].allow_volunteers]
            valley_ids = [bid for bid in subset_ids if self.base_map[bid].allow_volunteers]

            for bid in mountain_ids:
                if rem_pro <= 0 or self.base_map[bid].max_staff < 1:
                    return None
                alloc[bid]["professionals"] += 1
                rem_pro -= 1

            shuffled_valleys = list(valley_ids)
            rng.shuffle(shuffled_valleys)
            for bid in shuffled_valleys:
                if self.base_map[bid].max_staff < 1:
                    return None
                if rem_vol > 0 and (rem_pro == 0 or rng.random() < 0.65):
                    alloc[bid]["volunteers"] += 1
                    rem_vol -= 1
                elif rem_pro > 0:
                    alloc[bid]["professionals"] += 1
                    rem_pro -= 1
                elif rem_vol > 0:
                    alloc[bid]["volunteers"] += 1
                    rem_vol -= 1
                else:
                    return None

        while rem_vol > 0:
            eligible = [
                bid
                for bid in subset_ids
                if self.base_map[bid].allow_volunteers
                and (alloc[bid]["professionals"] + alloc[bid]["volunteers"]) < self.base_map[bid].max_staff
            ]
            if not eligible:
                return None
            under_pair = [
                bid
                for bid in eligible
                if (alloc[bid]["professionals"] + alloc[bid]["volunteers"]) < self.preferred_min_base_staff
            ]
            pool = under_pair if under_pair else eligible
            target = pool[int(rng.integers(0, len(pool)))]
            alloc[target]["volunteers"] += 1
            rem_vol -= 1

        while rem_pro > 0:
            eligible = [
                bid
                for bid in subset_ids
                if (alloc[bid]["professionals"] + alloc[bid]["volunteers"]) < self.base_map[bid].max_staff
            ]
            if not eligible:
                return None
            under_pair = [
                bid
                for bid in eligible
                if (alloc[bid]["professionals"] + alloc[bid]["volunteers"]) < self.preferred_min_base_staff
            ]
            pool = under_pair if under_pair else eligible
            target = pool[int(rng.integers(0, len(pool)))]
            alloc[target]["professionals"] += 1
            rem_pro -= 1

        while rem_quads > 0:
            eligible = [
                bid
                for bid in subset_ids
                if self.base_map[bid].allow_quads
                and alloc[bid]["quads"] < self.base_map[bid].max_quads
                and (
                    self.total_staff_budget == 0
                    or (alloc[bid]["professionals"] + alloc[bid]["volunteers"]) > 0
                )
            ]
            if not eligible:
                return None
            target = eligible[int(rng.integers(0, len(eligible)))]
            alloc[target]["quads"] += 1
            rem_quads -= 1

        return normalize_allocation_dict(alloc)

    # ------------------------------------------------------------------
    # Główny wybór sąsiada (4 operatory)
    # ------------------------------------------------------------------

    def propose_neighbor(
        self,
        current_alloc: AllocationDict,
        rng: np.random.Generator,
    ) -> Tuple[AllocationDict, str]:
        """
        Proponuje nowego, dopuszczalnego sąsiada różniącego się od `current_alloc`.
        Zwraca krotkę `(new_allocation_dict, operator_name)`.
        """
        base_norm = normalize_allocation_dict(current_alloc)
        current_key = canonical_allocation_key(base_norm)

        op_indices = list(
            rng.choice(
                len(self.operator_names),
                size=len(self.operator_names),
                replace=False,
                p=self.operator_probs,
            )
        )

        dispatch_table = (
            self._op_transfer_resource,
            self._op_swap_staff_roles,
            self._op_relocate_base,
            self._op_split_or_merge_base,
        )

        for idx in op_indices:
            op_fn = dispatch_table[int(idx)]
            op_name = self.operator_names[int(idx)]
            for _ in range(8):
                candidate = op_fn(base_norm, rng)
                if candidate is None:
                    continue
                cand_norm = normalize_allocation_dict(candidate)
                if canonical_allocation_key(cand_norm) == current_key:
                    continue
                if not self.validate_allocation_dict(cand_norm):
                    return cand_norm, op_name

        for _ in range(20):
            fallback = self.random_feasible_allocation(rng)
            if canonical_allocation_key(fallback) != current_key:
                return fallback, "random_restart_step"
        return base_norm, "noop"

    # ------------------------------------------------------------------
    # Operator 1: Transfer zasobu między aktywnymi bazami
    # ------------------------------------------------------------------

    def _op_transfer_resource(
        self,
        alloc: AllocationDict,
        rng: np.random.Generator,
    ) -> Optional[AllocationDict]:
        active_ids = list(alloc.keys())
        if len(active_ids) < 2:
            return None

        resource_choices: List[str] = []
        if self.pro_budget > 0:
            resource_choices.append("professionals")
        if self.vol_budget > 0:
            resource_choices.append("volunteers")
        if self.quad_budget > 0:
            resource_choices.append("quads")
        if not resource_choices:
            return None

        res = resource_choices[int(rng.integers(0, len(resource_choices)))]
        cand = {bid: dict(spec) for bid, spec in alloc.items()}

        if res == "quads":
            donors = [bid for bid in active_ids if cand[bid]["quads"] >= 1]
            if not donors:
                return None
            src = donors[int(rng.integers(0, len(donors)))]
            receivers = [
                bid
                for bid in active_ids
                if bid != src
                and self.base_map[bid].allow_quads
                and cand[bid]["quads"] < self.base_map[bid].max_quads
                and (
                    self.total_staff_budget == 0
                    or (cand[bid]["professionals"] + cand[bid]["volunteers"]) > 0
                )
            ]
            if not receivers:
                return None
            dst = receivers[int(rng.integers(0, len(receivers)))]
            cand[src]["quads"] -= 1
            cand[dst]["quads"] += 1
            return cand

        delta = 2 if (self.prefer_pair_transfers and rng.random() < 0.35) else 1
        donors = []
        for bid in active_ids:
            if cand[bid][res] < delta:
                continue
            rem_staff = (cand[bid]["professionals"] + cand[bid]["volunteers"]) - delta
            if rem_staff == 0:
                if cand[bid]["quads"] > 0 or (len(active_ids) - 1) < self.min_active_bases:
                    continue
            donors.append(bid)

        if not donors:
            return None

        clean_donors = [
            bid
            for bid in donors
            if ((cand[bid]["professionals"] + cand[bid]["volunteers"]) - delta) == 0
            or ((cand[bid]["professionals"] + cand[bid]["volunteers"]) - delta) >= self.preferred_min_base_staff
        ]
        donor_pool = clean_donors if (clean_donors and rng.random() < 0.75) else donors
        src = donor_pool[int(rng.integers(0, len(donor_pool)))]

        receivers = [
            bid
            for bid in active_ids
            if bid != src
            and (res != "volunteers" or self.base_map[bid].allow_volunteers)
            and (cand[bid]["professionals"] + cand[bid]["volunteers"] + delta) <= self.base_map[bid].max_staff
        ]
        if not receivers:
            return None

        dst = receivers[int(rng.integers(0, len(receivers)))]
        cand[src][res] -= delta
        cand[dst][res] += delta
        return cand

    # ------------------------------------------------------------------
    # Operator 2: Wymiana ról Zawodowiec <-> Ochotnik między bazami
    # ------------------------------------------------------------------

    def _op_swap_staff_roles(
        self,
        alloc: AllocationDict,
        rng: np.random.Generator,
    ) -> Optional[AllocationDict]:
        if self.pro_budget == 0 or self.vol_budget == 0 or len(alloc) < 2:
            return None

        cand = {bid: dict(spec) for bid, spec in alloc.items()}
        pro_valley_bases = [
            bid
            for bid, spec in cand.items()
            if self.base_map[bid].allow_volunteers and spec["professionals"] >= 1
        ]
        vol_bases = [bid for bid, spec in cand.items() if spec["volunteers"] >= 1]

        pairs = [(a, b) for a in pro_valley_bases for b in vol_bases if a != b]
        if not pairs:
            return None

        a_id, b_id = pairs[int(rng.integers(0, len(pairs)))]
        cand[a_id]["professionals"] -= 1
        cand[a_id]["volunteers"] += 1
        cand[b_id]["volunteers"] -= 1
        cand[b_id]["professionals"] += 1
        return cand

    # ------------------------------------------------------------------
    # Operator 3: Przeniesienie bazy w nową lokalizację z katalogu
    # ------------------------------------------------------------------

    def _op_relocate_base(
        self,
        alloc: AllocationDict,
        rng: np.random.Generator,
    ) -> Optional[AllocationDict]:
        active_ids = list(alloc.keys())
        inactive_ids = [bid for bid in self.all_base_ids if bid not in alloc]
        if not active_ids or not inactive_ids:
            return None

        src_id = active_ids[int(rng.integers(0, len(active_ids)))]
        dst_id = inactive_ids[int(rng.integers(0, len(inactive_ids)))]
        dst_meta = self.base_map[dst_id]

        other_ids = [bid for bid in active_ids if bid != src_id]
        cand: AllocationDict = {bid: dict(alloc[bid]) for bid in other_ids}

        rem_pro = int(alloc[src_id]["professionals"])
        rem_vol = int(alloc[src_id]["volunteers"])
        rem_quads = int(alloc[src_id]["quads"])

        dst_pro = 0
        dst_vol = 0
        dst_quads = 0

        if not dst_meta.allow_volunteers and rem_vol > 0:
            valley_others = [
                bid
                for bid in other_ids
                if self.base_map[bid].allow_volunteers and cand[bid]["professionals"] > 0
            ]
            rng.shuffle(valley_others)
            for obid in valley_others:
                while rem_vol > 0 and cand[obid]["professionals"] > 0 and (rem_pro + dst_pro) < dst_meta.max_staff:
                    cand[obid]["professionals"] -= 1
                    cand[obid]["volunteers"] += 1
                    rem_vol -= 1
                    rem_pro += 1

        take_pro = min(rem_pro, dst_meta.max_staff)
        dst_pro += take_pro
        rem_pro -= take_pro

        if dst_meta.allow_volunteers:
            take_vol = min(rem_vol, dst_meta.max_staff - dst_pro)
            dst_vol += take_vol
            rem_vol -= take_vol

        if self.total_staff_budget > 0 and (dst_pro + dst_vol) == 0:
            needed = min(self.preferred_min_base_staff, dst_meta.max_staff)
            for obid in other_ids:
                while (dst_pro + dst_vol) < needed:
                    o_staff = cand[obid]["professionals"] + cand[obid]["volunteers"]
                    if o_staff <= 1:
                        break
                    if cand[obid]["professionals"] > 0:
                        cand[obid]["professionals"] -= 1
                        dst_pro += 1
                    elif dst_meta.allow_volunteers and cand[obid]["volunteers"] > 0:
                        cand[obid]["volunteers"] -= 1
                        dst_vol += 1
                    else:
                        break

        if self.total_staff_budget > 0 and (dst_pro + dst_vol) == 0:
            return None

        if dst_meta.allow_quads and (self.total_staff_budget == 0 or (dst_pro + dst_vol) > 0):
            take_q = min(rem_quads, dst_meta.max_quads)
            dst_quads += take_q
            rem_quads -= take_q

        cand[dst_id] = {
            "professionals": dst_pro,
            "volunteers": dst_vol,
            "quads": dst_quads,
        }

        if not self._absorb_surplus(cand, other_ids, rem_pro=rem_pro, rem_vol=rem_vol, rem_quads=rem_quads, rng=rng):
            return None

        return cand

    # ------------------------------------------------------------------
    # Operator 4: Otwarcie nowej bazy (split) lub zamknięcie/konsolidacja (merge)
    # ------------------------------------------------------------------

    def _op_split_or_merge_base(
        self,
        alloc: AllocationDict,
        rng: np.random.Generator,
    ) -> Optional[AllocationDict]:
        k = len(alloc)
        can_split = (
            k < self.max_active_bases
            and len(alloc) < len(self.all_base_ids)
            and (self.total_staff_budget == 0 or self.total_staff_budget >= k + 1)
        )
        can_merge = k > self.min_active_bases

        if can_split and can_merge:
            do_split = bool(rng.random() < 0.5)
        elif can_split:
            do_split = True
        elif can_merge:
            do_split = False
        else:
            return None

        return self._split_open_base(alloc, rng) if do_split else self._merge_close_base(alloc, rng)

    def _split_open_base(
        self,
        alloc: AllocationDict,
        rng: np.random.Generator,
    ) -> Optional[AllocationDict]:
        inactive_ids = [bid for bid in self.all_base_ids if bid not in alloc]
        if not inactive_ids:
            return None

        new_id = inactive_ids[int(rng.integers(0, len(inactive_ids)))]
        new_meta = self.base_map[new_id]
        cand = {bid: dict(spec) for bid, spec in alloc.items()}
        existing_ids = list(cand.keys())

        target_staff = min(self.preferred_min_base_staff, new_meta.max_staff)
        if self.total_staff_budget == 0:
            target_staff = 0

        new_pro = 0
        new_vol = 0
        new_quads = 0

        for min_keep in (self.preferred_min_base_staff, 1):
            if (new_pro + new_vol) >= target_staff:
                break
            donors = sorted(
                existing_ids,
                key=lambda bid: cand[bid]["professionals"] + cand[bid]["volunteers"],
                reverse=True,
            )
            for dbid in donors:
                while (new_pro + new_vol) < target_staff:
                    d_staff = cand[dbid]["professionals"] + cand[dbid]["volunteers"]
                    if d_staff <= min_keep:
                        break
                    if not new_meta.allow_volunteers:
                        if cand[dbid]["professionals"] > 0:
                            cand[dbid]["professionals"] -= 1
                            new_pro += 1
                        else:
                            break
                    else:
                        if cand[dbid]["volunteers"] > 0 and (cand[dbid]["professionals"] == 0 or rng.random() < 0.5):
                            cand[dbid]["volunteers"] -= 1
                            new_vol += 1
                        elif cand[dbid]["professionals"] > 0:
                            cand[dbid]["professionals"] -= 1
                            new_pro += 1
                        else:
                            break

        if self.total_staff_budget > 0 and (new_pro + new_vol) == 0:
            return None

        if new_meta.allow_quads and new_meta.max_quads >= 1 and rng.random() < 0.5:
            q_donors = [bid for bid in existing_ids if cand[bid]["quads"] >= 2] or [
                bid for bid in existing_ids if cand[bid]["quads"] >= 1
            ]
            if q_donors:
                q_src = q_donors[int(rng.integers(0, len(q_donors)))]
                cand[q_src]["quads"] -= 1
                new_quads += 1

        if (new_pro + new_vol + new_quads) == 0:
            return None

        cand[new_id] = {
            "professionals": new_pro,
            "volunteers": new_vol,
            "quads": new_quads,
        }
        return cand

    def _merge_close_base(
        self,
        alloc: AllocationDict,
        rng: np.random.Generator,
    ) -> Optional[AllocationDict]:
        active_ids = list(alloc.keys())
        if len(active_ids) <= self.min_active_bases:
            return None

        sorted_by_size = sorted(
            active_ids,
            key=lambda bid: alloc[bid]["professionals"] + alloc[bid]["volunteers"] + alloc[bid]["quads"],
        )
        close_pool = sorted_by_size[: max(1, len(sorted_by_size) - 1)]
        close_id = close_pool[int(rng.integers(0, len(close_pool)))]

        other_ids = [bid for bid in active_ids if bid != close_id]
        cand = {bid: dict(alloc[bid]) for bid in other_ids}

        ok = self._absorb_surplus(
            cand,
            other_ids,
            rem_pro=alloc[close_id]["professionals"],
            rem_vol=alloc[close_id]["volunteers"],
            rem_quads=alloc[close_id]["quads"],
            rng=rng,
        )
        return cand if ok else None

    def _absorb_surplus(
        self,
        cand: AllocationDict,
        target_ids: Sequence[str],
        rem_pro: int,
        rem_vol: int,
        rem_quads: int,
        rng: np.random.Generator,
    ) -> bool:
        """Rozdziela nadmiarowe zasoby do wskazanych aktywnych baz z poszanowaniem pojemności."""
        while rem_vol > 0:
            elig = [
                bid
                for bid in target_ids
                if self.base_map[bid].allow_volunteers
                and (cand[bid]["professionals"] + cand[bid]["volunteers"]) < self.base_map[bid].max_staff
            ]
            if not elig:
                return False
            dst = elig[int(rng.integers(0, len(elig)))]
            cand[dst]["volunteers"] += 1
            rem_vol -= 1

        while rem_pro > 0:
            elig = [
                bid
                for bid in target_ids
                if (cand[bid]["professionals"] + cand[bid]["volunteers"]) < self.base_map[bid].max_staff
            ]
            if not elig:
                return False
            dst = elig[int(rng.integers(0, len(elig)))]
            cand[dst]["professionals"] += 1
            rem_pro -= 1

        while rem_quads > 0:
            elig = [
                bid
                for bid in target_ids
                if self.base_map[bid].allow_quads
                and cand[bid]["quads"] < self.base_map[bid].max_quads
                and (
                    self.total_staff_budget == 0
                    or (cand[bid]["professionals"] + cand[bid]["volunteers"]) > 0
                )
            ]
            if not elig:
                return False
            dst = elig[int(rng.integers(0, len(elig)))]
            cand[dst]["quads"] += 1
            rem_quads -= 1

        return True
