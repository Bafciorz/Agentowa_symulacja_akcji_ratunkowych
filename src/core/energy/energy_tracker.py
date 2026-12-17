"""
Stanowy licznik zapasu glikogenu pojedynczego agenta `Rescuer` (`RescuerEnergyTracker`).
Całkowicie odseparowany od grafów `nx.DiGraph` i trasowania A*.

Źródła literaturowe:
- Jentjens & Jeukendrup (2003), Sports Medicine, 33(2), 117-144 (zapas 8370 kJ, resynteza 24.5 kJ/min).
- Wu & Wang (2002), Ergonomics, 45(4), 280-289 (samoregulacja tempa do 0.85x poniżej 30% energii).
"""

from __future__ import annotations

from typing import Optional

from src.core.energy.energy_interface import (
    AbstractRescuerEnergyTracker,
    RescuerPhysiologyConfig,
)


class RescuerEnergyTracker(AbstractRescuerEnergyTracker):
    """
    Śledzi bieżący zapas glikogenu [kJ] ratownika, leniwą regenerację w bazie (`Jentjens & Jeukendrup, 2003`)
    oraz płynny modyfikator zmęczeniowy prędkości `K_fatigue` (`Wu & Wang, 2002`).
    """

    def __init__(
        self,
        physiology: Optional[RescuerPhysiologyConfig] = None,
        initial_energy_kj: Optional[float] = None,
    ) -> None:
        self._physiology = physiology or RescuerPhysiologyConfig()
        init_kj = self._physiology.max_glycogen_kj if initial_energy_kj is None else float(initial_energy_kj)
        self._energy_kj: float = max(0.0, min(self._physiology.max_glycogen_kj, init_kj))
        self._idle_since_min: Optional[float] = 0.0

    @property
    def physiology(self) -> RescuerPhysiologyConfig:
        return self._physiology

    def current_energy_kj(self, now_min: float) -> float:
        """
        Zwraca aktualny zapas glikogenu [kJ] w chwili `now_min` z leniwym doliczeniem resyntezy w `IDLE`
        (`24.5 kJ/min` wg Jentjens & Jeukendrup, 2003 — bez mutowania stanu przy odczycie).
        """
        if self._idle_since_min is not None and now_min > self._idle_since_min:
            elapsed_idle = float(now_min) - self._idle_since_min
            recovered = elapsed_idle * self._physiology.base_recovery_kj_per_min
            return min(self._physiology.max_glycogen_kj, self._energy_kj + recovered)
        return self._energy_kj

    def energy_ratio(self, now_min: float) -> float:
        """Zwraca stosunek `current_energy_kj(now_min) / max_glycogen_kj` w `[0.0, 1.0]`."""
        if self._physiology.max_glycogen_kj <= 0.0:
            return 0.0
        return max(0.0, min(1.0, self.current_energy_kj(now_min) / self._physiology.max_glycogen_kj))

    def speed_fatigue_modifier(self, now_min: float) -> float:
        """
        Zwraca płynny mnożnik prędkości marszu `K_fatigue` (Wu & Wang, 2002):
        - `1.0` dla `r >= 0.30`,
        - liniowy spadek do `0.85` dla `0 <= r < 0.30` (bez zatrzymywania ratownika na szlaku).
        """
        r = self.energy_ratio(now_min)
        threshold = self._physiology.fatigue_threshold_ratio
        min_mod = self._physiology.min_fatigue_speed_modifier
        if threshold <= 0.0 or r >= threshold:
            return 1.0
        return min_mod + (1.0 - min_mod) * (r / threshold)

    def mark_idle_in_base(self, now_min: float) -> None:
        """Rozpoczyna leniwą resyntezę glikogenu po powrocie ratownika do stacji macierzystej."""
        self._energy_kj = self.current_energy_kj(now_min)
        self._idle_since_min = float(now_min)

    def mark_active_departure(self, now_min: float) -> None:
        """Zatwierdza zregenerowaną energię w momencie opuszczenia stacji macierzystej."""
        self._energy_kj = self.current_energy_kj(now_min)
        self._idle_since_min = None

    def consume_kj(self, energy_kj: float, now_min: float) -> float:
        """Pobiera `energy_kj` z zapasu glikogenu ratownika i zwraca faktycznie odjętą wartość [kJ]."""
        if self._idle_since_min is not None:
            self.mark_active_departure(now_min)
        demand = max(0.0, float(energy_kj))
        spent = min(self._energy_kj, demand)
        self._energy_kj = max(0.0, self._energy_kj - spent)
        return spent

    def can_afford_kj(
        self,
        now_min: float,
        required_kj: float,
        min_reserve_ratio: Optional[float] = None,
    ) -> bool:
        """Sprawdza, czy po odjęciu `required_kj` pozostanie bezpieczna rezerwa `>= reserve_ratio * E_max`."""
        ratio = self._physiology.min_mission_reserve_ratio if min_reserve_ratio is None else float(min_reserve_ratio)
        reserve_kj = max(0.0, ratio) * self._physiology.max_glycogen_kj
        available_kj = self.current_energy_kj(now_min)
        return (available_kj - max(0.0, float(required_kj))) >= reserve_kj - 1e-9
