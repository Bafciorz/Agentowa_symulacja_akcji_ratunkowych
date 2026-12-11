"""
Stanowy licznik zapasu glikogenu pojedynczego agenta `Rescuer` (`RescuerEnergyTracker`).
Całkowicie odseparowany od grafów `nx.DiGraph` i trasowania A*.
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
        self._energy_kj: float = (
            float(initial_energy_kj) if initial_energy_kj is not None else self._physiology.max_glycogen_kj
        )
        self._idle_since_min: Optional[float] = 0.0

    @property
    def physiology(self) -> RescuerPhysiologyConfig:
        return self._physiology

    def current_energy_kj(self, now_min: float) -> float:
        """Zwraca aktualny zapas glikogenu [kJ] w chwili `now_min` z uwzględnieniem odpoczynku w bazie."""
        raise NotImplementedError("Szablon metody current_energy_kj do implementacji w Fazie 1.")

    def energy_ratio(self, now_min: float) -> float:
        """Zwraca stosunek `current_energy_kj(now_min) / max_glycogen_kj` w `[0.0, 1.0]`."""
        raise NotImplementedError("Szablon metody energy_ratio do implementacji w Fazie 1.")

    def speed_fatigue_modifier(self, now_min: float) -> float:
        """Zwraca mnożnik prędkości marszu `K_fatigue` w `[min_fatigue_speed_modifier, 1.0]`."""
        raise NotImplementedError("Szablon metody speed_fatigue_modifier do implementacji w Fazie 1.")

    def mark_idle_in_base(self, now_min: float) -> None:
        """Rozpoczyna leniwą resyntezę glikogenu po powrocie ratownika do stacji macierzystej."""
        raise NotImplementedError("Szablon metody mark_idle_in_base do implementacji w Fazie 1.")

    def mark_active_departure(self, now_min: float) -> None:
        """Zatwierdza zregenerowaną energię w momencie opuszczenia stacji macierzystej."""
        raise NotImplementedError("Szablon metody mark_active_departure do implementacji w Fazie 1.")

    def consume_kj(self, energy_kj: float, now_min: float) -> float:
        """Pobiera `energy_kj` z zapasu glikogenu ratownika i zwraca faktycznie odjętą wartość [kJ]."""
        raise NotImplementedError("Szablon metody consume_kj do implementacji w Fazie 1.")

    def can_afford_kj(
        self,
        now_min: float,
        required_kj: float,
        min_reserve_ratio: Optional[float] = None,
    ) -> bool:
        """Sprawdza, czy po odjęciu `required_kj` pozostanie wymagana rezerwa energii."""
        raise NotImplementedError("Szablon metody can_afford_kj do implementacji w Fazie 1.")
