"""
Deklaratywny rejestr doboru potoków taktyk poszukiwawczych (`ProfileTacticSelector`)
dla 6 kategorii osób zaginionych wg ISRID (Open/Closed Principle).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, Dict, Optional

from src.routing.rescuee.rescuee_state import LostPersonCategory
from src.sar.tactics.tactic_interface import TacticPipeline

PipelineFactory = Callable[[int], TacticPipeline]


class AbstractTacticSelector(ABC):
    """Abstrakcyjny kontrakt selektora potoku taktyk dla profilu `LostPersonCategory` (DIP)."""

    @abstractmethod
    def register_category(self, category: LostPersonCategory, factory: PipelineFactory) -> None:
        """Rejestruje lub nadpisuje fabrykę potoku taktyk dla danej kategorii zaginionego."""
        raise NotImplementedError

    @abstractmethod
    def select_pipeline(self, category: LostPersonCategory, patrol_ordinal: int = 0) -> TacticPipeline:
        """Zwraca potok `TacticPipeline` dla kategorii zaginionego i numeru porządkowego patrolu na akcji."""
        raise NotImplementedError


class ProfileTacticSelector(AbstractTacticSelector):
    """
    Domyślny rejestr mapujący `(LostPersonCategory, patrol_ordinal)` na dedykowany potok `TacticPipeline`
    zgodnie z Modelem Koła Rowerowego Koestera i doktryną STP/SPD Grupy Podhalańskiej GOPR.
    """

    def __init__(self, custom_registry: Optional[Dict[LostPersonCategory, PipelineFactory]] = None) -> None:
        self._registry: Dict[LostPersonCategory, PipelineFactory] = dict(custom_registry or {})

    def register_category(self, category: LostPersonCategory, factory: PipelineFactory) -> None:
        """Rejestruje fabrykę potoku taktyk bez konieczności modyfikowania agentów `Rescuer` ani `Dispatcher`."""
        raise NotImplementedError("Szablon metody ProfileTacticSelector.register_category do implementacji w Fazie 5.")

    def select_pipeline(self, category: LostPersonCategory, patrol_ordinal: int = 0) -> TacticPipeline:
        """Zwraca skonfigurowany `TacticPipeline` dla kategorii zaginionego i numeru patrolu (`0, 1, 2, ...`)."""
        raise NotImplementedError("Szablon metody ProfileTacticSelector.select_pipeline do implementacji w Fazie 5.")
