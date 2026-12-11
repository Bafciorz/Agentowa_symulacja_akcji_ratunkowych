"""
Kontrakty kwalifikowalności patroli w `Dispatcher` (`AbstractDispatchEligibilityEvaluator`, `MissionRole`, `EligibilityVerdict`).
Łączy politykę sprzętową (`AbstractEquipmentRequirementPolicy`), estymator energii (`AbstractMissionEnergyEstimator`)
oraz jedno autorytatywne źródło ETA z `Rescuer` / `PatrolGroup`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import enum
from typing import TYPE_CHECKING, FrozenSet, Optional, Sequence

from src.core.equipment.equipment_interface import EquipmentItem
from src.routing.routing_interface import AbstractRoutingService
from src.routing.weather_conditions import WeatherConditions

if TYPE_CHECKING:
    from src.core.incident import Incident
    from src.core.rescuer import Rescuer


class MissionRole(str, enum.Enum):
    """Rola przypisana ratownikowi lub patrolowi przy obsłudze danego incydentu."""

    FULL_ASSIGNMENT = "FULL_ASSIGNMENT"
    FIRST_RESPONDER = "FIRST_RESPONDER"
    EQUIPMENT_SUPPORT = "EQUIPMENT_SUPPORT"


class CandidateDispatchDecision(str, enum.Enum):
    """Decyzja kwalifikacyjna dla kandydującego zespołu ocenianego przez `Dispatcher`."""

    DISPATCH_FULL = "DISPATCH_FULL"
    DISPATCH_AS_FIRST_RESPONDER = "DISPATCH_AS_FIRST_RESPONDER"
    DISPATCH_AS_EQUIPMENT_SUPPORT = "DISPATCH_AS_EQUIPMENT_SUPPORT"
    REJECT_INSUFFICIENT_ENERGY = "REJECT_INSUFFICIENT_ENERGY"
    SKIP_KEEP_RETURNING_NO_EQUIPMENT = "SKIP_KEEP_RETURNING_NO_EQUIPMENT"


@dataclass(frozen=True)
class DispatchEligibilityConfig:
    """
    Parametry decyzyjne przekierowania patrolu ze szlaku.

    :param first_responder_min_eta_gain_min: Minimalny zysk ETA [min] patrolu ze szlaku bez sprzętu względem
        najszybszego zespołu ze sprzętem z bazy, uzasadniający wysłanie patrolu jako `FIRST_RESPONDER`.
    """

    first_responder_min_eta_gain_min: float = 5.0
    enforce_energy_threshold: bool = True
    enforce_equipment_check: bool = True


@dataclass(frozen=True)
class EligibilityVerdict:
    """Wynik oceny kandydującego zespołu pod kątem budżetu energetycznego, sprzętu i przewagi ETA."""

    decision: CandidateDispatchDecision
    assigned_role: Optional[MissionRole] = None
    estimated_eta_min: float = 0.0
    estimated_energy_kj: float = 0.0
    missing_equipment: FrozenSet[EquipmentItem] = field(default_factory=frozenset)

    @property
    def is_eligible(self) -> bool:
        """Czy zespół kwalifikuje się do wysłania na akcję."""
        return self.decision in {
            CandidateDispatchDecision.DISPATCH_FULL,
            CandidateDispatchDecision.DISPATCH_AS_FIRST_RESPONDER,
            CandidateDispatchDecision.DISPATCH_AS_EQUIPMENT_SUPPORT,
        }


class AbstractDispatchEligibilityEvaluator(ABC):
    """Abstrakcyjny kontrakt ewaluatora energii i sprzętu dla `Dispatcher` (SRP / DIP)."""

    @abstractmethod
    def fleet_manages_equipment(self, fleet: Sequence["Rescuer"]) -> bool:
        """Sprawdza, czy w bieżącej symulacji występują stacje `RescueBase` (kompatybilność z trybem `base is None`)."""
        raise NotImplementedError

    @abstractmethod
    def evaluate_candidate_unit(
        self,
        unit: Sequence["Rescuer"],
        unit_eta_min: float,
        incident: "Incident",
        fleet: Sequence["Rescuer"],
        routing_service: AbstractRoutingService,
        now_min: float,
        best_equipped_base_eta_min: Optional[float] = None,
        weather: Optional[WeatherConditions] = None,
    ) -> EligibilityVerdict:
        """
        Ocenia kandydujący zespół (korzystając z przekazanego, wyliczonego w jednym miejscu `unit_eta_min`),
        zwracając pełny `EligibilityVerdict`.
        """
        raise NotImplementedError
