"""
Implementacja ewaluatora kwalifikowalności patroli dla `Dispatcher` (`DispatchEligibilityEvaluator`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Sequence

from src.core.dispatch.eligibility_interface import (
    AbstractDispatchEligibilityEvaluator,
    DispatchEligibilityConfig,
    EligibilityVerdict,
)
from src.core.energy.energy_interface import AbstractMissionEnergyEstimator
from src.core.energy.mission_energy_estimator import MissionEnergyEstimator
from src.core.equipment.equipment_interface import AbstractEquipmentRequirementPolicy
from src.core.equipment.equipment_policy import GOPREquipmentRequirementPolicy
from src.routing.routing_interface import AbstractRoutingService
from src.routing.weather_conditions import WeatherConditions

if TYPE_CHECKING:
    from src.core.incident import Incident
    from src.core.rescuer import Rescuer


class DispatchEligibilityEvaluator(AbstractDispatchEligibilityEvaluator):
    """
    Komponuje `AbstractEquipmentRequirementPolicy` oraz `AbstractMissionEnergyEstimator` (bez własnego
    duplikowania liczenia ETA — przyjmuje autorytatywne `unit_eta_min` z `Rescuer` / `PatrolGroup`).
    """

    def __init__(
        self,
        config: Optional[DispatchEligibilityConfig] = None,
        equipment_policy: Optional[AbstractEquipmentRequirementPolicy] = None,
        energy_estimator: Optional[AbstractMissionEnergyEstimator] = None,
    ) -> None:
        self.config = config or DispatchEligibilityConfig()
        self.equipment_policy: AbstractEquipmentRequirementPolicy = (
            equipment_policy or GOPREquipmentRequirementPolicy()
        )
        self.energy_estimator: AbstractMissionEnergyEstimator = (
            energy_estimator or MissionEnergyEstimator()
        )

    def fleet_manages_equipment(self, fleet: Sequence["Rescuer"]) -> bool:
        """Sprawdza, czy w puli ratowników funkcjonują magazyny sprzętowe `RescueBase`."""
        raise NotImplementedError("Szablon metody fleet_manages_equipment do implementacji w Fazie 3.")

    def _verify_unit_energy_budget(
        self,
        unit: Sequence["Rescuer"],
        incident: "Incident",
        routing_service: AbstractRoutingService,
        now_min: float,
        weather: Optional[WeatherConditions] = None,
    ) -> tuple[bool, float]:
        """Weryfikuje budżet energetyczny wszystkich członków zespołu przy pomocy `energy_estimator`."""
        raise NotImplementedError("Szablon metody _verify_unit_energy_budget do implementacji w Fazie 3.")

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
        """Ocenia kandydujący patrol pod kątem energii i sprzętu, zwracając `EligibilityVerdict`."""
        raise NotImplementedError("Szablon metody evaluate_candidate_unit do implementacji w Fazie 3.")
