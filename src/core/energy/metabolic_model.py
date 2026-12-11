"""
Bezstanowa implementacja kalkulatora fizjologicznego ratownika (`PandolfRescuerMetabolicModel`).
Komponuje bazowy `PandolfEnergyModel` (dla podejść i terenu płaskiego G >= 0 — bez duplikowania wzoru Pandolfa 1977),
rozszerzając go o poprawkę zejść USARIEM (Santee et al., 2001 / Looney et al., 2019), koszt jazdy ATV (Burr et al., 2010)
oraz pracę medyczną ON_SCENE / RKO (Baubin et al., 1996 / Ainsworth et al., 2011).
"""

from __future__ import annotations

from typing import Optional

from src.core.energy.energy_interface import (
    AbstractRescuerMetabolicModel,
    RescuerActivityMode,
    RescuerPhysiologyConfig,
)
from src.routing.rescuee.energy_model import AbstractEnergyModel, PandolfEnergyModel
from src.routing.terrain_geometry import EdgeGeometry
from src.routing.weather_conditions import WeatherConditions


class PandolfRescuerMetabolicModel(AbstractRescuerMetabolicModel):
    """
    Oblicza wydatek energetyczny [kJ] marszu (komponując bazowy `PandolfEnergyModel` dla G >= 0
    z korektą zejścia Santee 2001 dla G < 0), jazdy quadem ATV oraz pracy na miejscu `ON_SCENE`.
    """

    def __init__(
        self,
        physiology: Optional[RescuerPhysiologyConfig] = None,
        base_pandolf_model: Optional[AbstractEnergyModel] = None,
    ) -> None:
        self._physiology = physiology or RescuerPhysiologyConfig()
        self.base_pandolf_model: AbstractEnergyModel = base_pandolf_model or PandolfEnergyModel()

    @property
    def physiology(self) -> RescuerPhysiologyConfig:
        return self._physiology

    def calculate_walking_energy_kj(
        self,
        geometry: EdgeGeometry,
        duration_min: float,
        total_load_kg: float,
        weather: Optional[WeatherConditions] = None,
    ) -> float:
        """
        Oblicza koszt energetyczny marszu [kJ]:
        - dla `geometry.delta_h_m >= 0` deleguje do `base_pandolf_model.calculate_move_energy(...)`,
        - dla `geometry.delta_h_m < 0` stosuje poprawkę zejścia USARIEM (Santee et al., 2001).
        """
        raise NotImplementedError("Szablon metody calculate_walking_energy_kj do implementacji w Fazie 1.")

    def calculate_atv_riding_energy_kj(
        self,
        duration_min: float,
        weather: Optional[WeatherConditions] = None,
    ) -> float:
        """Oblicza koszt energetyczny jazdy quadem ATV [kJ] na podstawie `atv_riding_met` (Burr et al., 2010)."""
        raise NotImplementedError("Szablon metody calculate_atv_riding_energy_kj do implementacji w Fazie 1.")

    def calculate_stationary_work_energy_kj(
        self,
        duration_min: float,
        activity_mode: RescuerActivityMode,
        weather: Optional[WeatherConditions] = None,
    ) -> float:
        """Oblicza koszt energetyczny działań medycznych na miejscu [kJ] (RKO / zaopatrzenie urazów)."""
        raise NotImplementedError("Szablon metody calculate_stationary_work_energy_kj do implementacji w Fazie 1.")
