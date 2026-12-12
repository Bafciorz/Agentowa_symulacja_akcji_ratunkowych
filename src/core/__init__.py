"""
Moduł Core (Model Agentowy & DES SimPy):
- base.py: Stacja ratunkowa GOPR (RescueBase) i katalog lokalizacji kandydujących (RescueBaseCatalog).
- config.py: Centralny loader konfiguracji symulacji z JSON (SimulationConfig).
- patrol.py: Polityka i struktura patroli/grup ratowniczych GOPR (Dwójka, Szybka Trójka STP, zespół noszowy).
- incident.py: Incydenty i Triage (priorytety zgłoszeń, bariera simpy.AllOf).
- rescuer.py: Agent Ratownik (maszyna stanów, ruch węzeł po węźle, simpy.Interrupt, sprzęt bazy).
- dispatcher.py: Agent Dyspozytor (dysponowanie grup z jednej bazy, kolejkowanie, wywłaszczanie po ETA).
"""

from src.core.base import RescueBase, RescueBaseCatalog, wgs84_to_epsg2180
from src.core.config import (
    ArrivalProcessConfig,
    DEFAULT_SIMULATION_CONFIG_PATH,
    IncidentTypeConfig,
    PathsConfig,
    SimulationConfig,
    SimulationParamsConfig,
    SpatialConfig,
    StaffingBudgetConfig,
    TerrainHotspotConfig,
)
from src.core.patrol import PatrolGroup, PatrolPolicy
from src.core.incident import Incident, Priority
from src.core.rescuer import Rescuer, RescuerState
from src.core.dispatcher import Dispatcher
from src.core.stochastic_generator import TerrainSpatialSampler

__all__ = [
    "RescueBase",
    "RescueBaseCatalog",
    "wgs84_to_epsg2180",
    "DEFAULT_SIMULATION_CONFIG_PATH",
    "SimulationConfig",
    "PathsConfig",
    "ArrivalProcessConfig",
    "IncidentTypeConfig",
    "TerrainHotspotConfig",
    "SpatialConfig",
    "StaffingBudgetConfig",
    "SimulationParamsConfig",
    "PatrolGroup",
    "PatrolPolicy",
    "Incident",
    "Priority",
    "Rescuer",
    "RescuerState",
    "Dispatcher",
    "TerrainSpatialSampler",
]
