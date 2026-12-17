"""
Moduł Core (Model Agentowy & DES SimPy):
- base.py: Stacja ratunkowa GOPR (RescueBase) i katalog lokalizacji kandydujących (RescueBaseCatalog).
- config.py: Centralny loader konfiguracji symulacji z JSON (SimulationConfig).
- patrol.py: Polityka i struktura patroli/grup ratowniczych GOPR (Dwójka, Szybka Trójka STP, zespół noszowy).
- incident.py: Encja incydentu, zegary i bariery zdarzeniowe SimPy.
- rescuer.py: Agent Ratownik (maszyna stanów, ruch krawędź po krawędzi, przerwania Interrupt).
- dispatcher.py: Agent Dyspozytor (formowanie grup, kolejka Triage, wywłaszczanie).
- equipment/: Katalog sprzętu specjalistycznego, masy ekwipunku i reguły zapotrzebowania.
- energy/: Bezstanowy model metaboliczny, licznik glikogenu ratownika i estymator kosztu misji.
- mobility/: Współdzielony kontroler stanu quada ATV dla zespołu ratowniczego.
- evacuation/: Kinematyka transportu poszkodowanego i wybór działającej placówki z dojazdem karetki.
- dispatch/: Ewaluator kwalifikowalności patroli na szlaku (`FULL_ASSIGNMENT`, `FIRST_RESPONDER`, `EQUIPMENT_SUPPORT`).
"""

from src.core.base import RescueBase, RescueBaseCatalog, wgs84_to_epsg2180
from src.core.config import (
    ArrivalProcessConfig,
    DEFAULT_SIMULATION_CONFIG_PATH,
    DispatchParamsConfig,
    IncidentTypeConfig,
    PathsConfig,
    SearchParamsConfig,
    SimulationConfig,
    SimulationParamsConfig,
    SpatialConfig,
    StaffingBudgetConfig,
    TerrainHotspotConfig,
)
from src.core.dispatch import (
    AbstractDispatchEligibilityEvaluator,
    CandidateDispatchDecision,
    DispatchEligibilityConfig,
    DispatchEligibilityEvaluator,
    EligibilityVerdict,
    MissionRole,
)
from src.core.dispatcher import Dispatcher
from src.core.energy import (
    AbstractMissionEnergyEstimator,
    AbstractRescuerEnergyTracker,
    AbstractRescuerMetabolicModel,
    MissionEnergyEstimator,
    PandolfRescuerMetabolicModel,
    RescuerActivityMode,
    RescuerEnergyTracker,
    RescuerPhysiologyConfig,
)
from src.core.equipment import (
    AbstractEquipmentRequirementPolicy,
    EquipmentItem,
    EquipmentLoadSpec,
    GOPREquipmentRequirementPolicy,
)
from src.core.evacuation import (
    AbstractEvacuationPolicy,
    EvacuationKinematicsConfig,
    EvacuationMode,
    EvacuationPlan,
    EvacuationPolicy,
)
from src.core.incident import Incident, Priority
from src.core.mobility import (
    AbstractQuadMobilityController,
    QuadGaragePolicyConfig,
    QuadMobilityController,
)
from src.core.patrol import PatrolGroup, PatrolPolicy
from src.core.rescuer import Rescuer, RescuerState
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
    "SearchParamsConfig",
    "DispatchParamsConfig",
    "SimulationParamsConfig",
    "PatrolGroup",
    "PatrolPolicy",
    "Incident",
    "Priority",
    "Rescuer",
    "RescuerState",
    "Dispatcher",
    "TerrainSpatialSampler",
    "EquipmentItem",
    "EquipmentLoadSpec",
    "AbstractEquipmentRequirementPolicy",
    "GOPREquipmentRequirementPolicy",
    "RescuerActivityMode",
    "RescuerPhysiologyConfig",
    "AbstractRescuerMetabolicModel",
    "PandolfRescuerMetabolicModel",
    "AbstractRescuerEnergyTracker",
    "RescuerEnergyTracker",
    "AbstractMissionEnergyEstimator",
    "MissionEnergyEstimator",
    "QuadGaragePolicyConfig",
    "AbstractQuadMobilityController",
    "QuadMobilityController",
    "EvacuationMode",
    "EvacuationKinematicsConfig",
    "EvacuationPlan",
    "AbstractEvacuationPolicy",
    "EvacuationPolicy",
    "MissionRole",
    "CandidateDispatchDecision",
    "DispatchEligibilityConfig",
    "EligibilityVerdict",
    "AbstractDispatchEligibilityEvaluator",
    "DispatchEligibilityEvaluator",
]
