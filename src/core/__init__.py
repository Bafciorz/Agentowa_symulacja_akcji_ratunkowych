"""
Moduł Core (Model Agentowy & DES SimPy):
- base.py: Stacja ratunkowa GOPR (RescueBase) i katalog lokalizacji kandydujących (RescueBaseCatalog).
- incident.py: Incydenty i Triage (priorytety zgłoszeń, bariera simpy.AllOf).
- rescuer.py: Agent Ratownik (maszyna stanów, ruch węzeł po węźle, simpy.Interrupt, sprzęt bazy).
- dispatcher.py: Agent Dyspozytor (kolejkowanie zdarzeń, wywłaszczanie po ETA).
"""

from src.core.base import RescueBase, RescueBaseCatalog, wgs84_to_epsg2180
from src.core.incident import Incident, Priority
from src.core.rescuer import Rescuer, RescuerState
from src.core.dispatcher import Dispatcher

__all__ = [
    "RescueBase",
    "RescueBaseCatalog",
    "wgs84_to_epsg2180",
    "Incident",
    "Priority",
    "Rescuer",
    "RescuerState",
    "Dispatcher",
]
