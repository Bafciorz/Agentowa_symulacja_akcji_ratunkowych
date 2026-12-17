"""
Kontrakty i modele sprzętu specjalistycznego GOPR (`EquipmentItem`, `EquipmentLoadSpec`, `AbstractEquipmentRequirementPolicy`).
Jedno źródło prawdy dla mas ekwipunku oraz reguł zapotrzebowania sprzętowego — usuwa duplikację stałych masowych
między modułami energii i ewakuacji oraz zdejmuje logikę polityki sprzętowej z encji `Incident`.

Źródła literaturowe:
- Callender, Ellerton & MacDonald (2012), Emerg. Med. J., 29(9), 753-757 (bazowy plecak ratownika górskiego ~17% masy ciała = 13.6 kg dla 80 kg).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import enum
from typing import TYPE_CHECKING, Sequence, Set

if TYPE_CHECKING:
    from src.core.incident import Incident
    from src.core.rescuer import Rescuer


class EquipmentItem(str, enum.Enum):
    """Specjalistyczny sprzęt ratunkowy pobierany z magazynu stacji `RescueBase`."""

    STRETCHER = "stretcher"
    AED = "aed"


@dataclass(frozen=True)
class EquipmentLoadSpec:
    """
    Jedno źródło prawdy dla mas ekwipunku ratowniczego i obciążenia transportowego [kg].

    Źródło: Callender et al. (2012), Emerg. Med. J. (`base_pack_kg = 13.6 kg` ~ 17% masy ciała 80 kg).
    """

    base_pack_kg: float = 13.6
    aed_mass_kg: float = 2.5
    empty_stretcher_mass_kg: float = 14.0
    casualty_mass_kg: float = 75.0


class AbstractEquipmentRequirementPolicy(ABC):
    """Abstrakcyjny kontrakt polityki określającej wymagany sprzęt i dodatkowe obciążenie ratowników (SRP / DIP)."""

    @property
    @abstractmethod
    def load_spec(self) -> EquipmentLoadSpec:
        """Zwraca specyfikację mas ekwipunku ratowniczego."""
        raise NotImplementedError

    @abstractmethod
    def required_equipment(self, incident: "Incident") -> Set[EquipmentItem]:
        """Zwraca zbiór sprzętu wymaganego przez dane zgłoszenie (`STRETCHER` dla HIGH, `AED` dla CRITICAL)."""
        raise NotImplementedError

    @abstractmethod
    def missing_equipment_on_incident(
        self,
        incident: "Incident",
        assigned_rescuers: Sequence["Rescuer"],
    ) -> Set[EquipmentItem]:
        """Zwraca brakujący sprzęt dla incydentu, którego nie posiada jeszcze żaden z przypisanych ratowników."""
        raise NotImplementedError

    @abstractmethod
    def equipment_accessible_to_unit(self, unit: Sequence["Rescuer"]) -> Set[EquipmentItem]:
        """
        Zwraca sprzęt, który dany zespół ma już przy sobie na szlaku LUB może pobrać od ręki
        z magazynu bazy, jeśli stoi w macierzystej stacji (`IDLE` w `base_node`).
        """
        raise NotImplementedError

    @abstractmethod
    def compute_extra_load_per_rescuer_kg(
        self,
        has_aed: bool = False,
        has_empty_stretcher: bool = False,
        is_evacuating_stretcher: bool = False,
        team_size: int = 1,
    ) -> float:
        """Wylicza dodatkowe obciążenie [kg] ponad plecak bazowy `base_pack_kg` przypadające na ratownika."""
        raise NotImplementedError
