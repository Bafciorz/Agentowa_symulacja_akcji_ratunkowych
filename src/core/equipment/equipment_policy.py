"""
Domyślna implementacja polityki sprzętowej GOPR (`GOPREquipmentRequirementPolicy`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Sequence, Set

from src.core.equipment.equipment_interface import (
    AbstractEquipmentRequirementPolicy,
    EquipmentItem,
    EquipmentLoadSpec,
)

if TYPE_CHECKING:
    from src.core.incident import Incident
    from src.core.rescuer import Rescuer


class GOPREquipmentRequirementPolicy(AbstractEquipmentRequirementPolicy):
    """
    Określa wymagania sprzętowe zgłoszeń (`MINOR_INJURY`, `SEARCH`, `MAJOR_TRAUMA`, `CRITICAL_CARDIAC`)
    oraz przelicza masy noszonego ekwipunku na pojedynczego członka patrolu.
    """

    def __init__(self, load_spec: Optional[EquipmentLoadSpec] = None) -> None:
        self._load_spec = load_spec or EquipmentLoadSpec()

    @property
    def load_spec(self) -> EquipmentLoadSpec:
        return self._load_spec

    def required_equipment(self, incident: "Incident") -> Set[EquipmentItem]:
        """Zwraca zbiór wymaganego sprzętu z magazynu bazy dla danego zgłoszenia."""
        raise NotImplementedError("Szablon metody required_equipment do implementacji w Fazie 3.")

    def missing_equipment_on_incident(
        self,
        incident: "Incident",
        assigned_rescuers: Sequence["Rescuer"],
    ) -> Set[EquipmentItem]:
        """Sprawdza, których wymaganych elementów sprzętu brakuje jeszcze wśród przypisanych do akcji ratowników."""
        raise NotImplementedError("Szablon metody missing_equipment_on_incident do implementacji w Fazie 3.")

    def equipment_accessible_to_unit(self, unit: Sequence["Rescuer"]) -> Set[EquipmentItem]:
        """Zwraca sprzęt posiadany przy sobie przez zespół lub dostępny od ręki w magazynie jego bazy."""
        raise NotImplementedError("Szablon metody equipment_accessible_to_unit do implementacji w Fazie 3.")

    def compute_extra_load_per_rescuer_kg(
        self,
        has_aed: bool = False,
        has_empty_stretcher: bool = False,
        is_evacuating_stretcher: bool = False,
        team_size: int = 1,
    ) -> float:
        """Wylicza masę dodatkowego sprzętu [kg] ponad bazowy plecak ratowniczy (`13.6 kg`)."""
        raise NotImplementedError("Szablon metody compute_extra_load_per_rescuer_kg do implementacji w Fazie 1/4.")
