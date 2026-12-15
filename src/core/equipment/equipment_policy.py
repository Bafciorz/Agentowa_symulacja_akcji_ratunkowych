"""
Domyślna implementacja polityki sprzętowej GOPR (`GOPREquipmentRequirementPolicy`).

Źródła literaturowe:
- Callender, Ellerton & MacDonald (2012), Emerg. Med. J., 29(9), 753-757
  (bazowy plecak ratownika górskiego ~17% masy ciała = 13.6 kg dla W = 80 kg).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Sequence, Set

from src.core.equipment.equipment_interface import (
    AbstractEquipmentRequirementPolicy,
    EquipmentItem,
    EquipmentLoadSpec,
)
from src.core.incident import Priority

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
        """
        Zwraca zbiór wymaganego sprzętu z magazynu bazy dla danego zgłoszenia:
        - `CRITICAL` / `CRITICAL_CARDIAC`: defibrylator AED,
        - `HIGH` / `MAJOR_TRAUMA` (lub `required_rescuers >= 2` poza `SEARCH`): nosze alpejskie,
        - `LOW` / `MINOR_INJURY` / `SEARCH`: brak wymogu sprzętu specjalistycznego (wystarcza plecak bazowy).
        """
        inc_type = str(incident.incident_type).upper()
        req: Set[EquipmentItem] = set()

        if incident.priority == Priority.CRITICAL or inc_type == "CRITICAL_CARDIAC":
            req.add(EquipmentItem.AED)

        # Używamy pierwotnego zapotrzebowania medycznego (sprzed podniesienia rozmiaru patrolu przez BHP)
        med_required = int(getattr(incident, "medical_required_rescuers", incident.required_rescuers))
        if (
            incident.priority == Priority.HIGH
            or inc_type == "MAJOR_TRAUMA"
            or (
                inc_type not in ("SEARCH", "MINOR_INJURY", "CRITICAL_CARDIAC")
                and incident.priority >= Priority.MEDIUM
                and med_required >= 2
            )
        ):
            req.add(EquipmentItem.STRETCHER)

        return req

    def missing_equipment_on_incident(
        self,
        incident: "Incident",
        assigned_rescuers: Sequence["Rescuer"],
    ) -> Set[EquipmentItem]:
        """
        Sprawdza, których wymaganych elementów sprzętu brakuje jeszcze wśród ratowników przypisanych
        do incydentu (uwzględniając zarówno sprzęt już niesiony, jak i możliwy do pobrania przed wyjściem z bazy).
        """
        required = self.required_equipment(incident)
        if not required:
            return set()

        covered: Set[EquipmentItem] = set()
        if incident.stretcher_holder is not None:
            covered.add(EquipmentItem.STRETCHER)
        if incident.aed_holder is not None:
            covered.add(EquipmentItem.AED)

        for rescuer in assigned_rescuers:
            if rescuer.has_stretcher:
                covered.add(EquipmentItem.STRETCHER)
            if rescuer.has_aed:
                covered.add(EquipmentItem.AED)

            # Ratownik jeszcze przed pobraniem sprzętu w bazie macierzystej (wyłącznie przed wyjściem: IDLE / MOBILIZING)
            state_val = getattr(getattr(rescuer, "state", None), "value", None)
            if (
                rescuer.base is not None
                and state_val in ("IDLE", "MOBILIZING")
                and rescuer.current_node == rescuer.base_node
                and rescuer._mid_edge is None
            ):
                if rescuer.base.available_stretchers > 0:
                    covered.add(EquipmentItem.STRETCHER)
                if rescuer.base.available_aed > 0:
                    covered.add(EquipmentItem.AED)

        return required - covered

    def equipment_accessible_to_unit(self, unit: Sequence["Rescuer"]) -> Set[EquipmentItem]:
        """
        Zwraca sprzęt posiadany już przy sobie przez członków `unit` na szlaku LUB dostępny od ręki
        w magazynie bazy macierzystej, jeśli zespół startuje z bazy (`current_node == base_node`).
        """
        accessible: Set[EquipmentItem] = set()
        for rescuer in unit:
            if rescuer.has_stretcher:
                accessible.add(EquipmentItem.STRETCHER)
            if rescuer.has_aed:
                accessible.add(EquipmentItem.AED)

            if (
                rescuer.base is not None
                and rescuer.current_node == rescuer.base_node
                and rescuer._mid_edge is None
            ):
                if rescuer.base.available_stretchers > 0:
                    accessible.add(EquipmentItem.STRETCHER)
                if rescuer.base.available_aed > 0:
                    accessible.add(EquipmentItem.AED)
        return accessible

    def compute_extra_load_per_rescuer_kg(
        self,
        has_aed: bool = False,
        has_empty_stretcher: bool = False,
        is_evacuating_stretcher: bool = False,
        team_size: int = 1,
    ) -> float:
        """
        Wylicza masę dodatkowego sprzętu [kg] ponad bazowy plecak ratowniczy (`13.6 kg`, Callender et al. 2012):
        - AED: +2.5 kg,
        - ewakuacja w noszach: +(75.0 kg pacjenta + 14.0 kg noszy) / team_size,
        - podejście z pustymi noszami: +14.0 kg / team_size.
        """
        eff_team = max(1, int(team_size))
        extra_kg = 0.0
        if has_aed:
            extra_kg += self._load_spec.aed_mass_kg
        if is_evacuating_stretcher:
            extra_kg += (self._load_spec.casualty_mass_kg + self._load_spec.empty_stretcher_mass_kg) / eff_team
        elif has_empty_stretcher:
            extra_kg += self._load_spec.empty_stretcher_mass_kg / eff_team
        return extra_kg
