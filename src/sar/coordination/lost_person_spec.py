"""
Specyfikacja profilu osoby zaginionej (`LostPersonSpec`) oraz strategia jej losowania
(`AbstractLostPersonProfileSampler` / `ISRIDLostPersonProfileSampler`) spójna z architekturą
wstrzykiwanych samplerów w `StochasticIncidentGenerator`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np

from src.routing.rescuee.rescuee_state import InjurySeverity, LostPersonCategory


@dataclass(frozen=True)
class LostPersonSpec:
    """
    Serializowalny do JSON i klonowalny zestaw parametrów wejściowych osoby zaginionej (`SEARCH`),
    gwarantujący powtarzalność (Common Random Numbers) przy klonowaniu `BenchmarkDataset`.
    """

    category: LostPersonCategory = LostPersonCategory.HIKER
    has_flashlight: bool = True
    report_delay_min: float = 60.0
    initial_energy_kj: float = 2500.0
    initial_injury: InjurySeverity = InjurySeverity.NONE
    lpb_seed: int = 42

    def to_dict(self) -> Dict[str, Any]:
        """Serializuje specyfikację profilu zaginionego do słownika JSON."""
        raise NotImplementedError("Szablon metody LostPersonSpec.to_dict do implementacji w Fazie 5.")

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LostPersonSpec":
        """Tworzy obiekt `LostPersonSpec` ze słownika wczytanego z pliku JSON."""
        raise NotImplementedError("Szablon metody LostPersonSpec.from_dict do implementacji w Fazie 5.")


class AbstractLostPersonProfileSampler(ABC):
    """
    Abstrakcyjny kontrakt strategii losowania profili osób zaginionych dla zgłoszeń `SEARCH` (OCP / DIP).
    Wstrzykiwany jako czwarta oś losowania do fasady `StochasticIncidentGenerator`.
    """

    @abstractmethod
    def sample_profile(
        self,
        sim_time_minutes: float,
        rng: Optional[np.random.Generator] = None,
    ) -> LostPersonSpec:
        """Losuje profil `LostPersonSpec` dla wezwania `SEARCH` w chwili `sim_time_minutes`."""
        raise NotImplementedError

    @abstractmethod
    def derive_deterministic_profile(
        self,
        incident_key: str,
        dataset_seed: Optional[int] = None,
        fallback_report_delay_min: float = 60.0,
    ) -> LostPersonSpec:
        """
        Deterministycznie odtwarza `LostPersonSpec` z pary `(dataset_seed, incident_key)` dla starszych
        plików benchmarkowych JSON nieposiadających zapisanego pola `lost_person_spec`.
        """
        raise NotImplementedError


class ISRIDLostPersonProfileSampler(AbstractLostPersonProfileSampler):
    """
    Domyślny sampler profili osób zaginionych w górach oparty na statystykach ISRID (Koester, 2008)
    oraz konfigurowalnych wagach kategorii (`HIKER`, `GATHERER`, `TRAIL_RUNNER`, `CHILD`, `DEMENTIA`, `BACKCOUNTRY_SKIER`).
    """

    def __init__(
        self,
        category_weights: Optional[Dict[LostPersonCategory, float]] = None,
        flashlight_probability: float = 0.70,
        report_delay_triangular_min: tuple[float, float, float] = (30.0, 90.0, 240.0),
    ) -> None:
        self.category_weights = dict(category_weights) if category_weights else None
        self.flashlight_probability = float(flashlight_probability)
        self.report_delay_triangular_min = report_delay_triangular_min

    def sample_profile(
        self,
        sim_time_minutes: float,
        rng: Optional[np.random.Generator] = None,
    ) -> LostPersonSpec:
        """Losuje profil `LostPersonSpec` wg wag kategorii ISRID i rozkładu opóźnienia zgłoszenia."""
        raise NotImplementedError("Szablon metody ISRIDLostPersonProfileSampler.sample_profile do implementacji w Fazie 5.")

    def derive_deterministic_profile(
        self,
        incident_key: str,
        dataset_seed: Optional[int] = None,
        fallback_report_delay_min: float = 60.0,
    ) -> LostPersonSpec:
        """Deterministycznie wyznacza `LostPersonSpec` z klucza zdarzenia i ziarna zbioru benchmarkowego."""
        raise NotImplementedError("Szablon metody derive_deterministic_profile do implementacji w Fazie 5.")
