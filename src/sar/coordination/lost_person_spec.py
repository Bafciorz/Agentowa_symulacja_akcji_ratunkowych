"""
Specyfikacja profilu osoby zaginionej (`LostPersonSpec`) oraz strategia jej losowania
(`AbstractLostPersonProfileSampler` / `ISRIDLostPersonProfileSampler`) spójna z architekturą
wstrzykiwanych samplerów w `StochasticIncidentGenerator`.

Źródła literaturowe:
- Koester, R. J. (2008). *Lost Person Behavior: A Search and Rescue Guide on Where to Look —
  for Land, Air and Water*. dbS Productions (ISRID — rozkład kategorii osób zaginionych w górach).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import hashlib
from typing import Any, Dict, Optional

import numpy as np

from src.routing.rescuee.rescuee_state import InjurySeverity, LostPersonCategory


DEFAULT_ISRID_CATEGORY_WEIGHTS: Dict[LostPersonCategory, float] = {
    LostPersonCategory.HIKER: 0.42,
    LostPersonCategory.GATHERER: 0.22,
    LostPersonCategory.TRAIL_RUNNER: 0.12,
    LostPersonCategory.CHILD: 0.10,
    LostPersonCategory.DEMENTIA: 0.08,
    LostPersonCategory.BACKCOUNTRY_SKIER: 0.06,
}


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
        """Serializuje specyfikację profilu zaginionego do słownika zgodnego z JSON."""
        return {
            "category": self.category.value,
            "has_flashlight": bool(self.has_flashlight),
            "report_delay_min": float(self.report_delay_min),
            "initial_energy_kj": float(self.initial_energy_kj),
            "initial_injury": self.initial_injury.value,
            "lpb_seed": int(self.lpb_seed),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LostPersonSpec":
        """Tworzy obiekt `LostPersonSpec` ze słownika wczytanego z pliku JSON."""
        raw_cat = data.get("category", LostPersonCategory.HIKER.value)
        if isinstance(raw_cat, LostPersonCategory):
            category = raw_cat
        else:
            raw_cat_str = str(raw_cat).strip()
            try:
                category = LostPersonCategory(raw_cat_str.lower())
            except ValueError:
                category = LostPersonCategory[raw_cat_str.upper()]

        raw_inj = data.get("initial_injury", InjurySeverity.NONE.value)
        if isinstance(raw_inj, InjurySeverity):
            initial_injury = raw_inj
        else:
            raw_inj_str = str(raw_inj).strip()
            try:
                initial_injury = InjurySeverity(raw_inj_str.lower())
            except ValueError:
                initial_injury = InjurySeverity[raw_inj_str.upper()]

        return cls(
            category=category,
            has_flashlight=bool(data.get("has_flashlight", True)),
            report_delay_min=float(data.get("report_delay_min", 60.0)),
            initial_energy_kj=float(data.get("initial_energy_kj", 2500.0)),
            initial_injury=initial_injury,
            lpb_seed=int(data.get("lpb_seed", 42)),
        )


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
        weights = dict(category_weights) if category_weights else dict(DEFAULT_ISRID_CATEGORY_WEIGHTS)
        total_w = sum(max(0.0, float(v)) for v in weights.values())
        if total_w <= 0.0:
            raise ValueError("Suma wag kategorii ISRID musi być dodatnia.")
        self.category_weights: Dict[LostPersonCategory, float] = {
            k: max(0.0, float(v)) / total_w for k, v in weights.items()
        }
        self.flashlight_probability = max(0.0, min(1.0, float(flashlight_probability)))
        low, mode, high = report_delay_triangular_min
        if not (0.0 <= low <= mode <= high):
            raise ValueError("Parametry rozkładu trójkątnego muszą spełniać 0 <= low <= mode <= high.")
        self.report_delay_triangular_min = (float(low), float(mode), float(high))

    def _draw_category(self, local_rng: np.random.Generator) -> LostPersonCategory:
        """Losuje kategorię `LostPersonCategory` zgodnie ze znormalizowanymi wagami ISRID."""
        categories = list(self.category_weights.keys())
        probs = np.array([self.category_weights[c] for c in categories], dtype=float)
        probs = probs / probs.sum()
        idx = int(local_rng.choice(len(categories), p=probs))
        return categories[idx]

    def sample_profile(
        self,
        sim_time_minutes: float,
        rng: Optional[np.random.Generator] = None,
    ) -> LostPersonSpec:
        """
        Losuje profil `LostPersonSpec` wg górskich proporcji kategorii ISRID (Koester, 2008),
        posiadania latarki oraz trójkątnego rozkładu opóźnienia zgłoszenia (30–90–240 min).
        """
        local_rng = rng if rng is not None else np.random.default_rng()
        category = self._draw_category(local_rng)
        has_flashlight = bool(local_rng.random() < self.flashlight_probability)
        low, mode, high = self.report_delay_triangular_min
        report_delay_min = round(float(local_rng.triangular(low, mode, high)), 2)
        lpb_seed = int(local_rng.integers(0, 2**31 - 1))

        return LostPersonSpec(
            category=category,
            has_flashlight=has_flashlight,
            report_delay_min=report_delay_min,
            initial_energy_kj=2500.0,
            initial_injury=InjurySeverity.NONE,
            lpb_seed=lpb_seed,
        )

    def derive_deterministic_profile(
        self,
        incident_key: str,
        dataset_seed: Optional[int] = None,
        fallback_report_delay_min: float = 60.0,
    ) -> LostPersonSpec:
        """
        Deterministycznie wyznacza `LostPersonSpec` za pomocą skrótu kryptograficznego `blake2b`
        (niezależnego od `PYTHONHASHSEED`) z pary `(dataset_seed, incident_key)`, gwarantując
        100% powtarzalności (CRN) pomiędzy kolejnymi uruchomieniami symulacji.
        """
        payload = f"{dataset_seed}:{incident_key}".encode("utf-8")
        digest = hashlib.blake2b(payload, digest_size=8).digest()
        derived_seed = int.from_bytes(digest, byteorder="little", signed=False)
        local_rng = np.random.default_rng(derived_seed)

        category = self._draw_category(local_rng)
        has_flashlight = bool(local_rng.random() < self.flashlight_probability)
        if fallback_report_delay_min > 0.0:
            report_delay_min = float(fallback_report_delay_min)
        else:
            low, mode, high = self.report_delay_triangular_min
            report_delay_min = round(float(local_rng.triangular(low, mode, high)), 2)
        lpb_seed = int(local_rng.integers(0, 2**31 - 1))

        return LostPersonSpec(
            category=category,
            has_flashlight=has_flashlight,
            report_delay_min=report_delay_min,
            initial_energy_kj=2500.0,
            initial_injury=InjurySeverity.NONE,
            lpb_seed=lpb_seed,
        )
