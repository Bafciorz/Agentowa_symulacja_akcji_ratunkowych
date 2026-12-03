"""
Model Bazy Ratunkowej GOPR (RescueBase) oraz Katalogu Lokalizacji Kandydujących (RescueBaseCatalog).

Odpowiada za:
1. Przechowywanie dokładnego położenia geograficznego (WGS84 lat/lon oraz EPSG:2180 x_metric/y_metric)
   i automatyczne przypinanie bazy do węzła siatki terenu 100 m (przez drzewo cKDTree).
2. Definiowanie ograniczeń fizycznych i logistycznych danej lokalizacji dla optymalizatora
   (allow_volunteers, allow_quads, has_ambulance_access, max_staff, max_quads, fixed_cost).
3. Zarządzanie obsadą i współdzielonym sprzętem w garażu bazy (quady, nosze alpejskie, AED)
   w trakcie symulacji zdarzeń dyskretnych SimPy.
4. Obsługę wyboru podzbioru K aktywnych baz z zamkniętej puli realnych kandydatów w Gorcach
   (Joint Facility Location & Staffing Optimization).
"""

from dataclasses import dataclass, field, replace
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import networkx as nx
import numpy as np
from pyproj import Transformer
from scipy.spatial import cKDTree
import simpy


DEFAULT_CANDIDATE_BASES_PATH = (
    Path(__file__).resolve().parent.parent.parent / "config" / "candidate_bases.json"
)

_WGS84_TO_EPSG2180 = Transformer.from_crs("EPSG:4326", "EPSG:2180", always_xy=True)


def wgs84_to_epsg2180(lon: float, lat: float) -> Tuple[float, float]:
    """Konwertuje współrzędne geograficzne (lon, lat) WGS84 do układu metrycznego PUWG 1992 (EPSG:2180)."""
    x_m, y_m = _WGS84_TO_EPSG2180.transform(float(lon), float(lat))
    return float(x_m), float(y_m)


@dataclass
class RescueBase:
    """
    Reprezentacja stacji / dyżurki ratunkowej GOPR (istniejącej lub kandydującej do optymalizacji).
    """

    base_id: str
    name: str
    lat: float
    lon: float
    elevation_m: float = 0.0
    x_metric: Optional[float] = None
    y_metric: Optional[float] = None
    node_id: Optional[Union[int, str]] = None
    snap_distance_m: Optional[float] = None

    # Metadane i ograniczenia fizyczne punktu kandydującego (dla optymalizatora lokalizacji)
    is_current_gopr_base: bool = False
    allow_volunteers: bool = True
    allow_quads: bool = True
    has_ambulance_access: bool = False
    max_staff: int = 8
    max_quads: int = 2
    fixed_cost: float = 0.0
    description: str = ""

    # Zasoby osobowe i sprzętowe przydzielone w danym scenariuszu
    professionals: int = 0
    volunteers: int = 0
    quads: int = 0
    stretchers: int = 2
    aed_units: int = 1

    # Stan wykonawczy garażu/magazynu w trakcie symulacji SimPy
    _available_quads: int = field(init=False, default=0, repr=False)
    _available_stretchers: int = field(init=False, default=0, repr=False)
    _available_aed: int = field(init=False, default=0, repr=False)
    _quad_store: Optional[simpy.Container] = field(init=False, default=None, repr=False)
    _stretcher_store: Optional[simpy.Container] = field(init=False, default=None, repr=False)
    _aed_store: Optional[simpy.Container] = field(init=False, default=None, repr=False)

    def __post_init__(self) -> None:
        if self.x_metric is None or self.y_metric is None:
            x_m, y_m = wgs84_to_epsg2180(self.lon, self.lat)
            self.x_metric = x_m
            self.y_metric = y_m
        self.reset_runtime_resources()

    # ------------------------------------------------------------------
    # Właściwości pomocnicze dla optymalizatora i ewaluatora
    # ------------------------------------------------------------------

    @property
    def total_staff(self) -> int:
        """Łączna liczba ratowników przypisanych do bazy (zawodowi + ochotnicy)."""
        return int(self.professionals) + int(self.volunteers)

    @property
    def is_active(self) -> bool:
        """Czy baza jest otwarta (posiada co najmniej jednego ratownika lub przydzielony pojazd)."""
        return (self.professionals + self.volunteers + self.quads) > 0

    @property
    def available_quads(self) -> int:
        """Liczba wolnych quadów aktualnie stojących w garażu bazy."""
        return self._available_quads

    @property
    def available_stretchers(self) -> int:
        """Liczba wolnych noszy alpejskich w magazynie bazy."""
        return self._available_stretchers

    @property
    def available_aed(self) -> int:
        """Liczba wolnych defibrylatorów AED w magazynie bazy."""
        return self._available_aed

    @property
    def aed(self) -> int:
        """Alias dla aed_units (liczba defibrylatorów AED przypisanych do bazy)."""
        return self.aed_units

    @aed.setter
    def aed(self, value: int) -> None:
        self.aed_units = max(0, int(value))

    def with_staffing(
        self,
        professionals: int = 0,
        volunteers: int = 0,
        quads: int = 0,
        stretchers: Optional[int] = None,
        aed_units: Optional[int] = None,
        clamp: bool = False,
    ) -> "RescueBase":
        """
        Zwraca nową kopię bazy z zadaną obsadą (bez mutowania wzorca w katalogu kandydatów).
        Jeśli clamp=True, automatycznie przycina wartości do fizycznych ograniczeń lokalizacji.
        """
        copy_base = replace(
            self,
            professionals=int(professionals),
            volunteers=int(volunteers),
            quads=int(quads),
            stretchers=self.stretchers if stretchers is None else max(0, int(stretchers)),
            aed_units=self.aed_units if aed_units is None else max(0, int(aed_units)),
        )
        if clamp:
            copy_base.clamp_allocation()
        copy_base.reset_runtime_resources()
        return copy_base

    def validate_allocation(self) -> List[str]:
        """
        Sprawdza zgodność przydzielonej obsady z ograniczeniami terenowo-logistycznymi bazy.
        Zwraca listę naruszeń (pusta lista oznacza w pełni dopuszczalną konfigurację).
        """
        violations: List[str] = []
        if self.professionals < 0 or self.volunteers < 0 or self.quads < 0:
            violations.append(f"[{self.base_id}] Liczba zasobów nie może być ujemna.")
        if not self.allow_volunteers and self.volunteers > 0:
            violations.append(
                f"[{self.base_id}] Lokalizacja wysokogórska nie obsługuje dochodzących ochotników (volunteers={self.volunteers})."
            )
        if not self.allow_quads and self.quads > 0:
            violations.append(
                f"[{self.base_id}] Lokalizacja nie pozwala na stacjonowanie quadów (quads={self.quads})."
            )
        if self.total_staff > self.max_staff:
            violations.append(
                f"[{self.base_id}] Przekroczono pojemność kadrową bazy ({self.total_staff} > max_staff={self.max_staff})."
            )
        if self.quads > self.max_quads:
            violations.append(
                f"[{self.base_id}] Przekroczono pojemność garażu bazy ({self.quads} > max_quads={self.max_quads})."
            )
        return violations

    def clamp_allocation(self) -> "RescueBase":
        """
        Rzutuje (naprawia) obsadę bazy na zbiór rozwiązań dopuszczalnych — przydatne
        przy operatorach mutacji/krzyżowania w optymalizatorze lokalizacji i obsady.
        """
        self.professionals = max(0, int(self.professionals))
        self.volunteers = 0 if not self.allow_volunteers else max(0, int(self.volunteers))
        self.quads = 0 if not self.allow_quads else min(max(0, int(self.quads)), self.max_quads)

        if self.total_staff > self.max_staff:
            # Najpierw zachowujemy zawodowców do limitu max_staff, resztę uzupełniamy ochotnikami
            self.professionals = min(self.professionals, self.max_staff)
            remaining_slots = max(0, self.max_staff - self.professionals)
            self.volunteers = min(self.volunteers, remaining_slots)

        self.reset_runtime_resources()
        return self

    # ------------------------------------------------------------------
    # Zarządzanie współdzielonym sprzętem bazy w SimPy (garaż / magazyn)
    # ------------------------------------------------------------------

    def reset_runtime_resources(self, env: Optional[simpy.Environment] = None) -> None:
        """Inicjalizuje liczniki sprzętu przed startem pojedynczej replikacji symulacji."""
        self._available_quads = max(0, int(self.quads))
        self._available_stretchers = max(0, int(self.stretchers))
        self._available_aed = max(0, int(self.aed_units))
        if env is not None:
            self._quad_store = (
                simpy.Container(env, capacity=int(self.quads), init=int(self.quads))
                if self.quads > 0
                else None
            )
            self._stretcher_store = (
                simpy.Container(env, capacity=int(self.stretchers), init=int(self.stretchers))
                if self.stretchers > 0
                else None
            )
            self._aed_store = (
                simpy.Container(env, capacity=int(self.aed_units), init=int(self.aed_units))
                if self.aed_units > 0
                else None
            )
        else:
            self._quad_store = None
            self._stretcher_store = None
            self._aed_store = None

    def checkout_quad(self) -> bool:
        """
        Pobiera wolnego quada z garażu bazy na czas wyjazdu ratownika.
        Zwraca True, jeśli pojazd był dostępny i został wydany.
        """
        if self._available_quads > 0:
            self._available_quads -= 1
            if self._quad_store is not None and self._quad_store.level > 0:
                self._quad_store.get(1)
            return True
        return False

    def return_quad(self) -> None:
        """Zwraca quada do garażu po powrocie ratownika do bazy macierzystej."""
        if self._available_quads < self.quads:
            self._available_quads += 1
            if self._quad_store is not None and self._quad_store.level < self._quad_store.capacity:
                self._quad_store.put(1)

    def checkout_stretcher(self) -> bool:
        """Pobiera nosze alpejskie z magazynu bazy."""
        if self._available_stretchers > 0:
            self._available_stretchers -= 1
            if self._stretcher_store is not None and self._stretcher_store.level > 0:
                self._stretcher_store.get(1)
            return True
        return False

    def return_stretcher(self) -> None:
        """Zwraca nosze alpejskie do magazynu bazy."""
        if self._available_stretchers < self.stretchers:
            self._available_stretchers += 1
            if self._stretcher_store is not None and self._stretcher_store.level < self._stretcher_store.capacity:
                self._stretcher_store.put(1)

    def checkout_aed(self) -> bool:
        """Pobiera defibrylator AED z magazynu bazy."""
        if self._available_aed > 0:
            self._available_aed -= 1
            if self._aed_store is not None and self._aed_store.level > 0:
                self._aed_store.get(1)
            return True
        return False

    def return_aed(self) -> None:
        """Zwraca defibrylator AED do magazynu bazy."""
        if self._available_aed < self.aed_units:
            self._available_aed += 1
            if self._aed_store is not None and self._aed_store.level < self._aed_store.capacity:
                self._aed_store.put(1)

    # ------------------------------------------------------------------
    # Przypinanie bazy do grafu terenu (100 m DEM lub graf szlakowy)
    # ------------------------------------------------------------------

    def snap_to_graph(
        self,
        graph: nx.DiGraph,
        prefer_trails: bool = True,
    ) -> Union[int, str]:
        """
        Przypina bazę do najbliższego węzła w grafie terenu (aktualizuje self.node_id i self.snap_distance_m).
        - Jeśli w grafie istnieje węzeł o kluczu równym base_id (np. lekki graf szlaków), przypina bezpośrednio.
        - W przeciwnym razie wyszukuje najbliższy węzeł w układzie EPSG:2180 (preferencyjnie leżący na szlaku).
        """
        if graph.number_of_nodes() == 0:
            raise ValueError("Nie można przypiąć bazy do pustego grafu.")

        if self.base_id in graph:
            self.node_id = self.base_id
            self.snap_distance_m = 0.0
            return self.node_id

        candidate_nodes = _collect_graph_snap_candidates(graph, prefer_trails=prefer_trails)
        node_ids = [nid for nid, _, _ in candidate_nodes]
        coords = np.array([[x, y] for _, x, y in candidate_nodes], dtype=float)

        bx = float(self.x_metric) if self.x_metric is not None else 0.0
        by = float(self.y_metric) if self.y_metric is not None else 0.0

        dist, idx = cKDTree(coords).query([bx, by])
        self.node_id = node_ids[int(idx)]
        self.snap_distance_m = round(float(dist), 2)
        return self.node_id

    def to_dict(self) -> Dict[str, Any]:
        """Serializuje definicję i obsadę bazy do słownika JSON."""
        return {
            "base_id": self.base_id,
            "name": self.name,
            "lat": self.lat,
            "lon": self.lon,
            "elevation_m": self.elevation_m,
            "node_id": self.node_id,
            "is_current_gopr_base": self.is_current_gopr_base,
            "allow_volunteers": self.allow_volunteers,
            "allow_quads": self.allow_quads,
            "has_ambulance_access": self.has_ambulance_access,
            "max_staff": self.max_staff,
            "max_quads": self.max_quads,
            "fixed_cost": self.fixed_cost,
            "professionals": self.professionals,
            "volunteers": self.volunteers,
            "quads": self.quads,
            "stretchers": self.stretchers,
            "aed_units": self.aed_units,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RescueBase":
        """Tworzy obiekt RescueBase ze słownika JSON."""
        return cls(
            base_id=str(data["base_id"]),
            name=str(data.get("name", data["base_id"])),
            lat=float(data["lat"]),
            lon=float(data["lon"]),
            elevation_m=float(data.get("elevation_m", 0.0)),
            x_metric=float(data["x_metric"]) if "x_metric" in data and data["x_metric"] is not None else None,
            y_metric=float(data["y_metric"]) if "y_metric" in data and data["y_metric"] is not None else None,
            node_id=data.get("node_id"),
            is_current_gopr_base=bool(data.get("is_current_gopr_base", False)),
            allow_volunteers=bool(data.get("allow_volunteers", True)),
            allow_quads=bool(data.get("allow_quads", True)),
            has_ambulance_access=bool(data.get("has_ambulance_access", False)),
            max_staff=int(data.get("max_staff", 8)),
            max_quads=int(data.get("max_quads", 2)),
            fixed_cost=float(data.get("fixed_cost", 0.0)),
            description=str(data.get("description", "")),
            professionals=int(data.get("professionals", 0)),
            volunteers=int(data.get("volunteers", 0)),
            quads=int(data.get("quads", 0)),
            stretchers=int(data.get("stretchers", 2)),
            aed_units=int(data.get("aed_units", data.get("aed", 1))),
        )


def _node_epsg2180_xy(node_data: Dict[str, Any]) -> Tuple[float, float]:
    """Wyznacza współrzędne (x, y) węzła w układzie EPSG:2180 niezależnie od konwencji grafu."""
    if "lon" in node_data and "lat" in node_data:
        return wgs84_to_epsg2180(float(node_data["lon"]), float(node_data["lat"]))
    if "x_metric" in node_data and "y_metric" in node_data:
        return float(node_data["x_metric"]), float(node_data["y_metric"])
    x_raw = float(node_data.get("x", 0.0))
    y_raw = float(node_data.get("y", 0.0))
    if -180.0 <= x_raw <= 180.0 and -90.0 <= y_raw <= 90.0:
        return wgs84_to_epsg2180(x_raw, y_raw)
    return x_raw, y_raw


def _is_node_on_trail(graph: nx.DiGraph, node_id: Any, node_data: Dict[str, Any]) -> bool:
    """Sprawdza, czy węzeł leży na szlaku (obsługuje zarówno on_path na krawędziach, jak i is_trail)."""
    if bool(node_data.get("on_path", False)) or bool(node_data.get("is_trail", False)):
        return True
    for _, _, edata in graph.out_edges(node_id, data=True):
        if bool(edata.get("on_path", False)) or bool(edata.get("is_trail", False)):
            return True
    if graph.is_directed():
        for _, _, edata in graph.in_edges(node_id, data=True):
            if bool(edata.get("on_path", False)) or bool(edata.get("is_trail", False)):
                return True
    return False


def _collect_graph_snap_candidates(
    graph: nx.DiGraph,
    prefer_trails: bool = True,
) -> List[Tuple[Any, float, float]]:
    trail_candidates: List[Tuple[Any, float, float]] = []
    all_candidates: List[Tuple[Any, float, float]] = []

    for nid, ndata in graph.nodes(data=True):
        x_m, y_m = _node_epsg2180_xy(ndata)
        entry = (nid, x_m, y_m)
        all_candidates.append(entry)
        if prefer_trails and _is_node_on_trail(graph, nid, ndata):
            trail_candidates.append(entry)

    return trail_candidates if (prefer_trails and trail_candidates) else all_candidates


class RescueBaseCatalog:
    """
    Katalog potencjalnych lokalizacji baz ratunkowych GOPR w Pasmie Gorców.
    Służy jako zamknięta przestrzeń wyboru lokalizacji (kandydatów) dla optymalizatora,
    eliminując losowanie baz w niedostępnych terenowo punktach grafu.
    """

    def __init__(self, bases: Iterable[RescueBase], metadata: Optional[Dict[str, Any]] = None):
        self._bases: Dict[str, RescueBase] = {b.base_id: replace(b) for b in bases}
        self.metadata: Dict[str, Any] = dict(metadata or {})

    @classmethod
    def load_default(cls) -> "RescueBaseCatalog":
        """Wczytuje domyślny katalog 14 lokalizacji kandydujących w Gorcach z config/candidate_bases.json."""
        return cls.from_json(DEFAULT_CANDIDATE_BASES_PATH)

    @classmethod
    def from_json(cls, filepath: Union[str, Path]) -> "RescueBaseCatalog":
        path = Path(filepath)
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        raw_list = payload["candidate_bases"] if isinstance(payload, dict) else payload
        meta = payload.get("metadata", {}) if isinstance(payload, dict) else {}
        bases = [RescueBase.from_dict(item) for item in raw_list]
        return cls(bases=bases, metadata=meta)

    def save_to_json(self, filepath: Union[str, Path]) -> None:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "metadata": self.metadata,
            "candidate_bases": [b.to_dict() for b in self._bases.values()],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    def __len__(self) -> int:
        return len(self._bases)

    def __contains__(self, base_id: str) -> bool:
        return base_id in self._bases

    def __getitem__(self, base_id: str) -> RescueBase:
        return replace(self._bases[base_id])

    @property
    def base_ids(self) -> List[str]:
        return list(self._bases.keys())

    def all_candidates(self) -> List[RescueBase]:
        """Zwraca kopie wszystkich lokalizacji kandydujących w katalogu."""
        return [replace(b) for b in self._bases.values()]

    def current_gopr_bases(self) -> List[RescueBase]:
        """Zwraca wyłącznie historyczne/obecne stacje GOPR (wariant odniesienia Status Quo)."""
        return [replace(b) for b in self._bases.values() if b.is_current_gopr_base]

    def ambulance_handoff_bases(self) -> List[RescueBase]:
        """Zwraca punkty posiadające dojazd karetki PRM (punkty przekazania poszkodowanego)."""
        return [replace(b) for b in self._bases.values() if b.has_ambulance_access]

    def select_bases(
        self,
        selected_ids: Sequence[str],
        max_active_bases: Optional[int] = None,
    ) -> List[RescueBase]:
        """
        Wybiera podzbiór K baz z puli kandydatów (np. K <= P_max dla optymalizatora lokalizacji).
        Rzuca KeyError dla nieznanych identyfikatorów oraz ValueError przy przekroczeniu limitu P_max.
        """
        if max_active_bases is not None and len(selected_ids) > max_active_bases:
            raise ValueError(
                f"Wybrano {len(selected_ids)} baz, ale maksymalny dopuszczalny limit to {max_active_bases}."
            )

        selected: List[RescueBase] = []
        seen = set()
        for bid in selected_ids:
            if bid not in self._bases:
                raise KeyError(
                    f"Lokalizacja '{bid}' nie należy do katalogu kandydatów. Dostępne: {self.base_ids}"
                )
            if bid not in seen:
                selected.append(replace(self._bases[bid]))
                seen.add(bid)
        return selected

    def build_configuration(
        self,
        staffing_by_base: Dict[str, Dict[str, int]],
        max_active_bases: Optional[int] = None,
        clamp: bool = False,
    ) -> List[RescueBase]:
        """
        Buduje gotową listę skonfigurowanych obiektów RescueBase ze słownika:
            {"Schronisko_Turbacz": {"professionals": 2, "quads": 1}, "Przelecz_Knurowska": {"volunteers": 2}}
        Weryfikuje, że wybrane bazy pochodzą wyłącznie z katalogu kandydatów.
        """
        active_ids = [
            bid
            for bid, spec in staffing_by_base.items()
            if (spec.get("professionals", 0) + spec.get("volunteers", 0) + spec.get("quads", 0)) > 0
        ]
        if max_active_bases is not None and len(active_ids) > max_active_bases:
            raise ValueError(
                f"Konfiguracja aktywuje {len(active_ids)} baz przy limicie max_active_bases={max_active_bases}."
            )

        configured: List[RescueBase] = []
        for bid, spec in staffing_by_base.items():
            if bid not in self._bases:
                raise KeyError(f"Baza '{bid}' nie znajduje się w katalogu kandydatów.")
            base_obj = self._bases[bid].with_staffing(
                professionals=spec.get("professionals", 0),
                volunteers=spec.get("volunteers", 0),
                quads=spec.get("quads", 0),
                stretchers=spec.get("stretchers"),
                aed_units=spec.get("aed_units", spec.get("aed")),
                clamp=clamp,
            )
            if not clamp:
                violations = base_obj.validate_allocation()
                if violations:
                    raise ValueError("Naruszenie ograniczeń bazy: " + "; ".join(violations))
            configured.append(base_obj)
        return configured

    def snap_all_to_graph(
        self,
        graph: nx.DiGraph,
        prefer_trails: bool = True,
    ) -> Dict[str, Union[int, str]]:
        """
        Masowo przypina wszystkie bazy w katalogu do węzłów przekazanego grafu (używając jednego drzewa KDTree).
        Zwraca mapowanie {base_id: node_id}.
        """
        if graph.number_of_nodes() == 0:
            raise ValueError("Nie można przypiąć katalogu baz do pustego grafu.")

        candidates = _collect_graph_snap_candidates(graph, prefer_trails=prefer_trails)
        node_ids = [nid for nid, _, _ in candidates]
        coords = np.array([[x, y] for _, x, y in candidates], dtype=float)
        tree = cKDTree(coords)

        mapping: Dict[str, Union[int, str]] = {}
        for bid, base in self._bases.items():
            if bid in graph:
                base.node_id = bid
                base.snap_distance_m = 0.0
            else:
                bx = float(base.x_metric) if base.x_metric is not None else 0.0
                by = float(base.y_metric) if base.y_metric is not None else 0.0
                dist, idx = tree.query([bx, by])
                base.node_id = node_ids[int(idx)]
                base.snap_distance_m = round(float(dist), 2)
            mapping[bid] = base.node_id
        return mapping
