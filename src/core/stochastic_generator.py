"""
Stochastyczny generator zdarzeń ratunkowych GOPR (Discrete Event Simulation - DES).

Architektura oparta na Wzorcu Strategii (Strategy Pattern) i wstrzykiwaniu zależności:
- AbstractArrivalProcess: PoissonArrivalProcess (szczyt/pozaszczyt), ConstantArrivalProcess
- AbstractIncidentTypeSampler: GOPRTriageSampler (proporcje urazów, czasy trójkątne, rejestracja nowych typów)
- AbstractSpatialSampler: NodeNetworkSpatialSampler (węzły szlaków Gorców, dane empiryczne GOPR)
- StochasticIncidentGenerator: fasada łącząca strategie w spójny strumień zdarzeń SimPy
"""

from dataclasses import replace
import json
from pathlib import Path
from typing import Dict, Any, List, Optional, Sequence, Tuple, Union, Callable
import networkx as nx
import numpy as np
from scipy.spatial import cKDTree
import simpy

from src.core.base import _is_node_on_trail, _node_epsg2180_xy, wgs84_to_epsg2180
from src.core.incident import Incident, Priority
from src.core.dispatcher import Dispatcher
from src.routing.gorce_trails_network import GORCE_TRAIL_NODES
from src.core.stochastic_interface import (
    IncidentTypeSpec,
    AbstractArrivalProcess,
    AbstractIncidentTypeSampler,
    AbstractSpatialSampler
)
from src.sar.coordination.lost_person_spec import (
    AbstractLostPersonProfileSampler,
    ISRIDLostPersonProfileSampler,
)


# ==============================================================================
# DOMYŚLNE WAGI RYZYKA I POPULARNOŚCI WĘZŁÓW W GORCACH (DO CZASU WGRANIA DANYCH GOPR)
# ==============================================================================

DEFAULT_TRAIL_NODE_WEIGHTS: Dict[str, float] = {
    "Schronisko_Turbacz": 35.0,     # Główny węzeł turystyczny, taras, polana pod schroniskiem
    "Hala_Dluga": 15.0,             # Otwarta przestrzeń, krzyżówka szlaków GSB
    "Turbacz_Szczyt": 10.0,         # Najwyższy punkt, kamienie, podejście ze schroniska
    "Polana_Gabrowska": 10.0,       # Kluczowe skrzyżowanie szlaków, kamieniste podejście
    "Kiczora": 8.0,                 # Drugi szczyt pasma, ekspozycja i rumowiska skalne
    "Stare_Wierchy": 10.0,          # Drugie schronisko na zachodnim ramieniu, duży ruch
    "Obidowiec": 4.0,               # Szlak grzbietowy GSB
    "Jaworzyna_Kamienicka": 3.0,    # Szlak zielony GPN, polana z kapliczką
    "Przelecz_Knurowska": 2.0,      # Początek podejścia od wschodu
    "Kowaniec_NowyTarg": 2.0,       # Początek szlaku żółtego w dolinie
    "Kudlon": 1.0,                  # Mniej uczęszczany, dziki szczyt GPN
    "Dolina_Kamienicy_Wiatrolomy": 0.0  # Teren poza szlakiem - brak typowych wypadków szlakowych
}

DEFAULT_SEARCH_NODE_WEIGHTS: Dict[str, float] = {
    "Dolina_Kamienicy_Wiatrolomy": 45.0,  # Gęsty las, wiatrołomy, zwalone pnie, strome zbocza potoku
    "Kudlon": 25.0,                       # Dziki, skalisty rejon północny GPN
    "Jaworzyna_Kamienicka": 15.0,         # Schodzenie w boczne żleby i doliny potoków
    "Obidowiec": 8.0,                     # Zgubienie szlaku w gęstym lesie grzbietowym
    "Kiczora": 5.0,                       # Trudne, strome stoki w stronę Knurowskiej
    "Polana_Gabrowska": 2.0,              # Błędne odbicie w nieznaną ścieżkę leśną
    "Hala_Dluga": 0.0,
    "Schronisko_Turbacz": 0.0,
    "Turbacz_Szczyt": 0.0,
    "Stare_Wierchy": 0.0,
    "Przelecz_Knurowska": 0.0,
    "Kowaniec_NowyTarg": 0.0
}


# ==============================================================================
# 1. IMPLEMENTACJE PROCESÓW NAPŁYWU (ARRIVAL PROCESSES)
# ==============================================================================

class PoissonArrivalProcess(AbstractArrivalProcess):
    """
    Niejednorodny proces Poissona (NHPP) realizowany dokładną metodą przerzedzania
    Lewisa-Shedlera (Thinning Algorithm).

    Eliminuje błąd przeskoku przedziałów czasowych na granicach szczytu (np. o 09:58):
    kandydaci losowani są z natężeniem maksymalnym lambda_max = max(1/peak_mean, 1/off_peak_mean)
    i akceptowani z prawdopodobieństwem lambda(t) / lambda_max.
    """

    def __init__(
        self,
        peak_mean: float = 60.0,
        off_peak_mean: float = 240.0,
        start_hour: float = 8.0,
        peak_start: float = 10.0,
        peak_end: float = 16.0
    ):
        self.peak_mean = peak_mean
        self.off_peak_mean = off_peak_mean
        self.start_hour = start_hour
        self.peak_start = peak_start
        self.peak_end = peak_end

    def _is_peak(self, sim_time_minutes: float) -> bool:
        hour_of_day = (self.start_hour + (sim_time_minutes / 60.0)) % 24.0
        if self.peak_start <= self.peak_end:
            return self.peak_start <= hour_of_day < self.peak_end
        return hour_of_day >= self.peak_start or hour_of_day < self.peak_end

    def get_next_delay(
        self,
        sim_time_minutes: float,
        rng: Optional[np.random.Generator] = None
    ) -> float:
        if rng is None:
            rng = np.random.default_rng()

        lambda_peak = 1.0 / max(self.peak_mean, 1e-6)
        lambda_off = 1.0 / max(self.off_peak_mean, 1e-6)
        lambda_max = max(lambda_peak, lambda_off)
        min_scale = 1.0 / lambda_max

        if abs(lambda_peak - lambda_off) < 1e-12:
            return max(float(rng.exponential(scale=min_scale)), 0.1)

        elapsed = 0.0
        while True:
            elapsed += float(rng.exponential(scale=min_scale))
            candidate_time = sim_time_minutes + elapsed
            lambda_t = lambda_peak if self._is_peak(candidate_time) else lambda_off
            if lambda_t >= lambda_max or float(rng.random()) < (lambda_t / lambda_max):
                return max(elapsed, 0.1)


class ConstantArrivalProcess(AbstractArrivalProcess):
    """
    Deterministyczny proces o stałym interwale czasowym.
    Idealny do testów regresyjnych, debugowania i benchmarków wydajnościowych.
    """

    def __init__(self, interval_minutes: float = 30.0):
        self.interval_minutes = interval_minutes

    def get_next_delay(
        self,
        sim_time_minutes: float,
        rng: Optional[np.random.Generator] = None
    ) -> float:
        return self.interval_minutes


# ==============================================================================
# 2. IMPLEMENTACJE MODELI PRZESTRZENNYCH (SPATIAL SAMPLERS)
# ==============================================================================

class GOPRHistoricalRiskModel:
    """
    Model danych empirycznych GOPR (przechowuje surowe zliczenia lub wagi dla szlaków i poszukiwań).
    """

    def __init__(
        self,
        trail_weights: Optional[Dict[str, float]] = None,
        search_weights: Optional[Dict[str, float]] = None
    ):
        self.trail_weights = dict(trail_weights or DEFAULT_TRAIL_NODE_WEIGHTS)
        self.search_weights = dict(search_weights or DEFAULT_SEARCH_NODE_WEIGHTS)

    @classmethod
    def from_counts(
        cls,
        trail_counts: Dict[str, Union[int, float]],
        search_counts: Optional[Dict[str, Union[int, float]]] = None
    ) -> "GOPRHistoricalRiskModel":
        return cls(trail_weights=trail_counts, search_weights=search_counts)

    @classmethod
    def from_json(cls, file_path: Union[str, Path]) -> "GOPRHistoricalRiskModel":
        path = Path(file_path)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        trail = data.get("trail_incidents", data)
        search = data.get("search_incidents", None)
        return cls(trail_weights=trail, search_weights=search)

    def to_json(self, file_path: Union[str, Path]) -> None:
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "trail_incidents": self.trail_weights,
            "search_incidents": self.search_weights
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def get_probabilities(self, incident_type: str = "TRAUMA") -> Dict[str, float]:
        source_weights = self.search_weights if str(incident_type).upper() == "SEARCH" else self.trail_weights
        total = sum(source_weights.values())
        if total <= 0:
            count = len(source_weights)
            return {node: 1.0 / count for node in source_weights}
        return {node: float(weight) / total for node, weight in source_weights.items()}


class NodeNetworkSpatialSampler(AbstractSpatialSampler):
    """
    Strategia przestrzenna losująca węzeł z sieci szlaków Gorców (GORCE_TRAIL_NODES).
    """

    def __init__(self, risk_model: Optional[GOPRHistoricalRiskModel] = None):
        self.risk_model = risk_model or GOPRHistoricalRiskModel()

    def get_probabilities(self, incident_type: str = "TRAUMA") -> Dict[str, float]:
        return self.risk_model.get_probabilities(incident_type)

    def sample_location(
        self,
        incident_type: str = "TRAUMA",
        rng: Optional[np.random.Generator] = None
    ) -> str:
        if rng is None:
            rng = np.random.default_rng()

        prob_map = self.get_probabilities(incident_type)
        nodes = list(prob_map.keys())
        probs = np.array(list(prob_map.values()), dtype=float)
        probs /= probs.sum()

        return str(rng.choice(nodes, p=probs))


def _extract_hotspot_xy_weight_radius(hotspot: Any) -> Tuple[float, float, float, float]:
    """
    Wyciąga (x_metric, y_metric, weight, radius_m) z obiektu hotspotu (TerrainHotspotConfig lub dict).
    Obsługuje zarówno współrzędne GPS (lat, lon -> EPSG:2180), jak i bezpośrednie (x_metric, y_metric).
    """
    if isinstance(hotspot, dict):
        weight = float(hotspot.get("weight", 1.0))
        radius_m = float(hotspot.get("radius_m", 600.0))
        if "x_metric" in hotspot and "y_metric" in hotspot and hotspot["x_metric"] is not None and hotspot["y_metric"] is not None:
            return float(hotspot["x_metric"]), float(hotspot["y_metric"]), weight, radius_m
        x_m, y_m = wgs84_to_epsg2180(float(hotspot["lon"]), float(hotspot["lat"]))
        return x_m, y_m, weight, radius_m

    weight = float(getattr(hotspot, "weight", 1.0))
    radius_m = float(getattr(hotspot, "radius_m", 600.0))
    x_attr = getattr(hotspot, "x_metric", None)
    y_attr = getattr(hotspot, "y_metric", None)
    if x_attr is not None and y_attr is not None:
        return float(x_attr), float(y_attr), weight, radius_m
    x_m, y_m = wgs84_to_epsg2180(float(hotspot.lon), float(hotspot.lat))
    return x_m, y_m, weight, radius_m


def _largest_walkable_component_nodes(graph: nx.DiGraph) -> set:
    """
    Wyznacza zbiór węzłów największej spójnej składowej krawędzi przechodnich
    (z wyłączeniem nieprzekraczalnych rzek 'river' i zbiorników 'water_body').
    """
    if graph.number_of_nodes() == 0:
        return set()

    nodes_dict = graph._node
    adj = graph._adj

    def _filter_node(n: Any) -> bool:
        return nodes_dict[n].get("water_type", "") not in ("river", "water_body")

    def _filter_edge(u: Any, v: Any) -> bool:
        return adj[u][v].get("edge_type") not in ("river", "water_body")

    walkable = nx.subgraph_view(graph, filter_node=_filter_node, filter_edge=_filter_edge)
    if walkable.number_of_nodes() == 0:
        return set(graph.nodes())
    if walkable.number_of_edges() == 0:
        return set(walkable.nodes())

    if graph.is_directed():
        largest_scc = max(nx.strongly_connected_components(walkable), key=len)
        if len(largest_scc) > 1:
            return set(largest_scc)
        largest_wcc = max(nx.weakly_connected_components(walkable), key=len)
        return set(largest_wcc)

    return set(max(nx.connected_components(walkable), key=len))


class TerrainSpatialSampler(AbstractSpatialSampler):
    """
    Strategia przestrzenna losująca prawdziwe węzły z grafu terenu DEM (.pkl).

    Działanie:
    1. Odfiltrowuje przechodnie węzły szlakowe (on_path=True, node_type != "water")
       należące do największej spójnej składowej krawędzi przechodnich (omija rzeki, jeziora i wyspy).
    2. Przypina hotspoty GPS (lub metryczne) z konfiguracji do węzłów w promieniu radius_m przez cKDTree
       z gęstością malejącą wykładniczo od centrum hotspotu (jądro Gaussa).
    3. Łączy rozkład hotspotów (1 - background_trail_probability) z równomiernym tłem
       po całej sieci szlaków (background_trail_probability).
    """

    def __init__(
        self,
        graph: nx.DiGraph,
        trail_hotspots: Optional[Sequence[Any]] = None,
        search_hotspots: Optional[Sequence[Any]] = None,
        background_trail_probability: float = 0.15,
        prefer_trails: bool = True,
    ):
        if graph.number_of_nodes() == 0:
            raise ValueError("Nie można utworzyć TerrainSpatialSampler dla pustego grafu.")
        if not (0.0 <= background_trail_probability <= 1.0):
            raise ValueError(
                f"background_trail_probability musi należeć do [0, 1], otrzymano: {background_trail_probability}"
            )

        self.graph = graph
        self.background_trail_probability = float(background_trail_probability)
        self.prefer_trails = bool(prefer_trails)

        walkable_nodes = _largest_walkable_component_nodes(graph)

        trail_candidates: List[Tuple[Union[str, int], float, float]] = []
        non_water_candidates: List[Tuple[Union[str, int], float, float]] = []
        fallback_candidates: List[Tuple[Union[str, int], float, float]] = []

        for nid, ndata in graph.nodes(data=True):
            if nid not in walkable_nodes:
                continue
            x_m, y_m = _node_epsg2180_xy(ndata)
            entry = (nid, x_m, y_m)
            fallback_candidates.append(entry)
            if ndata.get("node_type") == "water":
                continue
            non_water_candidates.append(entry)
            if self.prefer_trails and _is_node_on_trail(graph, nid, ndata):
                trail_candidates.append(entry)

        if self.prefer_trails and trail_candidates:
            selected = trail_candidates
        elif non_water_candidates:
            selected = non_water_candidates
        else:
            selected = fallback_candidates

        if not selected:
            raise ValueError("Brak jakichkolwiek przechodnich węzłów kandydatów w grafie terenu.")

        self.candidate_nodes: List[Union[str, int]] = [nid for nid, _, _ in selected]
        self._coords: np.ndarray = np.array([[x, y] for _, x, y in selected], dtype=float)
        self._kdtree: cKDTree = cKDTree(self._coords)

        self._trail_probs: np.ndarray = self._build_distribution(trail_hotspots or ())
        self._search_probs: np.ndarray = (
            self._build_distribution(search_hotspots)
            if search_hotspots
            else self._trail_probs.copy()
        )

    def _build_distribution(self, hotspots: Sequence[Any]) -> np.ndarray:
        n = len(self.candidate_nodes)
        bg = np.full(n, 1.0 / n, dtype=float)

        parsed = [_extract_hotspot_xy_weight_radius(h) for h in hotspots]
        positive = [(hx, hy, w, r) for hx, hy, w, r in parsed if w > 0.0]
        if not positive:
            return bg

        total_w = sum(w for _, _, w, _ in positive)
        hs = np.zeros(n, dtype=float)

        for hx, hy, weight, radius_m in positive:
            w_norm = weight / total_w
            idxs = self._kdtree.query_ball_point([hx, hy], r=radius_m) if radius_m > 0.0 else []
            if not idxs:
                _, nearest_idx = self._kdtree.query([hx, hy])
                idxs = [int(nearest_idx)]

            idx_arr = np.asarray(idxs, dtype=int)
            if radius_m > 0.0 and len(idx_arr) > 1:
                dx = self._coords[idx_arr, 0] - hx
                dy = self._coords[idx_arr, 1] - hy
                dists = np.hypot(dx, dy)
                sigma = max(radius_m * 0.5, 1.0)
                local_w = np.exp(-0.5 * (dists / sigma) ** 2)
            else:
                local_w = np.ones(len(idx_arr), dtype=float)

            local_sum = float(local_w.sum())
            if local_sum > 0.0:
                hs[idx_arr] += w_norm * (local_w / local_sum)

        hs_sum = float(hs.sum())
        if hs_sum <= 0.0:
            return bg
        hs /= hs_sum

        probs = self.background_trail_probability * bg + (1.0 - self.background_trail_probability) * hs
        probs /= float(probs.sum())
        return probs

    def _probs_for_type(self, incident_type: str) -> np.ndarray:
        if str(incident_type).upper() == "SEARCH":
            return self._search_probs
        return self._trail_probs

    def get_probabilities(self, incident_type: str = "TRAUMA") -> Dict[Union[str, int], float]:
        probs = self._probs_for_type(incident_type)
        return {nid: float(p) for nid, p in zip(self.candidate_nodes, probs)}

    def sample_location(
        self,
        incident_type: str = "TRAUMA",
        rng: Optional[np.random.Generator] = None
    ) -> Union[str, int]:
        if rng is None:
            rng = np.random.default_rng()
        probs = self._probs_for_type(incident_type)
        idx = int(rng.choice(len(self.candidate_nodes), p=probs))
        return self.candidate_nodes[idx]


# ==============================================================================
# 3. IMPLEMENTACJE KLASYFIKACJI MEDYCZNEJ / TRIAGE (INCIDENT TYPE SAMPLERS)
# ==============================================================================

class GOPRTriageSampler(AbstractIncidentTypeSampler):
    """
    Strategia kategoryzacji medycznej GOPR.
    Zamiast sztywnego if/elif, zarządza rejestrem obiektów IncidentTypeSpec i ich wagami.
    """

    def __init__(self, specs_with_weights: Optional[List[tuple[IncidentTypeSpec, float]]] = None):
        self.specs: List[IncidentTypeSpec] = []
        self.weights: List[float] = []

        if specs_with_weights:
            for spec, w in specs_with_weights:
                self.register_type(spec, w)

    def register_type(self, spec: IncidentTypeSpec, weight: float) -> None:
        """Dodaje nową kategorię urazu lub modyfikuje istniejącą."""
        self.specs.append(spec)
        self.weights.append(float(weight))

    @classmethod
    def default_gopr(cls, custom_weights: Optional[Dict[str, float]] = None) -> "GOPRTriageSampler":
        """Fabryka tworząca realistyczny profil wezwań GOPR."""
        w = custom_weights or {
            "LOW": 0.40,
            "HIGH": 0.30,
            "CRITICAL": 0.10,
            "SEARCH": 0.20
        }

        spec_low = IncidentTypeSpec(
            name="MINOR_INJURY",
            category_code="LOW",
            priority=Priority.LOW,
            required_rescuers=1,
            duration_sampler=lambda r: float(r.triangular(10.0, 15.0, 25.0)),
            description="Drobna kontuzja (skręcenie stawu skokowego, stłuczenie, odwodnienie)"
        )
        spec_high = IncidentTypeSpec(
            name="MAJOR_TRAUMA",
            category_code="HIGH",
            priority=Priority.HIGH,
            required_rescuers=2,  # Wymóg noszy alpejskich
            duration_sampler=lambda r: float(r.triangular(20.0, 30.0, 45.0)),
            description="Poważny uraz (złamanie otwarte kości, uraz kręgosłupa - wymóg noszy)"
        )
        spec_critical = IncidentTypeSpec(
            name="CRITICAL_CARDIAC",
            category_code="CRITICAL",
            priority=Priority.CRITICAL,
            required_rescuers=1,  # Defibrylator AED / Triage
            duration_sampler=lambda r: float(r.triangular(25.0, 40.0, 60.0)),
            description="Stan krytyczny (nagłe zatrzymanie krążenia NZK / głęboka hipotermia / AED)"
        )
        spec_search = IncidentTypeSpec(
            name="SEARCH",
            category_code="SEARCH",
            priority=Priority.MEDIUM,
            required_rescuers=1,  # Patrol WiSAR
            duration_sampler=lambda r: float(r.triangular(30.0, 60.0, 120.0)),
            description="Poszukiwanie zaginionego turysty poza szlakiem (procedura WiSAR)"
        )

        sampler = cls()
        sampler.register_type(spec_low, w.get("LOW", 0.40))
        sampler.register_type(spec_high, w.get("HIGH", 0.30))
        sampler.register_type(spec_critical, w.get("CRITICAL", 0.10))
        sampler.register_type(spec_search, w.get("SEARCH", 0.20))
        return sampler

    def get_category_probabilities(self) -> Dict[str, float]:
        total = sum(self.weights)
        if total <= 0:
            return {s.category_code: 1.0 / len(self.specs) for s in self.specs}
        return {s.category_code: w / total for s, w in zip(self.specs, self.weights)}

    def sample_incident_type(
        self,
        rng: Optional[np.random.Generator] = None
    ) -> IncidentTypeSpec:
        if rng is None:
            rng = np.random.default_rng()

        total = sum(self.weights)
        probs = [w / total for w in self.weights]
        chosen_idx = rng.choice(len(self.specs), p=probs)
        return self.specs[chosen_idx]


# ==============================================================================
# 4. GŁÓWNA FASADA GENERATORA (STOCHASTIC INCIDENT GENERATOR)
# ==============================================================================

class StochasticIncidentGenerator:
    """
    Fasada łącząca strategie: czasową, medyczną i przestrzenną.
    Udostępnia API do generowania zdarzeń i zarządzania ziarnem symulacji (seed).
    """

    def __init__(
        self,
        arrival_process: Optional[AbstractArrivalProcess] = None,
        spatial_sampler: Optional[AbstractSpatialSampler] = None,
        type_sampler: Optional[AbstractIncidentTypeSampler] = None,
        lost_person_sampler: Optional[AbstractLostPersonProfileSampler] = None,
        seed: Optional[int] = None,
        # Argumenty kompatybilności wstecznej:
        risk_model: Optional[GOPRHistoricalRiskModel] = None,
        start_hour: float = 8.0,
        peak_mean: float = 60.0,
        off_peak_mean: float = 240.0,
        category_weights: Optional[Dict[str, float]] = None
    ):
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        # 1. Oś czasowa
        if arrival_process is not None:
            self.arrival_process = arrival_process
        else:
            self.arrival_process = PoissonArrivalProcess(
                peak_mean=peak_mean,
                off_peak_mean=off_peak_mean,
                start_hour=start_hour
            )

        # 2. Oś przestrzenna
        if spatial_sampler is not None:
            self.spatial_sampler = spatial_sampler
        else:
            self.spatial_sampler = NodeNetworkSpatialSampler(risk_model=risk_model)

        # 3. Oś medyczna / Triage
        if type_sampler is not None:
            self.type_sampler = type_sampler
        else:
            self.type_sampler = GOPRTriageSampler.default_gopr(custom_weights=category_weights)

        # 4. Oś profili osób zaginionych WiSAR (ISRID)
        self.lost_person_sampler: AbstractLostPersonProfileSampler = (
            lost_person_sampler if lost_person_sampler is not None else ISRIDLostPersonProfileSampler()
        )

        self.incident_counter = 0

    def get_next_delay(self, sim_time_minutes: float) -> float:
        """Zwraca czas do kolejnego wezwania (w minutach)."""
        return self.arrival_process.get_next_delay(sim_time_minutes=sim_time_minutes, rng=self.rng)

    def generate_incident(
        self,
        sim_time_minutes: float,
        incident_id: Optional[str] = None
    ) -> Incident:
        """Generuje w pełni uformowany obiekt Incident."""
        self.incident_counter += 1

        # 1. Losowanie kategorii i parametrów urazu
        type_spec = self.type_sampler.sample_incident_type(rng=self.rng)

        # 2. Losowanie czasu akcji (i opcjonalnego opóźnienia zgłoszenia, np. dla SEARCH)
        duration = round(float(type_spec.duration_sampler(self.rng)), 2)
        report_delay = (
            round(float(type_spec.report_delay_sampler(self.rng)), 2)
            if type_spec.report_delay_sampler is not None
            else 0.0
        )

        # 3. Losowanie lokalizacji
        loc_node = self.spatial_sampler.sample_location(
            incident_type=type_spec.name,
            rng=self.rng
        )

        # 4. ID zgłoszenia
        if incident_id is None:
            incident_id = f"W_{self.incident_counter:03d}_{type_spec.category_code}_{str(loc_node)[:8]}"

        # 5. Profil osoby zaginionej dla zgłoszeń WiSAR (SEARCH)
        lost_person_spec = None
        if str(type_spec.name).upper() == "SEARCH":
            lost_person_spec = self.lost_person_sampler.sample_profile(
                sim_time_minutes=sim_time_minutes,
                rng=self.rng,
            )
            if type_spec.report_delay_sampler is not None:
                final_report_delay = report_delay
                lost_person_spec = replace(lost_person_spec, report_delay_min=final_report_delay)
            else:
                final_report_delay = float(lost_person_spec.report_delay_min)
        else:
            final_report_delay = report_delay

        # 6. Tworzenie obiektu Incident
        return Incident(
            incident_id=incident_id,
            target_node=loc_node,
            priority=type_spec.priority,
            required_rescuers=type_spec.required_rescuers,
            rescue_duration=duration,
            created_at=sim_time_minutes,
            incident_type=type_spec.name,
            description=type_spec.description,
            report_delay_min=final_report_delay,
            lost_person_spec=lost_person_spec,
        )


# ==============================================================================
# 5. FUNKCJE POMOCNICZE I PROCES SIMPY (KOMPATYBILNOŚĆ WSTECZNA)
# ==============================================================================

def get_next_incident_delay(
    sim_time_minutes: float,
    start_hour: float = 8.0,
    peak_mean: float = 60.0,
    off_peak_mean: float = 240.0,
    rng: Optional[np.random.Generator] = None
) -> float:
    """Funkcja pomocnicza: deleguje do PoissonArrivalProcess."""
    proc = PoissonArrivalProcess(
        peak_mean=peak_mean,
        off_peak_mean=off_peak_mean,
        start_hour=start_hour
    )
    return proc.get_next_delay(sim_time_minutes, rng=rng)


def sample_incident_category(
    rng: Optional[np.random.Generator] = None,
    category_weights: Optional[Dict[str, float]] = None
) -> Dict[str, Any]:
    """Funkcja pomocnicza: deleguje do GOPRTriageSampler."""
    if rng is None:
        rng = np.random.default_rng()
    sampler = GOPRTriageSampler.default_gopr(custom_weights=category_weights)
    spec = sampler.sample_incident_type(rng)
    duration = round(float(spec.duration_sampler(rng)), 2)
    return {
        "incident_type": spec.name,
        "category_code": spec.category_code,
        "priority": spec.priority,
        "required_rescuers": spec.required_rescuers,
        "duration": duration,
        "description": spec.description
    }


def sample_incident_location(
    incident_type: str = "TRAUMA",
    risk_model: Optional[GOPRHistoricalRiskModel] = None,
    rng: Optional[np.random.Generator] = None
) -> str:
    """Funkcja pomocnicza: deleguje do NodeNetworkSpatialSampler."""
    sampler = NodeNetworkSpatialSampler(risk_model=risk_model)
    return sampler.sample_location(incident_type=incident_type, rng=rng)


def stochastic_incident_stream(
    env: simpy.Environment,
    dispatcher: Dispatcher,
    generator: StochasticIncidentGenerator,
    max_incidents: Optional[int] = None,
    run_until: Optional[float] = None,
    collected_incidents: Optional[List[Incident]] = None
):
    """
    Proces SimPy generujący dynamiczny strumień zdarzeń na osi czasu DES.
    """
    count = 0
    while True:
        if max_incidents is not None and count >= max_incidents:
            break
        if run_until is not None and env.now >= run_until:
            break

        delay = generator.get_next_delay(env.now)
        if run_until is not None and (env.now + delay) > run_until:
            break

        yield env.timeout(delay)

        incident = generator.generate_incident(env.now)
        count += 1

        if collected_incidents is not None:
            collected_incidents.append(incident)

        dispatcher.handle_incident(incident)
