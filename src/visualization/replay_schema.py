"""
Schemat danych pliku `*.replay.json` dla odtwarzacza 3D WebGL (`gorce_replay_3d.html`).

Projektowany z myślą o:
1. Samowystarczalności względem ciężkiego grafu `gorce_terrain_grid.pkl` (163 MB) — przechowuje
   współrzędne `(x_metric, y_metric, z, node_type)` wyłącznie dla węzłów odwiedzonych w danym przebiegu.
2. Zwięzłości (typowy dyżur 20–100 wypadków mieści się w ~200–800 KB dzięki zapisowi odcinkowemu `spans`).
3. Bezstratnym odwzorowaniu mechanik DES: przerwań `simpy.Interrupt` w połowie krawędzi (`0 < f < 1`),
   szyku formacji patrolu (`slot_idx / group_size`), Park & Hike (`parked_quads`) oraz dokładnej
   rekonstrukcji mapy prawdopodobieństwa `Bayesian POA` w przeglądarce.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union


@dataclass
class ReplayMetadata:
    """Metadane pojedynczego nagranego przebiegu symulacji."""

    format_version: str = "1.0"
    scenario_name: str = "Dyżur Operacyjny GOPR Gorce"
    seed: Optional[int] = None
    start_hour: float = 8.0
    sim_until_min: float = 0.0
    weather_profile: str = "default"
    patrol_profile: str = "gopr_standard"
    weather: Dict[str, float] = field(default_factory=dict)
    graph_stats: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "format_version": self.format_version,
            "scenario_name": self.scenario_name,
            "seed": self.seed,
            "start_hour": round(float(self.start_hour), 2),
            "sim_until_min": round(float(self.sim_until_min), 3),
            "weather_profile": self.weather_profile,
            "patrol_profile": self.patrol_profile,
            "weather": {k: round(float(v), 3) for k, v in self.weather.items()},
            "graph_stats": dict(self.graph_stats),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ReplayMetadata":
        return cls(
            format_version=str(data.get("format_version", "1.0")),
            scenario_name=str(data.get("scenario_name", "Dyżur Operacyjny GOPR Gorce")),
            seed=data.get("seed"),
            start_hour=float(data.get("start_hour", 8.0)),
            sim_until_min=float(data.get("sim_until_min", 0.0)),
            weather_profile=str(data.get("weather_profile", "default")),
            patrol_profile=str(data.get("patrol_profile", "gopr_standard")),
            weather={str(k): float(v) for k, v in data.get("weather", {}).items()},
            graph_stats=dict(data.get("graph_stats", {})),
        )


@dataclass
class BaseReplayRecord:
    """Reprezentacja bazy ratunkowej GOPR (aktywnej lub kandydującej) wraz z osią zmian zasobów."""

    base_id: str
    name: str
    node_id: str
    is_active: bool = True
    is_current_gopr_base: bool = False
    has_ambulance_access: bool = False
    professionals: int = 0
    volunteers: int = 0
    quads: int = 0
    stretchers: int = 0
    aed_units: int = 0
    fixed_cost: float = 0.0
    # Lista zmian stanu magazynu/załogi: [t_min, idle_rescuers, free_quads, free_stretchers, free_aed]
    inventory_events: List[Tuple[float, int, int, int, int]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "base_id": self.base_id,
            "name": self.name,
            "node_id": str(self.node_id),
            "is_active": bool(self.is_active),
            "is_current_gopr_base": bool(self.is_current_gopr_base),
            "has_ambulance_access": bool(self.has_ambulance_access),
            "professionals": int(self.professionals),
            "volunteers": int(self.volunteers),
            "quads": int(self.quads),
            "stretchers": int(self.stretchers),
            "aed_units": int(self.aed_units),
            "fixed_cost": round(float(self.fixed_cost), 2),
            "inventory_events": [
                [round(float(t), 3), int(idle), int(q), int(s), int(a)]
                for t, idle, q, s, a in self.inventory_events
            ],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BaseReplayRecord":
        return cls(
            base_id=str(data["base_id"]),
            name=str(data.get("name", data["base_id"])),
            node_id=str(data["node_id"]),
            is_active=bool(data.get("is_active", True)),
            is_current_gopr_base=bool(data.get("is_current_gopr_base", False)),
            has_ambulance_access=bool(data.get("has_ambulance_access", False)),
            professionals=int(data.get("professionals", 0)),
            volunteers=int(data.get("volunteers", 0)),
            quads=int(data.get("quads", 0)),
            stretchers=int(data.get("stretchers", 0)),
            aed_units=int(data.get("aed_units", 0)),
            fixed_cost=float(data.get("fixed_cost", 0.0)),
            inventory_events=[
                (float(ev[0]), int(ev[1]), int(ev[2]), int(ev[3]), int(ev[4]))
                for ev in data.get("inventory_events", [])
            ],
        )


@dataclass
class RescuerMovementSpan:
    """
    Pojedynczy przedział czasu `[t0, t1]` w życiu ratownika.
    Pozycja w chwili `t in [t0, t1]` jest liniową interpolacją na krawędzi `(u, v)` pomiędzy
    ułamkami `f0` oraz `f1` (gdzie `f0 == f1 == 0.0` i `u == v` oznacza postój w węźle `u`,
    a `0 < f < 1` dokładnie odwzorowuje przerwanie/wznowienie marszu w połowie krawędzi `_mid_edge`).
    """

    t0: float
    t1: float
    u: str
    v: str
    f0: float = 0.0
    f1: float = 1.0
    state: str = "IDLE"
    group_id: Optional[str] = None
    slot_idx: int = 0
    group_size: int = 1
    incident_id: Optional[str] = None
    role: Optional[str] = None
    is_quad: bool = False
    e0_pct: float = 100.0
    e1_pct: float = 100.0
    equipment: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "t0": round(float(self.t0), 3),
            "t1": round(float(self.t1), 3),
            "u": str(self.u),
            "v": str(self.v),
            "f0": round(float(self.f0), 4),
            "f1": round(float(self.f1), 4),
            "state": self.state,
            "e0": round(float(self.e0_pct), 1),
            "e1": round(float(self.e1_pct), 1),
        }
        if self.group_id is not None:
            payload["grp"] = self.group_id
        if self.group_size > 1 or self.slot_idx != 0:
            payload["slot"] = int(self.slot_idx)
            payload["gsize"] = int(self.group_size)
        if self.incident_id is not None:
            payload["inc"] = self.incident_id
        if self.role is not None:
            payload["role"] = self.role
        if self.is_quad:
            payload["quad"] = True
        if self.equipment:
            payload["eq"] = list(self.equipment)
        return payload

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RescuerMovementSpan":
        return cls(
            t0=float(data["t0"]),
            t1=float(data["t1"]),
            u=str(data["u"]),
            v=str(data["v"]),
            f0=float(data.get("f0", 0.0)),
            f1=float(data.get("f1", 1.0)),
            state=str(data.get("state", "IDLE")),
            group_id=data.get("grp"),
            slot_idx=int(data.get("slot", 0)),
            group_size=int(data.get("gsize", 1)),
            incident_id=data.get("inc"),
            role=data.get("role"),
            is_quad=bool(data.get("quad", False)),
            e0_pct=float(data.get("e0", 100.0)),
            e1_pct=float(data.get("e1", 100.0)),
            equipment=[str(x) for x in data.get("eq", [])],
        )


@dataclass
class RescuerReplayRecord:
    """Pełny zapis trajektorii i stanów pojedynczego ratownika w trakcie dyżuru."""

    agent_id: str
    base_id: Optional[str]
    base_node: str
    is_volunteer: bool = False
    has_permanent_quad: bool = False
    spans: List[RescuerMovementSpan] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "base_id": self.base_id,
            "base_node": str(self.base_node),
            "is_volunteer": bool(self.is_volunteer),
            "has_permanent_quad": bool(self.has_permanent_quad),
            "spans": [s.to_dict() for s in self.spans],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RescuerReplayRecord":
        return cls(
            agent_id=str(data["agent_id"]),
            base_id=data.get("base_id"),
            base_node=str(data["base_node"]),
            is_volunteer=bool(data.get("is_volunteer", False)),
            has_permanent_quad=bool(data.get("has_permanent_quad", False)),
            spans=[RescuerMovementSpan.from_dict(s) for s in data.get("spans", [])],
        )


@dataclass
class ParkedQuadSpan:
    """Przedział czasu `[t0, t1]`, w którym quad stoi zaparkowany w terenie (Park & Hike)."""

    t0: float
    t1: float
    node_id: str
    group_id: Optional[str] = None
    base_id: Optional[str] = None
    quad_count: int = 1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "t0": round(float(self.t0), 3),
            "t1": round(float(self.t1), 3),
            "node_id": str(self.node_id),
            "group_id": self.group_id,
            "base_id": self.base_id,
            "quad_count": int(self.quad_count),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ParkedQuadSpan":
        return cls(
            t0=float(data["t0"]),
            t1=float(data["t1"]),
            node_id=str(data["node_id"]),
            group_id=data.get("group_id"),
            base_id=data.get("base_id"),
            quad_count=int(data.get("quad_count", 1)),
        )


@dataclass
class IncidentReplayRecord:
    """Oś życia pojedynczego zgłoszenia ratunkowego w trakcie symulacji."""

    incident_id: str
    incident_type: str
    priority: str
    priority_level: int
    target_node: str
    created_at: float
    required_rescuers: int
    rescue_duration: float
    description: str = ""
    report_delay_min: float = 0.0
    lkp_arrival_time: Optional[float] = None
    first_arrival_time: Optional[float] = None
    resolved_time: Optional[float] = None
    evacuation_started_time: Optional[float] = None
    evacuation_completed_time: Optional[float] = None
    evacuation_dest_node: Optional[str] = None
    evacuation_dest_base_id: Optional[str] = None
    evacuation_mode: Optional[str] = None
    is_resolved: bool = False
    is_evacuated: bool = False
    # Chronologiczne zmiany statusu: [t_min, status_name]
    status_events: List[Tuple[float, str]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "incident_id": self.incident_id,
            "incident_type": self.incident_type,
            "priority": self.priority,
            "priority_level": int(self.priority_level),
            "target_node": str(self.target_node),
            "created_at": round(float(self.created_at), 3),
            "required_rescuers": int(self.required_rescuers),
            "rescue_duration": round(float(self.rescue_duration), 2),
            "description": self.description,
            "report_delay_min": round(float(self.report_delay_min), 2),
            "lkp_arrival_time": round(float(self.lkp_arrival_time), 3) if self.lkp_arrival_time is not None else None,
            "first_arrival_time": (
                round(float(self.first_arrival_time), 3) if self.first_arrival_time is not None else None
            ),
            "resolved_time": round(float(self.resolved_time), 3) if self.resolved_time is not None else None,
            "evacuation_started_time": (
                round(float(self.evacuation_started_time), 3) if self.evacuation_started_time is not None else None
            ),
            "evacuation_completed_time": (
                round(float(self.evacuation_completed_time), 3) if self.evacuation_completed_time is not None else None
            ),
            "evacuation_dest_node": str(self.evacuation_dest_node) if self.evacuation_dest_node is not None else None,
            "evacuation_dest_base_id": self.evacuation_dest_base_id,
            "evacuation_mode": self.evacuation_mode,
            "is_resolved": bool(self.is_resolved),
            "is_evacuated": bool(self.is_evacuated),
            "status_events": [[round(float(t), 3), str(st)] for t, st in self.status_events],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "IncidentReplayRecord":
        return cls(
            incident_id=str(data["incident_id"]),
            incident_type=str(data.get("incident_type", "TRAUMA")),
            priority=str(data.get("priority", "LOW")),
            priority_level=int(data.get("priority_level", 1)),
            target_node=str(data["target_node"]),
            created_at=float(data.get("created_at", 0.0)),
            required_rescuers=int(data.get("required_rescuers", 1)),
            rescue_duration=float(data.get("rescue_duration", 30.0)),
            description=str(data.get("description", "")),
            report_delay_min=float(data.get("report_delay_min", 0.0)),
            lkp_arrival_time=float(data["lkp_arrival_time"]) if data.get("lkp_arrival_time") is not None else None,
            first_arrival_time=(
                float(data["first_arrival_time"]) if data.get("first_arrival_time") is not None else None
            ),
            resolved_time=float(data["resolved_time"]) if data.get("resolved_time") is not None else None,
            evacuation_started_time=(
                float(data["evacuation_started_time"]) if data.get("evacuation_started_time") is not None else None
            ),
            evacuation_completed_time=(
                float(data["evacuation_completed_time"]) if data.get("evacuation_completed_time") is not None else None
            ),
            evacuation_dest_node=data.get("evacuation_dest_node"),
            evacuation_dest_base_id=data.get("evacuation_dest_base_id"),
            evacuation_mode=data.get("evacuation_mode"),
            is_resolved=bool(data.get("is_resolved", False)),
            is_evacuated=bool(data.get("is_evacuated", False)),
            status_events=[(float(ev[0]), str(ev[1])) for ev in data.get("status_events", [])],
        )


@dataclass
class WisarSearchReplay:
    """
    Szczegółowy zapis operacji poszukiwawczej WiSAR (`SEARCH`):
    - rzadki rozkład początkowy `initial_poa` z `BayesianPOAModel`,
    - sekwencja kroków przeszukiwania `(t_end, group_id, u, v, tactic_name, r_eff_m, eff_pod)` do dokładnej
      rekonstrukcji aktualizacji Bayesa na osi czasu w JS,
    - ukryta trasa błądzenia zaginionego `lost_person_path` (*Ground Truth*).
    """

    incident_id: str
    lkp_node: str
    initialized_at: float
    category: str
    has_flashlight: bool = True
    report_delay_min: float = 60.0
    lost_person_path: List[str] = field(default_factory=list)
    lost_person_final_node: Optional[str] = None
    lost_person_behavior: str = "ROUTE_TRAVELING"
    lost_person_injury: str = "NONE"
    initial_poa: List[Tuple[str, float]] = field(default_factory=list)
    # Krok: [t_end, group_id, u_node, v_node, tactic_name, r_eff_m, eff_pod]
    search_steps: List[Tuple[float, str, str, str, str, float, float]] = field(default_factory=list)
    found_time: Optional[float] = None
    found_at_node: Optional[str] = None
    finder_group_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "incident_id": self.incident_id,
            "lkp_node": str(self.lkp_node),
            "initialized_at": round(float(self.initialized_at), 3),
            "category": self.category,
            "has_flashlight": bool(self.has_flashlight),
            "report_delay_min": round(float(self.report_delay_min), 2),
            "lost_person_path": [str(n) for n in self.lost_person_path],
            "lost_person_final_node": str(self.lost_person_final_node) if self.lost_person_final_node is not None else None,
            "lost_person_behavior": self.lost_person_behavior,
            "lost_person_injury": self.lost_person_injury,
            "initial_poa": [[str(nid), round(float(p), 6)] for nid, p in self.initial_poa],
            "search_steps": [
                [
                    round(float(t), 3),
                    str(grp),
                    str(u),
                    str(v),
                    str(tac),
                    round(float(r_m), 1),
                    round(float(pod), 4),
                ]
                for t, grp, u, v, tac, r_m, pod in self.search_steps
            ],
            "found_time": round(float(self.found_time), 3) if self.found_time is not None else None,
            "found_at_node": str(self.found_at_node) if self.found_at_node is not None else None,
            "finder_group_id": self.finder_group_id,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "WisarSearchReplay":
        return cls(
            incident_id=str(data["incident_id"]),
            lkp_node=str(data["lkp_node"]),
            initialized_at=float(data.get("initialized_at", 0.0)),
            category=str(data.get("category", "HIKER")),
            has_flashlight=bool(data.get("has_flashlight", True)),
            report_delay_min=float(data.get("report_delay_min", 60.0)),
            lost_person_path=[str(n) for n in data.get("lost_person_path", [])],
            lost_person_final_node=data.get("lost_person_final_node"),
            lost_person_behavior=str(data.get("lost_person_behavior", "ROUTE_TRAVELING")),
            lost_person_injury=str(data.get("lost_person_injury", "NONE")),
            initial_poa=[(str(item[0]), float(item[1])) for item in data.get("initial_poa", [])],
            search_steps=[
                (
                    float(st[0]),
                    str(st[1]),
                    str(st[2]),
                    str(st[3]),
                    str(st[4]),
                    float(st[5]),
                    float(st[6]),
                )
                for st in data.get("search_steps", [])
            ],
            found_time=float(data["found_time"]) if data.get("found_time") is not None else None,
            found_at_node=data.get("found_at_node"),
            finder_group_id=data.get("finder_group_id"),
        )


@dataclass
class TimelineEvent:
    """Pojedynczy wpis w dzienniku operacyjnym oraz marker na pasku osi czasu."""

    t: float
    kind: str
    severity: str
    title: str
    message: str
    focus_node: Optional[str] = None
    incident_id: Optional[str] = None
    group_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "t": round(float(self.t), 3),
            "kind": self.kind,
            "severity": self.severity,
            "title": self.title,
            "message": self.message,
            "focus_node": str(self.focus_node) if self.focus_node is not None else None,
            "incident_id": self.incident_id,
            "group_id": self.group_id,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TimelineEvent":
        return cls(
            t=float(data["t"]),
            kind=str(data["kind"]),
            severity=str(data.get("severity", "info")),
            title=str(data.get("title", "")),
            message=str(data.get("message", "")),
            focus_node=data.get("focus_node"),
            incident_id=data.get("incident_id"),
            group_id=data.get("group_id"),
        )


@dataclass
class ReplayArchive:
    """Kompletny, samowystarczalny zapis przebiegu symulacji gotowy do wczytania w odtwarzaczu 3D."""

    metadata: ReplayMetadata
    # Słownik: node_id_str -> [x_metric, y_metric, z, node_type]
    nodes: Dict[str, Tuple[float, float, float, str]] = field(default_factory=dict)
    bases: List[BaseReplayRecord] = field(default_factory=list)
    rescuers: List[RescuerReplayRecord] = field(default_factory=list)
    parked_quads: List[ParkedQuadSpan] = field(default_factory=list)
    incidents: List[IncidentReplayRecord] = field(default_factory=list)
    wisar_searches: List[WisarSearchReplay] = field(default_factory=list)
    events: List[TimelineEvent] = field(default_factory=list)
    summary: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "metadata": self.metadata.to_dict(),
            "nodes": {
                str(nid): [round(float(x), 2), round(float(y), 2), round(float(z), 2), str(ntype)]
                for nid, (x, y, z, ntype) in self.nodes.items()
            },
            "bases": [b.to_dict() for b in self.bases],
            "rescuers": [r.to_dict() for r in self.rescuers],
            "parked_quads": [pq.to_dict() for pq in self.parked_quads],
            "incidents": [inc.to_dict() for inc in self.incidents],
            "wisar_searches": [ws.to_dict() for ws in self.wisar_searches],
            "events": [ev.to_dict() for ev in self.events],
            "summary": dict(self.summary),
        }

    def save_to_json(self, filepath: Union[str, Path], compact: bool = True) -> Path:
        """Zapisuje archiwum replaya do pliku JSON."""
        out_path = Path(filepath)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_dict()
        with open(out_path, "w", encoding="utf-8") as f:
            if compact:
                json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
            else:
                json.dump(payload, f, ensure_ascii=False, indent=2)
        return out_path.resolve()

    @classmethod
    def load_from_json(cls, filepath: Union[str, Path]) -> "ReplayArchive":
        """Wczytuje archiwum replaya z pliku JSON."""
        in_path = Path(filepath)
        with open(in_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ReplayArchive":
        raw_nodes = data.get("nodes", {})
        parsed_nodes: Dict[str, Tuple[float, float, float, str]] = {}
        for nid, vals in raw_nodes.items():
            parsed_nodes[str(nid)] = (
                float(vals[0]),
                float(vals[1]),
                float(vals[2]),
                str(vals[3]) if len(vals) > 3 else "terrain",
            )
        return cls(
            metadata=ReplayMetadata.from_dict(data.get("metadata", {})),
            nodes=parsed_nodes,
            bases=[BaseReplayRecord.from_dict(b) for b in data.get("bases", [])],
            rescuers=[RescuerReplayRecord.from_dict(r) for r in data.get("rescuers", [])],
            parked_quads=[ParkedQuadSpan.from_dict(pq) for pq in data.get("parked_quads", [])],
            incidents=[IncidentReplayRecord.from_dict(inc) for inc in data.get("incidents", [])],
            wisar_searches=[WisarSearchReplay.from_dict(ws) for ws in data.get("wisar_searches", [])],
            events=[TimelineEvent.from_dict(ev) for ev in data.get("events", [])],
            summary=dict(data.get("summary", {})),
        )
