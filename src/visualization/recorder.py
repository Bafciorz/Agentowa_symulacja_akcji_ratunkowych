"""
Nieinwazyjny rejestrator przebiegu symulacji DES (`SimulationRecorder`).

Zbiera telemetrię w trakcie wywołania SimPy (ruchy krawędziowe, przerwania Triage `_mid_edge`,
szyki `PatrolGroup`, *Park & Hike*, inwentarz `RescueBase` oraz przebieg poszukiwań WiSAR `Bayesian POA`)
bez modyfikowania stanu generatorów losowych i bez zależności zwrotnych w `src.sar` ani `src.routing`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import networkx as nx

from src.visualization.replay_schema import (
    BaseReplayRecord,
    IncidentReplayRecord,
    ParkedQuadSpan,
    ReplayArchive,
    ReplayMetadata,
    RescuerMovementSpan,
    RescuerReplayRecord,
    TimelineEvent,
    WisarSearchReplay,
)


@dataclass
class _OpenRescuerSpan:
    """Wewnętrzny bufor aktualnie otwartego odcinka stanu/ruchu ratownika."""

    t0: float
    u: str
    v: str
    f0: float
    expected_f1: float
    expected_duration: float
    state: str
    group_id: Optional[str]
    slot_idx: int
    group_size: int
    incident_id: Optional[str]
    role: Optional[str]
    is_quad: bool
    e0_pct: float
    equipment: List[str]


@dataclass
class _OpenParkedQuad:
    """Wewnętrzny bufor aktualnie zaparkowanego quada w terenie."""

    t0: float
    node_id: str
    group_id: Optional[str]
    base_id: Optional[str]
    quad_count: int


class AbstractSimulationRecorder(ABC):
    """Lekki interfejs rejestratora wstrzykiwany opcjonalnie do `Dispatcher` i `Rescuer`."""

    @abstractmethod
    def register_rescuer(self, rescuer: Any) -> None:
        pass

    @abstractmethod
    def record_rescuer_stationary(self, now_min: float, rescuer: Any, state_override: Optional[str] = None) -> None:
        pass

    @abstractmethod
    def record_rescuer_edge_start(
        self,
        now_min: float,
        rescuer: Any,
        u: Any,
        v: Any,
        f0: float,
        expected_f1: float,
        expected_duration: float,
        is_quad: bool,
    ) -> None:
        pass

    @abstractmethod
    def record_rescuer_edge_end(
        self,
        now_min: float,
        rescuer: Any,
        f1: float,
        interrupted: bool = False,
    ) -> None:
        pass

    @abstractmethod
    def record_base_inventory(self, now_min: float, base: Optional[Any]) -> None:
        pass

    @abstractmethod
    def record_quad_parked(self, now_min: float, rescuer: Any, node_id: Any) -> None:
        pass

    @abstractmethod
    def record_quad_remounted(self, now_min: float, rescuer: Any) -> None:
        pass

    @abstractmethod
    def record_incident_created(self, now_min: float, incident: Any) -> None:
        pass

    @abstractmethod
    def record_incident_status(self, now_min: float, incident: Any, status: str) -> None:
        pass

    @abstractmethod
    def record_patrol_dispatched(
        self,
        now_min: float,
        members: Sequence[Any],
        incident: Any,
        group_id: Optional[str] = None,
        role_name: Optional[str] = None,
    ) -> None:
        pass

    @abstractmethod
    def record_triage_preemption(
        self,
        now_min: float,
        redirected_rescuers: Sequence[Any],
        old_incident: Any,
        new_incident: Any,
    ) -> None:
        pass

    @abstractmethod
    def record_shift_handover(
        self,
        now_min: float,
        incident: Any,
        departing_group: Any,
    ) -> None:
        pass

    @abstractmethod
    def record_wisar_initialized(
        self,
        now_min: float,
        incident: Any,
        context: Any,
    ) -> None:
        pass

    @abstractmethod
    def record_wisar_step(
        self,
        now_min: float,
        incident_id: str,
        group_id: str,
        u: Any,
        v: Any,
        tactic_name: str,
        radius_m: float,
        eff_pod: float,
    ) -> None:
        pass

    @abstractmethod
    def record_wisar_found(
        self,
        now_min: float,
        incident: Any,
        group_id: str,
        found_node: Any,
    ) -> None:
        pass


class SimulationRecorder(AbstractSimulationRecorder):
    """Domyślna implementacja rejestratora budująca kompletne `ReplayArchive`."""

    def __init__(
        self,
        scenario_name: str = "Dyżur Operacyjny GOPR Gorce",
        graph: Optional[nx.DiGraph] = None,
    ) -> None:
        self.scenario_name = scenario_name
        self.graph: Optional[nx.DiGraph] = graph
        self.metadata = ReplayMetadata(scenario_name=scenario_name)

        self._nodes: Dict[str, Tuple[float, float, float, str]] = {}
        self._bases: Dict[str, BaseReplayRecord] = {}
        self._live_bases_by_id: Dict[str, Any] = {}
        self._rescuers: Dict[str, RescuerReplayRecord] = {}
        self._live_rescuers: List[Any] = []
        self._open_spans: Dict[str, _OpenRescuerSpan] = {}
        self._open_parked_quads: Dict[int, _OpenParkedQuad] = {}
        self._parked_quads: List[ParkedQuadSpan] = []
        self._incidents: Dict[str, IncidentReplayRecord] = {}
        self._wisar: Dict[str, WisarSearchReplay] = {}
        self._events: List[TimelineEvent] = []
        self._summary: Dict[str, Any] = {}
        self._finalized_archive: Optional[ReplayArchive] = None

        if graph is not None:
            self.bind_graph(graph)

    def bind_graph(self, graph: Optional[nx.DiGraph]) -> None:
        """Przypina graf terenu w celu automatycznej ekstrakcji współrzędnych metrycznych węzłów."""
        if graph is None:
            return
        self.graph = graph
        if not self.metadata.graph_stats and graph.number_of_nodes() > 0:
            self.metadata.graph_stats = {
                "node_count": int(graph.number_of_nodes()),
                "edge_count": int(graph.number_of_edges()),
                "area_name": str(graph.graph.get("area_name", "Gorce")),
            }

    def configure_scenario(
        self,
        scenario_name: Optional[str] = None,
        seed: Optional[int] = None,
        start_hour: float = 8.0,
        weather_profile: Optional[str] = None,
        patrol_profile: Optional[str] = None,
        weather: Optional[Any] = None,
        active_bases: Optional[Sequence[Any]] = None,
        candidate_bases: Optional[Sequence[Any]] = None,
    ) -> None:
        """Inicjalizuje metadane scenariusza oraz rejestr aktywnych i kandydujących baz GOPR."""
        if scenario_name:
            self.scenario_name = scenario_name
            self.metadata.scenario_name = scenario_name
        if seed is not None:
            self.metadata.seed = int(seed)
        self.metadata.start_hour = float(start_hour)
        if weather_profile:
            self.metadata.weather_profile = str(weather_profile)
        if patrol_profile:
            self.metadata.patrol_profile = str(patrol_profile)
        if weather is not None:
            self.metadata.weather = {
                "rain_mm_h": float(getattr(weather, "rain_mm_h", 0.0)),
                "snow_cm": float(getattr(weather, "snow_cm", 0.0)),
                "wind_kmh": float(getattr(weather, "wind_kmh", 0.0)),
                "visibility_m": float(getattr(weather, "visibility_m", 1000.0)),
                "env_modifier": float(getattr(weather, "env_modifier", 1.0)),
            }

        active_ids = set()
        if active_bases:
            for base in active_bases:
                self.register_base(base, is_active_override=bool(base.is_active))
                active_ids.add(str(base.base_id))

        if candidate_bases:
            for cand in candidate_bases:
                if str(cand.base_id) not in active_ids:
                    self.register_base(cand, is_active_override=False)

    # ------------------------------------------------------------------
    # Wewnętrzne metody pomocnicze
    # ------------------------------------------------------------------

    def _ensure_node(self, node_id: Any, fallback_xy_z: Optional[Tuple[float, float, float]] = None) -> str:
        """Gwarantuje obecność węzła `node_id` w słowniku `self._nodes` i zwraca jego klucz tekstowy."""
        key = str(node_id)
        if key in self._nodes:
            return key

        if self.graph is not None and node_id in self.graph:
            ndata = self.graph.nodes[node_id]
            xm = float(ndata.get("x_metric", ndata.get("x", 0.0)))
            ym = float(ndata.get("y_metric", ndata.get("y", 0.0)))
            zm = float(ndata.get("z", 0.0))
            ntype = str(ndata.get("node_type", "trail" if ndata.get("on_path") else "terrain"))
            self._nodes[key] = (xm, ym, zm, ntype)
            return key

        if fallback_xy_z is not None:
            self._nodes[key] = (
                float(fallback_xy_z[0]),
                float(fallback_xy_z[1]),
                float(fallback_xy_z[2]),
                "base",
            )
        else:
            self._nodes[key] = (0.0, 0.0, 0.0, "unknown")
        return key

    @staticmethod
    def _rescuer_energy_pct(rescuer: Any, now_min: float) -> float:
        tracker = getattr(rescuer, "energy_tracker", None)
        if tracker is None:
            return 100.0
        return max(0.0, min(100.0, float(tracker.energy_ratio(float(now_min))) * 100.0))

    @staticmethod
    def _rescuer_equipment_list(rescuer: Any) -> List[str]:
        eq: List[str] = []
        if getattr(rescuer, "has_aed", False):
            eq.append("AED")
        if getattr(rescuer, "has_stretcher", False):
            eq.append("STRETCHER")
        evac_plan = getattr(rescuer, "_active_evacuation_plan", None)
        if evac_plan is not None and getattr(evac_plan, "requires_evacuation", False):
            mode_val = getattr(getattr(evac_plan, "mode", None), "value", "PATIENT")
            eq.append(f"EVAC:{mode_val}")
        return eq

    @staticmethod
    def _rescuer_group_slot(rescuer: Any) -> Tuple[Optional[str], int, int]:
        grp = getattr(rescuer, "patrol_group", None)
        if grp is None or not getattr(grp, "members", None):
            return None, 0, 1
        members = list(grp.members)
        try:
            slot_idx = members.index(rescuer)
        except ValueError:
            slot_idx = 0
        return str(grp.group_id), int(slot_idx), max(1, len(members))

    @staticmethod
    def _rescuer_role_str(rescuer: Any) -> Optional[str]:
        inc = getattr(rescuer, "current_incident", None)
        if inc is None:
            return None
        role = getattr(inc, "rescuer_roles", {}).get(rescuer.agent_id)
        if role is None:
            return None
        return str(getattr(role, "value", role))

    def _close_open_span(self, agent_id: str, now_min: float, e1_pct: float, f1_override: Optional[float] = None) -> None:
        open_span = self._open_spans.pop(agent_id, None)
        if open_span is None:
            return
        t1 = max(open_span.t0, float(now_min))
        if f1_override is not None:
            f1 = float(f1_override)
        elif open_span.u == open_span.v or open_span.expected_duration <= 1e-9:
            f1 = open_span.expected_f1
        else:
            alpha = min(1.0, max(0.0, (t1 - open_span.t0) / open_span.expected_duration))
            f1 = open_span.f0 + (open_span.expected_f1 - open_span.f0) * alpha

        # Pomijamy zerowe odcinki postojowe powstające przy natychmiastowym przejściu stanów w tym samym tiku
        if (
            t1 - open_span.t0 <= 1e-7
            and open_span.u == open_span.v
            and abs(f1 - open_span.f0) <= 1e-7
        ):
            return

        rec = self._rescuers.get(agent_id)
        if rec is None:
            return
        rec.spans.append(
            RescuerMovementSpan(
                t0=open_span.t0,
                t1=t1,
                u=open_span.u,
                v=open_span.v,
                f0=open_span.f0,
                f1=f1,
                state=open_span.state,
                group_id=open_span.group_id,
                slot_idx=open_span.slot_idx,
                group_size=open_span.group_size,
                incident_id=open_span.incident_id,
                role=open_span.role,
                is_quad=open_span.is_quad,
                e0_pct=open_span.e0_pct,
                e1_pct=e1_pct,
                equipment=list(open_span.equipment),
            )
        )

    def _add_event(
        self,
        t: float,
        kind: str,
        severity: str,
        title: str,
        message: str,
        focus_node: Optional[Any] = None,
        incident_id: Optional[str] = None,
        group_id: Optional[str] = None,
    ) -> None:
        node_str = self._ensure_node(focus_node) if focus_node is not None else None
        self._events.append(
            TimelineEvent(
                t=float(t),
                kind=kind,
                severity=severity,
                title=title,
                message=message,
                focus_node=node_str,
                incident_id=incident_id,
                group_id=group_id,
            )
        )

    # ------------------------------------------------------------------
    # Rejestracja baz, ratowników i zasobów
    # ------------------------------------------------------------------

    def register_base(self, base: Any, is_active_override: Optional[bool] = None) -> None:
        if base is None:
            return
        base_id = str(base.base_id)
        node_raw = base.node_id if base.node_id is not None else base.base_id
        fallback_xyz = (
            float(base.x_metric or 0.0),
            float(base.y_metric or 0.0),
            float(getattr(base, "elevation_m", 0.0)),
        )
        node_key = self._ensure_node(node_raw, fallback_xy_z=fallback_xyz)
        is_act = bool(base.is_active) if is_active_override is None else bool(is_active_override)
        if is_act:
            self._live_bases_by_id[base_id] = base

        if base_id not in self._bases:
            self._bases[base_id] = BaseReplayRecord(
                base_id=base_id,
                name=str(getattr(base, "name", base_id)),
                node_id=node_key,
                is_active=is_act,
                is_current_gopr_base=bool(getattr(base, "is_current_gopr_base", False)),
                has_ambulance_access=bool(getattr(base, "has_ambulance_access", False)),
                professionals=int(getattr(base, "professionals", 0)),
                volunteers=int(getattr(base, "volunteers", 0)),
                quads=int(getattr(base, "quads", 0)),
                stretchers=int(getattr(base, "stretchers", 0)),
                aed_units=int(getattr(base, "aed_units", 0)),
                fixed_cost=float(getattr(base, "fixed_cost", 0.0)),
            )
        elif is_act and not self._bases[base_id].is_active:
            self._bases[base_id].is_active = True
            self._bases[base_id].professionals = int(getattr(base, "professionals", 0))
            self._bases[base_id].volunteers = int(getattr(base, "volunteers", 0))
            self._bases[base_id].quads = int(getattr(base, "quads", 0))

    def register_rescuer(self, rescuer: Any) -> None:
        if self.graph is None:
            r_graph = getattr(getattr(rescuer, "routing_service", None), "graph", None)
            if r_graph is not None:
                self.bind_graph(r_graph)

        base_obj = getattr(rescuer, "base", None)
        if base_obj is not None:
            self.register_base(base_obj)

        agent_id = str(rescuer.agent_id)
        if agent_id in self._rescuers:
            return

        base_node_str = self._ensure_node(rescuer.base_node)
        self._live_rescuers.append(rescuer)
        self._rescuers[agent_id] = RescuerReplayRecord(
            agent_id=agent_id,
            base_id=str(base_obj.base_id) if base_obj is not None else None,
            base_node=base_node_str,
            is_volunteer=bool(getattr(rescuer, "is_volunteer", False)),
            has_permanent_quad=bool(getattr(rescuer, "has_permanent_quad", False)),
        )
        now_min = float(getattr(getattr(rescuer, "env", None), "now", 0.0))
        self.record_rescuer_stationary(now_min, rescuer)
        if base_obj is not None:
            self.record_base_inventory(now_min, base_obj)

    def record_base_inventory(self, now_min: float, base: Optional[Any]) -> None:
        if base is None:
            return
        base_id = str(base.base_id)
        if base_id not in self._bases:
            self.register_base(base)
        rec = self._bases[base_id]
        if not rec.is_active:
            return

        idle_count = sum(
            1
            for r in self._live_rescuers
            if getattr(r, "base", None) is not None
            and str(r.base.base_id) == base_id
            and str(getattr(r.state, "value", r.state)) == "IDLE"
            and r.current_node == r.base_node
            and getattr(r, "_mid_edge", None) is None
        )
        snap = (
            float(now_min),
            int(idle_count),
            int(getattr(base, "available_quads", 0)),
            int(getattr(base, "available_stretchers", 0)),
            int(getattr(base, "available_aed", 0)),
        )
        if rec.inventory_events:
            last = rec.inventory_events[-1]
            if last[1:] == snap[1:]:
                return
            if abs(last[0] - snap[0]) <= 1e-7:
                rec.inventory_events[-1] = snap
                return
        rec.inventory_events.append(snap)

    # ------------------------------------------------------------------
    # Rejestracja ruchu i stanów ratownika
    # ------------------------------------------------------------------

    def record_rescuer_stationary(self, now_min: float, rescuer: Any, state_override: Optional[str] = None) -> None:
        agent_id = str(rescuer.agent_id)
        if agent_id not in self._rescuers:
            self.register_rescuer(rescuer)

        e_pct = self._rescuer_energy_pct(rescuer, now_min)
        self._close_open_span(agent_id, now_min, e1_pct=e_pct)

        mid = getattr(rescuer, "_mid_edge", None)
        if mid is not None:
            u_str = self._ensure_node(mid[0])
            v_str = self._ensure_node(mid[1])
            frac = float(mid[2])
        else:
            u_str = self._ensure_node(rescuer.current_node)
            v_str = u_str
            frac = 0.0

        state_str = state_override if state_override is not None else str(getattr(rescuer.state, "value", rescuer.state))
        grp_id, slot_idx, grp_size = self._rescuer_group_slot(rescuer)
        inc = getattr(rescuer, "current_incident", None)
        inc_id = str(inc.incident_id) if inc is not None else None

        self._open_spans[agent_id] = _OpenRescuerSpan(
            t0=float(now_min),
            u=u_str,
            v=v_str,
            f0=frac,
            expected_f1=frac,
            expected_duration=0.0,
            state=state_str,
            group_id=grp_id,
            slot_idx=slot_idx,
            group_size=grp_size,
            incident_id=inc_id,
            role=self._rescuer_role_str(rescuer),
            is_quad=bool(getattr(rescuer, "is_using_quad", False)),
            e0_pct=e_pct,
            equipment=self._rescuer_equipment_list(rescuer),
        )
        if getattr(rescuer, "base", None) is not None:
            self.record_base_inventory(now_min, rescuer.base)

    def record_rescuer_edge_start(
        self,
        now_min: float,
        rescuer: Any,
        u: Any,
        v: Any,
        f0: float,
        expected_f1: float,
        expected_duration: float,
        is_quad: bool,
    ) -> None:
        agent_id = str(rescuer.agent_id)
        if agent_id not in self._rescuers:
            self.register_rescuer(rescuer)

        e_pct = self._rescuer_energy_pct(rescuer, now_min)
        self._close_open_span(agent_id, now_min, e1_pct=e_pct)

        u_str = self._ensure_node(u)
        v_str = self._ensure_node(v)
        state_str = str(getattr(rescuer.state, "value", rescuer.state))
        grp_id, slot_idx, grp_size = self._rescuer_group_slot(rescuer)
        inc = getattr(rescuer, "current_incident", None)
        inc_id = str(inc.incident_id) if inc is not None else None

        self._open_spans[agent_id] = _OpenRescuerSpan(
            t0=float(now_min),
            u=u_str,
            v=v_str,
            f0=float(f0),
            expected_f1=float(expected_f1),
            expected_duration=max(0.0, float(expected_duration)),
            state=state_str,
            group_id=grp_id,
            slot_idx=slot_idx,
            group_size=grp_size,
            incident_id=inc_id,
            role=self._rescuer_role_str(rescuer),
            is_quad=bool(is_quad),
            e0_pct=e_pct,
            equipment=self._rescuer_equipment_list(rescuer),
        )

    def record_rescuer_edge_end(
        self,
        now_min: float,
        rescuer: Any,
        f1: float,
        interrupted: bool = False,
    ) -> None:
        agent_id = str(rescuer.agent_id)
        e_pct = self._rescuer_energy_pct(rescuer, now_min)
        self._close_open_span(agent_id, now_min, e1_pct=e_pct, f1_override=float(f1))
        self.record_rescuer_stationary(now_min, rescuer)

    # ------------------------------------------------------------------
    # Park & Hike (zaparkowane quady w terenie)
    # ------------------------------------------------------------------

    def record_quad_parked(self, now_min: float, rescuer: Any, node_id: Any) -> None:
        qc = getattr(rescuer, "active_quad_controller", None)
        key = id(qc) if qc is not None else id(rescuer)
        if key in self._open_parked_quads:
            return
        node_str = self._ensure_node(node_id)
        grp = getattr(rescuer, "patrol_group", None)
        grp_id = str(grp.group_id) if grp is not None else str(rescuer.agent_id)
        base_obj = getattr(rescuer, "base", None)
        base_id = str(base_obj.base_id) if base_obj is not None else None
        q_cnt = max(1, int(getattr(qc, "checked_out_quads", 1) or 1))
        self._open_parked_quads[key] = _OpenParkedQuad(
            t0=float(now_min),
            node_id=node_str,
            group_id=grp_id,
            base_id=base_id,
            quad_count=q_cnt,
        )
        self._add_event(
            t=now_min,
            kind="PARK_AND_HIKE",
            severity="quad",
            title=f"Park & Hike ({grp_id})",
            message=f"Patrol {grp_id} parkuje {q_cnt} quad(y) w węźle {node_str} i rusza dalej pieszo.",
            focus_node=node_id,
            incident_id=str(rescuer.current_incident.incident_id) if rescuer.current_incident else None,
            group_id=grp_id,
        )

    def record_quad_remounted(self, now_min: float, rescuer: Any) -> None:
        qc = getattr(rescuer, "active_quad_controller", None)
        key = id(qc) if qc is not None else id(rescuer)
        open_pq = self._open_parked_quads.pop(key, None)
        if open_pq is None:
            return
        if float(now_min) > open_pq.t0 + 1e-7:
            self._parked_quads.append(
                ParkedQuadSpan(
                    t0=open_pq.t0,
                    t1=float(now_min),
                    node_id=open_pq.node_id,
                    group_id=open_pq.group_id,
                    base_id=open_pq.base_id,
                    quad_count=open_pq.quad_count,
                )
            )

    # ------------------------------------------------------------------
    # Zdarzenia incydentów i dyspozytora
    # ------------------------------------------------------------------

    def _ensure_incident_record(self, incident: Any) -> IncidentReplayRecord:
        inc_id = str(incident.incident_id)
        if inc_id in self._incidents:
            return self._incidents[inc_id]
        target_str = self._ensure_node(incident.target_node)
        rec = IncidentReplayRecord(
            incident_id=inc_id,
            incident_type=str(incident.incident_type),
            priority=str(incident.priority.name),
            priority_level=int(incident.priority),
            target_node=target_str,
            created_at=float(incident.created_at),
            required_rescuers=int(incident.required_rescuers),
            rescue_duration=float(incident.rescue_duration),
            description=str(getattr(incident, "description", "")),
            report_delay_min=float(getattr(incident, "report_delay_min", 0.0)),
        )
        self._incidents[inc_id] = rec
        return rec

    def record_incident_created(self, now_min: float, incident: Any) -> None:
        rec = self._ensure_incident_record(incident)
        rec.required_rescuers = int(incident.required_rescuers)
        self.record_incident_status(now_min, incident, "CREATED")
        sev = "critical" if rec.priority == "CRITICAL" else ("high" if rec.priority == "HIGH" else "info")
        self._add_event(
            t=now_min,
            kind="INCIDENT_CREATED",
            severity=sev,
            title=f"[{rec.priority}] Nowe zgłoszenie {rec.incident_id}",
            message=(
                f"{rec.incident_type} w węźle {rec.target_node} "
                f"(wymaganych ratowników: {rec.required_rescuers}). {rec.description}"
            ).strip(),
            focus_node=incident.target_node,
            incident_id=rec.incident_id,
        )

    def record_incident_status(self, now_min: float, incident: Any, status: str) -> None:
        rec = self._ensure_incident_record(incident)
        rec.required_rescuers = int(incident.required_rescuers)
        already_recorded_same_last = bool(rec.status_events and rec.status_events[-1][1] == status)
        has_ever_had_status = any(st == status for _, st in rec.status_events)
        if not already_recorded_same_last:
            rec.status_events.append((float(now_min), status))

        if status == "EVACUATING" and not has_ever_had_status:
            if rec.evacuation_started_time is None:
                rec.evacuation_started_time = float(now_min)
            plan = getattr(incident, "evacuation_plan", None)
            if plan is not None and getattr(plan, "destination_node", None) is not None:
                rec.evacuation_dest_node = self._ensure_node(plan.destination_node)
                rec.evacuation_dest_base_id = getattr(plan, "destination_base_id", None)
                rec.evacuation_mode = getattr(getattr(plan, "mode", None), "value", None)
                self._add_event(
                    t=now_min,
                    kind="EVACUATION_START",
                    severity="info",
                    title=f"Ewakuacja {rec.incident_id}",
                    message=(
                        f"Transport poszkodowanego ({rec.evacuation_mode or 'EVAC'}) "
                        f"do punktu przekazania PRM: {rec.evacuation_dest_base_id or rec.evacuation_dest_node}."
                    ),
                    focus_node=plan.destination_node,
                    incident_id=rec.incident_id,
                )
        elif status == "ON_SCENE" and not has_ever_had_status:
            self._add_event(
                t=now_min,
                kind="ON_SCENE_START",
                severity="info",
                title=f"Ratownicy na miejscu ({rec.incident_id})",
                message=f"Rozpoczęto działania ratownicze dla {rec.incident_id} ({rec.rescue_duration:.0f} min).",
                focus_node=incident.target_node,
                incident_id=rec.incident_id,
            )
        elif status == "RESOLVED" and not has_ever_had_status:
            rec.is_resolved = True
            rec.resolved_time = float(incident.resolved_time or now_min)
            self._add_event(
                t=now_min,
                kind="INCIDENT_RESOLVED",
                severity="success",
                title=f"Zaopatrzono {rec.incident_id}",
                message=f"Zakończono działania na miejscu wypadku {rec.incident_id}.",
                focus_node=incident.target_node,
                incident_id=rec.incident_id,
            )
        elif status == "EVACUATED" and not has_ever_had_status:
            rec.is_evacuated = True
            rec.evacuation_completed_time = float(incident.evacuation_completed_time or now_min)
            self._add_event(
                t=now_min,
                kind="EVACUATION_COMPLETED",
                severity="success",
                title=f"Przekazano PRM ({rec.incident_id})",
                message=f"Poszkodowany z {rec.incident_id} przekazany w {rec.evacuation_dest_base_id or rec.evacuation_dest_node}.",
                focus_node=rec.evacuation_dest_node or incident.target_node,
                incident_id=rec.incident_id,
            )

    def record_patrol_dispatched(
        self,
        now_min: float,
        members: Sequence[Any],
        incident: Any,
        group_id: Optional[str] = None,
        role_name: Optional[str] = None,
    ) -> None:
        if not members:
            return
        rec = self._ensure_incident_record(incident)
        self.record_incident_status(now_min, incident, "DISPATCHED")
        ids_str = ", ".join(str(r.agent_id) for r in members)
        label = group_id or str(members[0].agent_id)
        role_suffix = f" [{role_name}]" if role_name and role_name != "FULL_ASSIGNMENT" else ""
        self._add_event(
            t=now_min,
            kind="PATROL_DISPATCHED",
            severity="info",
            title=f"Zadysponowano {label}{role_suffix}",
            message=f"Skład ({len(members)} os.: {ids_str}) rusza do {rec.incident_id} ({rec.priority}).",
            focus_node=members[0].current_node,
            incident_id=rec.incident_id,
            group_id=group_id,
        )

    def record_triage_preemption(
        self,
        now_min: float,
        redirected_rescuers: Sequence[Any],
        old_incident: Any,
        new_incident: Any,
    ) -> None:
        if not redirected_rescuers:
            return
        old_rec = self._ensure_incident_record(old_incident)
        new_rec = self._ensure_incident_record(new_incident)
        self.record_incident_status(now_min, old_incident, "PREEMPTED_QUEUED")
        ids_str = ", ".join(str(r.agent_id) for r in redirected_rescuers)
        r0 = redirected_rescuers[0]
        grp = getattr(r0, "patrol_group", None)
        grp_id = str(grp.group_id) if grp is not None else None
        self._add_event(
            t=now_min,
            kind="TRIAGE_PREEMPTION",
            severity="triage",
            title=f"TRIAGE: Przekierowanie do {new_rec.incident_id}!",
            message=(
                f"Zespół ({ids_str}) przerywa akcję {old_rec.incident_id} ({old_rec.priority}) "
                f"i zawraca do wyższego priorytetu {new_rec.incident_id} ({new_rec.priority})."
            ),
            focus_node=r0.current_node,
            incident_id=new_rec.incident_id,
            group_id=grp_id,
        )

    def record_shift_handover(
        self,
        now_min: float,
        incident: Any,
        departing_group: Any,
    ) -> None:
        rec = self._ensure_incident_record(incident)
        grp_id = str(getattr(departing_group, "group_id", "PATROL"))
        leader = getattr(departing_group, "leader", None)
        focus = leader.current_node if leader is not None else incident.target_node
        self._add_event(
            t=now_min,
            kind="SHIFT_HANDOVER",
            severity="warning",
            title=f"Podmiana zmiany WiSAR ({grp_id})",
            message=(
                f"Patrol {grp_id} osiągnął próg rezerwy energii na powrót — schodzi do bazy, "
                f"dyspozytor wysyła kolejną zmianę na {rec.incident_id}."
            ),
            focus_node=focus,
            incident_id=rec.incident_id,
            group_id=grp_id,
        )

    # ------------------------------------------------------------------
    # Operacje poszukiwawcze WiSAR (SEARCH / Bayesian POA / Ground Truth)
    # ------------------------------------------------------------------

    def record_wisar_initialized(
        self,
        now_min: float,
        incident: Any,
        context: Any,
    ) -> None:
        inc_id = str(incident.incident_id)
        self._ensure_incident_record(incident)
        self.record_incident_status(now_min, incident, "SEARCHING")

        if inc_id in self._wisar:
            return

        lkp_str = self._ensure_node(context.lkp_node)
        spec = context.spec
        r_state = context.target_rescuee_state

        lp_path: List[str] = []
        lp_final: Optional[str] = None
        lp_beh = "ROUTE_TRAVELING"
        lp_inj = "NONE"
        if r_state is not None:
            for nid in getattr(r_state, "path_history", []):
                lp_path.append(self._ensure_node(nid))
            if r_state.current_node is not None:
                lp_final = self._ensure_node(r_state.current_node)
            lp_beh = str(getattr(r_state.behavior_state, "value", r_state.behavior_state))
            lp_inj = str(getattr(r_state.injury, "value", r_state.injury))

        init_poa: List[Tuple[str, float]] = []
        poa_model = getattr(context, "poa_model", None)
        raw_poa_map = getattr(poa_model, "_poa_map", None)
        if isinstance(raw_poa_map, dict) and raw_poa_map:
            sorted_items = sorted(raw_poa_map.items(), key=lambda kv: kv[1], reverse=True)
            for nid, prob in sorted_items:
                if float(prob) > 1e-6:
                    n_str = self._ensure_node(nid)
                    init_poa.append((n_str, float(prob)))

        cat_str = str(getattr(spec.category, "value", spec.category))
        self._wisar[inc_id] = WisarSearchReplay(
            incident_id=inc_id,
            lkp_node=lkp_str,
            initialized_at=float(now_min),
            category=cat_str,
            has_flashlight=bool(spec.has_flashlight),
            report_delay_min=float(spec.report_delay_min),
            lost_person_path=lp_path,
            lost_person_final_node=lp_final,
            lost_person_behavior=lp_beh,
            lost_person_injury=lp_inj,
            initial_poa=init_poa,
        )

        self._add_event(
            t=now_min,
            kind="LKP_ARRIVED",
            severity="search",
            title=f"Start poszukiwań WiSAR ({inc_id})",
            message=(
                f"Patrol dotarł do LKP ({lkp_str}). Profil ISRID: {cat_str}, "
                f"siatka POA: {len(init_poa)} sektorów."
            ),
            focus_node=context.lkp_node,
            incident_id=inc_id,
        )

    def record_wisar_step(
        self,
        now_min: float,
        incident_id: str,
        group_id: str,
        u: Any,
        v: Any,
        tactic_name: str,
        radius_m: float,
        eff_pod: float,
    ) -> None:
        ws = self._wisar.get(str(incident_id))
        if ws is None:
            return
        u_str = self._ensure_node(u)
        v_str = self._ensure_node(v)
        ws.search_steps.append(
            (
                float(now_min),
                str(group_id),
                u_str,
                v_str,
                str(tactic_name),
                float(radius_m),
                float(eff_pod),
            )
        )

    def record_wisar_found(
        self,
        now_min: float,
        incident: Any,
        group_id: str,
        found_node: Any,
    ) -> None:
        inc_id = str(incident.incident_id)
        found_str = self._ensure_node(found_node)
        ws = self._wisar.get(inc_id)
        if ws is not None and ws.found_time is None:
            ws.found_time = float(now_min)
            ws.found_at_node = found_str
            ws.finder_group_id = str(group_id)

        self.record_incident_status(now_min, incident, "VICTIM_FOUND")
        self._add_event(
            t=now_min,
            kind="VICTIM_FOUND",
            severity="success",
            title=f"Odnaleziono zaginionego! ({inc_id})",
            message=f"Zespół {group_id} odnalazł osobę poszukiwaną w pobliżu węzła {found_str}.",
            focus_node=found_node,
            incident_id=inc_id,
            group_id=str(group_id),
        )

    # ------------------------------------------------------------------
    # Finalizacja po zakończeniu `env.run(until=sim_until)`
    # ------------------------------------------------------------------

    def finalize(
        self,
        sim_until_min: float,
        incidents: Optional[Sequence[Any]] = None,
        results: Optional[Any] = None,
    ) -> ReplayArchive:
        """Domyka wszystkie otwarte przedziały na `sim_until_min` i zwraca gotowe `ReplayArchive`."""
        if self._finalized_archive is not None:
            return self._finalized_archive

        end_t = float(sim_until_min)
        self.metadata.sim_until_min = end_t

        for rescuer in self._live_rescuers:
            agent_id = str(rescuer.agent_id)
            e_pct = self._rescuer_energy_pct(rescuer, end_t)
            self._close_open_span(agent_id, end_t, e1_pct=e_pct)

        for open_pq in list(self._open_parked_quads.values()):
            if end_t > open_pq.t0 + 1e-7:
                self._parked_quads.append(
                    ParkedQuadSpan(
                        t0=open_pq.t0,
                        t1=end_t,
                        node_id=open_pq.node_id,
                        group_id=open_pq.group_id,
                        base_id=open_pq.base_id,
                        quad_count=open_pq.quad_count,
                    )
                )
        self._open_parked_quads.clear()

        for base_obj in self._live_bases_by_id.values():
            self.record_base_inventory(end_t, base_obj)

        if incidents is not None:
            for inc in incidents:
                rec = self._ensure_incident_record(inc)
                rec.lkp_arrival_time = getattr(inc, "lkp_arrival_time", None)
                rec.first_arrival_time = getattr(inc, "first_arrival_time", None)
                rec.resolved_time = getattr(inc, "resolved_time", None)
                rec.evacuation_completed_time = getattr(inc, "evacuation_completed_time", None)
                rec.is_resolved = bool(getattr(inc, "is_resolved", False))
                rec.is_evacuated = bool(getattr(inc, "is_evacuated", False))
                plan = getattr(inc, "evacuation_plan", None)
                if plan is not None and getattr(plan, "destination_node", None) is not None:
                    rec.evacuation_dest_node = self._ensure_node(plan.destination_node)
                    rec.evacuation_dest_base_id = getattr(plan, "destination_base_id", None)
                    rec.evacuation_mode = getattr(getattr(plan, "mode", None), "value", None)

        if results is not None and hasattr(results, "summary_dict"):
            self._summary = results.summary_dict()

        self._events.sort(key=lambda ev: ev.t)

        self._finalized_archive = ReplayArchive(
            metadata=self.metadata,
            nodes=dict(self._nodes),
            bases=list(self._bases.values()),
            rescuers=list(self._rescuers.values()),
            parked_quads=list(self._parked_quads),
            incidents=sorted(self._incidents.values(), key=lambda i: i.created_at),
            wisar_searches=list(self._wisar.values()),
            events=list(self._events),
            summary=dict(self._summary),
        )
        return self._finalized_archive

    def save_to_json(self, filepath: Union[str, Path], compact: bool = True) -> Path:
        if self._finalized_archive is None:
            self.finalize(sim_until_min=self.metadata.sim_until_min)
        assert self._finalized_archive is not None
        return self._finalized_archive.save_to_json(filepath, compact=compact)
