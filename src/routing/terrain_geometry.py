"""
Wspólne struktury i funkcje pomocnicze geometrii krawędzi grafu terenu (współdzielone przez
fizykę ruchu i metabolizmu zarówno ratowników GOPR, jak i osób zaginionych).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Tuple, Union

import networkx as nx

NodeId = Union[int, str]
IMPASSABLE_WATER_TYPES = frozenset({"river", "water_body"})


def is_passable_foot_edge(graph: nx.DiGraph, u: NodeId, v: NodeId) -> bool:
    """
    Sprawdza, czy krawędź `u -> v` i węzeł docelowy `v` są fizycznie przechodnie pieszo
    (blokuje nieprzekraczalne rzeki `'river'` oraz zbiorniki wodne `'water_body'`, spójnie z `TerrainRoutingService`).
    """
    if not graph.has_edge(u, v):
        return False
    edge_data = graph.get_edge_data(u, v) or {}
    if edge_data.get("edge_type") in IMPASSABLE_WATER_TYPES:
        return False
    node_data = graph.nodes[v]
    if node_data.get("water_type") in IMPASSABLE_WATER_TYPES:
        return False
    return True


@dataclass(frozen=True)
class EdgeGeometry:
    """Parametry fizyczne i terenowe pojedynczej krawędzi grafu (`u -> v`)."""

    dist_2d_m: float
    dist_3d_m: float
    delta_h_m: float
    on_path: bool
    eta_roughness: float

    @property
    def slope_ratio(self) -> float:
        """Nachylenie względne S = delta_h / dist_2d."""
        return self.delta_h_m / max(self.dist_2d_m, 1e-6)


def get_node_xy(graph: nx.DiGraph, node_id: NodeId) -> Optional[Tuple[float, float]]:
    """Zwraca metryczne współrzędne `(x, y)` węzła grafu lub `None`, gdy brak danych."""
    data = graph.nodes[node_id]
    if "x_metric" in data and "y_metric" in data:
        return float(data["x_metric"]), float(data["y_metric"])
    if "lon" in data and "lat" in data:
        return float(data["lon"]) * 72200.0, float(data["lat"]) * 111200.0
    if "x" in data and "y" in data:
        return float(data["x"]), float(data["y"])
    return None


def extract_edge_geometry(
    graph: nx.DiGraph,
    u: NodeId,
    v: NodeId,
) -> EdgeGeometry:
    """Pobiera lub wylicza parametry geometryczne i terenowe krawędzi `u -> v`."""
    edge_data = graph.get_edge_data(u, v) or {}
    u_node = graph.nodes[u]
    v_node = graph.nodes[v]

    if "distance_2d" in edge_data:
        dist_2d = float(edge_data["distance_2d"])
    elif "x_metric" in u_node and "x_metric" in v_node:
        dist_2d = math.hypot(
            float(v_node["x_metric"]) - float(u_node["x_metric"]),
            float(v_node["y_metric"]) - float(u_node["y_metric"]),
        )
    elif "lon" in u_node and "lon" in v_node:
        dist_2d = math.hypot(
            (float(v_node["lon"]) - float(u_node["lon"])) * 72200.0,
            (float(v_node["lat"]) - float(u_node["lat"])) * 111200.0,
        )
    else:
        dist_2d = math.hypot(
            float(v_node.get("x", 0.0)) - float(u_node.get("x", 0.0)),
            float(v_node.get("y", 0.0)) - float(u_node.get("y", 0.0)),
        )

    if "elevation_change" in edge_data:
        delta_h = float(edge_data["elevation_change"])
    else:
        delta_h = float(v_node.get("z", 0.0)) - float(u_node.get("z", 0.0))

    if "distance_3d" in edge_data:
        dist_3d = float(edge_data["distance_3d"])
    else:
        dist_3d = math.hypot(max(dist_2d, 1e-6), delta_h)

    on_path = bool(edge_data.get("on_path", True))
    eta_roughness = float(edge_data.get("eta_roughness", edge_data.get("eta", 1.0)))

    return EdgeGeometry(
        dist_2d_m=max(dist_2d, 1e-6),
        dist_3d_m=max(dist_3d, 1e-6),
        delta_h_m=delta_h,
        on_path=on_path,
        eta_roughness=max(eta_roughness, 1.0),
    )
