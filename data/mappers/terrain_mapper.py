#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Moduł odpowiedzialny za mapowanie punktów wysokościowych na graf przestrzenny terenu (2D/3D)
oraz integrację ze szlakami turystycznymi i modelem oporu terenu (Tobler + Friction Map).
Lokalizacja: data/mappers/terrain_mapper.py
"""

import math
import json
from typing import Optional, Tuple, Dict, Any, List
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import map_coordinates
import networkx as nx
import geopandas as gpd
import shapely.geometry as geom
import shapely.prepared
from pyproj import Transformer

try:
    import rasterio
except ImportError:
    rasterio = None


class TerrainGraphMapper:
    """
    Klasa odpowiedzialna za:
    - Wczytywanie punktów pomiarowych z pliku JSON (działanie w 100% offline).
    - Budowę dwuwarstwowego, zintegrowanego grafu przestrzennego:
        1. Regularna siatka terenu (8-kierunkowe sąsiedztwo, node_type="terrain").
        2. Węzły szlaków turystycznych dodawane w ich oryginalnych współrzędnych
           (node_type="trail", on_path=True) z rzędnymi z modelu DEM (interpolacja dwuliniowa).
        3. Krawędzie szlakowe (edge_type="trail", on_path=True, opór=1.0) łączące
           kolejne punkty wzdłuż przebiegu szlaku.
        4. Krawędzie łącznikowe (edge_type="connector", on_path=False, opór pozaszlakowy)
           łączące każdy punkt szlaku z k najbliższymi węzłami siatki terenu.
    - Obliczanie parametrów fizycznych krawędzi:
        * distance_2d: rzut poziomy w metrach
        * elevation_change: różnica wysokości dz (+ pod górę, - w dół)
        * distance_3d: rzeczywista odległość w przestrzeni 3D w metrach
        * slope_degrees: kąt nachylenia stoku (-90° do +90°)
        * slope_ratio: tangens kąta stoku (dz / d2d)
        * grade_pct: nachylenie wyrażone w procentach [%]
        * on_path: flaga oznaczająca krawędź szlaku turystycznego
        * edge_type: typ krawędzi ("terrain", "trail", "connector")
        * eta_roughness: współczynnik szorstkości/oporu podłoża (1.0 szlak, >= 1.0 bezdroża)
        * speed_kmh: wypadkowa prędkość marszu ratownika wg funkcji Toblera
        * travel_time_min: czas pokonania krawędzi w minutach
        * weight: waga krawędzi do algorytmów trasowania (równa travel_time_min)
    - Zapis grafu do formatu GraphML.
    - Odczyt gotowego grafu z formatu GraphML.
    """

    def __init__(self, metric_crs: str = "EPSG:2180"):
        self.metric_crs = metric_crs
        self.transformer_to_wgs84 = Transformer.from_crs(metric_crs, "EPSG:4326", always_xy=True)

    def load_terrain_points(self, input_path: str) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Wczytuje listę punktów terenu z pliku JSON (100% offline)."""
        in_file = Path(input_path)
        if not in_file.is_file():
            raise FileNotFoundError(f"Nie odnaleziono pliku danych terenu: {in_file}")

        with open(in_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        points = data.get("points", [])
        metadata = data.get("metadata", {})
        print(f"[*] Wczytano {len(points):,} punktów terenu z pliku: {in_file}")
        return points, metadata

    def load_trails_buffer(
        self,
        trails_path: str,
        buffer_meters: float = 20.0
    ) -> Optional[Any]:
        """
        Wczytuje szlaki z pliku GeoJSON, transformuje do układu metrycznego
        oraz tworzy przygotowaną geometrię bufora przestrzennego (Shapely PreparedGeometry)
        do błyskawicznego sprawdzania przecięć w czasie O(1)/O(log N).
        """
        p = Path(trails_path)
        if not p.is_file():
            print(f"[!] Nie znaleziono pliku szlaków: {trails_path}. Budowa grafu bez warstwy szlaków.")
            return None

        print(f"[*] Wczytywanie szlaków turystycznych z pliku: {p}...")
        gdf = gpd.read_file(str(p))
        if gdf.empty:
            print("[!] Plik szlaków jest pusty.")
            return None

        if gdf.crs is None or gdf.crs.to_string() != self.metric_crs:
            gdf = gdf.to_crs(self.metric_crs)

        print(f"[*] Budowa strefy buforowej szlaków (szerokość bufora: {buffer_meters:.1f} m)...")
        trails_union = gdf.geometry.unary_union
        buffered = trails_union.buffer(buffer_meters)
        prep_buffered = shapely.prepared.prep(buffered)
        print(f"[+] Przygotowano strefę buforową szlaków ({len(gdf):,} odcinków OSM).")
        return prep_buffered

    @staticmethod
    def _compute_edge_attributes(
        u_node: Dict[str, Any],
        v_node: Dict[str, Any],
        on_path: bool,
        friction: float,
        edge_type: str
    ) -> Dict[str, Any]:
        """Wylicza fizyczne atrybuty krawędzi (odległości 2D/3D, nachylenie, prędkość Toblera, czas przejścia)."""
        dx = v_node["x_metric"] - u_node["x_metric"]
        dy = v_node["y_metric"] - u_node["y_metric"]
        dist_2d = math.hypot(dx, dy)

        dz = v_node["z"] - u_node["z"]
        dist_3d = math.sqrt(dist_2d**2 + dz**2)

        if dist_2d > 1e-6:
            slope_ratio = dz / dist_2d
            slope_degrees = math.degrees(math.atan2(dz, dist_2d))
        else:
            slope_ratio = 0.0
            slope_degrees = 0.0
        grade_pct = slope_ratio * 100.0

        # 1. Prędkość marszu wg funkcji Toblera [km/h]
        v_tobler = 6.0 * math.exp(-3.5 * abs(slope_ratio + 0.05))
        v_tobler = max(0.1, v_tobler)

        # 2. Efektywna prędkość z uwzględnieniem oporu podłoża oraz czas przejścia [min]
        speed_kmh = v_tobler / friction
        speed_m_per_min = speed_kmh * (1000.0 / 60.0)
        if dist_3d <= 1e-6:
            travel_time_min = 0.0
        else:
            travel_time_min = dist_3d / speed_m_per_min if speed_m_per_min > 0 else 999.0

        eta_roughness = (
            round(max(1.0, float(friction)), 4)
            if on_path
            else round(max(1.0, 0.67 * float(friction)), 4)
        )

        return {
            "distance_2d": round(dist_2d, 2),
            "distance_3d": round(dist_3d, 2),
            "elevation_change": round(dz, 2),
            "slope_degrees": round(slope_degrees, 2),
            "slope_ratio": round(slope_ratio, 4),
            "grade_pct": round(grade_pct, 2),
            "on_path": bool(on_path),
            "edge_type": str(edge_type),
            "eta_roughness": eta_roughness,
            "speed_kmh": round(speed_kmh, 2),
            "travel_time_min": round(travel_time_min, 4),
            "weight": round(travel_time_min, 4),
        }

    def _sample_trail_elevations(
        self,
        xs_metric: np.ndarray,
        ys_metric: np.ndarray,
        lons: np.ndarray,
        lats: np.ndarray,
        terrain_kdtree: cKDTree,
        terrain_zs: np.ndarray,
        dem_raster_path: Optional[str] = None
    ) -> np.ndarray:
        """
        Pobiera ciągłe rzędne wysokościowe (z) dla punktów szlaków z lokalnego rastra GeoTIFF
        (interpolacja dwuliniowa eliminująca schodki 30m pikseli). Dla punktów spoza rastra
        lub w przypadku braku pliku DEM stosuje interpolację IDW z najbliższych węzłów siatki.
        """
        n_pts = len(xs_metric)
        z_out = np.full(n_pts, np.nan, dtype=np.float64)

        dem_file = Path(dem_raster_path) if dem_raster_path else (
            Path(__file__).resolve().parent.parent / "dem" / "gorce_dem.tif"
        )

        if rasterio is not None and dem_file.is_file():
            try:
                with rasterio.open(str(dem_file)) as src:
                    src_crs_str = str(src.crs).upper() if src.crs else ""
                    if src_crs_str == self.metric_crs.upper():
                        qx, qy = xs_metric, ys_metric
                    elif src_crs_str == "EPSG:4326":
                        qx, qy = lons, lats
                    else:
                        tr = Transformer.from_crs(self.metric_crs, src.crs, always_xy=True)
                        qx, qy = tr.transform(xs_metric, ys_metric)
                        qx = np.asarray(qx, dtype=np.float64)
                        qy = np.asarray(qy, dtype=np.float64)

                    inside = (
                        (qx >= src.bounds.left) & (qx <= src.bounds.right) &
                        (qy >= src.bounds.bottom) & (qy <= src.bounds.top)
                    )
                    if np.any(inside):
                        dem_arr = src.read(1).astype(np.float64)
                        if src.nodata is not None:
                            dem_arr[dem_arr == src.nodata] = np.nan

                        inv = ~src.transform
                        cols_f, rows_f = inv * (qx[inside], qy[inside])
                        cols = np.clip(np.asarray(cols_f, dtype=np.float64) - 0.5, 0.0, src.width - 1.0)
                        rows = np.clip(np.asarray(rows_f, dtype=np.float64) - 0.5, 0.0, src.height - 1.0)

                        sampled = map_coordinates(dem_arr, [rows, cols], order=1, mode="nearest")
                        valid = (~np.isnan(sampled)) & (sampled > -500.0)
                        inside_indices = np.flatnonzero(inside)
                        z_out[inside_indices[valid]] = sampled[valid]
                        print(
                            f"    -> Rzędne DEM (interpolacja dwuliniowa z {dem_file.name}): "
                            f"{int(np.sum(valid)):,} / {n_pts:,} punktów szlaku."
                        )
            except Exception as ex:
                print(f"    [!] Ostrzeżenie podczas odczytu DEM ({dem_file.name}): {ex}. Używam interpolacji z siatki.")

        # Fallback IDW dla punktów bez wysokości z rastra (np. testy jednostkowe lub brak pliku DEM)
        missing_mask = np.isnan(z_out)
        if np.any(missing_mask):
            k_idw = min(4, len(terrain_zs))
            missing_coords = np.column_stack([xs_metric[missing_mask], ys_metric[missing_mask]])
            dists, idxs = terrain_kdtree.query(missing_coords, k=k_idw)
            if k_idw == 1:
                dists = dists[:, np.newaxis]
                idxs = idxs[:, np.newaxis]

            interp_zs = np.empty(len(missing_coords), dtype=np.float64)
            for idx_row in range(len(missing_coords)):
                d_row = dists[idx_row]
                i_row = idxs[idx_row]
                if d_row[0] < 1e-6:
                    interp_zs[idx_row] = terrain_zs[i_row[0]]
                else:
                    weights = 1.0 / (d_row ** 2)
                    interp_zs[idx_row] = float(np.sum(weights * terrain_zs[i_row]) / np.sum(weights))

            z_out[missing_mask] = interp_zs
            print(f"    -> Rzędne IDW z siatki terenu dla pozostałych {int(np.sum(missing_mask)):,} punktów szlaku.")

        return np.round(z_out, 1)

    @staticmethod
    def _filter_isolated_trail_components(
        trail_nodes_meta: List[Tuple[str, float, float]],
        trail_edge_pairs: set,
        grid_bounds: Tuple[float, float, float, float],
        min_border_trail_meters: float = 500.0,
        border_tolerance_meters: float = 5.0
    ) -> Tuple[List[Tuple[str, float, float]], set]:
        """
        Odfiltrowuje odizolowane, niepołączone fragmenty ścieżek wewnątrz obszaru mapy.
        Zachowuje:
        1. Główną (największą) spójną sieć szlaków.
        2. Składowe stykające się z granicą siatki (ucięte przy przycinaniu BBox) o długości >= min_border_trail_meters.
        """
        if not trail_nodes_meta or not trail_edge_pairs:
            return trail_nodes_meta, trail_edge_pairs

        min_xm, min_ym, max_xm, max_ym = grid_bounds
        coord_by_id = {tid: (x_m, y_m) for tid, x_m, y_m in trail_nodes_meta}

        trail_g = nx.Graph()
        for u_tid, v_tid in trail_edge_pairs:
            x1, y1 = coord_by_id[u_tid]
            x2, y2 = coord_by_id[v_tid]
            trail_g.add_edge(u_tid, v_tid, length=math.hypot(x2 - x1, y2 - y1))

        components = sorted(nx.connected_components(trail_g), key=len, reverse=True)
        if not components:
            return [], set()

        kept_node_ids = set(components[0])
        kept_border_comps = 0
        removed_comps = 0

        for comp in components[1:]:
            touches_border = any(
                abs(coord_by_id[nid][0] - min_xm) <= border_tolerance_meters
                or abs(coord_by_id[nid][0] - max_xm) <= border_tolerance_meters
                or abs(coord_by_id[nid][1] - min_ym) <= border_tolerance_meters
                or abs(coord_by_id[nid][1] - max_ym) <= border_tolerance_meters
                for nid in comp
            )
            if touches_border:
                comp_len = sum(d["length"] for _, _, d in trail_g.subgraph(comp).edges(data=True))
                if comp_len >= min_border_trail_meters:
                    kept_node_ids.update(comp)
                    kept_border_comps += 1
                    continue
            removed_comps += 1

        filtered_nodes = [item for item in trail_nodes_meta if item[0] in kept_node_ids]
        filtered_edges = {
            (u, v) for u, v in trail_edge_pairs
            if u in kept_node_ids and v in kept_node_ids
        }

        removed_nodes = len(trail_nodes_meta) - len(filtered_nodes)
        print(
            f"    -> Filtrowanie odizolowanych fragmentów: usunięto {removed_comps:,} niepołączonych składowych "
            f"({removed_nodes:,} węzłów); zachowano główną sieć + {kept_border_comps} szlaków brzegowych "
            f"({len(filtered_nodes):,} węzłów)."
        )
        return filtered_nodes, filtered_edges

    def build_network_graph(
        self,
        grid_points: List[Dict[str, Any]],
        metadata: Optional[Dict[str, Any]] = None,
        trails_path: Optional[str] = None,
        trail_buffer_meters: Optional[float] = None,
        off_trail_friction: float = 4.0,
        trail_friction: float = 1.0,
        dem_raster_path: Optional[str] = None,
        trail_connect_k: int = 4,
        trail_simplify_tolerance: float = 0.0,
        max_trail_segment_meters: Optional[float] = None,
        filter_isolated_trails: bool = True,
        min_border_trail_meters: float = 500.0
    ) -> nx.DiGraph:
        """
        Buduje dwuwarstwowy skierowany graf topograficzny:
        1. Regularna siatka terenu (8-kierunkowe sąsiedztwo, node_type="terrain", edge_type="terrain").
        2. Punkty szlaków turystycznych dodawane na ich oryginalnej pozycji (node_type="trail", on_path=True),
           połączone ze sobą wzdłuż przebiegu szlaku (edge_type="trail", on_path=True, opór=trail_friction)
           oraz z k najbliższymi węzłami siatki terenu (edge_type="connector", on_path=False, opór=off_trail_friction).
        """
        print(f"[*] Budowa grafu topograficznego dla {len(grid_points):,} punktów siatki terenu...")
        G = nx.DiGraph()

        if metadata:
            for k, v in metadata.items():
                if isinstance(v, (int, float, str, bool)):
                    G.graph[k] = v
                elif isinstance(v, (list, tuple, dict)):
                    G.graph[k] = json.dumps(v)
                else:
                    G.graph[k] = str(v)

        step_meters = 100.0
        if metadata and "step_meters" in metadata:
            try:
                step_meters = float(metadata["step_meters"])
            except (ValueError, TypeError):
                step_meters = 100.0

        grid_map: Dict[Tuple[int, int], str] = {}
        terrain_node_ids: List[str] = []
        terrain_coords_list: List[Tuple[float, float]] = []
        terrain_zs_list: List[float] = []

        for pt in grid_points:
            node_id = f"N_{pt['grid_i']}_{pt['grid_j']}"
            grid_map[(pt["grid_i"], pt["grid_j"])] = node_id

            x_m = float(pt.get("x_metric", pt["x"]))
            y_m = float(pt.get("y_metric", pt["y"]))
            z_val = float(pt["z"])

            terrain_node_ids.append(node_id)
            terrain_coords_list.append((x_m, y_m))
            terrain_zs_list.append(z_val)

            G.add_node(
                node_id,
                x=float(pt["x"]),
                y=float(pt["y"]),
                z=z_val,
                x_metric=x_m,
                y_metric=y_m,
                grid_i=int(pt["grid_i"]),
                grid_j=int(pt["grid_j"]),
                on_path=False,
                node_type="terrain"
            )

        # 8 kierunków sąsiedztwa w regularnej siatce terenu
        neighbors_offsets = [
            (1, 0), (-1, 0), (0, 1), (0, -1),      # Ruch prostopadły: N, S, E, W
            (1, 1), (1, -1), (-1, 1), (-1, -1)     # Ruch po przekątnych: NE, NW, SE, SW
        ]

        terrain_edges_count = 0
        for (i, j), u_id in grid_map.items():
            u_node = G.nodes[u_id]

            for di, dj in neighbors_offsets:
                v_coords = (i + di, j + dj)
                if v_coords in grid_map:
                    v_id = grid_map[v_coords]
                    v_node = G.nodes[v_id]

                    edge_attrs = self._compute_edge_attributes(
                        u_node=u_node,
                        v_node=v_node,
                        on_path=False,
                        friction=off_trail_friction,
                        edge_type="terrain"
                    )
                    G.add_edge(u_id, v_id, **edge_attrs)
                    terrain_edges_count += 1

        # Dodawanie węzłów szlaków na ich oryginalnych pozycjach i łączenie z najbliższymi węzłami siatki
        trail_nodes_count = 0
        trail_edges_count = 0
        connector_edges_count = 0

        if trails_path and Path(trails_path).is_file() and terrain_node_ids:
            print(f"[*] Dodawanie punktów szlaków na ich oryginalnych pozycjach z pliku: {trails_path}...")
            gdf = gpd.read_file(trails_path)
            if not gdf.empty:
                if gdf.crs is None or gdf.crs.to_string() != self.metric_crs:
                    gdf = gdf.to_crs(self.metric_crs)

                terrain_coords_arr = np.asarray(terrain_coords_list, dtype=np.float64)
                terrain_zs_arr = np.asarray(terrain_zs_list, dtype=np.float64)
                min_xm, min_ym = float(terrain_coords_arr[:, 0].min()), float(terrain_coords_arr[:, 1].min())
                max_xm, max_ym = float(terrain_coords_arr[:, 0].max()), float(terrain_coords_arr[:, 1].max())
                grid_bbox = geom.box(min_xm, min_ym, max_xm, max_ym)

                # Przycięcie szlaków do zasięgu siatki terenu
                gdf_clipped = gdf.clip(grid_bbox)
                if gdf_clipped.empty:
                    print("    [!] Brak szlaków wewnątrz granic siatki terenu.")
                else:
                    geoms = (
                        gdf_clipped.geometry.simplify(trail_simplify_tolerance, preserve_topology=True)
                        if trail_simplify_tolerance and trail_simplify_tolerance > 0.0
                        else gdf_clipped.geometry
                    )

                    seg_limit = max_trail_segment_meters if max_trail_segment_meters is not None else step_meters

                    trail_coord_to_id: Dict[Tuple[float, float], str] = {}
                    trail_nodes_meta: List[Tuple[str, float, float]] = []
                    trail_edge_pairs = set()

                    def get_or_create_trail_node(x_val: float, y_val: float) -> str:
                        key = (round(x_val, 1), round(y_val, 1))
                        tid = trail_coord_to_id.get(key)
                        if tid is None:
                            tid = f"T_{len(trail_nodes_meta)}"
                            trail_coord_to_id[key] = tid
                            trail_nodes_meta.append((tid, x_val, y_val))
                        return tid

                    for geom_obj in geoms:
                        if geom_obj is None or geom_obj.is_empty:
                            continue
                        if geom_obj.geom_type == "LineString":
                            lines = [geom_obj]
                        elif geom_obj.geom_type == "MultiLineString":
                            lines = list(geom_obj.geoms)
                        else:
                            continue

                        for line in lines:
                            raw_coords = list(line.coords)
                            if len(raw_coords) < 2:
                                continue

                            # Zachowanie wszystkich oryginalnych wierzchołków + podział bardzo długich prostych odcinków
                            expanded_coords: List[Tuple[float, float]] = [(float(raw_coords[0][0]), float(raw_coords[0][1]))]
                            for c1, c2 in zip(raw_coords[:-1], raw_coords[1:]):
                                x1, y1 = float(c1[0]), float(c1[1])
                                x2, y2 = float(c2[0]), float(c2[1])
                                seg_len = math.hypot(x2 - x1, y2 - y1)
                                if seg_limit and seg_limit > 0 and seg_len > seg_limit:
                                    n_sub = int(math.ceil(seg_len / seg_limit))
                                    for s_idx in range(1, n_sub):
                                        frac = s_idx / n_sub
                                        expanded_coords.append((x1 + frac * (x2 - x1), y1 + frac * (y2 - y1)))
                                expanded_coords.append((x2, y2))

                            chain_ids: List[str] = []
                            for px, py in expanded_coords:
                                tid = get_or_create_trail_node(px, py)
                                if not chain_ids or chain_ids[-1] != tid:
                                    chain_ids.append(tid)

                            for u_tid, v_tid in zip(chain_ids[:-1], chain_ids[1:]):
                                if u_tid != v_tid:
                                    pair = (u_tid, v_tid) if u_tid < v_tid else (v_tid, u_tid)
                                    trail_edge_pairs.add(pair)

                    if filter_isolated_trails and trail_nodes_meta:
                        trail_nodes_meta, trail_edge_pairs = self._filter_isolated_trail_components(
                            trail_nodes_meta=trail_nodes_meta,
                            trail_edge_pairs=trail_edge_pairs,
                            grid_bounds=(min_xm, min_ym, max_xm, max_ym),
                            min_border_trail_meters=min_border_trail_meters
                        )

                    if trail_nodes_meta:
                        trail_nodes_count = len(trail_nodes_meta)
                        tx_arr = np.array([item[1] for item in trail_nodes_meta], dtype=np.float64)
                        ty_arr = np.array([item[2] for item in trail_nodes_meta], dtype=np.float64)

                        # Wektorowa transformacja do WGS84
                        tlons_raw, tlats_raw = self.transformer_to_wgs84.transform(tx_arr, ty_arr)
                        tlons = np.asarray(tlons_raw, dtype=np.float64)
                        tlats = np.asarray(tlats_raw, dtype=np.float64)

                        # Drzewo KDTree na węzłach siatki terenu
                        terrain_kdtree = cKDTree(terrain_coords_arr)

                        # Próbkowanie ciągłych rzędnych wysokościowych (DEM / IDW)
                        tz_arr = self._sample_trail_elevations(
                            xs_metric=tx_arr,
                            ys_metric=ty_arr,
                            lons=tlons,
                            lats=tlats,
                            terrain_kdtree=terrain_kdtree,
                            terrain_zs=terrain_zs_arr,
                            dem_raster_path=dem_raster_path
                        )

                        # 1. Dodanie węzłów szlaków do grafu na ich oryginalnych pozycjach
                        for idx_t, (tid, x_m, y_m) in enumerate(trail_nodes_meta):
                            G.add_node(
                                tid,
                                x=round(float(tlons[idx_t]), 6),
                                y=round(float(tlats[idx_t]), 6),
                                z=float(tz_arr[idx_t]),
                                x_metric=round(float(x_m), 2),
                                y_metric=round(float(y_m), 2),
                                grid_i=-1,
                                grid_j=-1,
                                on_path=True,
                                node_type="trail"
                            )

                        # 2. Dodanie dwukierunkowych krawędzi wzdłuż szlaków
                        for u_tid, v_tid in trail_edge_pairs:
                            u_node = G.nodes[u_tid]
                            v_node = G.nodes[v_tid]
                            G.add_edge(
                                u_tid, v_tid,
                                **self._compute_edge_attributes(
                                    u_node, v_node, on_path=True, friction=trail_friction, edge_type="trail"
                                )
                            )
                            G.add_edge(
                                v_tid, u_tid,
                                **self._compute_edge_attributes(
                                    v_node, u_node, on_path=True, friction=trail_friction, edge_type="trail"
                                )
                            )
                            trail_edges_count += 2

                        # 3. Połączenie każdego punktu szlaku z k najbliższymi węzłami siatki terenu
                        k_eff = max(1, min(int(trail_connect_k), len(terrain_node_ids)))
                        max_connect_dist = step_meters * 1.55
                        trail_xy = np.column_stack([tx_arr, ty_arr])
                        conn_dists, conn_idxs = terrain_kdtree.query(trail_xy, k=k_eff)
                        if k_eff == 1:
                            conn_dists = conn_dists[:, np.newaxis]
                            conn_idxs = conn_idxs[:, np.newaxis]

                        for idx_t, (tid, _, _) in enumerate(trail_nodes_meta):
                            t_node = G.nodes[tid]
                            for rank in range(k_eff):
                                dist_val = float(conn_dists[idx_t, rank])
                                if rank > 0 and dist_val > max_connect_dist:
                                    continue
                                g_nid = terrain_node_ids[int(conn_idxs[idx_t, rank])]
                                g_node = G.nodes[g_nid]
                                G.add_edge(
                                    tid, g_nid,
                                    **self._compute_edge_attributes(
                                        t_node, g_node, on_path=False, friction=off_trail_friction, edge_type="connector"
                                    )
                                )
                                G.add_edge(
                                    g_nid, tid,
                                    **self._compute_edge_attributes(
                                        g_node, t_node, on_path=False, friction=off_trail_friction, edge_type="connector"
                                    )
                                )
                                connector_edges_count += 2

        G.graph["trail_connect_k"] = int(trail_connect_k)
        G.graph["trail_integration_mode"] = "exact_nodes"

        print(f" -> Utworzono graf: {G.number_of_nodes():,} węzłów oraz {G.number_of_edges():,} krawędzi.")
        print(f"    * Węzły siatki terenu:                {len(terrain_node_ids):,}")
        if trails_path and Path(trails_path).is_file():
            print(f"    * Węzły szlaków (oryginalne pozycje): {trail_nodes_count:,}")
            print(f"    * Krawędzie siatki terenu:            {terrain_edges_count:,}")
            print(f"    * Krawędzie szlaków (opór {trail_friction}x):      {trail_edges_count:,}")
            print(f"    * Krawędzie łącznikowe (k={trail_connect_k}):         {connector_edges_count:,}")
            print(f"    * Opór poza szlakiem / na łącznikach: {off_trail_friction}x wolniej")

        return G

    def save_graph(self, G: nx.DiGraph, output_path: str):
        """
        Zapisuje graf do uniwersalnego formatu GraphML.
        Zapewnia zgodność ze specyfikacją GraphML (zamiana typów złożonych na ciągi tekstowe).
        """
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)

        for k, v in list(G.graph.items()):
            if isinstance(v, (list, tuple, dict)):
                G.graph[k] = json.dumps(v)
            elif not isinstance(v, (int, float, str, bool)):
                G.graph[k] = str(v)

        nx.write_graphml(G, str(out_file))
        print(f"[*] Graf pomyślnie zapisany w pliku: {out_file}")

    def load_graph(self, input_path: str) -> nx.DiGraph:
        """Wczytuje graf z formatu GraphML i zapewnia właściwe typy liczbowe i logiczne atrybutów."""
        in_file = Path(input_path)
        if not in_file.is_file():
            raise FileNotFoundError(f"Nie odnaleziono pliku grafu: {in_file}")

        G = nx.read_graphml(str(in_file))

        for node_id, data in G.nodes(data=True):
            data["x"] = float(data["x"])
            data["y"] = float(data["y"])
            data["z"] = float(data["z"])
            if "x_metric" in data:
                data["x_metric"] = float(data["x_metric"])
            if "y_metric" in data:
                data["y_metric"] = float(data["y_metric"])
            if "grid_i" in data:
                data["grid_i"] = int(data["grid_i"])
            if "grid_j" in data:
                data["grid_j"] = int(data["grid_j"])
            raw_on_path = data.get("on_path", data.get("is_trail", False))
            if isinstance(raw_on_path, str):
                data["on_path"] = raw_on_path.lower() in ["true", "1"]
            else:
                data["on_path"] = bool(raw_on_path)
            if "node_type" not in data:
                data["node_type"] = "trail" if data["on_path"] else "terrain"

        for u, v, data in G.edges(data=True):
            data["distance_2d"] = float(data.get("distance_2d", 0.0))
            data["distance_3d"] = float(data.get("distance_3d", 0.0))
            data["elevation_change"] = float(data.get("elevation_change", 0.0))
            data["slope_degrees"] = float(data.get("slope_degrees", 0.0))
            data["slope_ratio"] = float(data.get("slope_ratio", 0.0))
            data["grade_pct"] = float(data.get("grade_pct", 0.0))
            raw_edge_on_path = data.get("on_path", data.get("is_trail", False))
            if isinstance(raw_edge_on_path, str):
                data["on_path"] = raw_edge_on_path.lower() in ["true", "1"]
            else:
                data["on_path"] = bool(raw_edge_on_path)
            if "edge_type" not in data:
                data["edge_type"] = "trail" if data["on_path"] else "terrain"
            if "eta_roughness" in data:
                data["eta_roughness"] = max(1.0, float(data["eta_roughness"]))
            elif "surface_friction" in data:
                friction = max(1.0, float(data["surface_friction"]))
                data["eta_roughness"] = 1.0 if data["on_path"] else max(1.0, 0.67 * friction)
            else:
                data["eta_roughness"] = 1.0
            if "edge_time_constant_min" in data:
                data["edge_time_constant_min"] = float(data["edge_time_constant_min"])
            data["speed_kmh"] = float(data.get("speed_kmh", 4.0))
            data["travel_time_min"] = float(data.get("travel_time_min", 0.0))
            data["weight"] = float(data.get("weight", data["travel_time_min"]))

        if "step_meters" in G.graph:
            try:
                G.graph["step_meters"] = float(G.graph["step_meters"])
            except (ValueError, TypeError):
                pass

        trail_nodes = sum(1 for _, d in G.nodes(data=True) if d.get("on_path"))
        trail_edges = sum(1 for _, _, d in G.edges(data=True) if d.get("edge_type") == "trail" or d.get("on_path"))
        connector_edges = sum(1 for _, _, d in G.edges(data=True) if d.get("edge_type") == "connector")
        print(
            f"[*] Wczytano graf: {G.number_of_nodes():,} węzłów (szlaki: {trail_nodes:,}), "
            f"{G.number_of_edges():,} krawędzi (szlaki: {trail_edges:,}, łączniki: {connector_edges:,}) z: {in_file}"
        )
        return G
