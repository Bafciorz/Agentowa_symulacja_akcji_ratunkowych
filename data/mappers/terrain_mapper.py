#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Moduł odpowiedzialny za mapowanie punktów wysokościowych na graf przestrzenny terenu (2D/3D)
oraz integrację ze szlakami turystycznymi, siecią wodną i modelem ruchu (Campbell & Sullivan).
Lokalizacja: data/mappers/terrain_mapper.py
"""

from collections import deque
import math
import json
import pickle
from typing import Optional, Tuple, Dict, Any, List, Union
from pathlib import Path

import numpy as np
from scipy.spatial import KDTree
from scipy.ndimage import map_coordinates
import networkx as nx
import geopandas as gpd
import shapely.geometry as geom
import shapely.prepared
from shapely import STRtree, points as shp_points, linestrings as shp_linestrings
from pyproj import Transformer

try:
    import rasterio  # type: ignore[import-not-found, import-untyped]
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
    - Obliczanie parametrów fizycznych i hydrograficznych krawędzi:
        * distance_2d: rzut poziomy w metrach
        * elevation_change: różnica wysokości dz (+ pod górę, - w dół)
        * distance_3d: rzeczywista odległość w przestrzeni 3D w metrach
        * slope_degrees: kąt nachylenia stoku (-90° do +90°)
        * on_path: flaga oznaczająca krawędź szlaku turystycznego / mostu
        * edge_type: typ krawędzi ("terrain", "trail", "stream", "river", "water_body", "bridge", "connector")
        * eta_roughness: współczynnik szorstkości/oporu podłoża (używany m.in. w modelu Pandolfa)
        * edge_time_constant_min: prekomputowana stała czasowa krawędzi [min] wg modelu Campbella i Sullivana
        * quad_accessible: czy krawędź jest przejezdna dla quada (szlaki/mosty: True; poza szlakiem <= 15°: True; wody/potoki: False)
        * is_stream: czy krawędź biegnie wzdłuż potoku górskiego
        * near_water: czy krawędź leży w bezpośrednim sąsiedztwie wody (<= 50 m)
        * water_proximity: ciągła bliskość wody w zakresie [0.0, 1.0]
        * forest_density: zagęszczenie zadrzewienia/zarośli [0.0, 1.0] z satelitarnego rastra ESA WorldCover 10m
        * landcover: dominująca klasa pokrycia terenu ("forest", "shrub", "grassland", "cropland", "built_up", "bare", "water", "wetland")
    - Zapis i odczyt grafu w formacie binarnym .pkl (pickle) oraz GraphML.
    """

    MAX_OFF_PATH_QUAD_SLOPE_DEG: float = 15.0
    MAX_OFF_PATH_QUAD_FOREST_DENSITY: float = 0.35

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
    def _compute_water_proximity_array(dists: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Wylicza wektorowo water_proximity(d) oraz near_water(d) zgodnie ze wzorem:
          - d <= 50 m:         water_proximity = 1.0, near_water = True
          - 50 m < d <= 250 m: water_proximity = exp(-(d - 50) / 100), near_water = False
          - d > 250 m:         water_proximity = 0.0, near_water = False
        """
        prox = np.zeros_like(dists, dtype=np.float64)
        near_mask = dists <= 50.0
        mid_mask = (dists > 50.0) & (dists <= 250.0)
        prox[near_mask] = 1.0
        prox[mid_mask] = np.round(np.exp(-(dists[mid_mask] - 50.0) / 100.0), 4)
        return prox, near_mask

    @staticmethod
    def _compute_edge_time_constant_min(
        dist_2d: float,
        dist_3d: float,
        dz: float,
        on_path: bool,
        eta_roughness: float,
        c: float = 1.15,
        theta_0: float = -2.6,
        w: float = 14.5,
        d: float = 0.22,
        e: float = -0.0018,
        off_path_factor: float = 0.67,
        steep_slope_factor: float = 1.0,
    ) -> float:
        """
        Wylicza prekomputowaną stałą czasową krawędzi [min] wg modelu Lorentza (Campbell & Sullivan),
        zgodną z TerrainRoutingService.precompute_edge_constant().
        """
        if dist_3d <= 1e-6:
            return 0.0

        dist_2d_safe = max(dist_2d, 1e-6)
        slope_s = dz / dist_2d_safe
        theta_deg = math.degrees(math.atan(slope_s))
        v_base = max(
            (c / (1.0 + ((theta_deg - theta_0) / w) ** 2)) + d + e * theta_deg,
            0.08,
        )
        k_terrain = 1.0 if on_path else (off_path_factor / max(1.0, eta_roughness))
        k_steep = steep_slope_factor if abs(slope_s) > 0.27 else 1.0
        v_edge_base = max(v_base * k_terrain * k_steep, 1e-9)
        return round((dist_3d / v_edge_base) / 60.0, 6)

    @staticmethod
    def _compute_quad_accessible(
        on_path: bool,
        edge_type: str,
        slope_degrees: float,
        is_stream: bool = False,
        forest_density: float = 0.0,
        max_off_path_slope_deg: float = MAX_OFF_PATH_QUAD_SLOPE_DEG,
        max_off_path_forest_density: float = MAX_OFF_PATH_QUAD_FOREST_DENSITY,
    ) -> bool:
        """
        Wyznacza dostępność krawędzi dla quada ratowniczego:
        - rzeki, zbiorniki wodne i potoki: zawsze False,
        - szlaki i mosty (on_path == True): zawsze True,
        - teren poza szlakiem (on_path == False): True tylko dla łagodnego nachylenia <= 15°
          oraz otwartego terenu poza zwartym lasem (forest_density <= 0.35).
        """
        if edge_type in ("river", "water_body", "stream") or is_stream:
            return False
        if on_path:
            return True
        return (abs(slope_degrees) <= max_off_path_slope_deg) and (forest_density <= max_off_path_forest_density)

    @staticmethod
    def _compute_edge_attributes(
        u_node: Dict[str, Any],
        v_node: Dict[str, Any],
        on_path: bool,
        friction: float,
        edge_type: str,
        is_stream: bool = False,
        near_water: bool = False,
        water_proximity: float = 0.0,
    ) -> Dict[str, Any]:
        """Wylicza fizyczne atrybuty krawędzi (odległości 2D/3D, nachylenie, stałą Campbella-Sullivana, wodę)."""
        dx = v_node["x_metric"] - u_node["x_metric"]
        dy = v_node["y_metric"] - u_node["y_metric"]
        dist_2d = math.hypot(dx, dy)

        dz = v_node["z"] - u_node["z"]
        dist_3d = math.sqrt(dist_2d**2 + dz**2)

        if dist_2d > 1e-6:
            slope_degrees = math.degrees(math.atan2(dz, dist_2d))
        else:
            slope_degrees = 0.0

        eta_roughness = (
            round(max(1.0, float(friction)), 4)
            if on_path
            else round(max(1.0, 0.67 * float(friction)), 4)
        )

        edge_time_constant_min = TerrainGraphMapper._compute_edge_time_constant_min(
            dist_2d=dist_2d,
            dist_3d=dist_3d,
            dz=dz,
            on_path=on_path,
            eta_roughness=eta_roughness,
        )
        quad_accessible = TerrainGraphMapper._compute_quad_accessible(
            on_path=bool(on_path),
            edge_type=str(edge_type),
            slope_degrees=slope_degrees,
            is_stream=bool(is_stream),
        )

        return {
            "distance_2d": round(dist_2d, 2),
            "distance_3d": round(dist_3d, 2),
            "elevation_change": round(dz, 2),
            "slope_degrees": round(slope_degrees, 2),
            "on_path": bool(on_path),
            "edge_type": str(edge_type),
            "eta_roughness": eta_roughness,
            "edge_time_constant_min": edge_time_constant_min,
            "quad_accessible": bool(quad_accessible),
            "is_stream": bool(is_stream),
            "near_water": bool(near_water),
            "water_proximity": float(water_proximity),
            "forest_density": 0.0,
            "landcover": "unknown",
        }

    def _sample_trail_elevations(
        self,
        xs_metric: np.ndarray,
        ys_metric: np.ndarray,
        lons: np.ndarray,
        lats: np.ndarray,
        terrain_kdtree: KDTree,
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
            Path(__file__).resolve().parent.parent / "geo" / "gorce_dem.tif"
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
            raw_dists, raw_idxs = terrain_kdtree.query(missing_coords, k=k_idw)
            dists = np.asarray(raw_dists, dtype=np.float64).reshape(-1, k_idw)
            idxs = np.asarray(raw_idxs, dtype=np.intp).reshape(-1, k_idw)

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

    @staticmethod
    def _extract_geometries(geom_obj: Any) -> Tuple[List[geom.LineString], List[geom.Polygon], List[geom.Point]]:
        """Rozpakowuje dowolną geometrię Shapely (w tym Multi* i GeometryCollection) na linie, poligony i punkty."""
        lines: List[geom.LineString] = []
        polys: List[geom.Polygon] = []
        pts: List[geom.Point] = []
        if geom_obj is None or geom_obj.is_empty:
            return lines, polys, pts
        gtype = geom_obj.geom_type
        if gtype == "LineString":
            if len(geom_obj.coords) >= 2:
                lines.append(geom_obj)
        elif gtype == "MultiLineString":
            for sub in geom_obj.geoms:
                if len(sub.coords) >= 2:
                    lines.append(sub)
        elif gtype == "Polygon":
            if geom_obj.area > 0:
                polys.append(geom_obj)
            if len(geom_obj.exterior.coords) >= 2:
                lines.append(geom.LineString(geom_obj.exterior.coords))
        elif gtype == "MultiPolygon":
            for sub in geom_obj.geoms:
                if sub.area > 0:
                    polys.append(sub)
                if len(sub.exterior.coords) >= 2:
                    lines.append(geom.LineString(sub.exterior.coords))
        elif gtype == "Point":
            pts.append(geom_obj)
        elif gtype == "MultiPoint":
            pts.extend(list(geom_obj.geoms))
        elif gtype == "GeometryCollection":
            for sub in geom_obj.geoms:
                sl, sp, spt = TerrainGraphMapper._extract_geometries(sub)
                lines.extend(sl)
                polys.extend(sp)
                pts.extend(spt)
        return lines, polys, pts

    def _integrate_water_layer(
        self,
        G: nx.DiGraph,
        water_path: str,
        terrain_node_ids: List[str],
        terrain_coords_arr: np.ndarray,
        terrain_zs_arr: np.ndarray,
        terrain_kdtree: KDTree,
        grid_bbox: geom.Polygon,
        step_meters: float,
        off_trail_friction: float,
        trail_friction: float,
        dem_raster_path: Optional[str],
        water_connect_k: int = 4,
        trail_connect_k: int = 4,
        water_simplify_tolerance: float = 25.0
    ) -> Dict[str, int]:
        """
        Integruje warstwę hydrograficzną i mostową z grafem:
        1. Dodaje potoki (stream), rzeki (river), zbiorniki wodne (water_body) oraz mosty/brody (bridge)
           jako osobne węzły na ich oryginalnych pozycjach.
        2. Usuwa krawędzie ruchu (terrain / connector / przecinające stream) przechodzące przez
           nieprzekraczalne rzeki i zbiorniki wodne (poza szlakami i mostami/brodami).
        3. Wylicza dla wszystkich węzłów i krawędzi w grafie:
           is_stream, near_water oraz water_proximity(d) na podstawie odległości prostopadłej d.
        """
        stats = {
            "stream_nodes": 0,
            "river_nodes": 0,
            "water_body_nodes": 0,
            "bridge_nodes": 0,
            "stream_edges": 0,
            "river_edges": 0,
            "water_body_edges": 0,
            "bridge_edges": 0,
            "water_connectors": 0,
            "removed_barrier_edges": 0,
            "removed_stream_crossing_edges": 0,
        }

        print(f"[*] Integracja sieci rzecznej, potoków, zbiorników i mostów z pliku: {water_path}...")
        gdf_w = gpd.read_file(water_path)
        if gdf_w.empty:
            print("    [!] Plik danych wodnych jest pusty.")
            return stats

        if gdf_w.crs is None or gdf_w.crs.to_string() != self.metric_crs:
            gdf_w = gdf_w.to_crs(self.metric_crs)

        gdf_clipped = gdf_w.clip(grid_bbox)
        if gdf_clipped.empty:
            print("    [!] Brak obiektów wodnych wewnątrz granic siatki terenu.")
            return stats

        seg_limit = step_meters * 1.5

        def expand_line_coords(line_obj: geom.LineString) -> List[Tuple[float, float]]:
            if water_simplify_tolerance and water_simplify_tolerance > 0.0:
                line_use = line_obj.simplify(water_simplify_tolerance, preserve_topology=True)
            else:
                line_use = line_obj
            raw_c = list(line_use.coords)
            if len(raw_c) < 2:
                return []
            out_c: List[Tuple[float, float]] = [(float(raw_c[0][0]), float(raw_c[0][1]))]
            for c1, c2 in zip(raw_c[:-1], raw_c[1:]):
                x1, y1 = float(c1[0]), float(c1[1])
                x2, y2 = float(c2[0]), float(c2[1])
                slen = math.hypot(x2 - x1, y2 - y1)
                if seg_limit > 0 and slen > seg_limit:
                    nsub = int(math.ceil(slen / seg_limit))
                    for s_i in range(1, nsub):
                        fr = s_i / nsub
                        out_c.append((x1 + fr * (x2 - x1), y1 + fr * (y2 - y1)))
                out_c.append((x2, y2))
            return out_c

        # Zbiory geometrii do indeksów przestrzennych (bariery, potoki oraz bliskość wody)
        barrier_geoms: List[Any] = []
        stream_geoms: List[Any] = []
        water_body_polys: List[geom.Polygon] = []
        proximity_geoms: List[Any] = []

        # Rejestry węzłów dodawanych na oryginalnych pozycjach
        # (node_id, x_m, y_m, node_type, water_type, on_path, is_stream)
        new_nodes_meta: List[Tuple[str, float, float, str, str, bool, bool]] = []

        stream_coord_map: Dict[Tuple[float, float], str] = {}
        river_coord_map: Dict[Tuple[float, float], str] = {}
        wbody_coord_map: Dict[Tuple[float, float], str] = {}
        bridge_coord_map: Dict[Tuple[float, float], str] = {}

        stream_edge_pairs = set()
        river_edge_pairs = set()
        wbody_edge_pairs = set()
        bridge_edge_pairs = set()
        bridge_endpoint_ids = set()
        ford_point_ids = set()

        def register_node(
            cmap: Dict[Tuple[float, float], str],
            prefix: str,
            x_v: float,
            y_v: float,
            ntype: str,
            wtype: str,
            on_p: bool,
            is_str: bool,
        ) -> str:
            key = (round(x_v, 1), round(y_v, 1))
            nid = cmap.get(key)
            if nid is None:
                nid = f"{prefix}_{len(cmap)}"
                cmap[key] = nid
                new_nodes_meta.append((nid, x_v, y_v, ntype, wtype, on_p, is_str))
            return nid

        raw_bridges: List[Any] = []

        for _, row in gdf_clipped.iterrows():
            cat = str(row.get("category", "stream"))
            g_obj = row.geometry
            if g_obj is None or g_obj.is_empty:
                continue

            if cat == "bridge":
                raw_bridges.append(g_obj)
                continue

            lines, polys, _ = self._extract_geometries(g_obj)

            if cat == "stream":
                for ln in lines:
                    stream_geoms.append(ln)
                    proximity_geoms.append(ln)
                    coords_exp = expand_line_coords(ln)
                    chain: List[str] = []
                    for px, py in coords_exp:
                        nid = register_node(stream_coord_map, "W_S", px, py, "water", "stream", False, True)
                        if not chain or chain[-1] != nid:
                            chain.append(nid)
                    for u_id, v_id in zip(chain[:-1], chain[1:]):
                        pair = (u_id, v_id) if u_id < v_id else (v_id, u_id)
                        stream_edge_pairs.add(pair)

            elif cat == "river":
                for ln in lines:
                    barrier_geoms.append(ln)
                    proximity_geoms.append(ln)
                    coords_exp = expand_line_coords(ln)
                    chain = []
                    for px, py in coords_exp:
                        nid = register_node(river_coord_map, "W_R", px, py, "water", "river", False, False)
                        if not chain or chain[-1] != nid:
                            chain.append(nid)
                    for u_id, v_id in zip(chain[:-1], chain[1:]):
                        pair = (u_id, v_id) if u_id < v_id else (v_id, u_id)
                        river_edge_pairs.add(pair)

            elif cat == "water_body":
                for pl in polys:
                    barrier_geoms.append(pl)
                    water_body_polys.append(pl)
                    proximity_geoms.append(pl)
                for ln in lines:
                    if not polys:
                        barrier_geoms.append(ln)
                        proximity_geoms.append(ln)
                    coords_exp = expand_line_coords(ln)
                    chain = []
                    for px, py in coords_exp:
                        nid = register_node(wbody_coord_map, "W_L", px, py, "water", "water_body", False, False)
                        if not chain or chain[-1] != nid:
                            chain.append(nid)
                    for u_id, v_id in zip(chain[:-1], chain[1:]):
                        pair = (u_id, v_id) if u_id < v_id else (v_id, u_id)
                        wbody_edge_pairs.add(pair)

        # Wybór wyłącznie mostów i brodów przechodzących nad nieprzekraczalnymi rzekami / zbiornikami
        if raw_bridges and barrier_geoms:
            barrier_tree_for_bridges = STRtree(barrier_geoms)
            for b_geom in raw_bridges:
                hits = barrier_tree_for_bridges.query_nearest(b_geom, max_distance=25.0, all_matches=False)
                if len(hits) == 0:
                    continue
                b_lines, _, b_pts = self._extract_geometries(b_geom)
                for ln in b_lines:
                    raw_c = list(ln.coords)
                    chain = []
                    for px, py in raw_c:
                        nid = register_node(bridge_coord_map, "B", float(px), float(py), "bridge", "", True, False)
                        if not chain or chain[-1] != nid:
                            chain.append(nid)
                    if len(chain) >= 2:
                        bridge_endpoint_ids.add(chain[0])
                        bridge_endpoint_ids.add(chain[-1])
                        for u_id, v_id in zip(chain[:-1], chain[1:]):
                            pair = (u_id, v_id) if u_id < v_id else (v_id, u_id)
                            bridge_edge_pairs.add(pair)
                for pt in b_pts:
                    nid = register_node(bridge_coord_map, "B", float(pt.x), float(pt.y), "bridge", "", True, False)
                    ford_point_ids.add(nid)

        stats["stream_nodes"] = len(stream_coord_map)
        stats["river_nodes"] = len(river_coord_map)
        stats["water_body_nodes"] = len(wbody_coord_map)
        stats["bridge_nodes"] = len(bridge_coord_map)

        # Wektorowe wyznaczenie współrzędnych geograficznych oraz wysokości DEM dla wszystkich nowych węzłów
        if new_nodes_meta:
            wx_arr = np.array([item[1] for item in new_nodes_meta], dtype=np.float64)
            wy_arr = np.array([item[2] for item in new_nodes_meta], dtype=np.float64)
            wlons_raw, wlats_raw = self.transformer_to_wgs84.transform(wx_arr, wy_arr)
            wlons = np.asarray(wlons_raw, dtype=np.float64)
            wlats = np.asarray(wlats_raw, dtype=np.float64)

            wz_arr = self._sample_trail_elevations(
                xs_metric=wx_arr,
                ys_metric=wy_arr,
                lons=wlons,
                lats=wlats,
                terrain_kdtree=terrain_kdtree,
                terrain_zs=terrain_zs_arr,
                dem_raster_path=dem_raster_path
            )

            for idx_w, (nid, x_m, y_m, ntype, wtype, on_p, is_str) in enumerate(new_nodes_meta):
                is_water_node = (ntype == "water")
                G.add_node(
                    nid,
                    x=round(float(wlons[idx_w]), 6),
                    y=round(float(wlats[idx_w]), 6),
                    z=float(wz_arr[idx_w]),
                    x_metric=round(float(x_m), 2),
                    y_metric=round(float(y_m), 2),
                    grid_i=-1,
                    grid_j=-1,
                    on_path=bool(on_p),
                    node_type=ntype,
                    water_type=wtype,
                    is_stream=bool(is_str),
                    near_water=bool(is_water_node),
                    water_proximity=1.0 if is_water_node else 0.0,
                    forest_density=0.0,
                    landcover="water" if is_water_node else "unknown",
                    eta_roughness=1.0,
                )

            # 1. Krawędzie potoków (przechodnie, is_stream=True)
            for u_id, v_id in stream_edge_pairs:
                un, vn = G.nodes[u_id], G.nodes[v_id]
                G.add_edge(
                    u_id, v_id,
                    **self._compute_edge_attributes(
                        un, vn, on_path=False, friction=off_trail_friction, edge_type="stream",
                        is_stream=True, near_water=True, water_proximity=1.0
                    )
                )
                G.add_edge(
                    v_id, u_id,
                    **self._compute_edge_attributes(
                        vn, un, on_path=False, friction=off_trail_friction, edge_type="stream",
                        is_stream=True, near_water=True, water_proximity=1.0
                    )
                )
                stats["stream_edges"] += 2

            # 2. Krawędzie rzek i obrysów zbiorników wodnych (wizualne/geometryczne w grafie, bez łączników z siatką)
            for u_id, v_id in river_edge_pairs:
                un, vn = G.nodes[u_id], G.nodes[v_id]
                G.add_edge(
                    u_id, v_id,
                    **self._compute_edge_attributes(
                        un, vn, on_path=False, friction=off_trail_friction, edge_type="river",
                        is_stream=False, near_water=True, water_proximity=1.0
                    )
                )
                G.add_edge(
                    v_id, u_id,
                    **self._compute_edge_attributes(
                        vn, un, on_path=False, friction=off_trail_friction, edge_type="river",
                        is_stream=False, near_water=True, water_proximity=1.0
                    )
                )
                stats["river_edges"] += 2

            for u_id, v_id in wbody_edge_pairs:
                un, vn = G.nodes[u_id], G.nodes[v_id]
                G.add_edge(
                    u_id, v_id,
                    **self._compute_edge_attributes(
                        un, vn, on_path=False, friction=off_trail_friction, edge_type="water_body",
                        is_stream=False, near_water=True, water_proximity=1.0
                    )
                )
                G.add_edge(
                    v_id, u_id,
                    **self._compute_edge_attributes(
                        vn, un, on_path=False, friction=off_trail_friction, edge_type="water_body",
                        is_stream=False, near_water=True, water_proximity=1.0
                    )
                )
                stats["water_body_edges"] += 2

            # 3. Krawędzie mostów (przechodnie nad rzekami, edge_type="bridge", on_path=True)
            for u_id, v_id in bridge_edge_pairs:
                un, vn = G.nodes[u_id], G.nodes[v_id]
                G.add_edge(
                    u_id, v_id,
                    **self._compute_edge_attributes(
                        un, vn, on_path=True, friction=trail_friction, edge_type="bridge",
                        is_stream=False, near_water=True, water_proximity=1.0
                    )
                )
                G.add_edge(
                    v_id, u_id,
                    **self._compute_edge_attributes(
                        vn, un, on_path=True, friction=trail_friction, edge_type="bridge",
                        is_stream=False, near_water=True, water_proximity=1.0
                    )
                )
                stats["bridge_edges"] += 2

            # 4. Łączniki potoków (k najbliższych węzłów siatki) oraz przyczółków mostów/brodów
            max_conn_dist = step_meters * 1.55
            stream_ids = list(stream_coord_map.values())
            if stream_ids and water_connect_k > 0:
                k_w = max(1, min(int(water_connect_k), len(terrain_node_ids)))
                s_xy = np.array([[G.nodes[sid]["x_metric"], G.nodes[sid]["y_metric"]] for sid in stream_ids], dtype=np.float64)
                raw_s_dists, raw_s_idxs = terrain_kdtree.query(s_xy, k=k_w)
                s_dists = np.asarray(raw_s_dists, dtype=np.float64).reshape(-1, k_w)
                s_idxs = np.asarray(raw_s_idxs, dtype=np.intp).reshape(-1, k_w)

                for idx_s, sid in enumerate(stream_ids):
                    s_node = G.nodes[sid]
                    for rank in range(k_w):
                        d_val = float(s_dists[idx_s, rank])
                        if rank > 0 and d_val > max_conn_dist:
                            continue
                        g_nid = terrain_node_ids[int(s_idxs[idx_s, rank])]
                        g_node = G.nodes[g_nid]
                        G.add_edge(
                            sid, g_nid,
                            **self._compute_edge_attributes(
                                s_node, g_node, on_path=False, friction=off_trail_friction, edge_type="connector"
                            )
                        )
                        G.add_edge(
                            g_nid, sid,
                            **self._compute_edge_attributes(
                                g_node, s_node, on_path=False, friction=off_trail_friction, edge_type="connector"
                            )
                        )
                        stats["water_connectors"] += 2

            # Przyczółki mostów liniowych -> connector (zostaną przefiltrowane przez barierę rzeki, więc połączą tylko własny brzeg)
            if bridge_endpoint_ids:
                b_ids = sorted(bridge_endpoint_ids)
                k_b = max(1, min(int(trail_connect_k), len(terrain_node_ids)))
                b_xy = np.array([[G.nodes[bid]["x_metric"], G.nodes[bid]["y_metric"]] for bid in b_ids], dtype=np.float64)
                raw_b_dists, raw_b_idxs = terrain_kdtree.query(b_xy, k=k_b)
                b_dists = np.asarray(raw_b_dists, dtype=np.float64).reshape(-1, k_b)
                b_idxs = np.asarray(raw_b_idxs, dtype=np.intp).reshape(-1, k_b)
                for idx_b, bid in enumerate(b_ids):
                    b_node = G.nodes[bid]
                    for rank in range(k_b):
                        if rank > 0 and float(b_dists[idx_b, rank]) > max_conn_dist:
                            continue
                        g_nid = terrain_node_ids[int(b_idxs[idx_b, rank])]
                        g_node = G.nodes[g_nid]
                        G.add_edge(
                            bid, g_nid,
                            **self._compute_edge_attributes(
                                b_node, g_node, on_path=False, friction=off_trail_friction, edge_type="connector"
                            )
                        )
                        G.add_edge(
                            g_nid, bid,
                            **self._compute_edge_attributes(
                                g_node, b_node, on_path=False, friction=off_trail_friction, edge_type="connector"
                            )
                        )
                        stats["water_connectors"] += 2

            # Brody punktowe -> przechodnie krawędzie typu bridge do najbliższych węzłów po obu stronach
            if ford_point_ids:
                f_ids = sorted(ford_point_ids)
                k_f = max(1, min(int(trail_connect_k), len(terrain_node_ids)))
                f_xy = np.array([[G.nodes[fid]["x_metric"], G.nodes[fid]["y_metric"]] for fid in f_ids], dtype=np.float64)
                raw_f_dists, raw_f_idxs = terrain_kdtree.query(f_xy, k=k_f)
                f_dists = np.asarray(raw_f_dists, dtype=np.float64).reshape(-1, k_f)
                f_idxs = np.asarray(raw_f_idxs, dtype=np.intp).reshape(-1, k_f)
                for idx_f, fid in enumerate(f_ids):
                    f_node = G.nodes[fid]
                    for rank in range(k_f):
                        if rank > 0 and float(f_dists[idx_f, rank]) > max_conn_dist:
                            continue
                        g_nid = terrain_node_ids[int(f_idxs[idx_f, rank])]
                        g_node = G.nodes[g_nid]
                        G.add_edge(
                            fid, g_nid,
                            **self._compute_edge_attributes(
                                f_node, g_node, on_path=True, friction=off_trail_friction, edge_type="bridge"
                            )
                        )
                        G.add_edge(
                            g_nid, fid,
                            **self._compute_edge_attributes(
                                g_node, f_node, on_path=True, friction=off_trail_friction, edge_type="bridge"
                            )
                        )
                        stats["bridge_edges"] += 2

        # 5. Fizyczne usunięcie krawędzi ruchu przecinających nieprzekraczalne rzeki i zbiorniki wodne
        if barrier_geoms:
            barrier_tree = STRtree(barrier_geoms)
            edges_to_remove = set()

            # 5a. Węzły leżące wewnątrz poligonów zbiorników wodnych
            if water_body_polys:
                poly_tree = STRtree(water_body_polys)
                walkable_nids = [
                    nid for nid, nd in G.nodes(data=True)
                    if nd.get("node_type") in ("terrain", "water") and nd.get("water_type", "") not in ("river", "water_body")
                ]
                if walkable_nids:
                    wn_pts = shp_points(
                        [G.nodes[n]["x_metric"] for n in walkable_nids],
                        [G.nodes[n]["y_metric"] for n in walkable_nids]
                    )
                    hit_n_idx, _ = poly_tree.query(wn_pts, predicate="within")
                    for hi in np.unique(hit_n_idx):
                        submerged_nid = walkable_nids[int(hi)]
                        for succ in list(G.successors(submerged_nid)):
                            edges_to_remove.add((submerged_nid, succ))
                        for pred in list(G.predecessors(submerged_nid)):
                            edges_to_remove.add((pred, submerged_nid))

            # 5b. Szybki pre-filtr węzłów w pobliżu barier (<= 2 * step_meters), a następnie dokładny test przecięcia odcinków
            all_nids = list(G.nodes())
            all_nx = np.array([G.nodes[n]["x_metric"] for n in all_nids], dtype=np.float64)
            all_ny = np.array([G.nodes[n]["y_metric"] for n in all_nids], dtype=np.float64)
            near_b_idx, _ = barrier_tree.query_nearest(
                shp_points(all_nx, all_ny),
                max_distance=max(step_meters * 2.2, 220.0),
                all_matches=False
            )
            near_barrier_nodes = {all_nids[int(i)] for i in np.unique(near_b_idx)}

            tc_pairs: List[Tuple[str, str]] = []
            tc_coords: List[List[Tuple[float, float]]] = []
            st_pairs: List[Tuple[str, str]] = []
            st_coords: List[List[Tuple[float, float]]] = []
            seen_cand = set()

            for u_id, v_id, ed in G.edges(data=True):
                if u_id not in near_barrier_nodes and v_id not in near_barrier_nodes:
                    continue
                etype = ed.get("edge_type", "terrain")
                if etype not in ("terrain", "connector", "stream"):
                    continue
                ukey = (u_id, v_id) if u_id < v_id else (v_id, u_id)
                if ukey in seen_cand:
                    continue
                seen_cand.add(ukey)
                un, vn = G.nodes[u_id], G.nodes[v_id]
                seg_c = [(un["x_metric"], un["y_metric"]), (vn["x_metric"], vn["y_metric"])]
                if etype == "stream":
                    st_pairs.append(ukey)
                    st_coords.append(seg_c)
                else:
                    tc_pairs.append(ukey)
                    tc_coords.append(seg_c)

            if tc_pairs:
                tc_lines = shp_linestrings(tc_coords)
                hit_tc, _ = barrier_tree.query(tc_lines, predicate="intersects")
                for hi in np.unique(hit_tc):
                    a_id, b_id = tc_pairs[int(hi)]
                    edges_to_remove.add((a_id, b_id))
                    edges_to_remove.add((b_id, a_id))

            if st_pairs:
                st_lines = shp_linestrings(st_coords)
                hit_st, _ = barrier_tree.query(st_lines, predicate="crosses")
                for hi in np.unique(hit_st):
                    a_id, b_id = st_pairs[int(hi)]
                    edges_to_remove.add((a_id, b_id))
                    edges_to_remove.add((b_id, a_id))

            for a_id, b_id in edges_to_remove:
                if G.has_edge(a_id, b_id):
                    G.remove_edge(a_id, b_id)
                    stats["removed_barrier_edges"] += 1

            print(
                f"    -> Bariery rzeczne i zbiorniki: usunięto {stats['removed_barrier_edges']:,} "
                f"krawędzi przechodzących przez rzeki/jeziora (przejścia tylko przez mosty, brody i szlaki)."
            )

        # 5c. Usunięcie krawędzi terenowych (i łączników szlaków) przecinających potoki,
        #     aby każde przekroczenie potoku poza szlakiem przechodziło przez węzły potoku (is_stream=True).
        if stream_geoms:
            stream_tree = STRtree(stream_geoms)
            all_nids_s = list(G.nodes())
            all_sx = np.array([G.nodes[n]["x_metric"] for n in all_nids_s], dtype=np.float64)
            all_sy = np.array([G.nodes[n]["y_metric"] for n in all_nids_s], dtype=np.float64)
            near_s_idx, _ = stream_tree.query_nearest(
                shp_points(all_sx, all_sy),
                max_distance=max(step_meters * 2.2, 220.0),
                all_matches=False
            )
            near_stream_nodes = {all_nids_s[int(i)] for i in np.unique(near_s_idx)}

            sc_pairs: List[Tuple[str, str]] = []
            sc_coords: List[List[Tuple[float, float]]] = []
            seen_sc = set()

            for u_id, v_id, ed in G.edges(data=True):
                if u_id not in near_stream_nodes and v_id not in near_stream_nodes:
                    continue
                etype = ed.get("edge_type", "terrain")
                if etype == "terrain":
                    pass
                elif etype == "connector":
                    # Zachowujemy łączniki wychodzące z samych potoków i mostów
                    if G.nodes[u_id].get("node_type") in ("water", "bridge") or G.nodes[v_id].get("node_type") in ("water", "bridge"):
                        continue
                else:
                    continue

                ukey = (u_id, v_id) if u_id < v_id else (v_id, u_id)
                if ukey in seen_sc:
                    continue
                seen_sc.add(ukey)
                un, vn = G.nodes[u_id], G.nodes[v_id]
                sc_pairs.append(ukey)
                sc_coords.append([(un["x_metric"], un["y_metric"]), (vn["x_metric"], vn["y_metric"])])

            if sc_pairs:
                sc_lines = shp_linestrings(sc_coords)
                hit_sc, _ = stream_tree.query(sc_lines, predicate="intersects")
                for hi in np.unique(hit_sc):
                    a_id, b_id = sc_pairs[int(hi)]
                    if G.has_edge(a_id, b_id):
                        G.remove_edge(a_id, b_id)
                        stats["removed_stream_crossing_edges"] += 1
                    if G.has_edge(b_id, a_id):
                        G.remove_edge(b_id, a_id)
                        stats["removed_stream_crossing_edges"] += 1

            print(
                f"    -> Przekroczenia potoków: usunięto {stats['removed_stream_crossing_edges']:,} "
                f"krawędzi przecinających potoki (wymuszone przejście przez węzły potoków is_stream=True)."
            )

        # 6. Wyliczenie near_water oraz water_proximity(d) dla wszystkich węzłów i krawędzi (odległość prostopadła d)
        if proximity_geoms:
            prox_tree = STRtree(proximity_geoms)

            # 6a. Węzły niebędące samą wodą
            target_nids = [nid for nid, nd in G.nodes(data=True) if nd.get("node_type") != "water"]
            if target_nids:
                qx = np.array([G.nodes[n]["x_metric"] for n in target_nids], dtype=np.float64)
                qy = np.array([G.nodes[n]["y_metric"] for n in target_nids], dtype=np.float64)
                m_pairs, m_dists = prox_tree.query_nearest(
                    shp_points(qx, qy), max_distance=250.0, return_distance=True, all_matches=False
                )
                q_indices = m_pairs[0]
                if len(q_indices) > 0:
                    prox_vals, near_vals = self._compute_water_proximity_array(m_dists)
                    for k_i in range(len(q_indices)):
                        nid = target_nids[int(q_indices[k_i])]
                        G.nodes[nid]["water_proximity"] = float(prox_vals[k_i])
                        G.nodes[nid]["near_water"] = bool(near_vals[k_i])

            # 6b. Krawędzie niebędące ciekami wodnymi (odległość prostopadła od środka krawędzi)
            edge_pairs_prox: List[Tuple[str, str]] = []
            mid_x_list: List[float] = []
            mid_y_list: List[float] = []
            seen_ep = set()

            for u_id, v_id, ed in G.edges(data=True):
                if ed.get("edge_type") in ("stream", "river", "water_body"):
                    continue
                ukey = (u_id, v_id) if u_id < v_id else (v_id, u_id)
                if ukey in seen_ep:
                    continue
                seen_ep.add(ukey)
                un, vn = G.nodes[u_id], G.nodes[v_id]
                edge_pairs_prox.append(ukey)
                mid_x_list.append(0.5 * (un["x_metric"] + vn["x_metric"]))
                mid_y_list.append(0.5 * (un["y_metric"] + vn["y_metric"]))

            if edge_pairs_prox:
                em_pairs, em_dists = prox_tree.query_nearest(
                    shp_points(np.asarray(mid_x_list, dtype=np.float64), np.asarray(mid_y_list, dtype=np.float64)),
                    max_distance=250.0,
                    return_distance=True,
                    all_matches=False
                )
                eq_indices = em_pairs[0]
                if len(eq_indices) > 0:
                    eprox_vals, enear_vals = self._compute_water_proximity_array(em_dists)
                    for k_i in range(len(eq_indices)):
                        a_id, b_id = edge_pairs_prox[int(eq_indices[k_i])]
                        pval = float(eprox_vals[k_i])
                        nval = bool(enear_vals[k_i])
                        if G.has_edge(a_id, b_id):
                            G[a_id][b_id]["water_proximity"] = pval
                            G[a_id][b_id]["near_water"] = nval
                        if G.has_edge(b_id, a_id):
                            G[b_id][a_id]["water_proximity"] = pval
                            G[b_id][a_id]["near_water"] = nval

        near_nodes_total = sum(1 for _, nd in G.nodes(data=True) if nd.get("near_water"))
        print(
            f"    -> Obliczono water_proximity i near_water: {near_nodes_total:,} węzłów w bezpośrednim sąsiedztwie wody (<= 50 m)."
        )
        return stats

    @staticmethod
    def _box_sum_2d(mask_2d: np.ndarray, r0: np.ndarray, r1: np.ndarray, c0: np.ndarray, c1: np.ndarray) -> np.ndarray:
        """
        Oblicza wektorowo sumy pikseli w prostokątnych oknach [r0:r1, c0:c1] w czasie O(1) na punkt
        za pomocą dwuwymiarowej tablicy sum prefiksowych (2D Summed-Area Table / Integral Image).
        """
        h, w = mask_2d.shape
        sat = np.zeros((h + 1, w + 1), dtype=np.int32)
        sat[1:, 1:] = np.cumsum(np.cumsum(mask_2d, axis=0, dtype=np.int32), axis=1, dtype=np.int32)
        return sat[r1, c1] - sat[r0, c1] - sat[r1, c0] + sat[r0, c0]

    @classmethod
    def _sample_landcover_windows(
        cls,
        lons: np.ndarray,
        lats: np.ndarray,
        landcover_raster_path: Union[str, Path],
        window_radius_m: float = 50.0,
        default_off_trail_eta: float = 2.68,
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Próbkuje raster satelitarny ESA WorldCover 10m w oknie o promieniu window_radius_m wokół każdego punktu.
        Zwraca krotkę: (forest_densities [0..1], local_etas [>=1.0], landcover_keys [str]).
        """
        from data.downloaders.download_landcover_raster import WORLDCOVER_CLASSES, WorldCoverDownloader

        arr, (min_lon, min_lat, max_lon, max_lat) = WorldCoverDownloader.load_raster_array(Path(landcover_raster_path))
        h, w = arr.shape
        n_pts = len(lons)

        forest_densities = np.zeros(n_pts, dtype=np.float64)
        local_etas = np.full(n_pts, float(default_off_trail_eta), dtype=np.float64)
        landcover_keys: List[str] = ["unknown"] * n_pts

        if h == 0 or w == 0 or n_pts == 0:
            return forest_densities, local_etas, landcover_keys

        scale_x = (max_lon - min_lon) / w
        scale_y = (max_lat - min_lat) / h

        inside = (lons >= min_lon) & (lons <= max_lon) & (lats >= min_lat) & (lats <= max_lat)
        if not np.any(inside):
            return forest_densities, local_etas, landcover_keys

        in_idxs = np.flatnonzero(inside)
        q_lons = lons[in_idxs]
        q_lats = lats[in_idxs]

        mean_lat_rad = math.radians(float(np.mean(q_lats)))
        meters_per_deg_lat = 111220.0
        meters_per_deg_lon = max(111320.0 * math.cos(mean_lat_rad), 1e-3)

        half_rows = max(0, int(round(window_radius_m / max(scale_y * meters_per_deg_lat, 1e-6))))
        half_cols = max(0, int(round(window_radius_m / max(scale_x * meters_per_deg_lon, 1e-6))))

        center_cols = np.clip(np.floor((q_lons - min_lon) / scale_x).astype(np.int32), 0, w - 1)
        center_rows = np.clip(np.floor((max_lat - q_lats) / scale_y).astype(np.int32), 0, h - 1)

        r0 = np.clip(center_rows - half_rows, 0, h - 1)
        r1 = np.clip(center_rows + half_rows + 1, 1, h)
        c0 = np.clip(center_cols - half_cols, 0, w - 1)
        c1 = np.clip(center_cols + half_cols + 1, 1, w)

        valid_counts = cls._box_sum_2d(arr > 0, r0, r1, c0, c1)
        m = len(in_idxs)
        wooded_counts = np.zeros(m, dtype=np.int32)
        eta_weighted_sum = np.zeros(m, dtype=np.float64)
        best_counts = np.full(m, -1, dtype=np.int32)
        best_codes = np.zeros(m, dtype=np.int32)

        unique_codes = [int(c) for c in np.unique(arr) if int(c) > 0]
        for code in unique_codes:
            meta = WORLDCOVER_CLASSES.get(
                code,
                {"key": f"class_{code}", "eta_roughness": float(default_off_trail_eta), "is_wooded": False},
            )
            cnts = cls._box_sum_2d(arr == code, r0, r1, c0, c1)
            if bool(meta["is_wooded"]):
                wooded_counts += cnts
            eta_weighted_sum += cnts.astype(np.float64) * float(meta["eta_roughness"])

            better = cnts > best_counts
            best_counts[better] = cnts[better]
            best_codes[better] = code

        has_valid = valid_counts > 0
        if np.any(has_valid):
            denom = valid_counts[has_valid].astype(np.float64)
            valid_global_idxs = in_idxs[has_valid]
            forest_densities[valid_global_idxs] = np.round(wooded_counts[has_valid] / denom, 4)
            local_etas[valid_global_idxs] = np.round(np.maximum(1.0, eta_weighted_sum[has_valid] / denom), 4)

            code_to_key = {k: str(v["key"]) for k, v in WORLDCOVER_CLASSES.items()}
            for local_pos, global_pos in zip(np.flatnonzero(has_valid), valid_global_idxs):
                c_val = int(best_codes[local_pos])
                landcover_keys[int(global_pos)] = code_to_key.get(c_val, f"class_{c_val}")

        return forest_densities, local_etas, landcover_keys

    def _integrate_landcover_layer(
        self,
        G: nx.DiGraph,
        landcover_raster_path: str,
        off_trail_friction: float = 4.0,
        window_radius_m: float = 50.0,
        max_off_path_forest_density: float = MAX_OFF_PATH_QUAD_FOREST_DENSITY,
    ) -> Dict[str, Any]:
        """
        Integruje satelitarną warstwę pokrycia i zalesienia terenu (ESA WorldCover 10m) z grafem:
        1. Wylicza dla każdego węzła: forest_density [0..1], landcover oraz eta_roughness (używane m.in. przez POD w SearchManager).
        2. Aktualizuje krawędzie o średnie forest_density i landcover, a dla krawędzi pozaszlakowych
           przelicza realistyczne eta_roughness, stałą czasową edge_time_constant_min oraz quad_accessible
           (blokując wjazd quada poza szlakiem w gęsty las i zarośla).
        """
        print(f"[*] Integracja satelitarnej warstwy pokrycia i zalesienia terenu z pliku: {landcover_raster_path}...")
        node_ids = list(G.nodes())
        if not node_ids:
            return {"mean_forest_density": 0.0, "wooded_nodes": 0, "open_nodes": 0, "quad_edges": 0}

        lons = np.array([float(G.nodes[nid]["x"]) for nid in node_ids], dtype=np.float64)
        lats = np.array([float(G.nodes[nid]["y"]) for nid in node_ids], dtype=np.float64)
        default_eta = round(max(1.0, 0.67 * float(off_trail_friction)), 4)

        f_dens, loc_etas, lc_keys = self._sample_landcover_windows(
            lons=lons,
            lats=lats,
            landcover_raster_path=landcover_raster_path,
            window_radius_m=window_radius_m,
            default_off_trail_eta=default_eta,
        )

        raw_local_eta_by_node: Dict[str, float] = {}
        wooded_nodes = 0
        open_nodes = 0

        for idx_n, nid in enumerate(node_ids):
            ndata = G.nodes[nid]
            fd_val = float(f_dens[idx_n])
            eta_loc = float(loc_etas[idx_n])
            lc_val = lc_keys[idx_n]
            raw_local_eta_by_node[nid] = eta_loc

            ndata["forest_density"] = fd_val
            if ndata.get("node_type") == "water":
                ndata["landcover"] = "water"
            elif lc_val != "unknown":
                ndata["landcover"] = lc_val

            # Na przecince szlaku / moście widoczność z powietrza/patrolu jest wyższa niż w gęstwinie poza szlakiem
            if ndata.get("on_path"):
                ndata["eta_roughness"] = round(max(1.0, 1.0 + 0.35 * (eta_loc - 1.0)), 4)
            else:
                ndata["eta_roughness"] = eta_loc

            if fd_val >= 0.5:
                wooded_nodes += 1
            elif lc_val in ("grassland", "cropland", "built_up", "bare"):
                open_nodes += 1

        quad_edges = 0
        for u_id, v_id, edata in G.edges(data=True):
            u_node = G.nodes[u_id]
            v_node = G.nodes[v_id]
            u_fd = float(u_node.get("forest_density", 0.0))
            v_fd = float(v_node.get("forest_density", 0.0))
            edge_fd = round(0.5 * (u_fd + v_fd), 4)
            edata["forest_density"] = edge_fd

            etype = str(edata.get("edge_type", "terrain"))
            on_p = bool(edata.get("on_path", False))
            is_str = bool(edata.get("is_stream", False))

            if etype in ("river", "water_body", "stream"):
                edata["landcover"] = "water"
            else:
                edata["landcover"] = str(v_node.get("landcover", u_node.get("landcover", "unknown")))

            if not on_p and etype not in ("river", "water_body"):
                edge_eta = round(0.5 * (raw_local_eta_by_node[u_id] + raw_local_eta_by_node[v_id]), 4)
                if is_str:
                    edge_eta = max(edge_eta, 2.80)
                edata["eta_roughness"] = edge_eta
                edata["edge_time_constant_min"] = self._compute_edge_time_constant_min(
                    dist_2d=float(edata["distance_2d"]),
                    dist_3d=float(edata["distance_3d"]),
                    dz=float(edata["elevation_change"]),
                    on_path=False,
                    eta_roughness=edge_eta,
                )

            qa = self._compute_quad_accessible(
                on_path=on_p,
                edge_type=etype,
                slope_degrees=float(edata["slope_degrees"]),
                is_stream=is_str,
                forest_density=edge_fd,
                max_off_path_forest_density=max_off_path_forest_density,
            )
            edata["quad_accessible"] = qa
            if qa:
                quad_edges += 1

        mean_fd = round(float(np.mean(f_dens)), 4)
        G.graph["has_landcover"] = True
        G.graph["mean_forest_density"] = mean_fd
        print(
            f"    -> Zintegrowano pokrycie terenu (okno ±{window_radius_m:.0f} m): średnie zalesienie = {mean_fd * 100.0:.1f}%, "
            f"węzły zalesione = {wooded_nodes:,}, polany/otwarte = {open_nodes:,}, "
            f"krawędzie przejezdne dla quada = {quad_edges:,}."
        )
        return {
            "mean_forest_density": mean_fd,
            "wooded_nodes": wooded_nodes,
            "open_nodes": open_nodes,
            "quad_edges": quad_edges,
        }

    @staticmethod
    def _prune_disconnected_quad_edges(G: nx.DiGraph) -> int:
        """
        Ustawia quad_accessible = False na wszystkich krawędziach niepołączonych z główną
        siecią szlaków (na której leżą bazy GOPR). Eliminuje odcięte w środku lasu lub za rzeką
        "wyspy" płaskiego terenu, do których żaden quad fizycznie nie ma jak dojechać.
        Zwraca liczbę wyłączonych krawędzi.
        """
        on_path_nodes = [nid for nid, nd in G.nodes(data=True) if nd.get("on_path")]
        if not on_path_nodes:
            out_q = {u_id for u_id, _, ed in G.edges(data=True) if ed.get("quad_accessible")}
            in_q = {v_id for _, v_id, ed in G.edges(data=True) if ed.get("quad_accessible")}
            valid_local = out_q & in_q
            for nid, ndata in G.nodes(data=True):
                ndata["quad_accessible"] = nid in valid_local
            return 0

        on_path_set = set(on_path_nodes)
        visited: set = set()
        best_component: set = set()
        best_trail_count = -1

        for start_node in on_path_nodes:
            if start_node in visited:
                continue
            comp: set = {start_node}
            visited.add(start_node)
            queue: deque = deque([start_node])
            trail_count = 1

            while queue:
                curr = queue.popleft()
                for _, succ, edata in G.out_edges(curr, data=True):
                    if succ not in visited and edata.get("quad_accessible"):
                        visited.add(succ)
                        comp.add(succ)
                        if succ in on_path_set:
                            trail_count += 1
                        queue.append(succ)
                for pred, _, edata in G.in_edges(curr, data=True):
                    if pred not in visited and edata.get("quad_accessible"):
                        visited.add(pred)
                        comp.add(pred)
                        if pred in on_path_set:
                            trail_count += 1
                        queue.append(pred)

            if trail_count > best_trail_count or (
                trail_count == best_trail_count and len(comp) > len(best_component)
            ):
                best_trail_count = trail_count
                best_component = comp

        seed_trail_nodes = [n for n in best_component if n in on_path_set]
        fwd_reachable: set = set(seed_trail_nodes)
        q_fwd: deque = deque(seed_trail_nodes)
        while q_fwd:
            curr = q_fwd.popleft()
            for _, succ, edata in G.out_edges(curr, data=True):
                if succ not in fwd_reachable and edata.get("quad_accessible"):
                    fwd_reachable.add(succ)
                    q_fwd.append(succ)

        bwd_reachable: set = set(seed_trail_nodes)
        q_bwd: deque = deque(seed_trail_nodes)
        while q_bwd:
            curr = q_bwd.popleft()
            for pred, _, edata in G.in_edges(curr, data=True):
                if pred not in bwd_reachable and edata.get("quad_accessible"):
                    bwd_reachable.add(pred)
                    q_bwd.append(pred)

        valid_quad_nodes = fwd_reachable & bwd_reachable
        pruned_edges = 0
        for u_id, v_id, edata in G.edges(data=True):
            if edata.get("quad_accessible") and (u_id not in valid_quad_nodes or v_id not in valid_quad_nodes):
                edata["quad_accessible"] = False
                pruned_edges += 1

        for nid, ndata in G.nodes(data=True):
            ndata["quad_accessible"] = nid in valid_quad_nodes

        G.graph["quad_single_component"] = True
        if pruned_edges > 0:
            print(
                f"    -> Filtr spójności dróg quadowych z siecią szlaków/baz: wyłączono {pruned_edges:,} "
                f"odizolowanych krawędzi ('wysp' bez dojazdu)."
            )
        return pruned_edges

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
        trail_simplify_tolerance: float = 15.0,
        max_trail_segment_meters: Optional[float] = None,
        filter_isolated_trails: bool = True,
        min_border_trail_meters: float = 500.0,
        water_path: Optional[str] = None,
        water_connect_k: int = 4,
        water_simplify_tolerance: float = 25.0,
        landcover_raster_path: Optional[str] = None,
        landcover_window_meters: float = 50.0,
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
                node_type="terrain",
                water_type="",
                is_stream=False,
                near_water=False,
                water_proximity=0.0,
                forest_density=0.0,
                landcover="unknown",
                eta_roughness=1.0,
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

                    seg_limit = max_trail_segment_meters if max_trail_segment_meters is not None else (step_meters * 1.5)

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
                        if isinstance(geom_obj, geom.LineString):
                            lines: List[geom.LineString] = [geom_obj]
                        elif isinstance(geom_obj, geom.MultiLineString):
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
                        terrain_kdtree = KDTree(terrain_coords_arr)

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
                                node_type="trail",
                                water_type="",
                                is_stream=False,
                                near_water=False,
                                water_proximity=0.0,
                                forest_density=0.0,
                                landcover="unknown",
                                eta_roughness=1.0,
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
                        raw_conn_dists, raw_conn_idxs = terrain_kdtree.query(trail_xy, k=k_eff)
                        conn_dists = np.asarray(raw_conn_dists, dtype=np.float64).reshape(-1, k_eff)
                        conn_idxs = np.asarray(raw_conn_idxs, dtype=np.intp).reshape(-1, k_eff)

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

        # Integracja rzek, potoków, zbiorników wodnych, mostów oraz atrybutów bliskości wody
        water_stats = None
        if water_path and Path(water_path).is_file() and terrain_node_ids:
            t_coords_arr = np.asarray(terrain_coords_list, dtype=np.float64)
            t_zs_arr = np.asarray(terrain_zs_list, dtype=np.float64)
            w_min_xm, w_min_ym = float(t_coords_arr[:, 0].min()), float(t_coords_arr[:, 1].min())
            w_max_xm, w_max_ym = float(t_coords_arr[:, 0].max()), float(t_coords_arr[:, 1].max())
            w_bbox = geom.box(w_min_xm, w_min_ym, w_max_xm, w_max_ym)
            w_kdtree = KDTree(t_coords_arr)
            water_stats = self._integrate_water_layer(
                G=G,
                water_path=water_path,
                terrain_node_ids=terrain_node_ids,
                terrain_coords_arr=t_coords_arr,
                terrain_zs_arr=t_zs_arr,
                terrain_kdtree=w_kdtree,
                grid_bbox=w_bbox,
                step_meters=step_meters,
                off_trail_friction=off_trail_friction,
                trail_friction=trail_friction,
                dem_raster_path=dem_raster_path,
                water_connect_k=water_connect_k,
                trail_connect_k=trail_connect_k,
                water_simplify_tolerance=water_simplify_tolerance,
            )

        landcover_stats = None
        if landcover_raster_path and Path(landcover_raster_path).is_file():
            landcover_stats = self._integrate_landcover_layer(
                G=G,
                landcover_raster_path=landcover_raster_path,
                off_trail_friction=off_trail_friction,
                window_radius_m=landcover_window_meters,
            )

        pruned_quad_edges = self._prune_disconnected_quad_edges(G)
        G.graph["pruned_quad_island_edges"] = int(pruned_quad_edges)

        G.graph["trail_connect_k"] = int(trail_connect_k)
        G.graph["water_connect_k"] = int(water_connect_k)
        G.graph["trail_integration_mode"] = "exact_nodes"

        print(f" -> Utworzono graf: {G.number_of_nodes():,} węzłów oraz {G.number_of_edges():,} krawędzi.")
        print(f"    * Węzły siatki terenu:                {len(terrain_node_ids):,}")
        if trails_path and Path(trails_path).is_file():
            print(f"    * Węzły szlaków (oryginalne pozycje): {trail_nodes_count:,}")
            print(f"    * Krawędzie szlaków (opór {trail_friction}x):      {trail_edges_count:,}")
        if water_stats is not None:
            print(
                f"    * Węzły wodne i mostowe:              potoki={water_stats['stream_nodes']:,}, "
                f"rzeki={water_stats['river_nodes']:,}, zbiorniki={water_stats['water_body_nodes']:,}, "
                f"mosty={water_stats['bridge_nodes']:,}"
            )
            print(
                f"    * Krawędzie wodne i mostowe:          potoki={water_stats['stream_edges']:,}, "
                f"rzeki={water_stats['river_edges']:,}, zbiorniki={water_stats['water_body_edges']:,}, "
                f"mosty={water_stats['bridge_edges']:,}"
            )
        if landcover_stats is not None:
            print(
                f"    * Pokrycie terenu (WorldCover 10m):   zalesienie={landcover_stats['mean_forest_density'] * 100.0:.1f}%, "
                f"las/zarośla={landcover_stats['wooded_nodes']:,}, polany/otwarte={landcover_stats['open_nodes']:,}"
            )

        return G

    @staticmethod
    def save_pickle(G: nx.DiGraph, path: Union[str, Path]) -> None:
        """Zapisuje graf do pliku binarnego .pkl (pickle) z najwyższym protokołem."""
        out_file = Path(path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        with open(out_file, "wb") as f:
            pickle.dump(G, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"[*] Graf pomyślnie zapisany w pliku binarnym (pickle): {out_file}")

    @staticmethod
    def load_pickle(path: Union[str, Path]) -> nx.DiGraph:
        """Wczytuje graf bezpośrednio z pliku binarnego .pkl (pickle)."""
        in_file = Path(path)
        if not in_file.is_file():
            raise FileNotFoundError(f"Nie odnaleziono pliku grafu (pickle): {in_file}")

        with open(in_file, "rb") as f:
            G = pickle.load(f)

        if not isinstance(G, nx.DiGraph):
            raise TypeError(
                f"Obiekt wczytany z pliku {in_file} nie jest grafem nx.DiGraph (otrzymano: {type(G).__name__})."
            )

        trail_nodes = sum(1 for _, d in G.nodes(data=True) if d.get("node_type") == "trail" or d.get("on_path"))
        water_nodes = sum(1 for _, d in G.nodes(data=True) if d.get("node_type") == "water")
        trail_edges = sum(1 for _, _, d in G.edges(data=True) if d.get("edge_type") == "trail")
        water_edges = sum(1 for _, _, d in G.edges(data=True) if d.get("edge_type") in ("stream", "river", "water_body"))
        connector_edges = sum(1 for _, _, d in G.edges(data=True) if d.get("edge_type") == "connector")
        print(
            f"[*] Wczytano graf (pickle): {G.number_of_nodes():,} węzłów (szlaki: {trail_nodes:,}, wody: {water_nodes:,}), "
            f"{G.number_of_edges():,} krawędzi (szlaki: {trail_edges:,}, wody: {water_edges:,}, łączniki: {connector_edges:,}) z: {in_file}"
        )
        return G

    def save_graph(self, G: nx.DiGraph, output_path: str):
        """
        Zapisuje graf do uniwersalnego formatu GraphML.
        Zapewnia zgodność ze specyfikacją GraphML (zamiana typów złożonych na ciągi tekstowe).
        """
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)

        orig_graph_attrs = dict(G.graph)
        try:
            for k, v in list(G.graph.items()):
                if isinstance(v, (list, tuple, dict)):
                    G.graph[k] = json.dumps(v)
                elif not isinstance(v, (int, float, str, bool)):
                    G.graph[k] = str(v)

            nx.write_graphml(G, str(out_file))
        finally:
            G.graph.clear()
            G.graph.update(orig_graph_attrs)

        print(f"[*] Graf pomyślnie zapisany w pliku: {out_file}")

    def load_graph(self, input_path: str) -> nx.DiGraph:
        """Wczytuje graf z formatu GraphML (lub .pkl) i zapewnia właściwe typy liczbowe i logiczne atrybutów."""
        in_file = Path(input_path)
        if not in_file.is_file():
            raise FileNotFoundError(f"Nie odnaleziono pliku grafu: {in_file}")

        if in_file.suffix.lower() in (".pkl", ".pickle"):
            return self.load_pickle(in_file)

        G = nx.read_graphml(str(in_file))

        def _parse_bool(val: Any, default: bool = False) -> bool:
            if val is None:
                return default
            if isinstance(val, bool):
                return val
            if isinstance(val, str):
                return val.lower() in ("true", "1")
            return bool(val)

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
            data["on_path"] = _parse_bool(data.get("on_path", data.get("is_trail", False)), False)
            if "node_type" not in data:
                data["node_type"] = "trail" if data["on_path"] else "terrain"
            data["water_type"] = str(data.get("water_type", ""))
            data["is_stream"] = _parse_bool(data.get("is_stream", False), False)
            data["near_water"] = _parse_bool(data.get("near_water", False), False)
            data["water_proximity"] = float(data.get("water_proximity", 0.0))
            data["forest_density"] = float(data.get("forest_density", 0.0))
            data["landcover"] = str(data.get("landcover", "unknown"))
            data["eta_roughness"] = max(1.0, float(data.get("eta_roughness", 1.0)))

        for u, v, data in G.edges(data=True):
            data["distance_2d"] = float(data.get("distance_2d", 0.0))
            data["distance_3d"] = float(data.get("distance_3d", 0.0))
            data["elevation_change"] = float(data.get("elevation_change", 0.0))
            data["slope_degrees"] = float(data.get("slope_degrees", 0.0))
            data["on_path"] = _parse_bool(data.get("on_path", data.get("is_trail", False)), False)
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
            data["is_stream"] = _parse_bool(data.get("is_stream", False), False)
            data["near_water"] = _parse_bool(data.get("near_water", False), False)
            data["water_proximity"] = float(data.get("water_proximity", 0.0))
            data["forest_density"] = float(data.get("forest_density", 0.0))
            data["landcover"] = str(data.get("landcover", "unknown"))
            if "quad_accessible" in data:
                data["quad_accessible"] = _parse_bool(data["quad_accessible"], False)
            else:
                data["quad_accessible"] = self._compute_quad_accessible(
                    on_path=data["on_path"],
                    edge_type=str(data["edge_type"]),
                    slope_degrees=data["slope_degrees"],
                    is_stream=data["is_stream"],
                    forest_density=data["forest_density"],
                )

        out_quad_nodes = {u for u, _, d in G.edges(data=True) if d.get("quad_accessible")}
        in_quad_nodes = {v for _, v, d in G.edges(data=True) if d.get("quad_accessible")}
        valid_quad_nodes = out_quad_nodes & in_quad_nodes
        for node_id, ndata in G.nodes(data=True):
            if "quad_accessible" in ndata:
                ndata["quad_accessible"] = _parse_bool(ndata["quad_accessible"], False)
            else:
                ndata["quad_accessible"] = node_id in valid_quad_nodes

        if "step_meters" in G.graph:
            try:
                G.graph["step_meters"] = float(G.graph["step_meters"])
            except (ValueError, TypeError):
                pass
        if "quad_single_component" in G.graph:
            G.graph["quad_single_component"] = _parse_bool(G.graph["quad_single_component"], False)

        trail_nodes = sum(1 for _, d in G.nodes(data=True) if d.get("node_type") == "trail" or d.get("on_path"))
        water_nodes = sum(1 for _, d in G.nodes(data=True) if d.get("node_type") == "water")
        trail_edges = sum(1 for _, _, d in G.edges(data=True) if d.get("edge_type") == "trail")
        water_edges = sum(1 for _, _, d in G.edges(data=True) if d.get("edge_type") in ("stream", "river", "water_body"))
        connector_edges = sum(1 for _, _, d in G.edges(data=True) if d.get("edge_type") == "connector")
        print(
            f"[*] Wczytano graf: {G.number_of_nodes():,} węzłów (szlaki: {trail_nodes:,}, wody: {water_nodes:,}), "
            f"{G.number_of_edges():,} krawędzi (szlaki: {trail_edges:,}, wody: {water_edges:,}, łączniki: {connector_edges:,}) z: {in_file}"
        )
        return G
