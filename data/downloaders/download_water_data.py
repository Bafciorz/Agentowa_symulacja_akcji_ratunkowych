#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Skrypt pobierający sieć hydrograficzną (rzeki, potoki górskie, zbiorniki wodne oraz mosty/brody)
z OpenStreetMap (OSM) dla Rejonu Operacyjnego GOPR.
Lokalizacja: data/downloaders/download_water_data.py
Uruchomienie:
    python data/downloaders/download_water_data.py
"""

import sys
import time
import argparse
from pathlib import Path
from typing import List, Dict, Any

# Dołączenie głównego folderu projektu do sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import requests
import geopandas as gpd
from shapely.geometry import LineString, Polygon, Point

from data.downloaders.terrain_downloader import PRESETS

# Lista globalnych serwerów Overpass API z pełną bazą Polski
OVERPASS_ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://lz4.overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter"
]


class WaterDownloader:
    """
    Klasa odpowiedzialna za:
    - Pobieranie z OpenStreetMap:
        * rzek (waterway=river/canal) -> nieprzekraczalne bariery poza mostami,
        * potoków i strumieni górskich (waterway=stream/brook/ditch/drain) -> cieki spływowe (is_stream),
        * zbiorników wodnych i szerokich koryt (natural=water, waterway=riverbank, landuse=reservoir),
        * mostów, kładek i brodów (bridge=*, ford=yes).
    - Odporność na błędy serwerów Overpass API (rotacja serwerów, fallback na 4 sektory).
    - Transformację geometrii do układu metrycznego EPSG:2180 (PUWG 1992).
    - Zapis do pliku GeoJSON.
    """

    def __init__(self, metric_crs: str = "EPSG:2180"):
        self.metric_crs = metric_crs

    def _query_overpass(self, query: str, max_retries: int = 2, timeout: int = 90) -> Dict[str, Any]:
        """Wysyła zapytanie Overpass QL z rotacją serwerów i obsługą ponawiania."""
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:120.0) Gecko/20100101 Firefox/120.0",
            "Referer": "https://overpass-turbo.eu/",
            "Accept": "*/*"
        }

        last_error = None
        for endpoint in OVERPASS_ENDPOINTS:
            server_name = endpoint.split("/")[2]
            for attempt in range(1, max_retries + 1):
                try:
                    print(f"[*] Zapytanie do serwera {server_name} (próba {attempt}/{max_retries}, timeout {timeout}s)...")
                    resp = requests.post(
                        endpoint,
                        data={"data": query},
                        headers=headers,
                        timeout=timeout
                    )
                    if resp.status_code == 200:
                        data = resp.json()
                        elements = data.get("elements", [])
                        if len(elements) > 0:
                            return data
                        else:
                            print(f"    [!] Serwer {server_name} zwrócił 0 obiektów. Sprawdzam kolejny serwer...")
                            break
                    elif resp.status_code in [429, 502, 504]:
                        print(f"    [!] Serwer {server_name} zajęty (kod {resp.status_code}). Czekam...")
                        time.sleep(3.0 * attempt)
                    else:
                        print(f"    [!] Serwer {server_name} zwrócił kod: {resp.status_code}")
                        break
                except Exception as ex:
                    last_error = ex
                    print(f"    [!] Błąd połączenia z {server_name}: {ex}")
                    time.sleep(2.0)

            print("[*] Przełączanie na kolejny serwer Overpass...")

        raise RuntimeError(f"Wszystkie serwery Overpass API nie zwróciły danych. Ostatni błąd: {last_error}")

    @staticmethod
    def _build_overpass_ql(min_lat: float, min_lon: float, max_lat: float, max_lon: float) -> str:
        bbox = f"{min_lat},{min_lon},{max_lat},{max_lon}"
        return f"""[out:json][timeout:90];
(
  way["waterway"~"^(river|canal|stream|brook|ditch|drain|riverbank)$"]({bbox});
  way["natural"="water"]({bbox});
  relation["natural"="water"]({bbox});
  way["landuse"="reservoir"]({bbox});
  way["bridge"~"^(yes|viaduct|boardwalk|suspension|cantilever)$"]["highway"]({bbox});
  way["ford"="yes"]({bbox});
  node["ford"="yes"]({bbox});
);
out geom;"""

    def download_water_features(
        self,
        min_lon: float,
        min_lat: float,
        max_lon: float,
        max_lat: float
    ) -> gpd.GeoDataFrame:
        """Pobiera rzeki, potoki, zbiorniki wodne i mosty/brody dla wskazanego obszaru BBox."""
        print("[*] Pobieranie sieci rzecznej, potoków, zbiorników wodnych oraz mostów z OSM...")
        print(f"    Zakres BBox: lon [{min_lon:.4f}, {max_lon:.4f}], lat [{min_lat:.4f}, {max_lat:.4f}]")

        all_records: List[Dict[str, Any]] = []
        seen_keys = set()

        def parse_elements(elements: List[Dict[str, Any]]) -> int:
            added = 0
            for elem in elements:
                etype = elem.get("type")
                osm_id = elem.get("id")
                tags = elem.get("tags", {}) or {}

                # 1. Punktowe brody (node ford=yes)
                if etype == "node" and tags.get("ford") == "yes":
                    ukey = f"node/{osm_id}"
                    if ukey in seen_keys:
                        continue
                    lon, lat = elem.get("lon"), elem.get("lat")
                    if lon is not None and lat is not None:
                        seen_keys.add(ukey)
                        all_records.append({
                            "osm_id": ukey,
                            "category": "bridge",
                            "waterway": "",
                            "natural": "",
                            "bridge": "ford",
                            "highway": str(tags.get("highway", "")),
                            "name": str(tags.get("name", "")),
                            "geometry": Point(float(lon), float(lat))
                        })
                        added += 1
                    continue

                # 2. Obiekty liniowe i poligonowe (way)
                if etype == "way" and "geometry" in elem:
                    ukey = f"way/{osm_id}"
                    if ukey in seen_keys:
                        continue
                    pts = elem["geometry"]
                    if len(pts) < 2:
                        continue
                    coords = [(float(pt["lon"]), float(pt["lat"])) for pt in pts]

                    waterway = str(tags.get("waterway", ""))
                    natural = str(tags.get("natural", ""))
                    landuse = str(tags.get("landuse", ""))
                    bridge_val = str(tags.get("bridge", ""))
                    ford_val = str(tags.get("ford", ""))
                    highway = str(tags.get("highway", ""))
                    name = str(tags.get("name", ""))

                    # Klasyfikacja obiektu
                    if bridge_val or ford_val == "yes":
                        category = "bridge"
                        geom_obj = LineString(coords)
                    elif natural == "water" or landuse == "reservoir" or waterway == "riverbank":
                        category = "water_body"
                        if len(coords) >= 4 and coords[0] == coords[-1]:
                            poly = Polygon(coords)
                            geom_obj = poly if poly.is_valid and poly.area > 0 else LineString(coords)
                        else:
                            geom_obj = LineString(coords)
                    elif waterway in ("river", "canal"):
                        category = "river"
                        geom_obj = LineString(coords)
                    elif waterway in ("stream", "brook", "ditch", "drain"):
                        category = "stream"
                        geom_obj = LineString(coords)
                    else:
                        continue

                    seen_keys.add(ukey)
                    all_records.append({
                        "osm_id": ukey,
                        "category": category,
                        "waterway": waterway,
                        "natural": natural or landuse,
                        "bridge": bridge_val if bridge_val else ("ford" if ford_val == "yes" else ""),
                        "highway": highway,
                        "name": name,
                        "geometry": geom_obj
                    })
                    added += 1

                # 3. Relacje zbiorników wodnych (relation natural=water)
                elif etype == "relation" and tags.get("natural") == "water":
                    members = elem.get("members", [])
                    for m_idx, member in enumerate(members):
                        if member.get("type") == "way" and member.get("role", "outer") in ("outer", "") and "geometry" in member:
                            pts = member["geometry"]
                            if len(pts) < 4:
                                continue
                            ukey = f"rel/{osm_id}/{member.get('ref', m_idx)}"
                            if ukey in seen_keys:
                                continue
                            coords = [(float(pt["lon"]), float(pt["lat"])) for pt in pts]
                            if coords[0] == coords[-1]:
                                poly = Polygon(coords)
                                geom_obj = poly if poly.is_valid and poly.area > 0 else LineString(coords)
                            else:
                                geom_obj = LineString(coords)

                            seen_keys.add(ukey)
                            all_records.append({
                                "osm_id": ukey,
                                "category": "water_body",
                                "waterway": "",
                                "natural": "water",
                                "bridge": "",
                                "highway": "",
                                "name": str(tags.get("name", "")),
                                "geometry": geom_obj
                            })
                            added += 1

            return added

        try:
            print("[*] Próba pobrania całościowego obszaru jednym zapytaniem...")
            full_ql = self._build_overpass_ql(min_lat, min_lon, max_lat, max_lon)
            data = self._query_overpass(full_ql, max_retries=2, timeout=90)
            added = parse_elements(data.get("elements", []))
            print(f"[+] Pobrano pomyślnie cały obszar! Pozyskano {added:,} obiektów wodnych i mostowych.")
        except Exception as ex:
            print(f"[!] Zapytanie całościowe nie powiodło się ({ex}). Przełączam na podział na 4 sektory...")
            mid_lon = (min_lon + max_lon) / 2.0
            mid_lat = (min_lat + max_lat) / 2.0
            tiles = [
                (min_lon, min_lat, mid_lon, mid_lat, "SW (Rabka-Zdrój / Nowy Targ)"),
                (mid_lon, min_lat, max_lon, mid_lat, "SE (Ochotnica / Lubań / Krościenko)"),
                (min_lon, mid_lat, mid_lon, max_lat, "NW (Mszana Dolna / Poręba Wielka)"),
                (mid_lon, mid_lat, max_lon, max_lat, "NE (Kamienica / Szczawa / Gorc)")
            ]
            for t_min_lon, t_min_lat, t_max_lon, t_max_lat, tile_name in tiles:
                print(f"\n[*] Sektor: {tile_name}")
                tile_ql = self._build_overpass_ql(t_min_lat, t_min_lon, t_max_lat, t_max_lon)
                try:
                    data = self._query_overpass(tile_ql, max_retries=2, timeout=60)
                    added = parse_elements(data.get("elements", []))
                    print(f"    -> Dodano {added:,} obiektów z sektora {tile_name}.")
                except Exception as ex_tile:
                    print(f"    [!] Błąd sektora {tile_name}: {ex_tile}")

        if not all_records:
            print("[!] Nie znaleziono żadnych obiektów wodnych.")
            return gpd.GeoDataFrame(
                columns=["osm_id", "category", "waterway", "natural", "bridge", "highway", "name", "length", "area", "geometry"],
                crs=self.metric_crs
            )

        gdf_wgs84 = gpd.GeoDataFrame(all_records, crs="EPSG:4326")
        print(f"\n[*] Łącznie pozyskano {len(gdf_wgs84):,} obiektów hydrograficznych i przeprawowych.")
        print(f"[*] Reprojekcja geometrii do układu metrycznego: {self.metric_crs}...")
        gdf_metric = gdf_wgs84.to_crs(self.metric_crs)
        gdf_metric["length"] = gdf_metric.geometry.length.round(2)
        gdf_metric["area"] = gdf_metric.geometry.area.round(2)
        return gdf_metric

    def save_water_geojson(self, gdf: gpd.GeoDataFrame, output_path: str):
        """Zapisuje GeoDataFrame wód i mostów do pliku GeoJSON."""
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        gdf.to_file(str(out_file), driver="GeoJSON")
        print(f"[+] Dane hydrograficzne zapisane pomyślnie w pliku: {out_file}")


def main():
    parser = argparse.ArgumentParser(
        description="Pobieranie rzek, potoków, zbiorników wodnych i mostów z OSM dla GOPR."
    )
    parser.add_argument(
        "--preset",
        type=str,
        default="gopr-gorce",
        choices=["gopr-gorce"],
        help="Profil obszaru operacyjnego (domyślnie: 'gopr-gorce')"
    )
    parser.add_argument(
        "--bbox",
        nargs=4,
        type=float,
        metavar=("MIN_LON", "MIN_LAT", "MAX_LON", "MAX_LAT"),
        default=None,
        help="Opcjonalny własny zakres BBox: min_lon min_lat max_lon max_lat"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Ścieżka do pliku wyjściowego GeoJSON (domyślnie: data/water/gorce_water.geojson)"
    )

    args = parser.parse_args()

    output_path = Path(args.output) if args.output else PROJECT_ROOT / "data" / "water" / "gorce_water.geojson"
    area_display = "Rejon Operacyjny Grupy Podhalańskiej GOPR - Gorce" if not args.bbox else f"Własny BBox {args.bbox}"

    print("=" * 80)
    print(" POBIERANIE RZEK, POTOKÓW, ZBIORNIKÓW WODNYCH I MOSTÓW (OVERPASS / OSM)")
    print("=" * 80)
    print(f" Obszar:           {area_display}")
    print(f" Plik docelowy:    {output_path}")
    print(" Układ metryczny:  EPSG:2180 (PUWG 1992)")
    print("=" * 80)

    if args.bbox:
        min_lon, min_lat, max_lon, max_lat = args.bbox
    else:
        cfg = PRESETS[args.preset]
        min_lon, min_lat, max_lon, max_lat = cfg["min_lon"], cfg["min_lat"], cfg["max_lon"], cfg["max_lat"]

    downloader = WaterDownloader(metric_crs="EPSG:2180")
    water_gdf = downloader.download_water_features(
        min_lon=min_lon,
        min_lat=min_lat,
        max_lon=max_lon,
        max_lat=max_lat
    )

    downloader.save_water_geojson(water_gdf, str(output_path))

    print("\n" + "=" * 80)
    print(" PODSUMOWANIE POBRANYCH DANYCH WODNYCH:")
    print(f" - Łączna liczba obiektów:   {len(water_gdf):,}")
    if not water_gdf.empty and "category" in water_gdf.columns:
        for cat, grp in water_gdf.groupby("category"):
            tot_km = grp["length"].sum() / 1000.0
            print(f"    * {cat:14s}: {len(grp):5,} obiektów (długość/obwód: {tot_km:7.2f} km)")
    print("=" * 80)
    print(" Następny krok: Zbuduj graf terenu ze szlakami i wodami:")
    print(" -> python data/mappers/build_terrain_graph.py")
    print("=" * 80)


if __name__ == "__main__":
    main()
