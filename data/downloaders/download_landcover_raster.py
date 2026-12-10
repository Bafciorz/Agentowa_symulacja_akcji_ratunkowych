#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Automatyczny skrypt pobierający satelitarną mapę pokrycia i zagęszczenia terenu
ESA WorldCover 10m v200 (Sentinel-1 / Sentinel-2) z publicznego repozytorium AWS Open Data.

Wykorzystuje format Cloud-Optimized GeoTIFF (COG) oraz zapytania HTTP Range, aby pobrać
wyłącznie wycinek Rejonu Operacyjnego GOPR - Gorce (~4-8 MB zamiast pełnych kafelków >120 MB)
i zapisać zoptymalizowany raster GeoTIFF do: data/dem/gorce_worldcover.tif.

Lokalizacja: data/downloaders/download_landcover_raster.py
Uruchomienie:
    python data/downloaders/download_landcover_raster.py
    python data/downloaders/download_landcover_raster.py --preset gopr-gorce --margin 0.05
"""

import argparse
import math
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import rasterio  # type: ignore[import-not-found, import-untyped]
    from rasterio.merge import merge as rio_merge  # type: ignore[import-not-found, import-untyped]
    from rasterio.transform import from_bounds as rio_from_bounds  # type: ignore[import-not-found, import-untyped]
    from rasterio.windows import from_bounds as rio_window_from_bounds  # type: ignore[import-not-found, import-untyped]
except ImportError:
    rasterio = None
    rio_merge = None
    rio_from_bounds = None
    rio_window_from_bounds = None

try:
    from PIL import Image, TiffImagePlugin, TiffTags
    Image.MAX_IMAGE_PIXELS = None
except ImportError:
    Image = None  # type: ignore[assignment]
    TiffImagePlugin = None  # type: ignore[assignment]
    TiffTags = None  # type: ignore[assignment]

# Dołączenie głównego folderu projektu do sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Domyślne profile obszarów (zgodne z terrain_downloader.py oraz download_dem_raster.py)
LANDCOVER_PRESETS: Dict[str, Dict[str, Any]] = {
    "gopr-gorce": {
        "name": "Rejon Operacyjny Grupy Podhalańskiej GOPR - Gorce",
        "min_lon": 19.85,
        "min_lat": 49.42,
        "max_lon": 20.55,
        "max_lat": 49.72,
    }
}

# Domyślny BBox Gorców z marginesem (identyczny jak GORCE_CROP_BOX w download_dem_raster.py)
GORCE_CROP_BBOX: Tuple[float, float, float, float] = (19.85, 49.42, 20.55, 49.72)

# Publiczny bucket AWS S3 Open Data dla ESA WorldCover 10m (brak kluczy API i limitów)
WORLDCOVER_S3_V200_TEMPLATE = (
    "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
    "ESA_WorldCover_10m_2021_v200_{tile_code}_Map.tif"
)
WORLDCOVER_S3_V100_TEMPLATE = (
    "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v100/2020/map/"
    "ESA_WorldCover_10m_2020_v100_{tile_code}_Map.tif"
)

# Słownik klas ESA WorldCover 10m wraz z interpretacją fizyczną dla symulacji GOPR / WiSAR
WORLDCOVER_CLASSES: Dict[int, Dict[str, Any]] = {
    10: {"key": "forest", "name_pl": "Las / zadrzewienie zwarte (Tree cover)", "eta_roughness": 2.70, "is_wooded": True},
    20: {"key": "shrub", "name_pl": "Gęste krzewy / młodniki / wiatrołomy (Shrubland)", "eta_roughness": 3.80, "is_wooded": True},
    30: {"key": "grassland", "name_pl": "Hale, polany górskie i łąki (Grassland)", "eta_roughness": 1.25, "is_wooded": False},
    40: {"key": "cropland", "name_pl": "Pola uprawne w dolinach (Cropland)", "eta_roughness": 1.35, "is_wooded": False},
    50: {"key": "built_up", "name_pl": "Zabudowa i infrastruktura (Built-up)", "eta_roughness": 1.05, "is_wooded": False},
    60: {"key": "bare", "name_pl": "Skały, gołoborza, żwirowiska (Bare / sparse)", "eta_roughness": 1.80, "is_wooded": False},
    70: {"key": "snow_ice", "name_pl": "Śnieg i lód (Snow and ice)", "eta_roughness": 2.50, "is_wooded": False},
    80: {"key": "water", "name_pl": "Wody otwarte (Permanent water)", "eta_roughness": 4.00, "is_wooded": False},
    90: {"key": "wetland", "name_pl": "Tereny podmokłe / młaki / torfowiska (Wetland)", "eta_roughness": 3.60, "is_wooded": False},
    95: {"key": "mangroves", "name_pl": "Namorzyny (Mangroves)", "eta_roughness": 4.00, "is_wooded": True},
    100: {"key": "moss_lichen", "name_pl": "Mchy i porosty wysokogórskie (Moss & lichen)", "eta_roughness": 1.50, "is_wooded": False},
}

USER_AGENT = "GOPR-Simulation-WorldCover/1.0"


class WorldCoverDownloader:
    """
    Pobieracz satelitarnej warstwy pokrycia i zagęszczenia terenu ESA WorldCover 10m (Sposób A).

    Obsługuje 3-poziomową strategię pobierania:
    1. Strumieniowe wycięcie okna BBox przez HTTP Range w rasterio/GDAL (/vsicurl/) - pobiera ~4-8 MB.
    2. Strumieniowe wycięcie kafelków COG przez HTTP Range w czystym Pythonie (struct + zlib) - pobiera ~4-8 MB bez rasterio.
    3. Fallback pełnego kafelka do cache_tiles/ i lokalne przycięcie (rasterio lub Pillow).
    """

    PIXEL_SCALE_DEG: float = 1.0 / 12000.0  # 10 m (~0.0000833333° w WGS84, 36000x36000 px na kafelek 3°x3°)

    @staticmethod
    def format_tile_code(lat_sw: int, lon_sw: int) -> str:
        """Formatuje kod kafelka 3°x3° ESA WorldCover, np. (48, 18) -> 'N48E018'."""
        ns = "N" if lat_sw >= 0 else "S"
        ew = "E" if lon_sw >= 0 else "W"
        return f"{ns}{abs(lat_sw):02d}{ew}{abs(lon_sw):03d}"

    @classmethod
    def get_tiles_for_bbox(
        cls,
        min_lon: float,
        min_lat: float,
        max_lon: float,
        max_lat: float,
    ) -> List[Dict[str, Any]]:
        """Wyznacza wszystkie kafelki 3°x3° ESA WorldCover pokrywające zadany Bounding Box WGS84."""
        if min_lon >= max_lon or min_lat >= max_lat:
            raise ValueError(
                f"Niepoprawny Bounding Box: ({min_lon}, {min_lat}, {max_lon}, {max_lat}). "
                "Wymagane: min_lon < max_lon oraz min_lat < max_lat."
            )

        eps = 1e-9
        lat_start = int(math.floor(min_lat / 3.0) * 3)
        lat_end = int(math.floor((max_lat - eps) / 3.0) * 3)
        lon_start = int(math.floor(min_lon / 3.0) * 3)
        lon_end = int(math.floor((max_lon - eps) / 3.0) * 3)

        tiles: List[Dict[str, Any]] = []
        for lat_sw in range(lat_start, lat_end + 1, 3):
            for lon_sw in range(lon_start, lon_end + 1, 3):
                code = cls.format_tile_code(lat_sw, lon_sw)
                tiles.append(
                    {
                        "tile_code": code,
                        "lat_sw": lat_sw,
                        "lon_sw": lon_sw,
                        "tile_bbox": (float(lon_sw), float(lat_sw), float(lon_sw + 3), float(lat_sw + 3)),
                        "url_v200": WORLDCOVER_S3_V200_TEMPLATE.format(tile_code=code),
                        "url_v100": WORLDCOVER_S3_V100_TEMPLATE.format(tile_code=code),
                        "filename": f"ESA_WorldCover_10m_2021_v200_{code}_Map.tif",
                    }
                )
        return tiles

    @staticmethod
    def _fetch_range_bytes(source: str, start: int, end_inclusive: int, timeout: int = 60) -> bytes:
        """Pobiera wskazany zakres bajtów [start, end_inclusive] z URL (HTTP Range) lub lokalnego pliku."""
        p = Path(source)
        if not source.startswith(("http://", "https://")) and p.is_file():
            with open(p, "rb") as f:
                f.seek(start)
                return f.read(end_inclusive - start + 1)

        req = urllib.request.Request(
            source,
            headers={
                "User-Agent": USER_AGENT,
                "Range": f"bytes={start}-{end_inclusive}",
            },
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
            # Jeśli serwer zignorował nagłówek Range i zwrócił kod 200 z całym strumieniem, wycinamy zakres
            if getattr(resp, "status", 206) == 200 and len(data) > (end_inclusive - start + 1):
                return data[start : end_inclusive + 1]
            return data

    @classmethod
    def _read_cog_window_pure_python(
        cls,
        source: str,
        crop_bbox: Tuple[float, float, float, float],
    ) -> Tuple[np.ndarray, Tuple[float, float, float, float], Tuple[float, float]]:
        """
        Strumieniowo wycina okno BBox z pliku Cloud-Optimized GeoTIFF (Deflate / bez kompresji)
        za pomocą zapytań HTTP Range bez użycia biblioteki rasterio.
        Zwraca: (macierz_uint8, rzeczywisty_bbox_wgs84, (scale_x, scale_y)).
        """
        init_bytes = 262144  # 256 KB wystarcza na nagłówek i główne wpisy IFD0
        header_buf = cls._fetch_range_bytes(source, 0, init_bytes - 1)
        if len(header_buf) < 16:
            raise ValueError("Plik TIFF jest zbyt krótki.")

        byte_order = header_buf[:2]
        if byte_order == b"II":
            endian = "<"
        elif byte_order == b"MM":
            endian = ">"
        else:
            raise ValueError(f"Nieznany nagłówek TIFF: {byte_order!r}")

        magic = struct.unpack(endian + "H", header_buf[2:4])[0]
        if magic == 42:
            is_bigtiff = False
            ifd_offset = struct.unpack(endian + "I", header_buf[4:8])[0]
        elif magic == 43:
            is_bigtiff = True
            off_size, zero_val, ifd_offset = struct.unpack(endian + "HHQ", header_buf[4:16])
            if off_size != 8 or zero_val != 0:
                raise ValueError("Nieobsługiwany wariant nagłówka BigTIFF.")
        else:
            raise ValueError(f"Nieobsługiwany numer magiczny TIFF: {magic}")

        def ensure_slice(offset: int, length: int) -> bytes:
            if offset + length <= len(header_buf):
                return header_buf[offset : offset + length]
            return cls._fetch_range_bytes(source, offset, offset + length - 1)

        type_defs: Dict[int, Tuple[str, int]] = {
            1: ("B", 1),
            2: ("s", 1),
            3: ("H", 2),
            4: ("I", 4),
            8: ("h", 2),
            9: ("i", 4),
            11: ("f", 4),
            12: ("d", 8),
            16: ("Q", 8),
        }

        if is_bigtiff:
            num_entries = struct.unpack(endian + "Q", ensure_slice(ifd_offset, 8))[0]
            entries_raw = ensure_slice(ifd_offset + 8, num_entries * 20)
            entry_size = 20
            inline_limit = 8
        else:
            num_entries = struct.unpack(endian + "H", ensure_slice(ifd_offset, 2))[0]
            entries_raw = ensure_slice(ifd_offset + 2, num_entries * 12)
            entry_size = 12
            inline_limit = 4

        tags: Dict[int, Any] = {}
        needed_tags = {256, 257, 258, 259, 277, 317, 322, 323, 324, 325, 33550, 33922}

        for idx in range(num_entries):
            chunk = entries_raw[idx * entry_size : (idx + 1) * entry_size]
            if is_bigtiff:
                tag_id, typ_id, count = struct.unpack(endian + "HHQ", chunk[:12])
                val_bytes = chunk[12:20]
            else:
                tag_id, typ_id, count = struct.unpack(endian + "HHI", chunk[:8])
                val_bytes = chunk[8:12]

            if tag_id not in needed_tags or typ_id not in type_defs:
                continue

            fmt_char, unit_size = type_defs[typ_id]
            total_bytes = count * unit_size
            if total_bytes <= inline_limit:
                raw_val = val_bytes[:total_bytes]
            else:
                val_offset = struct.unpack(endian + ("Q" if is_bigtiff else "I"), val_bytes)[0]
                raw_val = ensure_slice(val_offset, total_bytes)

            if fmt_char == "s":
                tags[tag_id] = raw_val.decode("ascii", errors="ignore").rstrip("\x00")
            else:
                vals = struct.unpack(f"{endian}{count}{fmt_char}", raw_val)
                tags[tag_id] = vals[0] if count == 1 else vals

        required = {256, 257, 322, 323, 324, 325, 33550, 33922}
        if not required.issubset(tags.keys()):
            missing = sorted(required - set(tags.keys()))
            raise ValueError(f"Plik TIFF nie jest kafelkowym GeoTIFF-em COG (brak tagów: {missing}).")

        bits_per_sample = int(tags.get(258, 8))
        samples_per_pixel = int(tags.get(277, 1))
        compression = int(tags.get(259, 1))
        predictor = int(tags.get(317, 1))

        if bits_per_sample != 8 or samples_per_pixel != 1:
            raise ValueError(f"Oczekiwano 1-pasmowego UInt8, otrzymano bps={bits_per_sample}, spp={samples_per_pixel}.")
        if compression not in (1, 8, 32946):
            raise ValueError(f"Kompresja TIFF ({compression}) wymaga biblioteki rasterio/libtiff.")
        if predictor not in (1, 2):
            raise ValueError(f"Nieobsługiwany TIFF Predictor: {predictor}")

        img_w = int(tags[256])
        img_h = int(tags[257])
        tile_w = int(tags[322])
        tile_h = int(tags[323])

        tile_offsets = (tags[324],) if isinstance(tags[324], int) else tuple(int(x) for x in tags[324])
        tile_counts = (tags[325],) if isinstance(tags[325], int) else tuple(int(x) for x in tags[325])

        pixel_scale = tags[33550]
        tiepoint = tags[33922]
        scale_x = float(pixel_scale[0])
        scale_y = abs(float(pixel_scale[1]))
        origin_lon = float(tiepoint[3]) - float(tiepoint[0]) * scale_x
        origin_lat = float(tiepoint[4]) + float(tiepoint[1]) * scale_y

        min_lon, min_lat, max_lon, max_lat = crop_bbox
        col_min = max(0, int(math.floor((min_lon - origin_lon) / scale_x)))
        col_max = min(img_w, int(math.ceil((max_lon - origin_lon) / scale_x)))
        row_min = max(0, int(math.floor((origin_lat - max_lat) / scale_y)))
        row_max = min(img_h, int(math.ceil((origin_lat - min_lat) / scale_y)))

        if col_min >= col_max or row_min >= row_max:
            raise ValueError("Zadany obszar BBox nie przecina się z kafelkiem rastra.")

        tiles_across = (img_w + tile_w - 1) // tile_w
        tx_min = col_min // tile_w
        tx_max = (col_max - 1) // tile_w
        ty_min = row_min // tile_h
        ty_max = (row_max - 1) // tile_h

        out_h = row_max - row_min
        out_w = col_max - col_min
        out_arr = np.zeros((out_h, out_w), dtype=np.uint8)

        total_tiles = (ty_max - ty_min + 1) * (tx_max - tx_min + 1)
        fetched_tiles = 0
        downloaded_bytes = 0

        for ty in range(ty_min, ty_max + 1):
            # Grupowanie sąsiednich kafelków w wierszu w jedno zapytanie HTTP Range
            row_reqs: List[Tuple[int, int, List[Tuple[int, int, int]]]] = []
            for tx in range(tx_min, tx_max + 1):
                t_idx = ty * tiles_across + tx
                t_off = tile_offsets[t_idx]
                t_len = tile_counts[t_idx]
                if t_len == 0:
                    continue
                if row_reqs and (t_off - row_reqs[-1][1]) <= 65536 and t_off >= row_reqs[-1][0]:
                     r_start, r_end, items = row_reqs[-1]
                     items.append((tx, t_off, t_len))
                     row_reqs[-1] = (r_start, max(r_end, t_off + t_len), items)
                else:
                    row_reqs.append((t_off, t_off + t_len, [(tx, t_off, t_len)]))

            for r_start, r_end, items in row_reqs:
                buf = cls._fetch_range_bytes(source, r_start, r_end - 1)
                downloaded_bytes += len(buf)
                for tx, t_off, t_len in items:
                    raw_tile = buf[t_off - r_start : t_off - r_start + t_len]
                    if compression == 1:
                        decomp = raw_tile
                    else:
                        decomp = zlib.decompress(raw_tile)

                    tile_arr = np.frombuffer(decomp, dtype=np.uint8).reshape((tile_h, tile_w))
                    if predictor == 2:
                        tile_arr = np.cumsum(tile_arr, axis=1, dtype=np.uint8)

                    # Wyznaczenie części wspólnej kafelka i docelowego okna BBox
                    t_row0 = ty * tile_h
                    t_col0 = tx * tile_w
                    r0 = max(row_min, t_row0)
                    r1 = min(row_max, t_row0 + tile_h)
                    c0 = max(col_min, t_col0)
                    c1 = min(col_max, t_col0 + tile_w)

                    out_arr[r0 - row_min : r1 - row_min, c0 - col_min : c1 - col_min] = tile_arr[
                        r0 - t_row0 : r1 - t_row0,
                        c0 - t_col0 : c1 - t_col0,
                    ]
                    fetched_tiles += 1

            if source.startswith(("http://", "https://")):
                pct = (fetched_tiles / max(1, total_tiles)) * 100.0
                sys.stdout.write(
                    f"\r    -> Strumień COG HTTP Range: kafelki {fetched_tiles}/{total_tiles} "
                    f"({pct:.0f}%), pobrano {downloaded_bytes / (1024 * 1024):.2f} MB"
                )
                sys.stdout.flush()

        if source.startswith(("http://", "https://")):
            print()

        actual_min_lon = origin_lon + col_min * scale_x
        actual_max_lon = origin_lon + col_max * scale_x
        actual_max_lat = origin_lat - row_min * scale_y
        actual_min_lat = origin_lat - row_max * scale_y
        actual_bbox = (actual_min_lon, actual_min_lat, actual_max_lon, actual_max_lat)
        return out_arr, actual_bbox, (scale_x, scale_y)

    @staticmethod
    def save_geotiff(
        array_uint8: np.ndarray,
        bbox_wgs84: Tuple[float, float, float, float],
        output_path: Path,
        pixel_scale: Optional[Tuple[float, float]] = None,
    ) -> Path:
        """Zapisuje wyciętą macierz klas WorldCover (uint8) jako plik GeoTIFF (EPSG:4326, kompresja Deflate)."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        min_lon, min_lat, max_lon, max_lat = bbox_wgs84
        height, width = array_uint8.shape

        if rasterio is not None and rio_from_bounds is not None:
            transform = rio_from_bounds(min_lon, min_lat, max_lon, max_lat, width, height)
            with rasterio.open(
                output_path,
                "w",
                driver="GTiff",
                height=height,
                width=width,
                count=1,
                dtype="uint8",
                crs="EPSG:4326",
                transform=transform,
                compress="deflate",
                nodata=0,
            ) as dst:
                dst.write(array_uint8, 1)
            return output_path

        if Image is None or TiffImagePlugin is None or TiffTags is None:
            raise RuntimeError("Wymagana jest biblioteka 'rasterio' lub 'Pillow' (PIL) do zapisu pliku GeoTIFF.")

        sx = pixel_scale[0] if pixel_scale is not None else (max_lon - min_lon) / width
        sy = pixel_scale[1] if pixel_scale is not None else (max_lat - min_lat) / height

        ifd = TiffImagePlugin.ImageFileDirectory_v2()
        ifd.tagtype[33550] = TiffTags.DOUBLE  # ModelPixelScaleTag
        ifd.tagtype[33922] = TiffTags.DOUBLE  # ModelTiepointTag
        ifd.tagtype[34735] = TiffTags.SHORT   # GeoKeyDirectoryTag (EPSG:4326 Geographic WGS84)

        ifd[33550] = (float(sx), float(sy), 0.0)
        ifd[33922] = (0.0, 0.0, 0.0, float(min_lon), float(max_lat), 0.0)
        ifd[34735] = (
            1, 1, 0, 3,
            1024, 0, 1, 2,     # GTModelTypeGeoKey = ModelTypeGeographic
            1025, 0, 1, 1,     # GTRasterTypeGeoKey = RasterPixelIsArea
            2048, 0, 1, 4326,  # GeographicTypeGeoKey = EPSG:4326
        )

        img = Image.fromarray(array_uint8)
        img.save(output_path, format="TIFF", compression="tiff_deflate", tiffinfo=ifd)
        return output_path

    @staticmethod
    def _download_full_tile_with_progress(url: str, dest_path: Path, title: str) -> Path:
        """Pobiera pełny kafelek GeoTIFF do cache_tiles/ (fallback w razie blokady HTTP Range)."""
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        if dest_path.is_file() and dest_path.stat().st_size > 1024 * 1024:
            mb = dest_path.stat().st_size / (1024 * 1024)
            print(f"[*] {title}: pełny kafelek już w cache ({mb:.1f} MB).")
            return dest_path

        print(f"[*] Pobieranie pełnego kafelka do cache: {title}...")
        start_time = time.time()
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        temp_path = dest_path.with_suffix(".tmp")

        with urllib.request.urlopen(req, timeout=120) as resp, open(temp_path, "wb") as f_out:
            total_size = int(resp.headers.get("Content-Length", 0))
            block_size = 1024 * 256
            downloaded = 0
            while True:
                chunk = resp.read(block_size)
                if not chunk:
                    break
                f_out.write(chunk)
                downloaded += len(chunk)
                if total_size > 0:
                    pct = min(100.0, (downloaded / total_size) * 100.0)
                    elapsed = max(time.time() - start_time, 1e-6)
                    mb_down = downloaded / (1024 * 1024)
                    mb_tot = total_size / (1024 * 1024)
                    sys.stdout.write(
                        f"\r    -> Pobrano: {mb_down:.1f} / {mb_tot:.1f} MB ({pct:.1f}%) | {mb_down / elapsed:.1f} MB/s"
                    )
                    sys.stdout.flush()

        temp_path.replace(dest_path)
        print(f"\n    -> Zapisano kafelek w cache: {dest_path}")
        return dest_path

    def _extract_single_tile_window(
        self,
        tile_info: Dict[str, Any],
        target_bbox: Tuple[float, float, float, float],
        cache_dir: Path,
    ) -> Tuple[np.ndarray, Tuple[float, float, float, float], Tuple[float, float]]:
        """Wycina fragment jednego kafelka 3°x3° ESA WorldCover przecinający się z target_bbox."""
        t_min_lon, t_min_lat, t_max_lon, t_max_lat = tile_info["tile_bbox"]
        sub_bbox = (
            max(target_bbox[0], t_min_lon),
            max(target_bbox[1], t_min_lat),
            min(target_bbox[2], t_max_lon),
            min(target_bbox[3], t_max_lat),
        )

        code = tile_info["tile_code"]
        urls_to_try = [
            ("v200 (2021)", tile_info["url_v200"]),
            ("v100 (2020)", tile_info["url_v100"]),
        ]

        # 1. Jeśli pełny kafelek jest już lokalnie w cache, wycinamy od razu z dysku (0 zapytań sieciowych)
        cached_tile = cache_dir / tile_info["filename"]
        if cached_tile.is_file() and cached_tile.stat().st_size > 1024 * 1024:
            print(f"[*] Odczyt okna BBox z lokalnego cache kafelka {code}: {cached_tile.name}")
            if rasterio is not None and rio_window_from_bounds is not None:
                with rasterio.open(cached_tile) as src:
                    win = rio_window_from_bounds(*sub_bbox, transform=src.transform).round_offsets().round_lengths()
                    arr = src.read(1, window=win)
                    win_bounds = rasterio.windows.bounds(win, src.transform)
                    res_x, res_y = src.res
                    return arr, win_bounds, (float(res_x), float(res_y))
            return self._read_cog_window_pure_python(str(cached_tile), sub_bbox)

        # 2. Szybkie strumieniowanie wyłącznie wycinka COG przez HTTP Range (~4-8 MB zamiast ~130 MB)
        for ver_label, url in urls_to_try:
            if rasterio is not None and rio_window_from_bounds is not None:
                try:
                    print(f"[*] Strumieniowe wycinanie okna COG (rasterio /vsicurl/) - kafelek {code} [{ver_label}]...")
                    with rasterio.open(url) as src:
                        win = rio_window_from_bounds(*sub_bbox, transform=src.transform).round_offsets().round_lengths()
                        arr = src.read(1, window=win)
                        win_bounds = rasterio.windows.bounds(win, src.transform)
                        res_x, res_y = src.res
                        return arr, win_bounds, (float(res_x), float(res_y))
                except Exception as ex:
                    print(f"    [!] /vsicurl/ niedostępne dla {code} ({ex}). Próbuję czytnika HTTP Range...")

            try:
                print(f"[*] Strumieniowe pobieranie okna COG (HTTP Range) - kafelek {code} [{ver_label}]...")
                return self._read_cog_window_pure_python(url, sub_bbox)
            except urllib.error.HTTPError as http_err:
                if http_err.code == 404:
                    print(f"    [!] Brak wersji {ver_label} dla kafelka {code} (HTTP 404).")
                    continue
                print(f"    [!] Ostrzeżenie HTTP Range ({http_err}).")
            except Exception as ex:
                print(f"    [!] Ostrzeżenie strumienia COG ({ex}). Przechodzę do pobrania pełnego kafelka...")
                break

        # 3. Fallback: pobranie pełnego kafelka do cache_tiles/ i lokalne przycięcie
        dl_path = self._download_full_tile_with_progress(
            tile_info["url_v200"],
            cached_tile,
            f"ESA WorldCover 10m ({code})",
        )
        if rasterio is not None and rio_window_from_bounds is not None:
            with rasterio.open(dl_path) as src:
                win = rio_window_from_bounds(*sub_bbox, transform=src.transform).round_offsets().round_lengths()
                arr = src.read(1, window=win)
                win_bounds = rasterio.windows.bounds(win, src.transform)
                res_x, res_y = src.res
                return arr, win_bounds, (float(res_x), float(res_y))

        if Image is not None:
            with Image.open(dl_path) as im:
                scale_tag = im.tag_v2.get(33550, (self.PIXEL_SCALE_DEG, self.PIXEL_SCALE_DEG, 0.0))
                tie_tag = im.tag_v2.get(33922, (0.0, 0.0, 0.0, t_min_lon, t_max_lat, 0.0))
                sx, sy = float(scale_tag[0]), abs(float(scale_tag[1]))
                orig_lon = float(tie_tag[3]) - float(tie_tag[0]) * sx
                orig_lat = float(tie_tag[4]) + float(tie_tag[1]) * sy
                c0 = max(0, int(math.floor((sub_bbox[0] - orig_lon) / sx)))
                c1 = min(im.width, int(math.ceil((sub_bbox[2] - orig_lon) / sx)))
                r0 = max(0, int(math.floor((orig_lat - sub_bbox[3]) / sy)))
                r1 = min(im.height, int(math.ceil((orig_lat - sub_bbox[1]) / sy)))
                cropped_im = im.crop((c0, r0, c1, r1))
                arr = np.asarray(cropped_im, dtype=np.uint8)
                actual_bbox = (
                    orig_lon + c0 * sx,
                    orig_lat - r1 * sy,
                    orig_lon + c1 * sx,
                    orig_lat - r0 * sy,
                )
                return arr, actual_bbox, (sx, sy)

        raise RuntimeError("Nie udało się wyciąć rastra ESA WorldCover (brak rasterio oraz Pillow).")

    def download_and_crop(
        self,
        min_lon: float,
        min_lat: float,
        max_lon: float,
        max_lat: float,
        output_path: Path,
        force: bool = False,
    ) -> Path:
        """Pobiera i przycina warstwę ESA WorldCover 10m dla zadanego obszaru BBox (np. Gorców)."""
        if output_path.is_file() and output_path.stat().st_size > 1024 and not force:
            mb = output_path.stat().st_size / (1024 * 1024)
            print(f"[*] Raster pokrycia terenu już istnieje: {output_path} ({mb:.2f} MB). Pomijam pobieranie.")
            return output_path

        target_bbox = (float(min_lon), float(min_lat), float(max_lon), float(max_lat))
        tiles = self.get_tiles_for_bbox(*target_bbox)
        cache_dir = output_path.parent / "cache_tiles"

        print(f"[*] Wyznaczono {len(tiles)} kafelek(i) ESA WorldCover 10m: {[t['tile_code'] for t in tiles]}")

        if len(tiles) == 1:
            arr, actual_bbox, scale = self._extract_single_tile_window(tiles[0], target_bbox, cache_dir)
            return self.save_geotiff(arr, actual_bbox, output_path, pixel_scale=scale)

        # Mozaikowanie wielu kafelków (gdyby BBox przekroczył granicę siatki 3°x3°, np. południk 21°E)
        parts: List[Tuple[np.ndarray, Tuple[float, float, float, float], Tuple[float, float]]] = []
        for t_info in tiles:
            parts.append(self._extract_single_tile_window(t_info, target_bbox, cache_dir))

        sx, sy = parts[0][2]
        global_min_lon = min(p[1][0] for p in parts)
        global_min_lat = min(p[1][1] for p in parts)
        global_max_lon = max(p[1][2] for p in parts)
        global_max_lat = max(p[1][3] for p in parts)

        tot_w = int(round((global_max_lon - global_min_lon) / sx))
        tot_h = int(round((global_max_lat - global_min_lat) / sy))
        mosaic = np.zeros((tot_h, tot_w), dtype=np.uint8)

        for part_arr, part_bbox, _ in parts:
            ph, pw = part_arr.shape
            c0 = int(round((part_bbox[0] - global_min_lon) / sx))
            r0 = int(round((global_max_lat - part_bbox[3]) / sy))
            mosaic[r0 : r0 + ph, c0 : c0 + pw] = part_arr

        return self.save_geotiff(
            mosaic,
            (global_min_lon, global_min_lat, global_max_lon, global_max_lat),
            output_path,
            pixel_scale=(sx, sy),
        )

    @staticmethod
    def load_raster_array(raster_path: Path) -> Tuple[np.ndarray, Tuple[float, float, float, float]]:
        """Wczytuje zapisany plik GeoTIFF pokrycia terenu i zwraca (macierz_uint8, bbox_wgs84)."""
        if not raster_path.is_file():
            raise FileNotFoundError(f"Nie odnaleziono pliku rastra pokrycia terenu: {raster_path}")

        if rasterio is not None:
            with rasterio.open(raster_path) as src:
                arr = src.read(1)
                b = src.bounds
                return arr, (float(b.left), float(b.bottom), float(b.right), float(b.top))

        if Image is not None:
            with Image.open(raster_path) as im:
                arr = np.asarray(im, dtype=np.uint8)
                scale_tag = im.tag_v2.get(33550)
                tie_tag = im.tag_v2.get(33922)
                if scale_tag and tie_tag:
                    sx, sy = float(scale_tag[0]), abs(float(scale_tag[1]))
                    min_lon = float(tie_tag[3]) - float(tie_tag[0]) * sx
                    max_lat = float(tie_tag[4]) + float(tie_tag[1]) * sy
                    max_lon = min_lon + im.width * sx
                    min_lat = max_lat - im.height * sy
                    return arr, (min_lon, min_lat, max_lon, max_lat)
                return arr, GORCE_CROP_BBOX

        raise RuntimeError("Wymagana jest biblioteka 'rasterio' lub 'Pillow' do odczytu pliku GeoTIFF.")

    @classmethod
    def summarize_raster(cls, raster_path: Path) -> Dict[str, Any]:
        """Oblicza udział poszczególnych klas pokrycia terenu i średnią gęstość zalesienia w rastrze."""
        arr, bbox = cls.load_raster_array(raster_path)
        valid_mask = arr > 0
        total_valid = int(np.count_nonzero(valid_mask))
        if total_valid == 0:
            return {"shape": arr.shape, "bbox": bbox, "forest_density": 0.0, "classes": {}}

        unique_codes, counts = np.unique(arr[valid_mask], return_counts=True)
        classes_summary: Dict[int, Dict[str, Any]] = {}
        wooded_pixels = 0

        for code_raw, cnt_raw in zip(unique_codes, counts):
            code = int(code_raw)
            cnt = int(cnt_raw)
            meta = WORLDCOVER_CLASSES.get(
                code,
                {"key": f"class_{code}", "name_pl": f"Klasa {code}", "eta_roughness": 1.5, "is_wooded": False},
            )
            if meta["is_wooded"]:
                wooded_pixels += cnt
            classes_summary[code] = {
                "key": meta["key"],
                "name_pl": meta["name_pl"],
                "pixels": cnt,
                "share_pct": round((cnt / total_valid) * 100.0, 2),
                "eta_roughness": meta["eta_roughness"],
            }

        forest_density = round(wooded_pixels / total_valid, 4)
        return {
            "shape": (int(arr.shape[0]), int(arr.shape[1])),
            "bbox": bbox,
            "total_pixels": total_valid,
            "forest_density": forest_density,
            "classes": classes_summary,
        }


def ensure_landcover_raster(
    output_path: Optional[Path] = None,
    bbox: Tuple[float, float, float, float] = GORCE_CROP_BBOX,
    force: bool = False,
) -> Path:
    """
    Zapewnia dostępność lokalnego rastra pokrycia i zagęszczenia terenu (gorce_worldcover.tif).
    Jeśli plik już istnieje, natychmiast zwraca ścieżkę; w przeciwnym razie pobiera wycinek z AWS.
    """
    if output_path is None:
        output_path = PROJECT_ROOT / "data" / "dem" / "gorce_worldcover.tif"

    downloader = WorldCoverDownloader()
    return downloader.download_and_crop(
        min_lon=bbox[0],
        min_lat=bbox[1],
        max_lon=bbox[2],
        max_lat=bbox[3],
        output_path=output_path,
        force=force,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pobieranie satelitarnej mapy pokrycia i zalesienia ESA WorldCover 10m dla Gorców (Sposób A)."
    )
    parser.add_argument(
        "--preset",
        type=str,
        default="gopr-gorce",
        choices=list(LANDCOVER_PRESETS.keys()),
        help="Gotowy profil obszaru operacyjnego GOPR (domyślnie: gopr-gorce)",
    )
    parser.add_argument(
        "--bbox",
        type=float,
        nargs=4,
        metavar=("MIN_LON", "MIN_LAT", "MAX_LON", "MAX_LAT"),
        default=None,
        help="Własny Bounding Box WGS84 (nadpisuje --preset)",
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=0.0,
        help="Dodatkowy margines w stopniach wokół wybranego BBox (domyślnie: 0.0)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Ścieżka wyjściowego pliku GeoTIFF (domyślnie: data/dem/gorce_worldcover.tif)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="Wymusza ponowne pobranie pliku nawet jeśli istnieje już na dysku",
    )

    args = parser.parse_args()

    if args.bbox is not None:
        min_lon, min_lat, max_lon, max_lat = args.bbox
        area_name = "Własny obszar Bounding Box"
    else:
        preset_cfg = LANDCOVER_PRESETS[args.preset]
        min_lon = float(preset_cfg["min_lon"])
        min_lat = float(preset_cfg["min_lat"])
        max_lon = float(preset_cfg["max_lon"])
        max_lat = float(preset_cfg["max_lat"])
        area_name = str(preset_cfg["name"])

    if args.margin > 0.0:
        min_lon -= args.margin
        min_lat -= args.margin
        max_lon += args.margin
        max_lat += args.margin

    output_tif = Path(args.output) if args.output else PROJECT_ROOT / "data" / "dem" / "gorce_worldcover.tif"

    print("=" * 85)
    print(" POBIERANIE MAPY POKRYCIA I ZAGĘSZCZENIA TERENU (ESA WORLDCOVER 10M - AWS COG)")
    print("=" * 85)
    print(f" Rejon operacyjny:   {area_name}")
    print(f" Zakres WGS84:       lon [{min_lon:.4f}E, {max_lon:.4f}E], lat [{min_lat:.4f}N, {max_lat:.4f}N]")
    print(f" Rozdzielczość:      10 m / piksel (Sentinel-1 + Sentinel-2)")
    print(f" Plik wyjściowy:     {output_tif}")
    print("=" * 85)

    downloader = WorldCoverDownloader()
    saved_path = downloader.download_and_crop(
        min_lon=min_lon,
        min_lat=min_lat,
        max_lon=max_lon,
        max_lat=max_lat,
        output_path=output_tif,
        force=args.force,
    )

    stats = downloader.summarize_raster(saved_path)
    size_mb = saved_path.stat().st_size / (1024 * 1024)
    h_px, w_px = stats["shape"]

    print("\n" + "=" * 85)
    print(" SUKCES! RASTER POKRYCIA TERENU ZAPISANY I ZWERYFIKOWANY:")
    print("=" * 85)
    print(f" Ścieżka pliku:                 {saved_path} ({size_mb:.2f} MB)")
    print(f" Wymiary wycinka (10 m/px):     {w_px:,} x {h_px:,} px ({stats['total_pixels']:,} pikseli)")
    print(f" Średnie zalesienie obszaru:    {stats['forest_density'] * 100.0:.1f}% (drzewa + gęste zarośla)")
    print("-" * 85)
    print(" Struktura pokrycia terenu w wyciętym rejonie:")
    for code in sorted(stats["classes"].keys()):
        c_info = stats["classes"][code]
        print(
            f"  * [{code:3d}] {c_info['name_pl']:<52} {c_info['share_pct']:6.2f}% "
            f"(eta={c_info['eta_roughness']:.2f})"
        )
    print("=" * 85)


if __name__ == "__main__":
    main()
