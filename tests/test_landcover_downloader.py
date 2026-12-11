import struct
import zlib
from pathlib import Path

import numpy as np
import pytest

from data.downloaders.download_landcover_raster import (
    GORCE_CROP_BBOX,
    WorldCoverDownloader,
)


def _build_synthetic_tiled_cog(
    path: Path,
    array_2d: np.ndarray,
    origin_lon: float,
    origin_lat: float,
    scale_deg: float,
    tile_size: int = 16,
    predictor: int = 2,
) -> Path:
    """Buduje syntetyczny kafelkowy plik GeoTIFF (Deflate + Predictor) do testów czytnika COG."""
    height, width = array_2d.shape
    tiles_x = (width + tile_size - 1) // tile_size
    tiles_y = (height + tile_size - 1) // tile_size

    compressed_tiles = []
    for ty in range(tiles_y):
        for tx in range(tiles_x):
            tile = np.zeros((tile_size, tile_size), dtype=np.uint8)
            r0, c0 = ty * tile_size, tx * tile_size
            sub = array_2d[r0 : min(height, r0 + tile_size), c0 : min(width, c0 + tile_size)]
            tile[: sub.shape[0], : sub.shape[1]] = sub
            if predictor == 2:
                diff = np.empty_like(tile)
                diff[:, 0] = tile[:, 0]
                diff[:, 1:] = (tile[:, 1:].astype(np.int16) - tile[:, :-1].astype(np.int16)) % 256
                raw_bytes = diff.tobytes()
            else:
                raw_bytes = tile.tobytes()
            compressed_tiles.append(zlib.compress(raw_bytes))

    # Układ pliku Classic TIFF (little-endian): [Nagłówek 8B][IFD][Dane tagów zewnętrznych][Kafelki]
    num_entries = 12
    ifd_offset = 8
    ext_offset = ifd_offset + 2 + num_entries * 12 + 4

    ext_chunks = bytearray()

    def add_ext(data_bytes: bytes) -> int:
        off = ext_offset + len(ext_chunks)
        ext_chunks.extend(data_bytes)
        return off

    scale_off = add_ext(struct.pack("<3d", scale_deg, scale_deg, 0.0))
    tie_off = add_ext(struct.pack("<6d", 0.0, 0.0, 0.0, origin_lon, origin_lat, 0.0))

    n_tiles = len(compressed_tiles)
    # Rezerwacja miejsca na TileOffsets i TileByteCounts
    offsets_pos = ext_offset + len(ext_chunks)
    ext_chunks.extend(b"\x00" * (n_tiles * 4))
    counts_pos = ext_offset + len(ext_chunks)
    ext_chunks.extend(b"\x00" * (n_tiles * 4))

    tiles_start = ext_offset + len(ext_chunks)
    tile_offsets = []
    tile_counts = []
    tile_blob = bytearray()
    for comp in compressed_tiles:
        tile_offsets.append(tiles_start + len(tile_blob))
        tile_counts.append(len(comp))
        tile_blob.extend(comp)

    ext_chunks[offsets_pos - ext_offset : offsets_pos - ext_offset + n_tiles * 4] = struct.pack(
        f"<{n_tiles}I", *tile_offsets
    )
    ext_chunks[counts_pos - ext_offset : counts_pos - ext_offset + n_tiles * 4] = struct.pack(
        f"<{n_tiles}I", *tile_counts
    )

    entries = [
        (256, 4, 1, width),
        (257, 4, 1, height),
        (258, 3, 1, 8),
        (259, 3, 1, 8),          # Compression = Deflate
        (277, 3, 1, 1),
        (317, 3, 1, predictor),
        (322, 4, 1, tile_size),
        (323, 4, 1, tile_size),
        (324, 4, n_tiles, offsets_pos),
        (325, 4, n_tiles, counts_pos),
        (33550, 12, 3, scale_off),
        (33922, 12, 6, tie_off),
    ]

    out = bytearray(struct.pack("<2sHI", b"II", 42, ifd_offset))
    out.extend(struct.pack("<H", num_entries))
    for tag_id, typ_id, cnt, val_or_off in entries:
        if typ_id == 3 and cnt == 1:
            val_bytes = struct.pack("<HH", val_or_off, 0)
        else:
            val_bytes = struct.pack("<I", val_or_off)
        out.extend(struct.pack("<HHI", tag_id, typ_id, cnt) + val_bytes)
    out.extend(struct.pack("<I", 0))
    out.extend(ext_chunks)
    out.extend(tile_blob)

    path.write_bytes(bytes(out))
    return path


def test_worldcover_tile_selection_for_gorce_and_border():
    tiles = WorldCoverDownloader.get_tiles_for_bbox(*GORCE_CROP_BBOX)
    assert len(tiles) == 1
    assert tiles[0]["tile_code"] == "N48E018"
    assert "ESA_WorldCover_10m_2021_v200_N48E018_Map.tif" in tiles[0]["url_v200"]

    # Przekroczenie południka 21.0E powinno wyznaczyć dwa sąsiednie kafelki
    border_tiles = WorldCoverDownloader.get_tiles_for_bbox(20.8, 49.4, 21.2, 49.7)
    assert [t["tile_code"] for t in border_tiles] == ["N48E018", "N48E021"]

    with pytest.raises(ValueError):
        WorldCoverDownloader.get_tiles_for_bbox(20.5, 49.5, 19.9, 49.6)


def test_cog_window_slicing_geotiff_save_and_statistics(tmp_path):
    # Tworzymy syntetyczny kafelek 48x40 px (3x3 kafelki po 16x16) ze znanym rozkładem klas:
    # środek: las (10) + zarośla (20) + polana (30) + zabudowa (50)
    scale = 0.01
    origin_lon, origin_lat = 19.80, 49.80
    full = np.full((40, 48), 10, dtype=np.uint8)  # domyślnie las (10)
    full[10:20, 12:24] = 30  # polana / hala (30)
    full[20:25, 12:24] = 20  # zarośla / wiatrołomy (20)
    full[25:30, 12:24] = 50  # zabudowa (50)

    cog_path = _build_synthetic_tiled_cog(
        tmp_path / "synthetic_cog.tif",
        full,
        origin_lon=origin_lon,
        origin_lat=origin_lat,
        scale_deg=scale,
        tile_size=16,
        predictor=2,
    )

    # Wycinamy pod-okno: kolumny [12..24], wiersze [10..30] (przecinające granice kafelków 16x16!)
    crop_bbox = (
        origin_lon + 12 * scale,  # 19.92
        origin_lat - 30 * scale,  # 49.50
        origin_lon + 24 * scale,  # 20.04
        origin_lat - 10 * scale,  # 49.70
    )
    sub_arr, actual_bbox, px_scale = WorldCoverDownloader._read_cog_window_pure_python(str(cog_path), crop_bbox)

    assert sub_arr.shape == (20, 12)
    assert np.array_equal(sub_arr, full[10:30, 12:24])
    assert actual_bbox == pytest.approx(crop_bbox)

    # Zapis do docelowego GeoTIFF i weryfikacja odczytu oraz statystyk zalesienia
    out_tif = tmp_path / "gorce_worldcover.tif"
    WorldCoverDownloader.save_geotiff(sub_arr, actual_bbox, out_tif, pixel_scale=px_scale)
    assert out_tif.is_file()

    loaded_arr, loaded_bbox = WorldCoverDownloader.load_raster_array(out_tif)
    assert np.array_equal(loaded_arr, sub_arr)
    assert loaded_bbox == pytest.approx(crop_bbox)

    stats = WorldCoverDownloader.summarize_raster(out_tif)
    # W oknie 20x12 (240 px): 10x12=120 px polany (30), 5x12=60 px zarośli (20, is_wooded=True), 5x12=60 px zabudowy (50)
    assert stats["total_pixels"] == 240
    assert stats["forest_density"] == pytest.approx(60 / 240)
    assert stats["classes"][30]["share_pct"] == pytest.approx(50.0)
    assert stats["classes"][20]["share_pct"] == pytest.approx(25.0)
    assert stats["classes"][50]["share_pct"] == pytest.approx(25.0)


def test_terrain_graph_mapper_landcover_integration_and_pod(tmp_path):
    """
    Test end-to-end integracji rastra WorldCover 10m z TerrainGraphMapper, TerrainRoutingService i SearchManager:
    - węzły na otwartej hali (klasa 30) mają forest_density=0.0, niskie eta_roughness=1.25 i quad_accessible=True,
    - węzły w gęstym lesie (klasa 10) mają forest_density=1.0, wysokie eta_roughness=2.70, wolniejszy marsz
      oraz quad_accessible=False (nawet na zupełnie płaskim terenie 0°),
    - SearchManager uzyskuje wyższe prawdopodobieństwo wykrycia (POD) na otwartej polanie niż w gęstym lesie.
    """
    from data.mappers.terrain_mapper import TerrainGraphMapper
    from src.routing import TerrainRoutingService, WeatherConditions
    from src.routing.rescuee.rescuee_state import RescueeState
    from src.sar.search_manager import SearchConfig, SearchManager

    # Raster 100x200 px obejmujący [20.00..20.20E, 49.50..49.60N]:
    # lewa połowa (lon < 20.10): otwarta hala/polana (30), prawa połowa (lon >= 20.10): zwarty las (10)
    wc_arr = np.full((100, 200), 30, dtype=np.uint8)
    wc_arr[:, 100:] = 10
    wc_tif = tmp_path / "gorce_worldcover.tif"
    WorldCoverDownloader.save_geotiff(wc_arr, (20.00, 49.50, 20.20, 49.60), wc_tif)

    points = [
        # Dwa płaskie węzły na polanie (lon ~ 20.02)
        {"grid_i": 0, "grid_j": 0, "x": 20.020, "y": 49.550, "z": 1000.0, "x_metric": 574000.0, "y_metric": 188000.0},
        {"grid_i": 0, "grid_j": 1, "x": 20.020, "y": 49.551, "z": 1000.0, "x_metric": 574000.0, "y_metric": 188100.0},
        # Dwa płaskie węzły w zwartym lesie (lon ~ 20.15)
        {"grid_i": 5, "grid_j": 0, "x": 20.150, "y": 49.550, "z": 1000.0, "x_metric": 583000.0, "y_metric": 188000.0},
        {"grid_i": 5, "grid_j": 1, "x": 20.150, "y": 49.551, "z": 1000.0, "x_metric": 583000.0, "y_metric": 188100.0},
    ]

    mapper = TerrainGraphMapper(metric_crs="EPSG:2180")
    G = mapper.build_network_graph(
        points,
        metadata={"area_name": "Gorce Landcover Test", "step_meters": 100.0},
        landcover_raster_path=str(wc_tif),
        landcover_window_meters=50.0,
    )

    assert G.graph["has_landcover"] is True

    # 1. Polana: brak drzew, niski opór podłoża, płaska krawędź przejezdna dla quada
    assert G.nodes["N_0_0"]["landcover"] == "grassland"
    assert G.nodes["N_0_0"]["forest_density"] == pytest.approx(0.0)
    assert G.nodes["N_0_0"]["eta_roughness"] == pytest.approx(1.25)
    meadow_edge = G["N_0_0"]["N_0_1"]
    assert meadow_edge["quad_accessible"] is True

    # 2. Gęsty las: 100% zalesienia, wyższy opór, wolniejszy marsz i blokada quada mimo nachylenia 0°
    assert G.nodes["N_5_0"]["landcover"] == "forest"
    assert G.nodes["N_5_0"]["forest_density"] == pytest.approx(1.0)
    assert G.nodes["N_5_0"]["eta_roughness"] == pytest.approx(2.70)
    forest_edge = G["N_5_0"]["N_5_1"]
    assert forest_edge["quad_accessible"] is False
    assert forest_edge["edge_time_constant_min"] > meadow_edge["edge_time_constant_min"]

    routing = TerrainRoutingService(G)
    assert routing.is_quad_accessible("N_0_0", "N_0_1") is True
    assert routing.is_quad_accessible("N_5_0", "N_5_1") is False

    # 3. Wykrywalność zaginionego (POD) na polanie jest wyższa niż w gęstym lesie z tej samej odległości 100 m
    mgr = SearchManager(SearchConfig(base_pod=0.85))
    day = WeatherConditions(visibility_m=1000.0)
    meadow_hits = sum(
        mgr.check_detection("N_0_0", RescueeState(starting_node="N_0_1"), G, day, np.random.default_rng(i))
        for i in range(600)
    )
    forest_hits = sum(
        mgr.check_detection("N_5_0", RescueeState(starting_node="N_5_1"), G, day, np.random.default_rng(i))
        for i in range(600)
    )
    assert meadow_hits > forest_hits

