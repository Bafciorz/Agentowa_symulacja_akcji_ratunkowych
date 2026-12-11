import json
import math
import tempfile
from pathlib import Path
import networkx as nx
import shapely.geometry as geom

from data.downloaders.terrain_downloader import TerrainDownloader
from data.mappers.terrain_mapper import TerrainGraphMapper
from data.visualizers.terrain_visualizer import export_3d_interactive_html, get_graph_step_meters


def test_terrain_grid_graph_generation():
    downloader = TerrainDownloader(metric_crs="EPSG:2180")
    mapper = TerrainGraphMapper(metric_crs="EPSG:2180")

    # Tworzymy testowy poligon 2000m x 2000m w układzie EPSG:2180
    test_poly = geom.Polygon([
        (560000, 190000),
        (562000, 190000),
        (562000, 192000),
        (560000, 192000)
    ])

    # Krok 300m -> powstaną sąsiadujące punkty siatki
    points = downloader.generate_grid_points(test_poly, step_meters=300.0)
    assert len(points) > 1

    # Przypisujemy sztuczne wysokości do testu matematyki
    for i, p in enumerate(points):
        p["z"] = 1000.0 + (p["grid_i"] * 100.0)

    # Budujemy graf za pomocą mappera
    G = mapper.build_network_graph(points)
    assert G.number_of_nodes() == len(points)
    assert G.number_of_edges() > 0

    # Sprawdzamy atrybuty węzłów (x, y, z)
    for _, data in G.nodes(data=True):
        assert "x" in data
        assert "y" in data
        assert "z" in data

    # Sprawdzamy atrybuty krawędzi (odległość, kąt nachylenia)
    for _, _, edge_data in G.edges(data=True):
        assert "distance_2d" in edge_data
        assert "distance_3d" in edge_data
        assert "slope_degrees" in edge_data
        assert "elevation_change" in edge_data
        assert -90.0 <= edge_data["slope_degrees"] <= 90.0
        assert edge_data["distance_3d"] >= edge_data["distance_2d"]


def test_points_and_graph_save_load_lifecycle():
    downloader = TerrainDownloader(metric_crs="EPSG:2180")
    mapper = TerrainGraphMapper(metric_crs="EPSG:2180")

    sample_points = [
        {"grid_i": 0, "grid_j": 0, "x": 20.0, "y": 49.5, "z": 800.0, "x_metric": 560000.0, "y_metric": 190000.0},
        {"grid_i": 0, "grid_j": 1, "x": 20.0, "y": 49.51, "z": 850.0, "x_metric": 560000.0, "y_metric": 190100.0},
        {"grid_i": 1, "grid_j": 0, "x": 20.01, "y": 49.5, "z": 820.0, "x_metric": 560100.0, "y_metric": 190000.0},
        {"grid_i": 1, "grid_j": 1, "x": 20.01, "y": 49.51, "z": 890.0, "x_metric": 560100.0, "y_metric": 190100.0},
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        points_file = tmp_path / "test_points.json"
        graph_file = tmp_path / "test_graph.graphml"
        pickle_file = tmp_path / "test_graph.pkl"
        html_file = tmp_path / "test_model.html"

        # 1. Zapis punktów przez downloader i odczyt przez mapper
        meta = {"area_name": "Test Area", "step_meters": 100.0}
        downloader.save_terrain_points(sample_points, str(points_file), metadata=meta)
        loaded_pts, loaded_meta = mapper.load_terrain_points(str(points_file))
        assert len(loaded_pts) == 4
        assert loaded_meta["area_name"] == "Test Area"

        # 2. Budowa i zapis grafu przez mapper (GraphML oraz binarny .pkl)
        G = mapper.build_network_graph(loaded_pts, metadata=loaded_meta)
        mapper.save_graph(G, str(graph_file))
        mapper.save_pickle(G, str(pickle_file))

        # 3. Odczyt grafu przez mapper (GraphML oraz .pkl)
        loaded_G = mapper.load_graph(str(graph_file))
        assert loaded_G.number_of_nodes() == 4
        assert loaded_G.number_of_edges() > 0

        loaded_pkl_G = mapper.load_pickle(str(pickle_file))
        assert loaded_pkl_G.number_of_nodes() == 4
        assert loaded_pkl_G.number_of_edges() == loaded_G.number_of_edges()

        for _, d in loaded_G.nodes(data=True):
            assert isinstance(d["z"], float)
            assert isinstance(d["x_metric"], float)

        # 4. Detekcja kroku siatki
        step = get_graph_step_meters(loaded_G)
        assert abs(step - 100.0) < 1.0

        # 5. Generowanie HTML 3D przez visualizer
        export_3d_interactive_html(loaded_G, str(html_file), title="Test 3D")
        assert html_file.is_file()
        content = html_file.read_text(encoding="utf-8")
        assert "three.min.js" in content
        assert "Test 3D" in content
        assert 'id="toggle-quad"' in content
        assert '"quad_edge_vertices"' in content


def test_visualizer_quad_accessible_edges_highlight():
    G = nx.DiGraph()
    G.add_node("T0", x=20.0, y=49.5, z=800.0, x_metric=560000.0, y_metric=190000.0, node_type="terrain")
    G.add_node("T1", x=20.01, y=49.5, z=810.0, x_metric=560100.0, y_metric=190000.0, node_type="terrain")
    G.add_node("T2", x=20.0, y=49.51, z=860.0, x_metric=560000.0, y_metric=190100.0, node_type="terrain")
    G.add_node("W0", x=20.01, y=49.51, z=805.0, x_metric=560100.0, y_metric=190100.0, node_type="water")

    # Łagodna krawędź terenowa -> quad_accessible=True (dwukierunkowa, liczona raz)
    G.add_edge("T0", "T1", edge_type="terrain", distance_2d=100.0, slope_degrees=5.7, quad_accessible=True)
    G.add_edge("T1", "T0", edge_type="terrain", distance_2d=100.0, slope_degrees=-5.7, quad_accessible=True)
    # Stroma krawędź terenowa -> quad_accessible=False
    G.add_edge("T0", "T2", edge_type="terrain", distance_2d=100.0, slope_degrees=31.0, quad_accessible=False)
    G.add_edge("T2", "T0", edge_type="terrain", distance_2d=100.0, slope_degrees=-31.0, quad_accessible=False)
    # Krawędź wodna -> quad_accessible=False
    G.add_edge("T1", "W0", edge_type="stream", is_stream=True, distance_2d=100.0, slope_degrees=2.0, quad_accessible=False)

    with tempfile.TemporaryDirectory() as tmpdir:
        html_file = Path(tmpdir) / "quad_test.html"
        export_3d_interactive_html(G, str(html_file), title="Quad Test")
        content = html_file.read_text(encoding="utf-8")

        marker = "const data = "
        start = content.index(marker) + len(marker)
        end = content.index(";\n", start)
        payload = json.loads(content[start:end])

        assert payload["stats"]["quad_edges_count"] == 1
        assert len(payload["quad_edge_vertices"]) == 6
        assert 'id="toggle-quad"' in content
        assert "quadLinesMesh" in content
        assert 'id="btn-toggle-details"' in content
        assert 'id="panel-details"' in content
        assert 'id="btn-toggle-terrain-stats"' in content
        assert 'id="btn-toggle-layer-stats"' in content


def test_preset_and_bbox_boundary():
    downloader = TerrainDownloader(metric_crs="EPSG:2180")

    # Test gotowego presetu gopr-gorce
    gdf_preset, poly_metric = downloader.get_preset_boundary("gopr-gorce")
    assert not gdf_preset.empty
    assert poly_metric.area > 0
    minx, miny, maxx, maxy = poly_metric.bounds
    # Upewniamy się, że to obszar o szerokości kilkudziesięciu kilometrów
    width_km = (maxx - minx) / 1000.0
    height_km = (maxy - miny) / 1000.0
    assert 30.0 < width_km < 50.0
    assert 20.0 < height_km < 35.0

    # Test własnego BBox
    gdf_box, poly_box = downloader.create_bbox_boundary(20.0, 49.5, 20.1, 49.6, area_name="Test Box")
    assert not gdf_box.empty
    assert poly_box.area > 0
