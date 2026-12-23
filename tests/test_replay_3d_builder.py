"""
Testy generatora odtwarzacza 3D WebGL (`replay_3d_builder.py`) oraz kompatybilności wstecznej
`terrain_visualizer.py`.
"""

from pathlib import Path

from data.mappers.terrain_mapper import TerrainGraphMapper
from data.visualizers.terrain_visualizer import build_terrain_3d_payload, export_3d_interactive_html
from src.visualization.replay_3d_builder import (
    bundle_replay_into_existing_viewer_html,
    export_3d_replay_viewer_html,
)
from src.visualization.replay_schema import ReplayArchive, ReplayMetadata


def _make_mini_terrain_graph():
    pts = [
        {"grid_i": i, "grid_j": j, "x": 20.0 + i * 0.01, "y": 49.5 + j * 0.01, "z": 750.0 + 40.0 * i + 25.0 * j,
         "x_metric": 570000.0 + i * 100.0, "y_metric": 185000.0 + j * 100.0}
        for i in range(3)
        for j in range(3)
    ]
    mapper = TerrainGraphMapper(metric_crs="EPSG:2180")
    return mapper.build_network_graph(pts, metadata={"area_name": "Mini Gorce", "step_meters": 100.0})


def test_terrain_3d_payload_and_legacy_visualizer_compatibility(tmp_path: Path):
    graph = _make_mini_terrain_graph()
    payload = build_terrain_3d_payload(graph)

    assert "transform" in payload
    tf = payload["transform"]
    assert tf["scale"] > 0.0
    assert tf["y_exaggeration"] == 2.2
    assert len(payload["vertices"]) == 9 * 3
    assert len(payload["faces"]) > 0

    legacy_html = tmp_path / "legacy_3d.html"
    export_3d_interactive_html(graph, str(legacy_html), title="Test Legacy 3D")
    assert legacy_html.is_file()
    text = legacy_html.read_text(encoding="utf-8")
    assert "THREE.WebGLRenderer" in text
    assert "Test Legacy 3D" in text


def test_replay_viewer_generation_and_fast_html_bundling(tmp_path: Path):
    graph = _make_mini_terrain_graph()
    viewer_html = tmp_path / "gorce_replay_3d.html"

    saved_viewer = export_3d_replay_viewer_html(graph=graph, output_html_path=viewer_html, title="Test Replay 3D")
    assert saved_viewer.is_file()
    viewer_content = saved_viewer.read_text(encoding="utf-8")
    assert "GOPR GORCE 3D REPLAY" in viewer_content
    assert "/*__GOPR_EMBEDDED_REPLAY_START__*/null/*__GOPR_EMBEDDED_REPLAY_END__*/" in viewer_content

    sample_node = str(next(iter(graph.nodes())))
    nd = graph.nodes[next(iter(graph.nodes()))]
    archive = ReplayArchive(
        metadata=ReplayMetadata(scenario_name="Scenariusz Testowy Bundle", seed=101, sim_until_min=60.0),
        nodes={sample_node: (float(nd["x_metric"]), float(nd["y_metric"]), float(nd["z"]), "terrain")},
    )
    replay_json = tmp_path / "sample.replay.json"
    archive.save_to_json(replay_json)

    bundled_html = tmp_path / "bundled_demo.html"
    saved_bundle = bundle_replay_into_existing_viewer_html(
        base_viewer_html_path=saved_viewer,
        replay_source=replay_json,
        output_html_path=bundled_html,
    )
    assert saved_bundle.is_file()
    bundled_text = saved_bundle.read_text(encoding="utf-8")
    assert "Scenariusz Testowy Bundle" in bundled_text
    assert "/*__GOPR_EMBEDDED_REPLAY_START__*/null/*__GOPR_EMBEDDED_REPLAY_END__*/" not in bundled_text
