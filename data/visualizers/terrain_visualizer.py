#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Moduł odpowiedzialny za interaktywną trójwymiarową wizualizację siatki terenu (HTML WebGL / Three.js)
z wyróżnieniem szlaków turystycznych (wyraziste, ostre linie czerwone bez zamazywania terenu).
Lokalizacja: data/visualizers/terrain_visualizer.py
"""

import json
import math
from pathlib import Path

import numpy as np
import networkx as nx
import scipy.spatial


def get_graph_step_meters(graph: nx.DiGraph) -> float:
    """Pobiera lub automatycznie wylicza krok siatki terenu (step_meters) z grafu."""
    if "step_meters" in graph.graph:
        try:
            val = float(graph.graph["step_meters"])
            if val > 0:
                return val
        except (ValueError, TypeError):
            pass

    terrain_edge_dists = [
        float(d["distance_2d"])
        for _, _, d in graph.edges(data=True)
        if d.get("distance_2d", 0) > 0
        and d.get("edge_type", "terrain") == "terrain"
        and not d.get("on_path", d.get("is_trail", False))
    ]
    if terrain_edge_dists:
        return float(min(terrain_edge_dists))

    edge_dists = [
        float(d["distance_2d"])
        for _, _, d in graph.edges(data=True)
        if d.get("distance_2d", 0) > 0
    ]
    if edge_dists:
        return float(min(edge_dists))

    return 100.0


def export_3d_interactive_html(
    graph: nx.DiGraph,
    output_html_path: str,
    title: str = "Model Rzeźby Terenu 3D"
):
    """
    Eksportuje dwuwarstwowy graf terenu i szlaków do samodzielnego pliku HTML z grafiką 3D WebGL (Three.js).
    Trianguluje powierzchnię na węzłach siatki terenu, a węzły i krawędzie szlaków renderuje
    na ich dokładnych oryginalnych współrzędnych w kolorze czerwonym wraz z opcjonalną warstwą łączników.
    """
    nodes = list(graph.nodes(data=True))
    if not nodes:
        raise ValueError("Graf nie zawiera węzłów.")

    def _is_truthy(val) -> bool:
        if isinstance(val, str):
            return val.lower() in ["true", "1"]
        return bool(val)

    terrain_nodes = [
        (nid, d) for nid, d in nodes
        if d.get("node_type", "terrain") == "terrain"
    ]
    if not terrain_nodes:
        terrain_nodes = nodes

    trail_nodes = [
        (nid, d) for nid, d in nodes
        if d.get("node_type") in ("trail", "bridge")
        or (d.get("node_type", "terrain") != "water" and _is_truthy(d.get("on_path", d.get("is_trail", False))))
    ]

    water_nodes = [
        (nid, d) for nid, d in nodes
        if d.get("node_type") == "water"
    ]

    all_xs = np.array([float(d.get("x_metric", d["x"])) for _, d in nodes], dtype=np.float64)
    all_ys = np.array([float(d.get("y_metric", d["y"])) for _, d in nodes], dtype=np.float64)
    all_zs = np.array([float(d["z"]) for _, d in nodes], dtype=np.float64)

    cx = (all_xs.min() + all_xs.max()) / 2.0
    cy = (all_ys.min() + all_ys.max()) / 2.0
    cz_min = float(all_zs.min())
    cz_max = float(all_zs.max())

    scale = max(float(all_xs.max() - all_xs.min()), float(all_ys.max() - all_ys.min()))
    if scale == 0:
        scale = 1.0

    # Normalizacja współrzędnych wyłącznie dla węzłów siatki terenu (powierzchnia 3D)
    t_xs = np.array([float(d.get("x_metric", d["x"])) for _, d in terrain_nodes], dtype=np.float64)
    t_ys = np.array([float(d.get("y_metric", d["y"])) for _, d in terrain_nodes], dtype=np.float64)
    t_zs = np.array([float(d["z"]) for _, d in terrain_nodes], dtype=np.float64)

    t_norm_x = ((t_xs - cx) / scale) * 100.0
    t_norm_z = -((t_ys - cy) / scale) * 100.0
    t_norm_y = ((t_zs - cz_min) / scale) * 100.0 * 2.2

    step_meters = get_graph_step_meters(graph)
    max_edge_metric = step_meters * 1.55

    faces = []
    if len(terrain_nodes) >= 3:
        tri = scipy.spatial.Delaunay(np.column_stack([t_norm_x, t_norm_z]))
        valid_faces = []
        for simplex in tri.simplices:
            p0, p1, p2 = simplex
            d01 = math.hypot(t_xs[p1] - t_xs[p0], t_ys[p1] - t_ys[p0])
            d12 = math.hypot(t_xs[p2] - t_xs[p1], t_ys[p2] - t_ys[p1])
            d20 = math.hypot(t_xs[p0] - t_xs[p2], t_ys[p0] - t_ys[p2])
            if d01 <= max_edge_metric and d12 <= max_edge_metric and d20 <= max_edge_metric:
                valid_faces.extend([int(p0), int(p1), int(p2)])
        faces = valid_faces

    vertices = []
    vertex_colors = []

    def get_terrain_color(height_norm):
        if height_norm < 0.25:
            return [0.18, 0.42, 0.20]  # Doliny i lasy
        elif height_norm < 0.55:
            return [0.35, 0.55, 0.22]  # Regiel dolny/górny
        elif height_norm < 0.78:
            return [0.62, 0.52, 0.30]  # Polany i hale
        else:
            return [0.78, 0.76, 0.72]  # Grzbiety i skały

    node_render_pos = {}
    for i, (nid, _) in enumerate(terrain_nodes):
        rx = round(float(t_norm_x[i]), 3)
        ry = round(float(t_norm_y[i]), 3)
        rz = round(float(t_norm_z[i]), 3)
        vertices.extend([rx, ry, rz])
        h_norm = (t_zs[i] - cz_min) / (cz_max - cz_min) if (cz_max - cz_min) > 0 else 0.5
        vertex_colors.extend(get_terrain_color(h_norm))
        node_render_pos[nid] = (rx, ry, rz)

    # Wspólne drzewo cKDTree na węzłach siatki terenu do wyznaczania wysokości powierzchni pod warstwami
    k_surf = min(4, len(terrain_nodes))
    terrain_tree = scipy.spatial.cKDTree(np.column_stack([t_norm_x, t_norm_z])) if (trail_nodes or water_nodes) else None

    def _compute_overlay_positions(overlay_nodes, y_offset: float):
        o_xs = np.array([float(d.get("x_metric", d["x"])) for _, d in overlay_nodes], dtype=np.float64)
        o_ys = np.array([float(d.get("y_metric", d["y"])) for _, d in overlay_nodes], dtype=np.float64)
        o_zs = np.array([float(d["z"]) for _, d in overlay_nodes], dtype=np.float64)

        o_norm_x = ((o_xs - cx) / scale) * 100.0
        o_norm_z = -((o_ys - cy) / scale) * 100.0
        o_norm_y = ((o_zs - cz_min) / scale) * 100.0 * 2.2

        s_dists, s_idxs = terrain_tree.query(np.column_stack([o_norm_x, o_norm_z]), k=k_surf)
        if k_surf == 1:
            s_dists = s_dists[:, np.newaxis]
            s_idxs = s_idxs[:, np.newaxis]

        weights = 1.0 / np.maximum(s_dists, 1e-6) ** 2
        surf_y = np.sum(weights * t_norm_y[s_idxs], axis=1) / np.sum(weights, axis=1)
        vis_y = np.maximum(o_norm_y, surf_y) + y_offset

        verts_flat = []
        for idx_o, (nid, _) in enumerate(overlay_nodes):
            rx = round(float(o_norm_x[idx_o]), 3)
            ry = round(float(vis_y[idx_o]), 3)
            rz = round(float(o_norm_z[idx_o]), 3)
            node_render_pos[nid] = (rx, ry, rz)
            verts_flat.extend([rx, ry, rz])
        return verts_flat

    # Węzły wodne (niebieskie, lekko poniżej poziomu szlaków/mostów aby mosty były na wierzchu)
    water_node_vertices = _compute_overlay_positions(water_nodes, y_offset=0.045) if water_nodes else []
    water_nodes_count = len(water_nodes)

    # Węzły szlaków i mostów (czerwone, na wierzchu)
    trail_node_vertices = _compute_overlay_positions(trail_nodes, y_offset=0.068) if trail_nodes else []
    trail_nodes_count = len(trail_nodes)

    # Wyodrębnienie krawędzi szlaków (czerwone), wód (niebieskie) oraz łączników (bursztynowe)
    trail_edge_vertices = []
    trail_edges_count = 0
    seen_trail_edges = set()

    river_edge_vertices = []
    river_edges_count = 0
    seen_river_edges = set()

    stream_edge_vertices = []
    stream_edges_count = 0
    seen_stream_edges = set()

    connector_edge_vertices = []
    connector_edges_count = 0
    seen_connector_edges = set()

    for u, v, d in graph.edges(data=True):
        edge_type = d.get("edge_type")
        is_trail = _is_truthy(d.get("on_path", d.get("is_trail", False)))
        is_stream = _is_truthy(d.get("is_stream", False))

        if edge_type in ("trail", "bridge") or (edge_type is None and is_trail):
            edge_key = (u, v) if u < v else (v, u)
            if edge_key in seen_trail_edges:
                continue
            seen_trail_edges.add(edge_key)
            if u in node_render_pos and v in node_render_pos:
                trail_edges_count += 1
                ux, uy, uz = node_render_pos[u]
                vx, vy, vz = node_render_pos[v]
                trail_edge_vertices.extend([ux, uy, uz, vx, vy, vz])
        elif edge_type in ("river", "water_body"):
            edge_key = (u, v) if u < v else (v, u)
            if edge_key in seen_river_edges:
                continue
            seen_river_edges.add(edge_key)
            if u in node_render_pos and v in node_render_pos:
                river_edges_count += 1
                ux, uy, uz = node_render_pos[u]
                vx, vy, vz = node_render_pos[v]
                river_edge_vertices.extend([ux, uy, uz, vx, vy, vz])
        elif edge_type == "stream" or is_stream:
            edge_key = (u, v) if u < v else (v, u)
            if edge_key in seen_stream_edges:
                continue
            seen_stream_edges.add(edge_key)
            if u in node_render_pos and v in node_render_pos:
                stream_edges_count += 1
                ux, uy, uz = node_render_pos[u]
                vx, vy, vz = node_render_pos[v]
                stream_edge_vertices.extend([ux, uy, uz, vx, vy, vz])
        elif edge_type == "connector":
            edge_key = (u, v) if u < v else (v, u)
            if edge_key in seen_connector_edges:
                continue
            seen_connector_edges.add(edge_key)
            if u in node_render_pos and v in node_render_pos:
                connector_edges_count += 1
                ux, uy, uz = node_render_pos[u]
                vx, vy, vz = node_render_pos[v]
                connector_edge_vertices.extend([ux, round(uy + 0.02, 3), uz, vx, round(vy + 0.02, 3), vz])

    data_payload = {
        "vertices": vertices,
        "faces": faces,
        "colors": vertex_colors,
        "trail_node_vertices": trail_node_vertices,
        "trail_edge_vertices": trail_edge_vertices,
        "water_node_vertices": water_node_vertices,
        "river_edge_vertices": river_edge_vertices,
        "stream_edge_vertices": stream_edge_vertices,
        "connector_edge_vertices": connector_edge_vertices,
        "stats": {
            "node_count": len(nodes),
            "terrain_nodes_count": len(terrain_nodes),
            "edge_count": graph.number_of_edges(),
            "trail_nodes_count": trail_nodes_count,
            "trail_edges_count": trail_edges_count,
            "water_nodes_count": water_nodes_count,
            "river_edges_count": river_edges_count,
            "stream_edges_count": stream_edges_count,
            "connector_edges_count": connector_edges_count,
            "step_meters": round(float(step_meters), 1),
            "min_z": round(float(cz_min), 1),
            "max_z": round(float(cz_max), 1),
        }
    }

    html_content = f"""<!DOCTYPE html>
<html lang="pl">
<head>
  <meta charset="UTF-8">
  <title>{title}</title>
  <style>
    body {{
      margin: 0;
      padding: 0;
      overflow: hidden;
      background: radial-gradient(circle at 50% 30%, #1e293b, #0f172a);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      color: #f8fafc;
    }}
    #canvas-container {{
      width: 100vw;
      height: 100vh;
      display: block;
    }}
    #ui-panel {{
      position: absolute;
      top: 20px;
      left: 20px;
      background: rgba(15, 23, 42, 0.92);
      backdrop-filter: blur(12px);
      padding: 16px 20px;
      border-radius: 12px;
      border: 1px solid rgba(255, 255, 255, 0.15);
      box-shadow: 0 8px 32px rgba(0, 0, 0, 0.45);
      max-width: 350px;
      pointer-events: auto;
      z-index: 50;
      transition: opacity 0.2s ease, transform 0.2s ease;
    }}
    .panel-header {{
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      margin-bottom: 12px;
      gap: 10px;
    }}
    .panel-header h1 {{
      font-size: 14px;
      margin: 0;
      font-weight: 700;
      color: #38bdf8;
      line-height: 1.35;
    }}
    .btn-close {{
      background: rgba(255, 255, 255, 0.08);
      border: 1px solid rgba(255, 255, 255, 0.15);
      color: #94a3b8;
      border-radius: 6px;
      padding: 3px 8px;
      font-size: 11px;
      font-weight: 600;
      cursor: pointer;
      transition: all 0.2s;
      flex-shrink: 0;
    }}
    .btn-close:hover {{
      background: rgba(239, 68, 68, 0.25);
      color: #fca5a5;
      border-color: rgba(239, 68, 68, 0.4);
    }}
    .stat-row {{
      display: flex;
      justify-content: space-between;
      font-size: 12px;
      margin: 5px 0;
      color: #cbd5e1;
    }}
    .stat-row.trail-stat {{
      color: #fca5a5;
      font-weight: 500;
    }}
    .stat-val {{
      font-weight: 600;
      color: #f1f5f9;
    }}
    .stat-val.red {{
      color: #ff1e42;
    }}
    .separator {{
      height: 1px;
      background: rgba(255, 255, 255, 0.1);
      margin: 10px 0;
    }}
    .btn {{
      margin-top: 8px;
      width: 100%;
      background: #0284c7;
      color: white;
      border: none;
      padding: 8px 12px;
      border-radius: 6px;
      cursor: pointer;
      font-weight: 600;
      font-size: 12px;
      transition: background 0.2s;
    }}
    .btn:hover {{
      background: #0369a1;
    }}
    .btn-danger {{
      background: #dc2626;
    }}
    .btn-danger:hover {{
      background: #b91c1c;
    }}
    .btn-secondary {{
      background: rgba(255, 255, 255, 0.12);
      color: #cbd5e1;
    }}
    .btn-secondary:hover {{
      background: rgba(255, 255, 255, 0.20);
      color: #ffffff;
    }}
    #btn-show-panel {{
      display: none;
      position: absolute;
      top: 20px;
      left: 20px;
      background: rgba(15, 23, 42, 0.90);
      backdrop-filter: blur(10px);
      padding: 8px 14px;
      border-radius: 8px;
      border: 1px solid rgba(255, 255, 255, 0.15);
      color: #38bdf8;
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
      box-shadow: 0 4px 16px rgba(0, 0, 0, 0.35);
      transition: background 0.2s, color 0.2s;
      z-index: 50;
    }}
    #btn-show-panel:hover {{
      background: #0284c7;
      color: #ffffff;
    }}
    .legend-box {{
      display: flex;
      align-items: center;
      gap: 8px;
      font-size: 11px;
      margin-top: 4px;
      color: #94a3b8;
    }}
    .color-dot {{
      width: 10px;
      height: 10px;
      border-radius: 50%;
      display: inline-block;
    }}
  </style>
  <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
</head>
<body>
  <div id="canvas-container"></div>

  <button id="btn-show-panel">Pokaż panel</button>

  <div id="ui-panel">
    <div class="panel-header">
      <h1>{title}</h1>
      <button class="btn-close" id="btn-close-panel" title="Schowaj panel">Schowaj</button>
    </div>
    <div class="stat-row">
      <span>Węzły siatki terenu:</span>
      <span class="stat-val">{data_payload['stats']['terrain_nodes_count']:,}</span>
    </div>
    <div class="stat-row">
      <span>Krawędzie ogółem:</span>
      <span class="stat-val">{data_payload['stats']['edge_count']:,}</span>
    </div>
    <div class="stat-row">
      <span>Rozdzielczość (krok):</span>
      <span class="stat-val">{data_payload['stats']['step_meters']} m</span>
    </div>
    <div class="stat-row">
      <span>Wysokość min / max:</span>
      <span class="stat-val">{data_payload['stats']['min_z']} / {data_payload['stats']['max_z']} m</span>
    </div>

    <div class="separator"></div>

    <div class="stat-row trail-stat">
      <span>Węzły szlaków (oryginalne):</span>
      <span class="stat-val red">{data_payload['stats']['trail_nodes_count']:,}</span>
    </div>
    <div class="stat-row trail-stat">
      <span>Odcinki szlaków / mostów:</span>
      <span class="stat-val red">{data_payload['stats']['trail_edges_count']:,}</span>
    </div>
    <div class="stat-row" style="color: #7dd3fc; font-weight: 500;">
      <span>Węzły wodne (rzeki/potoki):</span>
      <span class="stat-val" style="color: #38bdf8;">{data_payload['stats']['water_nodes_count']:,}</span>
    </div>
    <div class="stat-row" style="color: #7dd3fc;">
      <span>Odcinki rzek / potoków:</span>
      <span class="stat-val" style="color: #38bdf8;">{data_payload['stats']['river_edges_count']:,} / {data_payload['stats']['stream_edges_count']:,}</span>
    </div>
    <div class="stat-row">
      <span>Łączniki z siatką:</span>
      <span class="stat-val" style="color: #fbbf24;">{data_payload['stats']['connector_edges_count']:,}</span>
    </div>

    <div class="legend-box">
      <span class="color-dot" style="background: #ff1e42;"></span>
      <span>Czerwone: Szlaki turystyczne i mosty</span>
    </div>
    <div class="legend-box">
      <span class="color-dot" style="background: #0284c7;"></span>
      <span>Ciemnoniebieskie: Rzeki i zbiorniki (nieprzekraczalne)</span>
    </div>
    <div class="legend-box">
      <span class="color-dot" style="background: #38bdf8;"></span>
      <span>Jasnoniebieskie: Potoki górskie (is_stream)</span>
    </div>
    <div class="legend-box">
      <span class="color-dot" style="background: #f59e0b;"></span>
      <span>Bursztynowe: Łączniki z siatką terenu</span>
    </div>

    <div class="separator"></div>

    <button class="btn btn-danger" id="toggle-trails">Ukryj linie szlaków (Czerwone)</button>
    <button class="btn" id="toggle-water" style="background: #0369a1;">Ukryj rzeki i potoki (Niebieskie)</button>
    <button class="btn btn-secondary" id="toggle-trail-nodes">Ukryj węzły szlaków i wód</button>
    <button class="btn btn-secondary" id="toggle-connectors">Pokaż łączniki z siatką</button>
    <button class="btn" id="toggle-wireframe">Przełącz siatkę terenu (Wireframe)</button>
  </div>

  <script>
    const data = {json.dumps(data_payload, separators=(',', ':'))};

    // 1. Obsługa zwijania / rozwijania panelu
    const panel = document.getElementById('ui-panel');
    const showBtn = document.getElementById('btn-show-panel');
    const closeBtn = document.getElementById('btn-close-panel');

    closeBtn.addEventListener('click', () => {{
      panel.style.display = 'none';
      showBtn.style.display = 'block';
    }});

    showBtn.addEventListener('click', () => {{
      panel.style.display = 'block';
      showBtn.style.display = 'none';
    }});

    // 2. Scena Three.js
    const container = document.getElementById('canvas-container');
    const scene = new THREE.Scene();
    scene.fog = new THREE.FogExp2(0x0f172a, 0.003);

    const camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 0.1, 1000);
    camera.position.set(0, 65, 105);

    const renderer = new THREE.WebGLRenderer({{ antialias: true, alpha: true }});
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.setPixelRatio(window.devicePixelRatio);
    renderer.shadowMap.enabled = true;
    container.appendChild(renderer.domElement);

    const controls = new THREE.OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.05;
    controls.maxPolarAngle = Math.PI / 2 - 0.02;

    // 3. Oświetlenie
    const ambientLight = new THREE.AmbientLight(0xffffff, 0.65);
    scene.add(ambientLight);

    const sunLight = new THREE.DirectionalLight(0xfffaed, 0.95);
    sunLight.position.set(60, 100, 40);
    sunLight.castShadow = true;
    scene.add(sunLight);

    const fillLight = new THREE.DirectionalLight(0x93c5fd, 0.35);
    fillLight.position.set(-60, 40, -40);
    scene.add(fillLight);

    // 4. Geometria powierzchni stoku (wyłącznie węzły siatki terenu)
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.Float32BufferAttribute(data.vertices, 3));
    geometry.setAttribute('color', new THREE.Float32BufferAttribute(data.colors, 3));
    geometry.setIndex(data.faces);
    geometry.computeVertexNormals();

    const material = new THREE.MeshLambertMaterial({{
      vertexColors: true,
      side: THREE.DoubleSide,
      wireframe: false
    }});

    const terrainMesh = new THREE.Mesh(geometry, material);
    terrainMesh.receiveShadow = true;
    scene.add(terrainMesh);

    // 5. Wyraziste, ostre linie szlaków turystycznych i mostów (czerwień)
    let trailLinesMesh = null;
    if (data.trail_edge_vertices && data.trail_edge_vertices.length > 0) {{
      const trailLinesGeom = new THREE.BufferGeometry();
      trailLinesGeom.setAttribute('position', new THREE.Float32BufferAttribute(data.trail_edge_vertices, 3));
      const trailLinesMat = new THREE.LineBasicMaterial({{
        color: 0xff1e42,
        linewidth: 2,
        transparent: false,
        depthTest: true
      }});
      trailLinesMesh = new THREE.LineSegments(trailLinesGeom, trailLinesMat);
      scene.add(trailLinesMesh);
    }}

    // 5b. Rzeki i zbiorniki wodne (wyrazisty głęboki błękit)
    let riverLinesMesh = null;
    if (data.river_edge_vertices && data.river_edge_vertices.length > 0) {{
      const riverGeom = new THREE.BufferGeometry();
      riverGeom.setAttribute('position', new THREE.Float32BufferAttribute(data.river_edge_vertices, 3));
      const riverMat = new THREE.LineBasicMaterial({{
        color: 0x0284c7,
        linewidth: 2,
        transparent: false,
        depthTest: true
      }});
      riverLinesMesh = new THREE.LineSegments(riverGeom, riverMat);
      scene.add(riverLinesMesh);
    }}

    // 5c. Potoki górskie (jasnoniebieski)
    let streamLinesMesh = null;
    if (data.stream_edge_vertices && data.stream_edge_vertices.length > 0) {{
      const streamGeom = new THREE.BufferGeometry();
      streamGeom.setAttribute('position', new THREE.Float32BufferAttribute(data.stream_edge_vertices, 3));
      const streamMat = new THREE.LineBasicMaterial({{
        color: 0x38bdf8,
        linewidth: 1,
        transparent: true,
        opacity: 0.9,
        depthTest: true
      }});
      streamLinesMesh = new THREE.LineSegments(streamGeom, streamMat);
      scene.add(streamLinesMesh);
    }}

    // 6. Czerwone węzły szlaków na oryginalnych współrzędnych
    let trailPointsMesh = null;
    if (data.trail_node_vertices && data.trail_node_vertices.length > 0) {{
      const trailPointsGeom = new THREE.BufferGeometry();
      trailPointsGeom.setAttribute('position', new THREE.Float32BufferAttribute(data.trail_node_vertices, 3));
      const trailPointsMat = new THREE.PointsMaterial({{
        size: 0.35,
        color: 0xff2a4b,
        sizeAttenuation: true,
        transparent: true,
        opacity: 0.9
      }});
      trailPointsMesh = new THREE.Points(trailPointsGeom, trailPointsMat);
      trailPointsMesh.visible = true;
      scene.add(trailPointsMesh);
    }}

    // 6b. Niebieskie węzły wodne na oryginalnych współrzędnych
    let waterPointsMesh = null;
    if (data.water_node_vertices && data.water_node_vertices.length > 0) {{
      const waterPointsGeom = new THREE.BufferGeometry();
      waterPointsGeom.setAttribute('position', new THREE.Float32BufferAttribute(data.water_node_vertices, 3));
      const waterPointsMat = new THREE.PointsMaterial({{
        size: 0.30,
        color: 0x38bdf8,
        sizeAttenuation: true,
        transparent: true,
        opacity: 0.85
      }});
      waterPointsMesh = new THREE.Points(waterPointsGeom, waterPointsMat);
      waterPointsMesh.visible = true;
      scene.add(waterPointsMesh);
    }}

    // 7. Krawędzie łącznikowe z siatką terenu (domyślnie ukryte)
    let connectorLinesMesh = null;
    if (data.connector_edge_vertices && data.connector_edge_vertices.length > 0) {{
      const connGeom = new THREE.BufferGeometry();
      connGeom.setAttribute('position', new THREE.Float32BufferAttribute(data.connector_edge_vertices, 3));
      const connMat = new THREE.LineBasicMaterial({{
        color: 0xf59e0b,
        transparent: true,
        opacity: 0.55,
        depthTest: true
      }});
      connectorLinesMesh = new THREE.LineSegments(connGeom, connMat);
      connectorLinesMesh.visible = false;
      scene.add(connectorLinesMesh);
    }}

    // 8. Przełączanie widoczności linii szlaków
    let trailsVisible = true;
    const btnToggleTrails = document.getElementById('toggle-trails');
    if (btnToggleTrails) {{
      btnToggleTrails.addEventListener('click', () => {{
        trailsVisible = !trailsVisible;
        if (trailLinesMesh) trailLinesMesh.visible = trailsVisible;
        btnToggleTrails.innerText = trailsVisible ? "Ukryj linie szlaków (Czerwone)" : "Pokaż linie szlaków (Czerwone)";
      }});
    }}

    // 8b. Przełączanie widoczności rzek i potoków
    let waterVisible = true;
    const btnToggleWater = document.getElementById('toggle-water');
    if (btnToggleWater) {{
      btnToggleWater.addEventListener('click', () => {{
        waterVisible = !waterVisible;
        if (riverLinesMesh) riverLinesMesh.visible = waterVisible;
        if (streamLinesMesh) streamLinesMesh.visible = waterVisible;
        if (waterPointsMesh) waterPointsMesh.visible = waterVisible && trailNodesVisible;
        btnToggleWater.innerText = waterVisible ? "Ukryj rzeki i potoki (Niebieskie)" : "Pokaż rzeki i potoki (Niebieskie)";
      }});
    }}

    // 9. Przełączanie widoczności węzłów szlaków i wód
    let trailNodesVisible = true;
    const btnToggleNodes = document.getElementById('toggle-trail-nodes');
    if (btnToggleNodes) {{
      btnToggleNodes.addEventListener('click', () => {{
        trailNodesVisible = !trailNodesVisible;
        if (trailPointsMesh) trailPointsMesh.visible = trailNodesVisible;
        if (waterPointsMesh) waterPointsMesh.visible = trailNodesVisible && waterVisible;
        btnToggleNodes.innerText = trailNodesVisible ? "Ukryj węzły szlaków i wód" : "Pokaż węzły szlaków i wód";
      }});
    }}

    // 10. Przełączanie widoczności krawędzi łącznikowych
    let connectorsVisible = false;
    const btnToggleConnectors = document.getElementById('toggle-connectors');
    if (btnToggleConnectors) {{
      btnToggleConnectors.addEventListener('click', () => {{
        connectorsVisible = !connectorsVisible;
        if (connectorLinesMesh) connectorLinesMesh.visible = connectorsVisible;
        btnToggleConnectors.innerText = connectorsVisible ? "Ukryj łączniki z siatką" : "Pokaż łączniki z siatką";
      }});
    }}

    // 11. Przełączanie siatki krawędzi (Wireframe)
    let isWireframe = false;
    document.getElementById('toggle-wireframe').addEventListener('click', () => {{
      isWireframe = !isWireframe;
      material.wireframe = isWireframe;
    }});

    // 12. Pętla renderująca
    function animate() {{
      requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, camera);
    }}
    animate();

    window.addEventListener('resize', () => {{
      camera.aspect = window.innerWidth / window.innerHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(window.innerWidth, window.innerHeight);
    }});
  </script>
</body>
</html>
"""
    Path(output_html_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_html_path, "w", encoding="utf-8") as f:
        f.write(html_content)

    print(f" -> Zapisano interaktywny model 3D (HTML/WebGL) w: {output_html_path}")
    if trail_nodes_count > 0 or trail_edges_count > 0 or water_nodes_count > 0:
        print(
            f"    * Szlaki (czerwone): {trail_edges_count:,} odcinków, {trail_nodes_count:,} węzłów | "
            f"Wody (niebieskie): {river_edges_count:,} rzek/zb., {stream_edges_count:,} potoków, {water_nodes_count:,} węzłów | "
            f"Łączniki: {connector_edges_count:,}."
        )
