"""
Generator interaktywnego odtwarzacza 3D WebGL (Three.js) dla zapisanych symulacji GOPR (`*.replay.json`)
na pełnym dwuwarstwowym grafie terenu `gorce_terrain_grid.pkl`.

Kluczowe cechy architektury:
1. Siatka 3D terenu (~95 tys. węzłów DEM, szlaki, rzeki, potoki, krawędzie quadów) jest generowana raz
   do pliku `gorce_replay_3d.html`, wraz z macierzą normalizacji `transform`.
2. Odtwarzacz działa po dwukliku w przeglądarce (`file://`, bez serwera) — dowolny plik `*.replay.json`
   wczytuje się przez przycisk wyboru pliku lub *Drag & Drop*.
3. Opcjonalny tryb `embedded_replay` (`--bundle-html`) pozwala osadzić wybrany przebieg bezpośrednio
   wewnątrz pliku HTML (gotowy pojedynczy plik na prezentację) bez utraty możliwości wczytania kolejnych.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Dict, Optional, Union

import networkx as nx

from data.visualizers.terrain_visualizer import build_terrain_3d_payload
from src.visualization.replay_schema import ReplayArchive

_EMBEDDED_REPLAY_PLACEHOLDER = "/*__GOPR_EMBEDDED_REPLAY_START__*/null/*__GOPR_EMBEDDED_REPLAY_END__*/"
_EMBEDDED_REPLAY_REGEX = re.compile(
    r"/\*__GOPR_EMBEDDED_REPLAY_START__\*/.*?/\*__GOPR_EMBEDDED_REPLAY_END__\*/",
    re.DOTALL,
)


def _build_viewer_html_document(
    terrain_payload: Dict[str, Any],
    title: str = "GOPR Gorce 3D — Odtwarzacz Akcji Ratunkowych (DES + WiSAR)",
    embedded_replay_dict: Optional[Dict[str, Any]] = None,
) -> str:
    terrain_json = json.dumps(terrain_payload, separators=(",", ":"))
    if embedded_replay_dict is not None:
        replay_js_expr = (
            "/*__GOPR_EMBEDDED_REPLAY_START__*/"
            + json.dumps(embedded_replay_dict, ensure_ascii=False, separators=(",", ":"))
            + "/*__GOPR_EMBEDDED_REPLAY_END__*/"
        )
    else:
        replay_js_expr = _EMBEDDED_REPLAY_PLACEHOLDER

    template = """<!DOCTYPE html>
<html lang="pl">
<head>
  <meta charset="UTF-8">
  <title>__TITLE__</title>
  <style>
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 0;
      overflow: hidden;
      background: radial-gradient(circle at 50% 25%, #1e293b, #090d16);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      color: #f8fafc;
      user-select: none;
    }
    #canvas-container {
      width: 100vw;
      height: 100vh;
      display: block;
      position: relative;
    }
    #labels-layer {
      position: fixed;
      inset: 0;
      pointer-events: none;
      overflow: hidden;
      z-index: 20;
    }
    /* Pływające etykiety 3D -> 2D */
    .world-label {
      position: absolute;
      transform: translate(-50%, -100%);
      pointer-events: auto;
      white-space: nowrap;
      font-size: 11px;
      border-radius: 7px;
      padding: 4px 7px;
      backdrop-filter: blur(6px);
      box-shadow: 0 4px 14px rgba(0, 0, 0, 0.5);
      transition: border-color 0.15s;
    }
    .base-label {
      background: rgba(15, 23, 42, 0.86);
      border: 1px solid rgba(56, 189, 248, 0.55);
      color: #e0f2fe;
      cursor: pointer;
    }
    .base-label.prm {
      border-color: rgba(52, 211, 153, 0.75);
    }
    .base-label.inactive {
      background: rgba(15, 23, 42, 0.60);
      border: 1px dashed rgba(148, 163, 184, 0.45);
      color: #94a3b8;
      font-size: 10px;
    }
    .patrol-label {
      background: rgba(15, 23, 42, 0.90);
      border: 1px solid rgba(255, 255, 255, 0.25);
      color: #f8fafc;
      cursor: pointer;
    }
    .patrol-label:hover, .patrol-label.followed {
      border-color: #38bdf8;
      box-shadow: 0 0 0 2px rgba(56, 189, 248, 0.35), 0 6px 18px rgba(0,0,0,0.6);
    }
    .patrol-energy-track {
      width: 100%;
      height: 3px;
      background: rgba(255, 255, 255, 0.15);
      border-radius: 2px;
      margin-top: 3px;
      overflow: hidden;
    }
    .patrol-energy-fill {
      height: 100%;
      border-radius: 2px;
    }
    .inc-label {
      background: rgba(15, 23, 42, 0.90);
      border: 1.5px solid #38bdf8;
      color: #f8fafc;
      cursor: pointer;
      font-weight: 600;
    }
    .pill {
      display: inline-block;
      padding: 1px 5px;
      border-radius: 4px;
      font-size: 9px;
      font-weight: 700;
      margin-left: 3px;
      letter-spacing: 0.02em;
    }
    .pill-quad { background: #a21caf; color: #fae8ff; }
    .pill-aed { background: #dc2626; color: #fee2e2; }
    .pill-str { background: #d97706; color: #fef3c7; }
    .pill-prm { background: #059669; color: #d1fae5; }
    .pill-fr { background: #0284c7; color: #e0f2fe; }

    /* Górny pasek narzędziowy */
    #top-bar {
      position: fixed;
      top: 14px;
      left: 50%;
      transform: translateX(-50%);
      z-index: 60;
      display: flex;
      align-items: center;
      gap: 10px;
      background: rgba(15, 23, 42, 0.92);
      backdrop-filter: blur(12px);
      padding: 8px 14px;
      border-radius: 12px;
      border: 1px solid rgba(255, 255, 255, 0.16);
      box-shadow: 0 8px 28px rgba(0, 0, 0, 0.5);
    }
    .top-title {
      font-size: 13px;
      font-weight: 700;
      color: #38bdf8;
      margin-right: 4px;
    }
    .top-sub {
      font-size: 11px;
      color: #cbd5e1;
      max-width: 320px;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }
    .btn-top {
      background: #0284c7;
      color: #fff;
      border: none;
      border-radius: 7px;
      padding: 6px 11px;
      font-size: 11px;
      font-weight: 600;
      cursor: pointer;
      transition: background 0.15s;
    }
    .btn-top:hover { background: #0369a1; }
    .btn-top.secondary {
      background: rgba(255, 255, 255, 0.10);
      color: #e2e8f0;
      border: 1px solid rgba(255, 255, 255, 0.15);
    }
    .btn-top.secondary:hover { background: rgba(255, 255, 255, 0.20); }
    .btn-top.follow-active {
      background: rgba(16, 185, 129, 0.25);
      border: 1px solid #34d399;
      color: #a7f3d0;
    }

    /* Panele boczne */
    .side-panel {
      position: fixed;
      top: 66px;
      bottom: 94px;
      width: 330px;
      background: rgba(15, 23, 42, 0.90);
      backdrop-filter: blur(12px);
      border-radius: 12px;
      border: 1px solid rgba(255, 255, 255, 0.14);
      box-shadow: 0 8px 32px rgba(0, 0, 0, 0.45);
      z-index: 50;
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }
    #left-panel { left: 14px; }
    #right-panel { right: 14px; width: 350px; }
    .panel-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 10px 14px;
      border-bottom: 1px solid rgba(255, 255, 255, 0.10);
      background: rgba(30, 41, 59, 0.55);
    }
    .panel-head h2 {
      margin: 0;
      font-size: 12px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: #7dd3fc;
    }
    .panel-scroll {
      flex: 1;
      overflow-y: auto;
      padding: 10px 14px;
    }
    .panel-scroll::-webkit-scrollbar { width: 6px; }
    .panel-scroll::-webkit-scrollbar-thumb { background: rgba(148, 163, 184, 0.35); border-radius: 3px; }

    .btn-mini {
      background: rgba(255, 255, 255, 0.08);
      border: 1px solid rgba(255, 255, 255, 0.15);
      color: #cbd5e1;
      border-radius: 5px;
      padding: 2px 7px;
      font-size: 10px;
      cursor: pointer;
    }
    .btn-mini:hover { background: rgba(255, 255, 255, 0.18); color: #fff; }
    .panel-restore-btn {
      display: none;
      position: fixed;
      top: 70px;
      z-index: 55;
      background: rgba(15, 23, 42, 0.92);
      border: 1px solid rgba(56, 189, 248, 0.4);
      color: #7dd3fc;
      padding: 7px 12px;
      border-radius: 8px;
      font-size: 11px;
      font-weight: 600;
      cursor: pointer;
    }
    #restore-left { left: 14px; }
    #restore-right { right: 14px; }

    /* Sekcje w lewym panelu */
    .sec-title {
      font-size: 10px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: #94a3b8;
      margin: 10px 0 6px 0;
    }
    .sec-title:first-child { margin-top: 0; }
    .kpi-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 6px;
    }
    .kpi-card {
      background: rgba(30, 41, 59, 0.65);
      border: 1px solid rgba(255, 255, 255, 0.08);
      border-radius: 8px;
      padding: 7px 9px;
    }
    .kpi-lbl { font-size: 10px; color: #94a3b8; }
    .kpi-val { font-size: 15px; font-weight: 700; color: #f8fafc; margin-top: 2px; }
    .kpi-val.accent { color: #38bdf8; }
    .kpi-val.crit { color: #f87171; }
    .kpi-val.ok { color: #34d399; }

    .weather-strip {
      background: rgba(30, 41, 59, 0.55);
      border: 1px solid rgba(255, 255, 255, 0.08);
      border-radius: 8px;
      padding: 7px 9px;
      font-size: 11px;
      color: #cbd5e1;
      line-height: 1.45;
    }

    .base-card {
      background: rgba(30, 41, 59, 0.6);
      border: 1px solid rgba(255, 255, 255, 0.09);
      border-radius: 8px;
      padding: 7px 9px;
      margin-bottom: 6px;
      cursor: pointer;
      transition: border-color 0.15s;
    }
    .base-card:hover { border-color: #38bdf8; }
    .base-card-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 11px;
      font-weight: 600;
      color: #e2e8f0;
      margin-bottom: 4px;
    }
    .base-card-stats {
      display: flex;
      gap: 8px;
      font-size: 10px;
      color: #94a3b8;
    }
    .base-card-stats b { color: #f1f5f9; }

    .layer-check {
      display: flex;
      align-items: center;
      gap: 7px;
      font-size: 11px;
      color: #cbd5e1;
      margin: 5px 0;
      cursor: pointer;
    }
    .layer-check input { cursor: pointer; accent-color: #0284c7; }
    .swatch {
      width: 10px;
      height: 10px;
      border-radius: 50%;
      display: inline-block;
      flex-shrink: 0;
    }

    /* Dziennik zdarzeń w prawym panelu */
    .filter-bar {
      display: flex;
      gap: 4px;
      padding: 7px 10px;
      border-bottom: 1px solid rgba(255, 255, 255, 0.08);
      flex-wrap: wrap;
    }
    .filter-chip {
      background: rgba(255, 255, 255, 0.07);
      border: 1px solid rgba(255, 255, 255, 0.12);
      color: #cbd5e1;
      font-size: 10px;
      border-radius: 999px;
      padding: 2px 8px;
      cursor: pointer;
    }
    .filter-chip.active {
      background: #0284c7;
      border-color: #38bdf8;
      color: #fff;
      font-weight: 600;
    }
    .ev-item {
      padding: 7px 9px;
      border-radius: 7px;
      border-left: 3px solid #475569;
      background: rgba(30, 41, 59, 0.55);
      margin-bottom: 6px;
      cursor: pointer;
      transition: background 0.12s, opacity 0.15s;
    }
    .ev-item:hover { background: rgba(51, 65, 85, 0.85); }
    .ev-item.future { opacity: 0.40; }
    .ev-item.current { box-shadow: inset 0 0 0 1px rgba(56, 189, 248, 0.6); background: rgba(14, 116, 144, 0.28); }
    .ev-item.sev-critical { border-left-color: #ef4444; }
    .ev-item.sev-high { border-left-color: #f97316; }
    .ev-item.sev-triage { border-left-color: #f43f5e; background: rgba(159, 18, 57, 0.25); }
    .ev-item.sev-quad { border-left-color: #e879f9; }
    .ev-item.sev-search { border-left-color: #eab308; }
    .ev-item.sev-warning { border-left-color: #fbbf24; }
    .ev-item.sev-success { border-left-color: #10b981; }
    .ev-item.sev-info { border-left-color: #38bdf8; }
    .ev-head {
      display: flex;
      justify-content: space-between;
      font-size: 11px;
      font-weight: 600;
      color: #f1f5f9;
      margin-bottom: 2px;
    }
    .ev-time { color: #7dd3fc; font-variant-numeric: tabular-nums; margin-left: 6px; flex-shrink: 0; }
    .ev-msg { font-size: 10.5px; color: #cbd5e1; line-height: 1.35; user-select: text; }

    /* Dolny pasek osi czasu */
    #timeline-bar {
      position: fixed;
      left: 14px;
      right: 14px;
      bottom: 12px;
      height: 70px;
      background: rgba(15, 23, 42, 0.94);
      backdrop-filter: blur(14px);
      border-radius: 12px;
      border: 1px solid rgba(255, 255, 255, 0.16);
      box-shadow: 0 10px 32px rgba(0, 0, 0, 0.55);
      z-index: 60;
      padding: 8px 16px;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
    }
    .tl-controls {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }
    .tl-btns {
      display: flex;
      align-items: center;
      gap: 6px;
    }
    .btn-tl {
      background: rgba(255, 255, 255, 0.10);
      border: 1px solid rgba(255, 255, 255, 0.16);
      color: #f1f5f9;
      border-radius: 6px;
      padding: 4px 10px;
      font-size: 11px;
      font-weight: 600;
      cursor: pointer;
    }
    .btn-tl:hover { background: rgba(255, 255, 255, 0.22); }
    .btn-tl.play {
      background: #0284c7;
      border-color: #38bdf8;
      min-width: 78px;
    }
    .btn-tl.play:hover { background: #0369a1; }
    .speed-select {
      background: rgba(30, 41, 59, 0.9);
      color: #e2e8f0;
      border: 1px solid rgba(255, 255, 255, 0.18);
      border-radius: 6px;
      padding: 3px 7px;
      font-size: 11px;
      font-weight: 600;
    }
    .clock-box {
      font-size: 13px;
      font-weight: 700;
      color: #38bdf8;
      font-variant-numeric: tabular-nums;
    }
    .clock-box span {
      color: #94a3b8;
      font-weight: 500;
      font-size: 11px;
      margin-left: 8px;
    }
    .scrubber-wrap {
      position: relative;
      width: 100%;
      height: 22px;
      display: flex;
      align-items: center;
    }
    #time-slider {
      width: 100%;
      margin: 0;
      cursor: pointer;
      accent-color: #38bdf8;
      z-index: 2;
      position: relative;
      background: transparent;
    }
    #timeline-markers {
      position: absolute;
      left: 6px;
      right: 6px;
      top: 2px;
      bottom: 2px;
      pointer-events: none;
      z-index: 1;
    }
    .tl-tick {
      position: absolute;
      top: 0;
      bottom: 0;
      width: 2px;
      border-radius: 1px;
      opacity: 0.85;
    }

    /* Overlay Drag & Drop oraz pustego stanu */
    #drop-overlay {
      display: none;
      position: fixed;
      inset: 0;
      z-index: 200;
      background: rgba(2, 132, 199, 0.28);
      backdrop-filter: blur(4px);
      border: 3px dashed #38bdf8;
      align-items: center;
      justify-content: center;
      font-size: 20px;
      font-weight: 700;
      color: #f0f9ff;
      pointer-events: none;
    }
    #empty-banner {
      position: fixed;
      bottom: 94px;
      left: 50%;
      transform: translateX(-50%);
      z-index: 55;
      background: rgba(15, 23, 42, 0.92);
      border: 1px solid rgba(56, 189, 248, 0.5);
      border-radius: 10px;
      padding: 10px 18px;
      font-size: 12px;
      color: #e0f2fe;
      box-shadow: 0 8px 24px rgba(0, 0, 0, 0.45);
      text-align: center;
    }
  </style>
  <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
</head>
<body>
  <div id="canvas-container"></div>
  <div id="labels-layer"></div>
  <div id="drop-overlay">Upuść plik *.replay.json tutaj, aby uruchomić wizualizację 3D</div>

  <div id="top-bar">
    <span class="top-title">GOPR GORCE 3D REPLAY</span>
    <span class="top-sub" id="scenario-title-lbl">Brak wczytanej symulacji (tryb eksploracji siatki DEM)</span>
    <input type="file" id="replay-file-input" accept=".json" style="display:none;" />
    <button class="btn-top" id="btn-load-replay">Wczytaj *.replay.json</button>
    <button class="btn-top secondary" id="btn-reset-cam" title="Pokaż całe pasmo Gorców">Panorama Gorców</button>
    <button class="btn-top follow-active" id="btn-stop-follow" style="display:none;">Śledzenie: — [×]</button>
  </div>

  <div id="empty-banner">
    <b>Gotowa siatka 3D Gorców (__TERRAIN_NODES__ węzłów DEM, __EDGE_COUNT__ krawędzi).</b><br>
    Kliknij <b>„Wczytaj *.replay.json”</b> u góry lub przeciągnij i upuść plik zapisanej symulacji bezpośrednio na okno przeglądarki.
  </div>

  <button class="panel-restore-btn" id="restore-left">Pokaż KPI i warstwy</button>
  <button class="panel-restore-btn" id="restore-right">Pokaż dziennik operacyjny</button>

  <!-- LEWY PANEL: KPI, POGODA, STACJE GOPR, WARSTWY 3D -->
  <div class="side-panel" id="left-panel">
    <div class="panel-head">
      <h2>Telemetria &amp; Warstwy 3D</h2>
      <button class="btn-mini" id="hide-left">Ukryj</button>
    </div>
    <div class="panel-scroll">
      <div class="sec-title">Warunki i Scenariusz</div>
      <div class="weather-strip" id="weather-box">
        Siatka DEM: krok __STEP_M__ m (__MIN_Z__–__MAX_Z__ m n.p.m.)<br>
        Wczytaj plik replaya, aby zobaczyć przebieg dyżuru.
      </div>

      <div class="sec-title">Wskaźniki Operacyjne (na chwilę t)</div>
      <div class="kpi-grid">
        <div class="kpi-card">
          <div class="kpi-lbl">Zaopatrzone / Aktywne</div>
          <div class="kpi-val ok" id="kpi-resolved">0 / 0</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-lbl">Kolejka / Ewakuacje PRM</div>
          <div class="kpi-val accent" id="kpi-queue-evac">0 / 0</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-lbl">Mean / P95 Reakcji</div>
          <div class="kpi-val" id="kpi-resp">— / —</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-lbl">P95 Critical / Koszt J</div>
          <div class="kpi-val crit" id="kpi-crit-j">— / —</div>
        </div>
      </div>

      <div class="sec-title">Aktywne Stacje GOPR (Kliknij -> Kamera)</div>
      <div id="bases-list">
        <div style="font-size:11px; color:#64748b;">Brak załadowanych stacji.</div>
      </div>

      <div class="sec-title">Warstwy Akcji i WiSAR</div>
      <label class="layer-check"><input type="checkbox" id="chk-labels" checked><span class="swatch" style="background:#38bdf8;"></span>Etykiety HUD patroli, baz i zgłoszeń</label>
      <label class="layer-check"><input type="checkbox" id="chk-ribbons" checked><span class="swatch" style="background:#22d3ee;"></span>Ślady przebytych tras patroli (ostatnie 45 min)</label>
      <label class="layer-check"><input type="checkbox" id="chk-poa" checked><span class="swatch" style="background:#f59e0b;"></span>WiSAR: Mapa prawdopodobieństwa Bayesian POA</label>
      <label class="layer-check"><input type="checkbox" id="chk-search-trails" checked><span class="swatch" style="background:#4ade80;"></span>WiSAR: Przeszukane odcinki i pierścień R_eff</label>
      <label class="layer-check"><input type="checkbox" id="chk-ground-truth"><span class="swatch" style="background:#facc15;"></span>WiSAR: Pokaż Ground Truth (ukryty zaginiony)</label>
      <label class="layer-check"><input type="checkbox" id="chk-resolved-inc"><span class="swatch" style="background:#10b981;"></span>Pokazuj zakończone zgłoszenia na mapie</label>
      <label class="layer-check"><input type="checkbox" id="chk-candidate-bases"><span class="swatch" style="background:#94a3b8;"></span>Pokaż nieaktywne bazy kandydujące</label>

      <div class="sec-title">Warstwy Terenu (`gorce_terrain_grid`)</div>
      <label class="layer-check"><input type="checkbox" id="chk-trails" checked><span class="swatch" style="background:#ff1e42;"></span>Szlaki turystyczne i mosty (__TRAIL_EDGES__)</label>
      <label class="layer-check"><input type="checkbox" id="chk-water" checked><span class="swatch" style="background:#0284c7;"></span>Rzeki i potoki górskie (__WATER_EDGES__)</label>
      <label class="layer-check"><input type="checkbox" id="chk-quad-edges"><span class="swatch" style="background:#e879f9;"></span>Siatka przejezdna dla quada ATV (<=15°)</label>
      <label class="layer-check"><input type="checkbox" id="chk-connectors"><span class="swatch" style="background:#f59e0b;"></span>Łączniki szlak-siatka DEM</label>
      <label class="layer-check"><input type="checkbox" id="chk-wireframe"><span class="swatch" style="background:#64748b;"></span>Siatka trójkątów terenu (Wireframe)</label>
    </div>
  </div>

  <!-- PRAWY PANEL: DZIENNIK OPERACYJNY -->
  <div class="side-panel" id="right-panel">
    <div class="panel-head">
      <h2>Dziennik Operacyjny (Kliknij -> Skocz)</h2>
      <button class="btn-mini" id="hide-right">Ukryj</button>
    </div>
    <div class="filter-bar" id="event-filters">
      <button class="filter-chip active" data-filter="ALL">Wszystkie</button>
      <button class="filter-chip" data-filter="CRITICAL_TRIAGE">Critical &amp; Triage</button>
      <button class="filter-chip" data-filter="WISAR">WiSAR (SEARCH)</button>
      <button class="filter-chip" data-filter="QUAD_EVAC">Quad &amp; Ewakuacja</button>
    </div>
    <div class="panel-scroll" id="events-list">
      <div style="font-size:11px; color:#64748b;">Po wczytaniu pliku *.replay.json pojawi się tu zsynchronizowana z zegarem lista zdarzeń dyspozytora i patroli.</div>
    </div>
  </div>

  <!-- DOLNY PASEK OSI CZASU -->
  <div id="timeline-bar">
    <div class="tl-controls">
      <div class="tl-btns">
        <button class="btn-tl" id="btn-prev-ev" title="Poprzednie zdarzenie">⏮ Zdarz.</button>
        <button class="btn-tl play" id="btn-play">▶ Start</button>
        <button class="btn-tl" id="btn-next-ev" title="Następne zdarzenie">Zdarz. ⏭</button>
        <select class="speed-select" id="speed-select" title="Prędkość symulacji (minuty symulacji na sekundę rzeczywistą)">
          <option value="2">2 min/s (120x)</option>
          <option value="6">6 min/s</option>
          <option value="15" selected>15 min/s (Domyślna)</option>
          <option value="40">40 min/s (Szybka)</option>
          <option value="90">90 min/s (Przegląd)</option>
          <option value="0.5">0.5 min/s (Dokładna)</option>
        </select>
      </div>
      <div class="clock-box" id="clock-display">
        08:00:00 <span>(t = 0.0 / 0.0 min)</span>
      </div>
    </div>
    <div class="scrubber-wrap">
      <div id="timeline-markers"></div>
      <input type="range" id="time-slider" min="0" max="100" step="0.05" value="0" disabled />
    </div>
  </div>

  <script>
    const TERRAIN_DATA = __TERRAIN_JSON__;
    const EMBEDDED_REPLAY = __EMBEDDED_REPLAY__;

    // =========================================================================
    // 1. INDEKS WYSOKOŚCI POWIERZCHNI 3D (IDW NA SIATCE TERENU — BRAK ZAPADANIA)
    // =========================================================================
    const TF = TERRAIN_DATA.transform;
    const SurfaceIndex = (() => {
      const verts = TERRAIN_DATA.vertices;
      const nVerts = (verts.length / 3) | 0;
      const GRID_N = 128;
      let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
      for (let i = 0; i < verts.length; i += 3) {
        const x = verts[i], z = verts[i + 2];
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (z < minZ) minZ = z;
        if (z > maxZ) maxZ = z;
      }
      const spanX = Math.max(1e-6, maxX - minX);
      const spanZ = Math.max(1e-6, maxZ - minZ);
      const buckets = new Array(GRID_N * GRID_N);
      for (let i = 0; i < nVerts; i++) {
        const x = verts[i * 3], z = verts[i * 3 + 2];
        const bx = Math.min(GRID_N - 1, Math.max(0, Math.floor(((x - minX) / spanX) * GRID_N)));
        const bz = Math.min(GRID_N - 1, Math.max(0, Math.floor(((z - minZ) / spanZ) * GRID_N)));
        const idx = bz * GRID_N + bx;
        if (!buckets[idx]) buckets[idx] = [];
        buckets[idx].push(i);
      }

      function sampleSurfaceY(rx, rz, fallbackY) {
        const bx = Math.min(GRID_N - 1, Math.max(0, Math.floor(((rx - minX) / spanX) * GRID_N)));
        const bz = Math.min(GRID_N - 1, Math.max(0, Math.floor(((rz - minZ) / spanZ) * GRID_N)));
        let best1D = Infinity, best1Y = fallbackY;
        let wSum = 0.0, ySum = 0.0, found = 0;
        for (let r = 1; r <= 3 && found < 4; r++) {
          wSum = 0.0; ySum = 0.0; found = 0;
          for (let dz = -r; dz <= r; dz++) {
            const cz = bz + dz;
            if (cz < 0 || cz >= GRID_N) continue;
            for (let dx = -r; dx <= r; dx++) {
              const cx = bx + dx;
              if (cx < 0 || cx >= GRID_N) continue;
              const arr = buckets[cz * GRID_N + cx];
              if (!arr) continue;
              for (let k = 0; k < arr.length; k++) {
                const vi = arr[k] * 3;
                const ddx = verts[vi] - rx;
                const ddz = verts[vi + 2] - rz;
                const d2 = ddx * ddx + ddz * ddz;
                if (d2 < 1e-8) return verts[vi + 1];
                if (d2 < best1D) { best1D = d2; best1Y = verts[vi + 1]; }
                if (d2 < 4.0) {
                  const w = 1.0 / d2;
                  wSum += w;
                  ySum += w * verts[vi + 1];
                  found++;
                }
              }
            }
          }
        }
        return wSum > 0.0 ? (ySum / wSum) : best1Y;
      }

      function metricToWorld(xm, ym, zm, yOffset = 0.08) {
        const rx = ((xm - TF.cx) / TF.scale) * 100.0;
        const rz = -((ym - TF.cy) / TF.scale) * 100.0;
        const rawY = ((zm - TF.cz_min) / TF.scale) * 100.0 * TF.y_exaggeration;
        const surfY = sampleSurfaceY(rx, rz, rawY);
        return [rx, Math.max(rawY, surfY) + yOffset, rz];
      }

      function clampXZToSurface(rx, rz, yOffset = 0.10) {
        return sampleSurfaceY(rx, rz, 0.0) + yOffset;
      }

      return { metricToWorld, clampXZToSurface };
    })();

    // =========================================================================
    // 2. INICJALIZACJA SCENY THREE.JS (TEREN + WARSTWY BAZOWE)
    // =========================================================================
    const container = document.getElementById('canvas-container');
    const labelsLayer = document.getElementById('labels-layer');
    const scene = new THREE.Scene();
    scene.fog = new THREE.FogExp2(0x090d16, 0.0024);

    const camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 0.1, 1200);
    camera.position.set(0, 68, 108);

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    container.appendChild(renderer.domElement);

    const controls = new THREE.OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.06;
    controls.maxPolarAngle = Math.PI / 2 - 0.02;

    scene.add(new THREE.AmbientLight(0xffffff, 0.66));
    const sunLight = new THREE.DirectionalLight(0xfffaed, 0.95);
    sunLight.position.set(60, 105, 45);
    scene.add(sunLight);
    const fillLight = new THREE.DirectionalLight(0x93c5fd, 0.35);
    fillLight.position.set(-60, 45, -45);
    scene.add(fillLight);

    const terrainGeom = new THREE.BufferGeometry();
    terrainGeom.setAttribute('position', new THREE.Float32BufferAttribute(TERRAIN_DATA.vertices, 3));
    terrainGeom.setAttribute('color', new THREE.Float32BufferAttribute(TERRAIN_DATA.colors, 3));
    terrainGeom.setIndex(TERRAIN_DATA.faces);
    terrainGeom.computeVertexNormals();
    const terrainMat = new THREE.MeshLambertMaterial({
      vertexColors: true,
      side: THREE.DoubleSide,
      wireframe: false
    });
    const terrainMesh = new THREE.Mesh(terrainGeom, terrainMat);
    scene.add(terrainMesh);

    function buildStaticLineSegments(arr, colorHex, opacity = 1.0, visible = true) {
      if (!arr || arr.length === 0) return null;
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.Float32BufferAttribute(arr, 3));
      const m = new THREE.LineBasicMaterial({
        color: colorHex,
        transparent: opacity < 1.0,
        opacity: opacity,
        depthTest: true
      });
      const mesh = new THREE.LineSegments(g, m);
      mesh.visible = visible;
      scene.add(mesh);
      return mesh;
    }

    const trailLinesMesh = buildStaticLineSegments(TERRAIN_DATA.trail_edge_vertices, 0xff1e42, 0.88, true);
    const riverLinesMesh = buildStaticLineSegments(TERRAIN_DATA.river_edge_vertices, 0x0284c7, 1.0, true);
    const streamLinesMesh = buildStaticLineSegments(TERRAIN_DATA.stream_edge_vertices, 0x38bdf8, 0.85, true);
    const connectorLinesMesh = buildStaticLineSegments(TERRAIN_DATA.connector_edge_vertices, 0xf59e0b, 0.50, false);
    const quadLinesMesh = buildStaticLineSegments(TERRAIN_DATA.quad_edge_vertices, 0xe879f9, 0.82, false);

    // Grupa dynamiczna czyszczona przy wczytaniu nowej symulacji
    const dynamicRoot = new THREE.Group();
    scene.add(dynamicRoot);

    // =========================================================================
    // 3. STAN ODTWARZACZA I ZARZĄDZANIE KAMERĄ / PŁYWAJĄCYMI ETYKIETAMI
    // =========================================================================
    const STATE_COLORS = {
      IDLE: 0x60a5fa,
      MOBILIZING: 0xfbbf24,
      EN_ROUTE: 0x38bdf8,
      EN_ROUTE_QUAD: 0xe879f9,
      SEARCHING: 0x4ade80,
      ON_SCENE: 0xfb923c,
      EVACUATING: 0x2dd4bf,
      RETURNING: 0x94a3b8
    };
    const PRIORITY_COLORS = {
      CRITICAL: '#ef4444',
      HIGH: '#f97316',
      MEDIUM: '#eab308',
      LOW: '#38bdf8'
    };
    const PRIORITY_HEX = {
      CRITICAL: 0xef4444,
      HIGH: 0xf97316,
      MEDIUM: 0xeab308,
      LOW: 0x38bdf8
    };

    let activeReplay = null;
    let nodeWorldMap = new Map();
    let simTime = 0.0;
    let simMaxTime = 100.0;
    let isPlaying = false;
    let playbackSpeedMinPerSec = 15.0;
    let lastFrameMs = performance.now();
    let followedEntityKey = null; // np. "GRP:PATROL_001" lub "AG:GOPR_1"
    let cameraFlyAnim = null;
    let currentEventFilter = 'ALL';

    // Obiekty aktualnego replaya
    let baseRenderItems = [];
    let rescuerRenderItems = [];
    let parkedQuadItems = [];
    let incidentRenderItems = [];
    let wisarRenderItems = [];
    let patrolLabelPool = new Map();

    function disposeGroup(group) {
      while (group.children.length > 0) {
        const ch = group.children[0];
        group.remove(ch);
        if (ch.children && ch.children.length > 0) disposeGroup(ch);
        if (ch.geometry) ch.geometry.dispose();
        if (ch.material) {
          if (Array.isArray(ch.material)) ch.material.forEach(m => m.dispose());
          else ch.material.dispose();
        }
      }
    }

    function flyCameraTo(wx, wy, wz, distance = 22.0) {
      followedEntityKey = null;
      updateFollowButton();
      const startTarget = controls.target.clone();
      const endTarget = new THREE.Vector3(wx, wy, wz);
      const offsetDir = camera.position.clone().sub(controls.target);
      if (offsetDir.lengthSq() < 1e-3) offsetDir.set(0, 18, 22);
      offsetDir.normalize().multiplyScalar(distance);
      offsetDir.y = Math.max(offsetDir.y, distance * 0.52);
      const startPos = camera.position.clone();
      const endPos = endTarget.clone().add(offsetDir);
      cameraFlyAnim = {
        t0: performance.now(),
        durMs: 520,
        startTarget,
        endTarget,
        startPos,
        endPos
      };
    }

    function resetPanoramaCamera() {
      followedEntityKey = null;
      updateFollowButton();
      const startTarget = controls.target.clone();
      const endTarget = new THREE.Vector3(0, 4, 0);
      const startPos = camera.position.clone();
      const endPos = new THREE.Vector3(0, 68, 108);
      cameraFlyAnim = {
        t0: performance.now(),
        durMs: 600,
        startTarget,
        endTarget,
        startPos,
        endPos
      };
    }

    function setFollowedEntity(key, labelText) {
      followedEntityKey = key;
      cameraFlyAnim = null;
      updateFollowButton(labelText);
    }

    function updateFollowButton(labelText) {
      const btn = document.getElementById('btn-stop-follow');
      if (!followedEntityKey) {
        btn.style.display = 'none';
      } else {
        btn.style.display = 'inline-block';
        btn.textContent = `Śledzenie: ${labelText || followedEntityKey.replace(/^(GRP:|AG:)/, '')} [×]`;
      }
    }

    const _projVec = new THREE.Vector3();
    function projectToScreen(wx, wy, wz, elem) {
      _projVec.set(wx, wy, wz);
      _projVec.project(camera);
      if (_projVec.z < -1.0 || _projVec.z > 1.0) {
        elem.style.display = 'none';
        return false;
      }
      const x = (_projVec.x * 0.5 + 0.5) * window.innerWidth;
      const y = (-_projVec.y * 0.5 + 0.5) * window.innerHeight;
      if (x < -120 || x > window.innerWidth + 120 || y < -60 || y > window.innerHeight + 60) {
        elem.style.display = 'none';
        return false;
      }
      elem.style.display = 'block';
      elem.style.left = `${x.toFixed(1)}px`;
      elem.style.top = `${y.toFixed(1)}px`;
      return true;
    }

    function formatClock(simMin, startHour = 8.0) {
      const totalSeconds = Math.round((startHour * 3600) + simMin * 60);
      const daySec = ((totalSeconds % 86400) + 86400) % 86400;
      const hh = String(Math.floor(daySec / 3600)).padStart(2, '0');
      const mm = String(Math.floor((daySec % 3600) / 60)).padStart(2, '0');
      const ss = String(daySec % 60).padStart(2, '0');
      const dayOffset = Math.floor(totalSeconds / 86400);
      return dayOffset > 0 ? `D+${dayOffset} ${hh}:${mm}:${ss}` : `${hh}:${mm}:${ss}`;
    }

    // Wyszukiwanie binarne przedziału ruchu O(log M)
    function findSpanAt(spans, t) {
      if (!spans || spans.length === 0) return null;
      if (t <= spans[0].t0) return spans[0];
      const last = spans[spans.length - 1];
      if (t >= last.t1) return last;
      let lo = 0, hi = spans.length - 1;
      while (lo <= hi) {
        const mid = (lo + hi) >> 1;
        const sp = spans[mid];
        if (t < sp.t0) hi = mid - 1;
        else if (t > sp.t1) lo = mid + 1;
        else return sp;
      }
      return spans[Math.min(spans.length - 1, Math.max(0, hi))];
    }

    function getBaseInventoryAt(events, t, fallback) {
      if (!events || events.length === 0) return fallback;
      let chosen = events[0];
      for (let i = 0; i < events.length; i++) {
        if (events[i][0] <= t + 1e-6) chosen = events[i];
        else break;
      }
      return chosen;
    }

    // =========================================================================
    // 4. BUDOWA OBIEKTÓW 3D PO WCZYTANIU PLIKU *.REPLAY.JSON
    // =========================================================================
    function loadReplayObject(replay) {
      isPlaying = false;
      document.getElementById('btn-play').textContent = '▶ Start';
      followedEntityKey = null;
      updateFollowButton();
      disposeGroup(dynamicRoot);
      labelsLayer.innerHTML = '';
      baseRenderItems = [];
      rescuerRenderItems = [];
      parkedQuadItems = [];
      incidentRenderItems = [];
      wisarRenderItems = [];
      patrolLabelPool.clear();

      activeReplay = replay;
      document.getElementById('empty-banner').style.display = 'none';

      const meta = replay.metadata || {};
      simTime = 0.0;
      simMaxTime = Math.max(1.0, Number(meta.sim_until_min || 300.0));
      const slider = document.getElementById('time-slider');
      slider.min = '0';
      slider.max = String(simMaxTime);
      slider.value = '0';
      slider.disabled = false;

      document.getElementById('scenario-title-lbl').textContent =
        `${meta.scenario_name || 'Symulacja GOPR'} (seed=${meta.seed ?? '—'}, ${meta.patrol_profile || ''})`;

      const w = meta.weather || {};
      document.getElementById('weather-box').innerHTML =
        `<b>Profil pogody:</b> ${meta.weather_profile || 'default'} (mnożnik <b>${(w.env_modifier ?? 1.0).toFixed(2)}x</b>)<br>` +
        `Śnieg: <b>${w.snow_cm ?? 0} cm</b> | Deszcz: <b>${w.rain_mm_h ?? 0} mm/h</b> | Wiatr: <b>${w.wind_kmh ?? 0} km/h</b> | Wid.: <b>${w.visibility_m ?? 1000} m</b><br>` +
        `Polityka patroli: <b>${meta.patrol_profile || '—'}</b>`;

      // 1. Słownik współrzędnych 3D węzłów
      nodeWorldMap.clear();
      const rawNodes = replay.nodes || {};
      for (const [nid, arr] of Object.entries(rawNodes)) {
        const pos = SurfaceIndex.metricToWorld(Number(arr[0]), Number(arr[1]), Number(arr[2]), 0.09);
        nodeWorldMap.set(String(nid), { x: pos[0], y: pos[1], z: pos[2], zMetric: Number(arr[2]), type: arr[3] || 'terrain' });
      }

      // 2. Bazy GOPR (aktywne i kandydujące)
      const basesContainerEl = document.getElementById('bases-list');
      basesContainerEl.innerHTML = '';
      (replay.bases || []).forEach(b => {
        const wp = nodeWorldMap.get(String(b.node_id));
        if (!wp) return;

        const grp = new THREE.Group();
        grp.position.set(wp.x, wp.y, wp.z);
        const isAct = Boolean(b.is_active);
        const baseColor = !isAct ? 0x64748b : (b.has_ambulance_access ? 0x10b981 : 0x0ea5e9);

        const pole = new THREE.Mesh(
          new THREE.CylinderGeometry(0.10, 0.14, isAct ? 2.2 : 1.3, 10),
          new THREE.MeshLambertMaterial({ color: baseColor, transparent: !isAct, opacity: isAct ? 0.95 : 0.55 })
        );
        pole.position.y = isAct ? 1.1 : 0.65;
        grp.add(pole);

        const topMesh = new THREE.Mesh(
          new THREE.OctahedronGeometry(isAct ? 0.62 : 0.38, 0),
          new THREE.MeshLambertMaterial({ color: baseColor, emissive: isAct ? baseColor : 0x000000, emissiveIntensity: 0.25 })
        );
        topMesh.position.y = isAct ? 2.35 : 1.4;
        grp.add(topMesh);

        dynamicRoot.add(grp);

        const lbl = document.createElement('div');
        lbl.className = `world-label base-label ${b.has_ambulance_access ? 'prm' : ''} ${!isAct ? 'inactive' : ''}`;
        lbl.addEventListener('click', () => flyCameraTo(wp.x, wp.y, wp.z, 18.0));
        labelsLayer.appendChild(lbl);

        let cardStatsEl = null;
        if (isAct) {
          const card = document.createElement('div');
          card.className = 'base-card';
          card.innerHTML =
            `<div class="base-card-head"><span>${b.name}</span>${b.has_ambulance_access ? '<span class="pill pill-prm">PRM Karetka</span>' : ''}</div>` +
            `<div class="base-card-stats"></div>`;
          card.addEventListener('click', () => flyCameraTo(wp.x, wp.y, wp.z, 18.0));
          basesContainerEl.appendChild(card);
          cardStatsEl = card.querySelector('.base-card-stats');
        }

        baseRenderItems.push({ data: b, pos: wp, group3d: grp, labelEl: lbl, cardStatsEl });
      });

      // 3. Ratownicy + ślady tras
      const sphereGeom = new THREE.SphereGeometry(0.34, 14, 12);
      const quadBoxGeom = new THREE.BoxGeometry(0.68, 0.42, 0.68);
      (replay.rescuers || []).forEach((r, rIdx) => {
        const mat = new THREE.MeshLambertMaterial({ color: STATE_COLORS.IDLE, emissive: STATE_COLORS.IDLE, emissiveIntensity: 0.22 });
        const footMesh = new THREE.Mesh(sphereGeom, mat);
        const quadMesh = new THREE.Mesh(quadBoxGeom, mat);
        quadMesh.visible = false;

        const holder = new THREE.Group();
        holder.add(footMesh);
        holder.add(quadMesh);
        dynamicRoot.add(holder);

        // Wstęga przebytej trasy (prealokowany bufor do 400 punktów)
        const maxPts = 400;
        const ribbonArr = new Float32Array(maxPts * 3);
        const ribbonGeom = new THREE.BufferGeometry();
        ribbonGeom.setAttribute('position', new THREE.BufferAttribute(ribbonArr, 3));
        ribbonGeom.setDrawRange(0, 0);
        const ribbonMat = new THREE.LineBasicMaterial({ color: 0x22d3ee, transparent: true, opacity: 0.72 });
        const ribbonLine = new THREE.Line(ribbonGeom, ribbonMat);
        dynamicRoot.add(ribbonLine);

        rescuerRenderItems.push({
          data: r,
          index: rIdx,
          holder,
          footMesh,
          quadMesh,
          mat,
          ribbonLine,
          ribbonArr,
          maxPts,
          worldPos: { x: 0, y: 0, z: 0 }
        });
      });

      // 4. Zaparkowane quady (Park & Hike)
      const pqGeom = new THREE.BoxGeometry(0.62, 0.38, 0.62);
      (replay.parked_quads || []).forEach(pq => {
        const wp = nodeWorldMap.get(String(pq.node_id));
        if (!wp) return;
        const mesh = new THREE.Mesh(
          pqGeom,
          new THREE.MeshLambertMaterial({ color: 0xe879f9, emissive: 0xa21caf, emissiveIntensity: 0.35 })
        );
        mesh.position.set(wp.x, wp.y + 0.28, wp.z);
        mesh.visible = false;
        dynamicRoot.add(mesh);

        const lbl = document.createElement('div');
        lbl.className = 'world-label patrol-label';
        lbl.innerHTML = `<span class="pill pill-quad">QUAD P&amp;H ×${pq.quad_count || 1}</span> ${pq.group_id || ''}`;
        lbl.style.display = 'none';
        lbl.addEventListener('click', () => flyCameraTo(wp.x, wp.y, wp.z, 15.0));
        labelsLayer.appendChild(lbl);

        parkedQuadItems.push({ data: pq, pos: wp, mesh, labelEl: lbl });
      });

      // 5. Incydenty + linie ewakuacji
      (replay.incidents || []).forEach(inc => {
        const wp = nodeWorldMap.get(String(inc.target_node));
        if (!wp) return;
        const pHex = PRIORITY_HEX[inc.priority] || 0x38bdf8;
        const grp = new THREE.Group();
        grp.position.set(wp.x, wp.y, wp.z);

        const cone = new THREE.Mesh(
          new THREE.ConeGeometry(0.52, 1.55, 14),
          new THREE.MeshLambertMaterial({ color: pHex, emissive: pHex, emissiveIntensity: 0.35 })
        );
        cone.position.y = 1.15;
        cone.rotation.x = Math.PI;
        grp.add(cone);

        const ring = new THREE.Mesh(
          new THREE.RingGeometry(0.65, 0.95, 24),
          new THREE.MeshBasicMaterial({ color: pHex, side: THREE.DoubleSide, transparent: true, opacity: 0.85 })
        );
        ring.rotation.x = -Math.PI / 2;
        ring.position.y = 0.06;
        grp.add(ring);

        dynamicRoot.add(grp);

        // Opcjonalna linia celu ewakuacji
        let evacLine = null;
        if (inc.evacuation_dest_node) {
          const destWp = nodeWorldMap.get(String(inc.evacuation_dest_node));
          if (destWp) {
            const eg = new THREE.BufferGeometry().setFromPoints([
              new THREE.Vector3(wp.x, wp.y + 0.4, wp.z),
              new THREE.Vector3(destWp.x, destWp.y + 0.4, destWp.z)
            ]);
            evacLine = new THREE.Line(
              eg,
              new THREE.LineBasicMaterial({ color: 0x2dd4bf, transparent: true, opacity: 0.80 })
            );
            evacLine.visible = false;
            dynamicRoot.add(evacLine);
          }
        }

        const lbl = document.createElement('div');
        lbl.className = 'world-label inc-label';
        lbl.style.borderColor = PRIORITY_COLORS[inc.priority] || '#38bdf8';
        lbl.addEventListener('click', () => flyCameraTo(wp.x, wp.y, wp.z, 17.0));
        labelsLayer.appendChild(lbl);

        incidentRenderItems.push({ data: inc, pos: wp, group3d: grp, cone, ring, evacLine, labelEl: lbl });
      });

      // 6. Operacje poszukiwawcze WiSAR (Bayesian POA + Przeszukane odcinki + Pierścień R_eff + Ground Truth)
      const pillarGeom = new THREE.CylinderGeometry(0.22, 0.28, 1.0, 8);
      pillarGeom.translate(0, 0.5, 0);

      (replay.wisar_searches || []).forEach(ws => {
        const lkpWp = nodeWorldMap.get(String(ws.lkp_node));

        // 6a. InstancedMesh dla rzadkiego rozkładu Bayesian POA
        let poaInstanced = null;
        const poaNodes = [];
        const initPoa = ws.initial_poa || [];
        if (initPoa.length > 0) {
          const validPoa = initPoa.filter(pair => nodeWorldMap.has(String(pair[0])));
          if (validPoa.length > 0) {
            const pMat = new THREE.MeshLambertMaterial({ transparent: true, opacity: 0.78 });
            poaInstanced = new THREE.InstancedMesh(pillarGeom, pMat, validPoa.length);
            poaInstanced.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
            validPoa.forEach((pair, idx) => {
              const nid = String(pair[0]);
              poaNodes.push({ nid, poa0: Number(pair[1]), curPoa: Number(pair[1]), pos: nodeWorldMap.get(nid), idx });
            });
            poaInstanced.visible = false;
            dynamicRoot.add(poaInstanced);
          }
        }

        // 6b. Ślad przeszukanych odcinków
        const steps = ws.search_steps || [];
        const stepVerts = new Float32Array(Math.max(1, steps.length) * 6);
        let validStepSegments = 0;
        const stepSegmentIndex = [];
        steps.forEach(st => {
          const uWp = nodeWorldMap.get(String(st[2]));
          const vWp = nodeWorldMap.get(String(st[3]));
          if (uWp && vWp && String(st[2]) !== String(st[3])) {
            const base = validStepSegments * 6;
            stepVerts[base] = uWp.x; stepVerts[base + 1] = uWp.y + 0.08; stepVerts[base + 2] = uWp.z;
            stepVerts[base + 3] = vWp.x; stepVerts[base + 4] = vWp.y + 0.08; stepVerts[base + 5] = vWp.z;
            validStepSegments++;
          }
          stepSegmentIndex.push(validStepSegments);
        });
        const searchedGeom = new THREE.BufferGeometry();
        searchedGeom.setAttribute('position', new THREE.BufferAttribute(stepVerts, 3));
        searchedGeom.setDrawRange(0, 0);
        const searchedLines = new THREE.LineSegments(
          searchedGeom,
          new THREE.LineBasicMaterial({ color: 0x4ade80, transparent: true, opacity: 0.90 })
        );
        dynamicRoot.add(searchedLines);

        // 6c. Pierścień promienia detekcji R_eff dopasowany do powierzchni terenu
        const RING_SEG = 48;
        const detRingArr = new Float32Array((RING_SEG + 1) * 3);
        const detRingGeom = new THREE.BufferGeometry();
        detRingGeom.setAttribute('position', new THREE.BufferAttribute(detRingArr, 3));
        const detRingLine = new THREE.Line(
          detRingGeom,
          new THREE.LineBasicMaterial({ color: 0x86efac, transparent: true, opacity: 0.85 })
        );
        detRingLine.visible = false;
        dynamicRoot.add(detRingLine);

        // 6d. Ground Truth (ukryta trasa błądzenia LPB i pozycja zaginionego)
        let gtPathLine = null;
        let gtTargetMesh = null;
        let gtLabelEl = null;
        const lpPathPts = (ws.lost_person_path || []).map(nid => nodeWorldMap.get(String(nid))).filter(Boolean);
        if (lpPathPts.length >= 2) {
          const pts3 = lpPathPts.map(p => new THREE.Vector3(p.x, p.y + 0.14, p.z));
          const gtpGeom = new THREE.BufferGeometry().setFromPoints(pts3);
          gtPathLine = new THREE.Line(
            gtpGeom,
            new THREE.LineDashedMaterial({ color: 0xfacc15, dashSize: 0.55, gapSize: 0.30 })
          );
          gtPathLine.computeLineDistances();
          gtPathLine.visible = false;
          dynamicRoot.add(gtPathLine);
        }
        const finalWp = ws.lost_person_final_node ? nodeWorldMap.get(String(ws.lost_person_final_node)) : null;
        if (finalWp) {
          gtTargetMesh = new THREE.Mesh(
            new THREE.OctahedronGeometry(0.48, 1),
            new THREE.MeshLambertMaterial({ color: 0xfacc15, emissive: 0xeab308, emissiveIntensity: 0.45 })
          );
          gtTargetMesh.position.set(finalWp.x, finalWp.y + 0.55, finalWp.z);
          gtTargetMesh.visible = false;
          dynamicRoot.add(gtTargetMesh);

          gtLabelEl = document.createElement('div');
          gtLabelEl.className = 'world-label inc-label';
          gtLabelEl.style.borderColor = '#facc15';
          gtLabelEl.style.color = '#fef08a';
          gtLabelEl.style.display = 'none';
          gtLabelEl.innerHTML = `[ZAGINIONY: ${ws.category}] ${ws.lost_person_behavior} (uraz: ${ws.lost_person_injury})`;
          gtLabelEl.addEventListener('click', () => flyCameraTo(finalWp.x, finalWp.y, finalWp.z, 15.0));
          labelsLayer.appendChild(gtLabelEl);
        }

        wisarRenderItems.push({
          data: ws,
          lkpWp,
          poaInstanced,
          poaNodes,
          poaNodeIndexById: new Map(poaNodes.map((n, idx) => [n.nid, idx])),
          cachedStepCount: -1,
          searchedLines,
          searchedGeom,
          stepSegmentIndex,
          detRingLine,
          detRingArr,
          RING_SEG,
          gtPathLine,
          gtTargetMesh,
          gtLabelEl,
          finalWp
        });
      });

      buildTimelineMarkers(replay.events || []);
      renderEventsList();
      updateSimulationFrame(0.0);
    }

    // =========================================================================
    // 5. AKTUALIZACJA KLATKI SYMULACJI W CHWILI `t` (60 FPS)
    // =========================================================================
    const _dummyObj = new THREE.Object3D();
    const _poaColor = new THREE.Color();

    function updateWisarAtTime(t) {
      const showPoa = document.getElementById('chk-poa').checked;
      const showSearchTrails = document.getElementById('chk-search-trails').checked;
      const showGroundTruth = document.getElementById('chk-ground-truth').checked;
      const showLabels = document.getElementById('chk-labels').checked;

      wisarRenderItems.forEach(item => {
        const ws = item.data;
        const started = t >= ws.initialized_at - 1e-6;
        const isFound = ws.found_time !== null && ws.found_time !== undefined && t >= ws.found_time - 1e-6;

        // Ile kroków przeszukiwania wykonano do chwili t?
        const steps = ws.search_steps || [];
        let stepCount = 0;
        while (stepCount < steps.length && steps[stepCount][0] <= t + 1e-6) {
          stepCount++;
        }

        // Przeszukane odcinki
        if (started && showSearchTrails && stepCount > 0) {
          const segs = item.stepSegmentIndex[stepCount - 1] || 0;
          item.searchedGeom.setDrawRange(0, segs * 2);
          item.searchedLines.visible = segs > 0;
        } else {
          item.searchedLines.visible = false;
        }

        // Pierścień detekcji R_eff wokół ostatniego aktywnego patrolu SEARCHING na tej akcji
        if (started && !isFound && showSearchTrails) {
          let activeLeaderPos = null;
          let activeRadiusM = steps.length > 0 ? steps[Math.max(0, stepCount - 1)][5] : 200.0;
          for (let i = 0; i < rescuerRenderItems.length; i++) {
            const ri = rescuerRenderItems[i];
            const sp = ri.activeSpan;
            if (sp && sp.state === 'SEARCHING' && sp.inc === ws.incident_id && (sp.slot === undefined || sp.slot === 0)) {
              activeLeaderPos = ri.worldPos;
              break;
            }
          }
          if (activeLeaderPos) {
            const rWorld = (activeRadiusM / TF.scale) * 100.0;
            const arr = item.detRingArr;
            for (let k = 0; k <= item.RING_SEG; k++) {
              const ang = (k / item.RING_SEG) * Math.PI * 2.0;
              const rx = activeLeaderPos.x + Math.cos(ang) * rWorld;
              const rz = activeLeaderPos.z + Math.sin(ang) * rWorld;
              const ry = SurfaceIndex.clampXZToSurface(rx, rz, 0.14);
              arr[k * 3] = rx; arr[k * 3 + 1] = ry; arr[k * 3 + 2] = rz;
            }
            item.detRingLine.geometry.attributes.position.needsUpdate = true;
            item.detRingLine.visible = true;
          } else {
            item.detRingLine.visible = false;
          }
        } else {
          item.detRingLine.visible = false;
        }

        // Dokładna aktualizacja Bayesa dla rzadkiej mapy POA
        if (item.poaInstanced) {
          if (!started || !showPoa || isFound) {
            item.poaInstanced.visible = false;
          } else {
            item.poaInstanced.visible = true;
            if (item.cachedStepCount !== stepCount) {
              // Jeśli cofnęliśmy suwak czasu — reset do initial_poa; jeśli idziemy do przodu — dogrywamy różnicę
              let startIdx = 0;
              if (item.cachedStepCount >= 0 && stepCount >= item.cachedStepCount) {
                startIdx = item.cachedStepCount;
              } else {
                for (let j = 0; j < item.poaNodes.length; j++) {
                  item.poaNodes[j].curPoa = item.poaNodes[j].poa0;
                }
              }
              for (let s = startIdx; s < stepCount; s++) {
                const vId = String(steps[s][3]);
                const pod = Math.max(0.0, Math.min(0.99, Number(steps[s][6])));
                const pIdx = item.poaNodeIndexById.get(vId);
                if (pIdx === undefined || pod <= 0.0) continue;
                const oldPoa = item.poaNodes[pIdx].curPoa;
                if (oldPoa <= 0.0) continue;
                const denom = 1.0 - oldPoa * pod;
                if (denom <= 1e-12) {
                  item.poaNodes[pIdx].curPoa = 0.0;
                } else {
                  const inv = 1.0 / denom;
                  for (let j = 0; j < item.poaNodes.length; j++) {
                    if (j === pIdx) item.poaNodes[j].curPoa = (item.poaNodes[j].curPoa * (1.0 - pod)) * inv;
                    else item.poaNodes[j].curPoa *= inv;
                  }
                }
              }
              item.cachedStepCount = stepCount;

              let maxPoa = 1e-6;
              for (let j = 0; j < item.poaNodes.length; j++) {
                if (item.poaNodes[j].curPoa > maxPoa) maxPoa = item.poaNodes[j].curPoa;
              }
              for (let j = 0; j < item.poaNodes.length; j++) {
                const pn = item.poaNodes[j];
                const rel = pn.curPoa / maxPoa;
                const h = rel > 0.015 ? (0.35 + rel * 3.8) : 0.001;
                _dummyObj.position.set(pn.pos.x, pn.pos.y, pn.pos.z);
                _dummyObj.scale.set(1.0, h, 1.0);
                _dummyObj.updateMatrix();
                item.poaInstanced.setMatrixAt(j, _dummyObj.matrix);
                // Gradient: złoty -> pomarańczowy -> gorąca magenta dla najwyższego POA
                _poaColor.setHSL(0.13 - rel * 0.13, 0.95, 0.48 + rel * 0.12);
                item.poaInstanced.setColorAt(j, _poaColor);
              }
              item.poaInstanced.instanceMatrix.needsUpdate = true;
              if (item.poaInstanced.instanceColor) item.poaInstanced.instanceColor.needsUpdate = true;
            }
          }
        }

        // Ground Truth (pokazywane gdy przełącznik aktywny LUB po faktycznym odnalezieniu)
        const revealGt = (showGroundTruth && t >= (activeReplay.incidents.find(i => i.incident_id === ws.incident_id)?.created_at ?? 0)) || isFound;
        if (item.gtPathLine) item.gtPathLine.visible = revealGt && showGroundTruth;
        if (item.gtTargetMesh) {
          item.gtTargetMesh.visible = revealGt;
          if (revealGt) {
            item.gtTargetMesh.material.color.setHex(isFound ? 0x10b981 : 0xfacc15);
            item.gtTargetMesh.rotation.y = t * 1.5;
          }
        }
        if (item.gtLabelEl) {
          if (revealGt && showLabels && item.finalWp) {
            item.gtLabelEl.style.borderColor = isFound ? '#10b981' : '#facc15';
            projectToScreen(item.finalWp.x, item.finalWp.y + 1.35, item.finalWp.z, item.gtLabelEl);
          } else {
            item.gtLabelEl.style.display = 'none';
          }
        }
      });
    }

    function updateSimulationFrame(t) {
      if (!activeReplay) return;
      simTime = Math.max(0.0, Math.min(simMaxTime, t));

      const meta = activeReplay.metadata || {};
      document.getElementById('time-slider').value = String(simTime);
      document.getElementById('clock-display').innerHTML =
        `${formatClock(simTime, meta.start_hour ?? 8.0)} <span>(t = ${simTime.toFixed(1)} / ${simMaxTime.toFixed(1)} min)</span>`;

      const showLabels = document.getElementById('chk-labels').checked;
      const showRibbons = document.getElementById('chk-ribbons').checked;
      const showCandBases = document.getElementById('chk-candidate-bases').checked;
      const showResolvedInc = document.getElementById('chk-resolved-inc').checked;

      // 1. Bazy GOPR i ich inwentarz
      baseRenderItems.forEach(bItem => {
        const b = bItem.data;
        const vis = b.is_active || showCandBases;
        bItem.group3d.visible = vis;
        if (!vis) {
          bItem.labelEl.style.display = 'none';
          return;
        }
        if (b.is_active) {
          const inv = getBaseInventoryAt(b.inventory_events, simTime, [0, b.professionals + b.volunteers, b.quads, b.stretchers, b.aed_units]);
          const htmlTxt = `Dyżur: <b>${inv[1]}</b> | Q: <b>${inv[2]}/${b.quads}</b> | Nosze: <b>${inv[3]}</b> | AED: <b>${inv[4]}</b>`;
          if (bItem.cardStatsEl) bItem.cardStatsEl.innerHTML = htmlTxt;
          if (showLabels) {
            bItem.labelEl.innerHTML = `<b>${b.name}</b> ${b.has_ambulance_access ? '<span class="pill pill-prm">PRM</span>' : ''}<br><span style="font-size:10px;color:#94a3b8;">Wolni: ${inv[1]} | Q:${inv[2]} N:${inv[3]} AED:${inv[4]}</span>`;
            projectToScreen(bItem.pos.x, bItem.pos.y + 2.9, bItem.pos.z, bItem.labelEl);
          } else {
            bItem.labelEl.style.display = 'none';
          }
        } else {
          if (showLabels) {
            bItem.labelEl.textContent = `[Kandydat] ${b.name}`;
            projectToScreen(bItem.pos.x, bItem.pos.y + 1.8, bItem.pos.z, bItem.labelEl);
          } else {
            bItem.labelEl.style.display = 'none';
          }
        }
      });

      // 2. Ratownicy, formacje grupowe i ślady tras
      const activePatrolGroups = new Map();
      let followPos = null;

      rescuerRenderItems.forEach(ri => {
        const spans = ri.data.spans || [];
        const sp = findSpanAt(spans, simTime);
        ri.activeSpan = sp;
        if (!sp) {
          ri.holder.visible = false;
          ri.ribbonLine.visible = false;
          return;
        }
        ri.holder.visible = true;

        const uWp = nodeWorldMap.get(String(sp.u));
        const vWp = nodeWorldMap.get(String(sp.v)) || uWp;
        if (!uWp) return;

        const dur = Math.max(0.0, sp.t1 - sp.t0);
        const alpha = dur > 1e-7 ? Math.min(1.0, Math.max(0.0, (simTime - sp.t0) / dur)) : 1.0;
        const frac = sp.f0 + (sp.f1 - sp.f0) * alpha;
        const energyPct = sp.e0 + (sp.e1 - sp.e0) * alpha;

        let wx = uWp.x + (vWp.x - uWp.x) * frac;
        let wz = uWp.z + (vWp.z - uWp.z) * frac;

        // Szyk formacji (rozsunięcie prostopadłe w marszu lub okrąg na postoju)
        const gSize = sp.gsize || 1;
        const slot = sp.slot || 0;
        const dxEdge = vWp.x - uWp.x;
        const dzEdge = vWp.z - uWp.z;
        const edgeLen = Math.hypot(dxEdge, dzEdge);

        if (sp.state === 'IDLE') {
          // Rozmieszczenie dyżurnych wokół stacji bazowej bez nakładania się
          const ang = (ri.index * 1.618 * Math.PI * 2.0);
          wx += Math.cos(ang) * 0.58;
          wz += Math.sin(ang) * 0.58;
        } else if (gSize > 1) {
          if (edgeLen > 1e-4 && Math.abs(sp.f1 - sp.f0) > 1e-5) {
            const nx = -dzEdge / edgeLen;
            const nz = dxEdge / edgeLen;
            const lat = (slot - (gSize - 1) * 0.5) * 0.44;
            wx += nx * lat;
            wz += nz * lat;
          } else {
            const ang = (slot / gSize) * Math.PI * 2.0;
            wx += Math.cos(ang) * 0.48;
            wz += Math.sin(ang) * 0.48;
          }
        }

        const wy = SurfaceIndex.clampXZToSurface(wx, wz, 0.34);
        ri.holder.position.set(wx, wy, wz);
        ri.worldPos = { x: wx, y: wy, z: wz };

        const isQuad = Boolean(sp.quad);
        ri.footMesh.visible = !isQuad;
        ri.quadMesh.visible = isQuad;
        const colHex = (isQuad && (sp.state === 'EN_ROUTE' || sp.state === 'RETURNING'))
          ? STATE_COLORS.EN_ROUTE_QUAD
          : (STATE_COLORS[sp.state] || 0x38bdf8);
        ri.mat.color.setHex(colHex);
        ri.mat.emissive.setHex(colHex);

        // Ślad trasy z ostatnich 45 minut (tylko dla lidera grupy lub ratownika solo, aby nie dublować kresek)
        if (showRibbons && (gSize <= 1 || slot === 0) && sp.state !== 'IDLE') {
          const tMinTrail = Math.max(0.0, simTime - 45.0);
          let ptCount = 0;
          const arr = ri.ribbonArr;
          for (let k = 0; k < spans.length && ptCount < ri.maxPts - 2; k++) {
            const s = spans[k];
            if (s.t1 < tMinTrail) continue;
            if (s.t0 > simTime) break;
            if (s.u === s.v && Math.abs(s.f1 - s.f0) < 1e-5) continue;
            const su = nodeWorldMap.get(String(s.u));
            const sv = nodeWorldMap.get(String(s.v));
            if (!su || !sv) continue;
            const a0 = s.t0 < tMinTrail && s.t1 > s.t0 ? (tMinTrail - s.t0) / (s.t1 - s.t0) : 0.0;
            const a1 = s.t1 > simTime && s.t1 > s.t0 ? (simTime - s.t0) / (s.t1 - s.t0) : 1.0;
            const ff0 = s.f0 + (s.f1 - s.f0) * a0;
            const ff1 = s.f0 + (s.f1 - s.f0) * a1;
            if (ptCount === 0) {
              const px0 = su.x + (sv.x - su.x) * ff0;
              const pz0 = su.z + (sv.z - su.z) * ff0;
              arr[0] = px0; arr[1] = SurfaceIndex.clampXZToSurface(px0, pz0, 0.16); arr[2] = pz0;
              ptCount = 1;
            }
            const px1 = su.x + (sv.x - su.x) * ff1;
            const pz1 = su.z + (sv.z - su.z) * ff1;
            arr[ptCount * 3] = px1;
            arr[ptCount * 3 + 1] = SurfaceIndex.clampXZToSurface(px1, pz1, 0.16);
            arr[ptCount * 3 + 2] = pz1;
            ptCount++;
          }
          ri.ribbonLine.geometry.setDrawRange(0, ptCount);
          ri.ribbonLine.geometry.attributes.position.needsUpdate = true;
          ri.ribbonLine.material.color.setHex(colHex);
          ri.ribbonLine.visible = ptCount >= 2;
        } else {
          ri.ribbonLine.visible = false;
        }

        // Agregacja etykiet HUD per aktywny patrol (lub ratownik solo poza IDLE)
        if (sp.state !== 'IDLE') {
          const grpKey = sp.grp ? `GRP:${sp.grp}` : `AG:${ri.data.agent_id}`;
          let agg = activePatrolGroups.get(grpKey);
          if (!agg) {
            agg = {
              key: grpKey,
              title: sp.grp ? `${sp.grp}` : ri.data.agent_id,
              count: 0,
              state: sp.state,
              inc: sp.inc,
              role: sp.role,
              isQuad: isQuad,
              minEnergy: energyPct,
              eqSet: new Set(),
              sumX: 0, sumY: 0, sumZ: 0
            };
            activePatrolGroups.set(grpKey, agg);
          }
          agg.count++;
          agg.minEnergy = Math.min(agg.minEnergy, energyPct);
          if (isQuad) agg.isQuad = true;
          (sp.eq || []).forEach(e => agg.eqSet.add(e));
          agg.sumX += wx; agg.sumY += wy; agg.sumZ += wz;
        }

        if (followedEntityKey === `AG:${ri.data.agent_id}`) {
          followPos = { x: wx, y: wy, z: wz };
        }
      });

      // Wyświetlanie pływających etykiet HUD dla aktywnych patroli
      for (const [k, el] of patrolLabelPool.entries()) {
        if (!activePatrolGroups.has(k) || !showLabels) el.style.display = 'none';
      }
      for (const [k, agg] of activePatrolGroups.entries()) {
        const cx = agg.sumX / agg.count;
        const cy = agg.sumY / agg.count;
        const cz = agg.sumZ / agg.count;
        if (followedEntityKey === k) followPos = { x: cx, y: cy, z: cz };

        if (!showLabels) continue;
        let el = patrolLabelPool.get(k);
        if (!el) {
          el = document.createElement('div');
          el.className = 'world-label patrol-label';
          el.addEventListener('click', () => setFollowedEntity(k, agg.title));
          labelsLayer.appendChild(el);
          patrolLabelPool.set(k, el);
        }
        el.classList.toggle('followed', followedEntityKey === k);
        let pills = '';
        if (agg.isQuad) pills += '<span class="pill pill-quad">QUAD</span>';
        if (agg.eqSet.has('AED')) pills += '<span class="pill pill-aed">AED</span>';
        if (agg.eqSet.has('STRETCHER')) pills += '<span class="pill pill-str">NOSZE</span>';
        if (agg.role === 'FIRST_RESPONDER') pills += '<span class="pill pill-fr">1ST RESP</span>';

        const eColor = agg.minEnergy < 30 ? '#ef4444' : (agg.minEnergy < 55 ? '#f59e0b' : '#22c55e');
        const sizeStr = agg.count > 1 ? ` (${agg.count} os.)` : '';
        const incStr = agg.inc ? ` → ${agg.inc}` : '';
        el.innerHTML =
          `<div><b>${agg.title}${sizeStr}</b> <span style="color:#94a3b8;">[${agg.state}]${incStr}</span>${pills}</div>` +
          `<div class="patrol-energy-track"><div class="patrol-energy-fill" style="width:${agg.minEnergy.toFixed(0)}%;background:${eColor};"></div></div>`;
        projectToScreen(cx, cy + 1.05, cz, el);
      }

      // 3. Zaparkowane quady w terenie
      parkedQuadItems.forEach(pq => {
        const active = simTime >= pq.data.t0 - 1e-6 && simTime <= pq.data.t1 + 1e-6;
        pq.mesh.visible = active;
        if (active && showLabels) {
          projectToScreen(pq.pos.x, pq.pos.y + 0.9, pq.pos.z, pq.labelEl);
        } else {
          pq.labelEl.style.display = 'none';
        }
      });

      // 4. Incydenty + dynamiczne wyliczanie KPI na chwilę `t`
      let createdCnt = 0, resolvedCnt = 0, activeCnt = 0, queuedCnt = 0, evacCnt = 0;
      const respTimesNow = [];
      const critRespTimesNow = [];

      incidentRenderItems.forEach(item => {
        const inc = item.data;
        if (simTime < inc.created_at - 1e-6) {
          item.group3d.visible = false;
          if (item.evacLine) item.evacLine.visible = false;
          item.labelEl.style.display = 'none';
          return;
        }
        createdCnt++;

        const isResNow = inc.resolved_time !== null && simTime >= inc.resolved_time - 1e-6;
        const isEvacStartNow = inc.evacuation_started_time !== null && simTime >= inc.evacuation_started_time - 1e-6;
        const isEvacDoneNow = inc.evacuation_completed_time !== null && simTime >= inc.evacuation_completed_time - 1e-6;
        const finishedCompletely = inc.evacuation_completed_time !== null ? isEvacDoneNow : isResNow;

        if (isResNow) resolvedCnt++;
        if (isEvacDoneNow) evacCnt++;

        if (inc.first_arrival_time !== null && simTime >= inc.first_arrival_time - 1e-6) {
          const rt = Math.max(0.0, inc.first_arrival_time - inc.created_at);
          respTimesNow.push(rt);
          if (inc.priority === 'CRITICAL') critRespTimesNow.push(rt);
        }

        // Bieżący status z listy status_events
        let curStatus = 'CREATED';
        for (let i = 0; i < (inc.status_events || []).length; i++) {
          if (inc.status_events[i][0] <= simTime + 1e-6) curStatus = inc.status_events[i][1];
          else break;
        }
        if (!finishedCompletely) {
          activeCnt++;
          if (curStatus === 'QUEUED' || curStatus === 'PREEMPTED_QUEUED') queuedCnt++;
        }

        const showThis = !finishedCompletely || showResolvedInc;
        item.group3d.visible = showThis;
        if (item.evacLine) item.evacLine.visible = isEvacStartNow && !isEvacDoneNow;

        if (showThis) {
          const pulse = finishedCompletely ? 0.65 : (1.0 + 0.22 * Math.sin(performance.now() * 0.006));
          item.ring.scale.set(pulse, pulse, 1.0);
          item.cone.material.opacity = finishedCompletely ? 0.45 : 1.0;
          item.cone.material.transparent = finishedCompletely;
          if (showLabels) {
            const pCol = PRIORITY_COLORS[inc.priority] || '#38bdf8';
            item.labelEl.innerHTML = `<span style="color:${pCol};">[${inc.priority}]</span> ${inc.incident_id} <span style="color:#94a3b8;font-weight:400;">(${curStatus})</span>`;
            projectToScreen(item.pos.x, item.pos.y + 2.25, item.pos.z, item.labelEl);
          } else {
            item.labelEl.style.display = 'none';
          }
        } else {
          item.labelEl.style.display = 'none';
        }
      });

      // Aktualizacja kart KPI
      document.getElementById('kpi-resolved').textContent = `${resolvedCnt} / ${activeCnt}`;
      document.getElementById('kpi-queue-evac').textContent = `${queuedCnt} / ${evacCnt}`;
      const meanStr = respTimesNow.length > 0
        ? (respTimesNow.reduce((a, b) => a + b, 0) / respTimesNow.length).toFixed(1) + 'm'
        : '—';
      const sortedResp = [...respTimesNow].sort((a, b) => a - b);
      const p95Str = sortedResp.length > 0
        ? sortedResp[Math.min(sortedResp.length - 1, Math.floor(sortedResp.length * 0.95))].toFixed(1) + 'm'
        : '—';
      document.getElementById('kpi-resp').textContent = `${meanStr} / ${p95Str}`;

      const sortedCrit = [...critRespTimesNow].sort((a, b) => a - b);
      const p95CritStr = sortedCrit.length > 0
        ? sortedCrit[Math.min(sortedCrit.length - 1, Math.floor(sortedCrit.length * 0.95))].toFixed(1) + 'm'
        : '—';
      const finalJ = activeReplay.summary && activeReplay.summary.fitness_score_J !== undefined
        ? Number(activeReplay.summary.fitness_score_J).toFixed(1)
        : '—';
      document.getElementById('kpi-crit-j').textContent = `${p95CritStr} / ${finalJ}`;

      // 5. WiSAR
      updateWisarAtTime(simTime);

      // 6. Podświetlenie dziennika zdarzeń
      highlightEventsAtTime(simTime);

      // 7. Podążanie kamerą za wybranym patrolem
      if (followPos && followedEntityKey) {
        const delta = new THREE.Vector3(followPos.x, followPos.y, followPos.z).sub(controls.target);
        controls.target.addScaledVector(delta, 0.18);
        camera.position.addScaledVector(delta, 0.18);
      }
    }

    // =========================================================================
    // 6. DZIENNIK OPERACYJNY I MARKERY NA OSI CZASU
    // =========================================================================
    function buildTimelineMarkers(events) {
      const box = document.getElementById('timeline-markers');
      box.innerHTML = '';
      if (!events || simMaxTime <= 0) return;
      const importantKinds = {
        INCIDENT_CREATED: '#38bdf8',
        TRIAGE_PREEMPTION: '#f43f5e',
        PARK_AND_HIKE: '#e879f9',
        LKP_ARRIVED: '#eab308',
        SHIFT_HANDOVER: '#fbbf24',
        VICTIM_FOUND: '#10b981'
      };
      events.forEach(ev => {
        let col = importantKinds[ev.kind];
        if (ev.kind === 'INCIDENT_CREATED' && ev.severity === 'critical') col = '#ef4444';
        else if (ev.kind === 'INCIDENT_CREATED' && ev.severity === 'high') col = '#f97316';
        if (!col) return;
        const tick = document.createElement('div');
        tick.className = 'tl-tick';
        tick.style.left = `${Math.min(100, Math.max(0, (ev.t / simMaxTime) * 100)).toFixed(2)}%`;
        tick.style.background = col;
        box.appendChild(tick);
      });
    }

    function eventMatchesFilter(ev, filter) {
      if (filter === 'ALL') return true;
      if (filter === 'CRITICAL_TRIAGE') {
        return ev.severity === 'critical' || ev.kind === 'TRIAGE_PREEMPTION' || ev.severity === 'triage';
      }
      if (filter === 'WISAR') {
        return ev.kind === 'LKP_ARRIVED' || ev.kind === 'VICTIM_FOUND' || ev.kind === 'SHIFT_HANDOVER' || ev.severity === 'search';
      }
      if (filter === 'QUAD_EVAC') {
        return ev.kind === 'PARK_AND_HIKE' || ev.kind === 'EVACUATION_START' || ev.kind === 'EVACUATION_COMPLETED';
      }
      return true;
    }

    let renderedEventEls = [];
    function renderEventsList() {
      const listEl = document.getElementById('events-list');
      listEl.innerHTML = '';
      renderedEventEls = [];
      if (!activeReplay || !activeReplay.events) return;
      const startHour = activeReplay.metadata?.start_hour ?? 8.0;

      activeReplay.events.forEach(ev => {
        if (!eventMatchesFilter(ev, currentEventFilter)) return;
        const div = document.createElement('div');
        div.className = `ev-item sev-${ev.severity || 'info'}`;
        div.innerHTML =
          `<div class="ev-head"><span>${ev.title}</span><span class="ev-time">${formatClock(ev.t, startHour)}</span></div>` +
          `<div class="ev-msg">${ev.message}</div>`;
        div.addEventListener('click', () => {
          updateSimulationFrame(ev.t);
          if (ev.focus_node && nodeWorldMap.has(String(ev.focus_node))) {
            const wp = nodeWorldMap.get(String(ev.focus_node));
            flyCameraTo(wp.x, wp.y, wp.z, 17.5);
          }
        });
        listEl.appendChild(div);
        renderedEventEls.push({ t: ev.t, el: div });
      });
      highlightEventsAtTime(simTime);
    }

    let lastHighlightedIdx = -1;
    function highlightEventsAtTime(t) {
      let latestIdx = -1;
      for (let i = 0; i < renderedEventEls.length; i++) {
        const item = renderedEventEls[i];
        const isFut = item.t > t + 1e-5;
        item.el.classList.toggle('future', isFut);
        item.el.classList.remove('current');
        if (!isFut) latestIdx = i;
      }
      if (latestIdx >= 0) {
        renderedEventEls[latestIdx].el.classList.add('current');
        if (isPlaying && latestIdx !== lastHighlightedIdx) {
          renderedEventEls[latestIdx].el.scrollIntoView({ block: 'nearest' });
        }
      }
      lastHighlightedIdx = latestIdx;
    }

    // =========================================================================
    // 7. ZDARZENIA INTERFEJSU UŻYTKOWNIKA (PLIKI, DRAG&DROP, PRZEŁĄCZNIKI, KLAWIATURA)
    // =========================================================================
    function handleReplayFile(file) {
      if (!file) return;
      const reader = new FileReader();
      reader.onload = (e) => {
        try {
          const parsed = JSON.parse(e.target.result);
          loadReplayObject(parsed);
        } catch (err) {
          alert('Błąd parsowania pliku *.replay.json: ' + err.message);
        }
      };
      reader.readAsText(file, 'utf-8');
    }

    document.getElementById('btn-load-replay').addEventListener('click', () => {
      document.getElementById('replay-file-input').click();
    });
    document.getElementById('replay-file-input').addEventListener('change', (e) => {
      if (e.target.files && e.target.files[0]) handleReplayFile(e.target.files[0]);
      e.target.value = '';
    });

    const dropOverlay = document.getElementById('drop-overlay');
    window.addEventListener('dragover', (e) => {
      e.preventDefault();
      dropOverlay.style.display = 'flex';
    });
    window.addEventListener('dragleave', (e) => {
      if (e.relatedTarget === null) dropOverlay.style.display = 'none';
    });
    window.addEventListener('drop', (e) => {
      e.preventDefault();
      dropOverlay.style.display = 'none';
      if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]) {
        handleReplayFile(e.dataTransfer.files[0]);
      }
    });

    document.getElementById('btn-reset-cam').addEventListener('click', resetPanoramaCamera);
    document.getElementById('btn-stop-follow').addEventListener('click', () => {
      followedEntityKey = null;
      updateFollowButton();
    });

    // Ukrywanie / przywracanie paneli bocznych
    document.getElementById('hide-left').addEventListener('click', () => {
      document.getElementById('left-panel').style.display = 'none';
      document.getElementById('restore-left').style.display = 'block';
    });
    document.getElementById('restore-left').addEventListener('click', () => {
      document.getElementById('left-panel').style.display = 'flex';
      document.getElementById('restore-left').style.display = 'none';
    });
    document.getElementById('hide-right').addEventListener('click', () => {
      document.getElementById('right-panel').style.display = 'none';
      document.getElementById('restore-right').style.display = 'block';
    });
    document.getElementById('restore-right').addEventListener('click', () => {
      document.getElementById('right-panel').style.display = 'flex';
      document.getElementById('restore-right').style.display = 'none';
    });

    // Filtry dziennika
    document.querySelectorAll('#event-filters .filter-chip').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('#event-filters .filter-chip').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        currentEventFilter = btn.dataset.filter;
        renderEventsList();
      });
    });

    // Przełączniki warstw 3D
    document.getElementById('chk-trails').addEventListener('change', (e) => {
      if (trailLinesMesh) trailLinesMesh.visible = e.target.checked;
    });
    document.getElementById('chk-water').addEventListener('change', (e) => {
      if (riverLinesMesh) riverLinesMesh.visible = e.target.checked;
      if (streamLinesMesh) streamLinesMesh.visible = e.target.checked;
    });
    document.getElementById('chk-quad-edges').addEventListener('change', (e) => {
      if (quadLinesMesh) quadLinesMesh.visible = e.target.checked;
    });
    document.getElementById('chk-connectors').addEventListener('change', (e) => {
      if (connectorLinesMesh) connectorLinesMesh.visible = e.target.checked;
    });
    document.getElementById('chk-wireframe').addEventListener('change', (e) => {
      terrainMat.wireframe = e.target.checked;
    });
    ['chk-labels', 'chk-ribbons', 'chk-poa', 'chk-search-trails', 'chk-ground-truth', 'chk-resolved-inc', 'chk-candidate-bases'].forEach(id => {
      document.getElementById(id).addEventListener('change', () => updateSimulationFrame(simTime));
    });

    // Kontrolki osi czasu
    const btnPlay = document.getElementById('btn-play');
    function togglePlay() {
      if (!activeReplay) return;
      if (simTime >= simMaxTime - 1e-4) simTime = 0.0;
      isPlaying = !isPlaying;
      btnPlay.textContent = isPlaying ? '⏸ Pauza' : '▶ Start';
      lastFrameMs = performance.now();
    }
    btnPlay.addEventListener('click', togglePlay);

    document.getElementById('time-slider').addEventListener('input', (e) => {
      updateSimulationFrame(Number(e.target.value));
    });
    document.getElementById('speed-select').addEventListener('change', (e) => {
      playbackSpeedMinPerSec = Number(e.target.value);
    });

    document.getElementById('btn-prev-ev').addEventListener('click', () => {
      if (!activeReplay || !activeReplay.events) return;
      let prevT = 0.0;
      for (const ev of activeReplay.events) {
        if (ev.t < simTime - 0.15) prevT = ev.t;
        else break;
      }
      updateSimulationFrame(prevT);
    });
    document.getElementById('btn-next-ev').addEventListener('click', () => {
      if (!activeReplay || !activeReplay.events) return;
      for (const ev of activeReplay.events) {
        if (ev.t > simTime + 0.05) {
          updateSimulationFrame(ev.t);
          return;
        }
      }
      updateSimulationFrame(simMaxTime);
    });

    window.addEventListener('keydown', (e) => {
      if (e.code === 'Space' && document.activeElement.tagName !== 'BUTTON') {
        e.preventDefault();
        togglePlay();
      }
    });

    // =========================================================================
    // 8. GŁÓWNA PĘTLA RENDERUJĄCA WEBGL (60 FPS)
    // =========================================================================
    function animate(nowMs) {
      requestAnimationFrame(animate);
      const dtSec = Math.min(0.1, Math.max(0.0, (nowMs - lastFrameMs) / 1000.0));
      lastFrameMs = nowMs;

      if (cameraFlyAnim) {
        const u = Math.min(1.0, (nowMs - cameraFlyAnim.t0) / cameraFlyAnim.durMs);
        const ease = 1.0 - Math.pow(1.0 - u, 3);
        controls.target.lerpVectors(cameraFlyAnim.startTarget, cameraFlyAnim.endTarget, ease);
        camera.position.lerpVectors(cameraFlyAnim.startPos, cameraFlyAnim.endPos, ease);
        if (u >= 1.0) cameraFlyAnim = null;
      }

      if (activeReplay) {
        if (isPlaying) {
          const nextT = simTime + dtSec * playbackSpeedMinPerSec;
          if (nextT >= simMaxTime) {
            updateSimulationFrame(simMaxTime);
            isPlaying = false;
            btnPlay.textContent = '▶ Start';
          } else {
            updateSimulationFrame(nextT);
          }
        } else {
          // Przy obrocie kamerą na pauzie nadal aktualizujemy pozycje ekranowe etykiet 3D->2D i pulsowanie
          updateSimulationFrame(simTime);
        }
      }

      controls.update();
      renderer.render(scene, camera);
    }

    window.addEventListener('resize', () => {
      camera.aspect = window.innerWidth / window.innerHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(window.innerWidth, window.innerHeight);
    });

    if (EMBEDDED_REPLAY) {
      loadReplayObject(EMBEDDED_REPLAY);
    }
    requestAnimationFrame(animate);
  </script>
</body>
</html>
"""
    stats = terrain_payload["stats"]
    water_total = int(stats["river_edges_count"]) + int(stats["stream_edges_count"])
    html = (
        template.replace("__TITLE__", title)
        .replace("__TERRAIN_NODES__", f"{stats['terrain_nodes_count']:,}")
        .replace("__EDGE_COUNT__", f"{stats['edge_count']:,}")
        .replace("__STEP_M__", f"{stats['step_meters']}")
        .replace("__MIN_Z__", f"{stats['min_z']}")
        .replace("__MAX_Z__", f"{stats['max_z']}")
        .replace("__TRAIL_EDGES__", f"{stats['trail_edges_count']:,}")
        .replace("__WATER_EDGES__", f"{water_total:,}")
        .replace("__TERRAIN_JSON__", terrain_json)
        .replace("__EMBEDDED_REPLAY__", replay_js_expr)
    )
    return html


def export_3d_replay_viewer_html(
    graph: nx.DiGraph,
    output_html_path: Union[str, Path],
    title: str = "GOPR Gorce 3D — Odtwarzacz Akcji Ratunkowych (DES + WiSAR)",
    embedded_replay: Optional[Union[ReplayArchive, Dict[str, Any], str, Path]] = None,
) -> Path:
    """
    Generuje z grafu `gorce_terrain_grid.pkl` samodzielny odtwarzacz 3D WebGL (`gorce_replay_3d.html`).
    Opcjonalnie osadza wskazany plik lub obiekt `embedded_replay` bezpośrednio w dokumencie HTML.
    """
    terrain_payload = build_terrain_3d_payload(graph)
    replay_dict: Optional[Dict[str, Any]] = None
    if embedded_replay is not None:
        if isinstance(embedded_replay, ReplayArchive):
            replay_dict = embedded_replay.to_dict()
        elif isinstance(embedded_replay, dict):
            replay_dict = embedded_replay
        elif isinstance(embedded_replay, (str, Path)):
            with open(embedded_replay, "r", encoding="utf-8") as f:
                replay_dict = json.load(f)
        else:
            raise TypeError(f"Nieobsługiwany typ embedded_replay: {type(embedded_replay)}")

    html = _build_viewer_html_document(
        terrain_payload=terrain_payload,
        title=title,
        embedded_replay_dict=replay_dict,
    )
    out_path = Path(output_html_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path.resolve()


def bundle_replay_into_existing_viewer_html(
    base_viewer_html_path: Union[str, Path],
    replay_source: Union[ReplayArchive, Dict[str, Any], str, Path],
    output_html_path: Union[str, Path],
) -> Path:
    """
    Błyskawicznie (< 0.2 s, bez ponownej triangulacji Delaunaya 95 tys. węzłów!) skleja istniejący
    odtwarzacz `gorce_replay_3d.html` z wybranym plikiem `*.replay.json` w jeden pokazowy plik HTML.
    """
    viewer_file = Path(base_viewer_html_path)
    if not viewer_file.is_file():
        raise FileNotFoundError(f"Nie znaleziono bazowego pliku odtwarzacza 3D: {viewer_file}")

    if isinstance(replay_source, ReplayArchive):
        replay_dict = replay_source.to_dict()
    elif isinstance(replay_source, dict):
        replay_dict = replay_source
    else:
        with open(replay_source, "r", encoding="utf-8") as f:
            replay_dict = json.load(f)

    replacement = (
        "/*__GOPR_EMBEDDED_REPLAY_START__*/"
        + json.dumps(replay_dict, ensure_ascii=False, separators=(",", ":"))
        + "/*__GOPR_EMBEDDED_REPLAY_END__*/"
    )
    base_html = viewer_file.read_text(encoding="utf-8")
    if not _EMBEDDED_REPLAY_REGEX.search(base_html):
        raise ValueError(f"Plik {viewer_file} nie zawiera znacznika osadzenia __GOPR_EMBEDDED_REPLAY__.")

    bundled_html = _EMBEDDED_REPLAY_REGEX.sub(lambda _m: replacement, base_html, count=1)
    out_path = Path(output_html_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(bundled_html, encoding="utf-8")
    return out_path.resolve()
