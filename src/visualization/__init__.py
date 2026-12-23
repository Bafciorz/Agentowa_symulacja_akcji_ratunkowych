"""
Pakiet wizualizacji i nagrywania przebiegów symulacji (Post-hoc 3D WebGL Replay)
dla pełnego grafu terenu Gorców (`gorce_terrain_grid.pkl`).
"""

from src.visualization.recorder import AbstractSimulationRecorder, SimulationRecorder
from src.visualization.replay_3d_builder import (
    bundle_replay_into_existing_viewer_html,
    export_3d_replay_viewer_html,
)
from src.visualization.replay_schema import (
    BaseReplayRecord,
    IncidentReplayRecord,
    ParkedQuadSpan,
    ReplayArchive,
    ReplayMetadata,
    RescuerMovementSpan,
    RescuerReplayRecord,
    TimelineEvent,
    WisarSearchReplay,
)

__all__ = [
    "AbstractSimulationRecorder",
    "SimulationRecorder",
    "bundle_replay_into_existing_viewer_html",
    "export_3d_replay_viewer_html",
    "BaseReplayRecord",
    "IncidentReplayRecord",
    "ParkedQuadSpan",
    "ReplayArchive",
    "ReplayMetadata",
    "RescuerMovementSpan",
    "RescuerReplayRecord",
    "TimelineEvent",
    "WisarSearchReplay",
]
