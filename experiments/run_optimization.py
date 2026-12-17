#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Skrypt CLI uruchamiający optymalizację lokalizacji i obsady baz GOPR (Symulowane Wyżarzanie)
wraz z eksportem najlepszej konfiguracji JSON, historii CSV i wykresu zbieżności convergence.png.

Przykłady uruchomienia:
    # Szybki przebieg testowy na lekkim grafie szlaków (12 węzłów):
    python experiments/run_optimization.py --light-graph --iterations 40 --train-replications 3 --incidents 25

    # Pełny bieg na grafie DEM .pkl:
    python experiments/run_optimization.py --iterations 120 --train-replications 4 --incidents 40
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.optimization.cli import main


if __name__ == "__main__":
    main()
