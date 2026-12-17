"""
Punkt wejścia pozwalający uruchomić optymalizator jako moduł:
    python -m src.optimization [opcje]
"""

from src.optimization.cli import main

if __name__ == "__main__":
    main()
