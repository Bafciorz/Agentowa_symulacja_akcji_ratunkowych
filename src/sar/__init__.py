"""
Moduł SAR (Search and Rescue - Poszukiwania Zaginionych):
- lost_person.py: Model zachowania zaginionego turysty (statystyki Koestera / NASAR / LPB).
- search_manager.py: Przeszukiwanie sektorów, wskaźnik Probability of Detection (PoD).
"""

try:
    from src.sar.lost_person import LostPerson
    from src.sar.search_manager import SearchConfig, SearchManager
except ImportError:
    LostPerson = None
    SearchConfig = None
    SearchManager = None

__all__ = ["LostPerson", "SearchConfig", "SearchManager"]
