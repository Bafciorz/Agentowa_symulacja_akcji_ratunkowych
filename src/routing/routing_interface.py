from abc import ABC, abstractmethod
from typing import List, Union, Optional

from src.routing.weather_conditions import WeatherConditions


class AbstractRoutingService(ABC):
    """
    Abstrakcyjny kontrakt serwisu trasowania dla symulacji GOPR / WiSAR.
    Definiuje operacje trasowania (przeliczanie kosztów krawędzi, wyznaczanie ścieżek
    i łącznego czasu dojścia) wykorzystywane przez agentów (ratownik, dyspozytor).
    """

    @abstractmethod
    def get_edge_travel_time(
        self,
        u: Union[int, str],
        v: Union[int, str],
        weather: Optional[WeatherConditions] = None,
        speed_factor: float = 1.0,
        **kwargs
    ) -> float:
        """
        Zwraca czas pokonania krawędzi u -> v [min] dla zadanej pogody i speed_factor.
        """
        pass

    @abstractmethod
    def get_path(
        self,
        origin: Union[int, str],
        destination: Union[int, str],
        **kwargs
    ) -> List[Union[int, str]]:
        """
        Zwraca kolejność przechodzenia węzłów (ścieżkę) od origin do destination.
        """
        pass

    @abstractmethod
    def get_total_time(
        self,
        origin: Union[int, str],
        destination: Union[int, str],
        **kwargs
    ) -> float:
        """
        Zwraca łączny czas pokonania całej trasy na bazie get_path i get_edge_travel_time.
        """
        pass

    def get_travel_time(
        self,
        origin: Union[int, str],
        destination: Union[int, str],
        **kwargs
    ) -> float:
        """
        Alias zachowujący pełną kompatybilność z silnikiem symulacji i dyspozytorem.
        """
        return self.get_total_time(origin, destination, **kwargs)

    def is_quad_accessible(
        self,
        origin: Union[int, str],
        destination: Union[int, str],
    ) -> bool:
        """
        Sprawdza, czy istnieje przejezdna wyłącznie dla quada trasa pomiędzy `origin` a `destination`
        (`quad_accessible == True`, z fallbackiem do `on_path` w grafach bez prekomputacji).
        """
        if origin == destination:
            return True
        graph = getattr(self, "graph", None)
        if graph is None:
            return True
        if origin not in graph or destination not in graph:
            return False
        if graph.has_edge(origin, destination):
            ed = graph.get_edge_data(origin, destination) or {}
            if bool(ed.get("quad_accessible", ed.get("on_path", True))):
                return True
        try:
            path = self.get_path(origin, destination, is_quad=True)
        except Exception:
            return False
        if not path or len(path) <= 1:
            return False
        for u, v in zip(path[:-1], path[1:]):
            ed = graph.get_edge_data(u, v)
            if ed is None or not bool(ed.get("quad_accessible", ed.get("on_path", True))):
                return False
        return True

