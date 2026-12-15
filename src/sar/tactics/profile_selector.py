"""
Deklaratywny rejestr doboru potoków taktyk poszukiwawczych (`ProfileTacticSelector`)
dla 6 kategorii osób zaginionych wg ISRID (Open/Closed Principle).

Źródła literaturowe:
- Koester, R. J. (2008). *Lost Person Behavior* — kwartyle odległości ISRID i matryce zadań odruchowych
  (Reflex Tasking) dla 6 górskich kategorii osób zaginionych.
- Doktryna Grupy Podhalańskiej GOPR — podział zadań na zespoły SPD (szlaki/drogi) oraz STP (sektory i cieki).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, Dict, Optional

from src.routing.rescuee.rescuee_state import LostPersonCategory
from src.sar.tactics.bayesian_poa_tactic import BayesianPOASearchTactic
from src.sar.tactics.drainage_tactic import DrainageSearchTactic
from src.sar.tactics.sector_sweep_tactic import SectorSweepTactic
from src.sar.tactics.tactic_interface import ISRID_MOUNTAIN_QUARTILES, TacticPipeline
from src.sar.tactics.trail_hasty_tactic import TrailHastySearchTactic

PipelineFactory = Callable[[int], TacticPipeline]


def _build_default_isrid_registry() -> Dict[LostPersonCategory, PipelineFactory]:
    """
    Buduje domyślny rejestr potoków taktyk oparty wyłącznie na górskich kwartylach `ISRID_MOUNTAIN_QUARTILES`
    dla wszystkich 6 kategorii osób zaginionych (Koester 2008 / GOPR).
    """

    def _trail_runner_factory(ordinal: int) -> TacticPipeline:
        q = ISRID_MOUNTAIN_QUARTILES[LostPersonCategory.TRAIL_RUNNER]
        if ordinal == 0:
            return TacticPipeline(
                [
                    TrailHastySearchTactic(max_radius_m=q.q75_m, prefer_downhill_trails=True),
                    BayesianPOASearchTactic(),
                ]
            )
        if ordinal == 1:
            return TacticPipeline(
                [
                    TrailHastySearchTactic(max_radius_m=q.q75_m),
                    DrainageSearchTactic(max_radius_m=q.q75_m),
                    BayesianPOASearchTactic(),
                ]
            )
        return TacticPipeline([BayesianPOASearchTactic()])

    def _hiker_factory(ordinal: int) -> TacticPipeline:
        q = ISRID_MOUNTAIN_QUARTILES[LostPersonCategory.HIKER]
        if ordinal == 0:
            return TacticPipeline(
                [
                    TrailHastySearchTactic(max_radius_m=q.q75_m),
                    BayesianPOASearchTactic(),
                ]
            )
        if ordinal == 1:
            return TacticPipeline(
                [
                    DrainageSearchTactic(max_radius_m=q.q75_m),
                    BayesianPOASearchTactic(),
                ]
            )
        return TacticPipeline(
            [
                SectorSweepTactic(ring_radii_m=(q.q25_m, q.q50_m)),
                BayesianPOASearchTactic(),
            ]
        )

    def _gatherer_factory(ordinal: int) -> TacticPipeline:
        q = ISRID_MOUNTAIN_QUARTILES[LostPersonCategory.GATHERER]
        if ordinal == 0:
            return TacticPipeline(
                [
                    SectorSweepTactic(ring_radii_m=(q.q25_m, q.q50_m), prefer_off_path_forest=True),
                    BayesianPOASearchTactic(),
                ]
            )
        if ordinal == 1:
            return TacticPipeline(
                [
                    DrainageSearchTactic(max_radius_m=q.q75_m),
                    BayesianPOASearchTactic(),
                ]
            )
        return TacticPipeline([BayesianPOASearchTactic()])

    def _child_factory(ordinal: int) -> TacticPipeline:
        q = ISRID_MOUNTAIN_QUARTILES[LostPersonCategory.CHILD]
        if ordinal == 0:
            return TacticPipeline(
                [
                    SectorSweepTactic(ring_radii_m=(q.q25_m, q.q50_m), thorough_visual=True),
                    BayesianPOASearchTactic(),
                ]
            )
        if ordinal == 1:
            return TacticPipeline(
                [
                    DrainageSearchTactic(max_radius_m=q.q75_m),
                    BayesianPOASearchTactic(),
                ]
            )
        return TacticPipeline(
            [
                TrailHastySearchTactic(max_radius_m=q.q50_m),
                BayesianPOASearchTactic(),
            ]
        )

    def _dementia_factory(ordinal: int) -> TacticPipeline:
        q = ISRID_MOUNTAIN_QUARTILES[LostPersonCategory.DEMENTIA]
        if ordinal == 0:
            return TacticPipeline(
                [
                    SectorSweepTactic(ring_radii_m=(q.q25_m, q.q50_m), thorough_visual=True),
                    BayesianPOASearchTactic(emphasize_water_barriers=True),
                ]
            )
        if ordinal == 1:
            return TacticPipeline([BayesianPOASearchTactic(emphasize_water_barriers=True)])
        return TacticPipeline(
            [
                TrailHastySearchTactic(max_radius_m=max(q.q50_m, 1000.0), thorough_roadside=True),
                BayesianPOASearchTactic(emphasize_water_barriers=True),
            ]
        )

    def _skier_factory(ordinal: int) -> TacticPipeline:
        q = ISRID_MOUNTAIN_QUARTILES[LostPersonCategory.BACKCOUNTRY_SKIER]
        if ordinal == 0:
            return TacticPipeline(
                [
                    DrainageSearchTactic(max_radius_m=q.q75_m),
                    BayesianPOASearchTactic(),
                ]
            )
        if ordinal == 1:
            return TacticPipeline(
                [
                    TrailHastySearchTactic(max_radius_m=q.q75_m, valley_containment=True),
                    BayesianPOASearchTactic(),
                ]
            )
        return TacticPipeline([BayesianPOASearchTactic()])

    return {
        LostPersonCategory.TRAIL_RUNNER: _trail_runner_factory,
        LostPersonCategory.HIKER: _hiker_factory,
        LostPersonCategory.GATHERER: _gatherer_factory,
        LostPersonCategory.CHILD: _child_factory,
        LostPersonCategory.DEMENTIA: _dementia_factory,
        LostPersonCategory.BACKCOUNTRY_SKIER: _skier_factory,
    }


class AbstractTacticSelector(ABC):
    """Abstrakcyjny kontrakt selektora potoku taktyk dla profilu `LostPersonCategory` (DIP)."""

    @abstractmethod
    def register_category(self, category: LostPersonCategory, factory: PipelineFactory) -> None:
        """Rejestruje lub nadpisuje fabrykę potoku taktyk dla danej kategorii zaginionego."""
        raise NotImplementedError

    @abstractmethod
    def select_pipeline(self, category: LostPersonCategory, patrol_ordinal: int = 0) -> TacticPipeline:
        """Zwraca potok `TacticPipeline` dla kategorii zaginionego i numeru porządkowego patrolu na akcji."""
        raise NotImplementedError


class ProfileTacticSelector(AbstractTacticSelector):
    """
    Domyślny rejestr mapujący `(LostPersonCategory, patrol_ordinal)` na dedykowany potok `TacticPipeline`
    zgodnie z Modelem Koła Rowerowego Koestera i doktryną STP/SPD Grupy Podhalańskiej GOPR.
    """

    def __init__(self, custom_registry: Optional[Dict[LostPersonCategory, PipelineFactory]] = None) -> None:
        self._registry: Dict[LostPersonCategory, PipelineFactory] = _build_default_isrid_registry()
        if custom_registry:
            self._registry.update(custom_registry)

    def register_category(self, category: LostPersonCategory, factory: PipelineFactory) -> None:
        """Rejestruje fabrykę potoku taktyk bez konieczności modyfikowania agentów `Rescuer` ani `Dispatcher`."""
        self._registry[category] = factory

    def select_pipeline(self, category: LostPersonCategory, patrol_ordinal: int = 0) -> TacticPipeline:
        """Zwraca skonfigurowany `TacticPipeline` dla kategorii zaginionego i numeru patrolu (`0, 1, 2, ...`)."""
        factory = self._registry.get(category) or self._registry[LostPersonCategory.HIKER]
        return factory(max(0, int(patrol_ordinal)))
