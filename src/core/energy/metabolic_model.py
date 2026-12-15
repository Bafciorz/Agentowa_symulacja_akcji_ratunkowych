"""
Bezstanowa implementacja kalkulatora fizjologicznego ratownika (`PandolfRescuerMetabolicModel`).

Źródła literaturowe dla wszystkich wzorów (zob. literature/FIZJOLOGIA_ENERGIA_ZMECZENIE_I_QUAD_RATOWNIKA.md):
- Pandolf, Givoni & Goldman (1977), J. Appl. Physiol., 43(4), 577-581 (marsz płaski i pod górę G >= 0).
- Santee, Blanchard et al. (2001), USARIEM Technical Report T01-7 & Looney et al. (2019), Med. Sci. Sports Exerc.
  (poprawka zejścia w dół G < 0 z dolnym ograniczeniem kosztu stania M >= M_stand).
- Burr, Jamnik, Shaw & Gledhill (2010), Med. Sci. Sports Exerc., 42(7), 1345-1354 (jazda ATV = 3.46 MET).
- Baubin et al. (1996), Resuscitation, 33(1), 13-19 (RKO: 5.5 MET zespół / 7.0 MET solo).
- Ainsworth et al. (2011), Med. Sci. Sports Exerc., 43(8), 1575-1581 (zaopatrzenie urazów: 3.5 MET).
"""

from __future__ import annotations

from typing import Optional

from src.core.energy.energy_interface import (
    AbstractRescuerMetabolicModel,
    RescuerActivityMode,
    RescuerPhysiologyConfig,
)
from src.routing.rescuee.energy_model import AbstractEnergyModel, PandolfEnergyModel
from src.routing.terrain_geometry import EdgeGeometry
from src.routing.weather_conditions import WeatherConditions


class PandolfRescuerMetabolicModel(AbstractRescuerMetabolicModel):
    """
    Oblicza wydatek energetyczny [kJ] marszu (komponując bazowy `PandolfEnergyModel` dla G >= 0
    z korektą zejścia Santee 2001 dla G < 0), jazdy quadem ATV oraz pracy na miejscu `ON_SCENE`.
    """

    def __init__(
        self,
        physiology: Optional[RescuerPhysiologyConfig] = None,
        base_pandolf_model: Optional[AbstractEnergyModel] = None,
    ) -> None:
        self._physiology = physiology or RescuerPhysiologyConfig()
        self.base_pandolf_model: AbstractEnergyModel = base_pandolf_model or PandolfEnergyModel()

    @property
    def physiology(self) -> RescuerPhysiologyConfig:
        return self._physiology

    @staticmethod
    def _effective_snow_eta(base_eta: float, weather: Optional[WeatherConditions]) -> float:
        """
        Zwiększa efektywny współczynnik podłoża `eta` w obecności pokrywy śnieżnej
        (wg Pandolf, Haisman & Goldman 1976 — wyższy koszt grzęźnięcia w śniegu).
        """
        eta = max(1.0, float(base_eta))
        if weather is None or weather.snow_cm <= 0.0:
            return eta
        # Łagodny wzrost oporu podłoża proporcjonalny do głębokości śniegu (Pandolf 1976)
        snow_eta = 1.30 + 0.03 * min(weather.snow_cm, 60.0)
        return max(eta, snow_eta)

    @staticmethod
    def _cold_thermoregulation_factor(weather: Optional[WeatherConditions]) -> float:
        """Łagodny mnożnik kosztu termoregulacji dla aktywności statycznych/ATV w skrajnym chłodzie."""
        if weather is None:
            return 1.0
        bonus = 0.0
        if weather.wind_kmh >= 50.0:
            bonus += 0.08
        if weather.rain_mm_h > 10.0:
            bonus += 0.07
        if weather.snow_cm > 15.0:
            bonus += 0.05
        return 1.0 + bonus

    def _santee_downhill_watts(
        self,
        w_kg: float,
        l_kg: float,
        v_ms: float,
        grade_pct: float,
        eta: float,
    ) -> float:
        """
        Oblicza moc metaboliczną [W] marszu w dół (`grade_pct < 0`):
        - na łagodnych spadkach `(-2%, 0%)`: płynne sklejenie C0 z kosztem marszu płaskiego,
        - w skalibrowanej dziedzinie USARIEM `[-12%, -2%]`: równanie Santee et al. (2001),
        - na stromych zejściach górskich (`grade_pct < -12%`): liniowy wzrost kosztu hamowania
          ekscentrycznego proporcjonalny do prędkości `v_ms` (Minetti 2002 / Looney et al. 2019),
          z ograniczeniem dolnym `M_stand` oraz górnym `M_uphill(|G|)` (zejście nigdy nie przekracza podejścia).
        """
        m_stand = 1.5 * w_kg + 2.0 * (w_kg + l_kg) * ((l_kg / w_kg) ** 2)
        m_level = m_stand + eta * (w_kg + l_kg) * (1.5 * (v_ms ** 2))
        m_uphill_cap = m_level + eta * (w_kg + l_kg) * (0.35 * v_ms * abs(grade_pct))

        def raw_santee(g_neg: float) -> float:
            m_pandolf_signed = m_level + eta * (w_kg + l_kg) * (0.35 * v_ms * g_neg)
            c_down = eta * (
                (g_neg * v_ms * (w_kg + l_kg)) / 3.5
                - ((w_kg + l_kg) * ((g_neg + 6.0) ** 2)) / w_kg
                + (25.0 - (v_ms ** 2))
            )
            return max(m_stand, m_pandolf_signed - c_down)

        # 1. Płynne sklejenie w przedziale (-2%, 0%) eliminujące skok ~5% wzoru Santee w G = 0-
        if -2.0 < grade_pct < 0.0:
            alpha = abs(grade_pct) / 2.0
            m_at_minus2 = raw_santee(-2.0)
            return max(m_stand, min(m_uphill_cap, (1.0 - alpha) * m_level + alpha * m_at_minus2))

        # 2. Skalibrowana dziedzina Santee et al. (2001): [-12%, -2%]
        if grade_pct >= -12.0:
            return max(m_stand, min(m_uphill_cap, raw_santee(grade_pct)))

        # 3. Strome zejścia (< -12%): hamowanie ekscentryczne proporcjonalne do prędkości (Minetti 2002 / Looney 2019)
        m_at_minus12 = raw_santee(-12.0)
        extra_pct = min(abs(grade_pct) - 12.0, 45.0)
        eccentric_braking_w = eta * (w_kg + l_kg) * v_ms * 0.18 * extra_pct
        return max(m_stand, min(m_uphill_cap, m_at_minus12 + eccentric_braking_w))

    def calculate_walking_energy_kj(
        self,
        geometry: EdgeGeometry,
        duration_min: float,
        total_load_kg: float,
        weather: Optional[WeatherConditions] = None,
    ) -> float:
        """
        Oblicza koszt energetyczny marszu [kJ]:
        - dla `geometry.delta_h_m >= 0` deleguje do `base_pandolf_model.calculate_move_energy(...)` (Pandolf 1977),
        - dla `geometry.delta_h_m < 0` stosuje poprawkę zejścia USARIEM (Santee et al., 2001).
        """
        if duration_min <= 0.0 or geometry.dist_3d_m <= 0.0:
            return 0.0

        w_kg = max(1.0, float(self._physiology.body_mass_kg))
        l_kg = max(0.0, float(total_load_kg))
        eta = self._effective_snow_eta(geometry.eta_roughness, weather)

        if geometry.delta_h_m >= 0.0:
            return float(
                self.base_pandolf_model.calculate_move_energy(
                    dist_2d_m=geometry.dist_2d_m,
                    dist_3d_m=geometry.dist_3d_m,
                    delta_h_m=geometry.delta_h_m,
                    travel_time_min=duration_min,
                    body_mass_kg=w_kg,
                    load_mass_kg=l_kg,
                    eta_roughness=eta,
                )
            )

        dt_sec = duration_min * 60.0
        v_ms = geometry.dist_3d_m / max(dt_sec, 1e-6)
        grade_pct = (geometry.delta_h_m / max(geometry.dist_2d_m, 1e-6)) * 100.0
        watts = self._santee_downhill_watts(w_kg=w_kg, l_kg=l_kg, v_ms=v_ms, grade_pct=grade_pct, eta=eta)
        return (watts * dt_sec) / 1000.0

    def calculate_atv_riding_energy_kj(
        self,
        duration_min: float,
        weather: Optional[WeatherConditions] = None,
    ) -> float:
        """
        Oblicza koszt energetyczny jazdy quadem ATV [kJ] na podstawie bezpośrednich pomiarów
        VO2 = 12.1 mL/kg/min ~ 3.46 MET (Burr et al., 2010, Med. Sci. Sports Exerc.).
        """
        if duration_min <= 0.0:
            return 0.0
        watts = (
            self._physiology.atv_riding_met
            * self._physiology.met_to_w_per_kg
            * self._physiology.body_mass_kg
            * self._cold_thermoregulation_factor(weather)
        )
        return (watts * duration_min * 60.0) / 1000.0

    def calculate_stationary_work_energy_kj(
        self,
        duration_min: float,
        activity_mode: RescuerActivityMode,
        weather: Optional[WeatherConditions] = None,
    ) -> float:
        """
        Oblicza koszt energetyczny działań medycznych na miejscu [kJ]:
        - RKO solo: 7.0 MET, RKO zespół (zmiany co 2 min): 5.5 MET (Baubin et al., 1996, Resuscitation),
        - zaopatrzenie urazów / pakowanie w nosze: 3.5 MET (Ainsworth et al., 2011, Compendium).
        """
        if duration_min <= 0.0 or activity_mode == RescuerActivityMode.IDLE_BASE_RECOVERY:
            return 0.0

        met_by_mode = {
            RescuerActivityMode.ON_SCENE_CPR_SOLO: self._physiology.cpr_solo_met,
            RescuerActivityMode.ON_SCENE_CPR_TEAM: self._physiology.cpr_team_met,
            RescuerActivityMode.ON_SCENE_TRAUMA_CARE: self._physiology.trauma_care_met,
            RescuerActivityMode.QUAD_RIDING: self._physiology.atv_riding_met,
            RescuerActivityMode.FOOT_MARCH: self._physiology.trauma_care_met,
            RescuerActivityMode.STRETCHER_EVACUATION: self._physiology.cpr_team_met,
        }
        met = met_by_mode.get(activity_mode, self._physiology.trauma_care_met)
        watts = (
            met
            * self._physiology.met_to_w_per_kg
            * self._physiology.body_mass_kg
            * self._cold_thermoregulation_factor(weather)
        )
        return (watts * duration_min * 60.0) / 1000.0
