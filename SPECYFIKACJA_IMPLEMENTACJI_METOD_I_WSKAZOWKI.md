# Specyfikacja Implementacji Metod i Wskazówki Techniczne (Fazy 1–5)

**Gałąź:** `rescue-teams-heurestics-and-quad-implementation-and-integration`  
**Data utworzenia:** 2026-12-11  
**Dokumenty powiązane:**
- [PLAN_IMPLEMENTACJI_CYKLU_RATOWNIKA_I_WISAR.md](PLAN_IMPLEMENTACJI_CYKLU_RATOWNIKA_I_WISAR.md) (architektura i zatwierdzone decyzje projektowe)
- [literature/FIZJOLOGIA_ENERGIA_ZMECZENIE_I_QUAD_RATOWNIKA.md](literature/FIZJOLOGIA_ENERGIA_ZMECZENIE_I_QUAD_RATOWNIKA.md) (źródła naukowe do `docstring`ów)
- [TAKTYKI_POSZUKIWAWCZE_WISAR_GOPR.md](TAKTYKI_POSZUKIWAWCZE_WISAR_GOPR.md) (doktryna GOPR: STP, SPD, Koester, Koopman/Bayes)

---

## 0. Zasady nadrzędne i granice zmian w repozytorium

1. **Zero wymyślonych stałych (*no magic numbers*) + źródła w `docstring`:** każda implementowana metoda fizjologiczna, kinematyczna i taktyczna korzysta ze stałych w niemutowalnych obiektach `*Config` / `EquipmentLoadSpec` / `ISRID_MOUNTAIN_QUARTILES` i cytuje publikację źródłową w `docstring`.
2. **Jednokierunkowy graf zależności pakietów:**
   $$\texttt{src.metrics} \longrightarrow \texttt{src.core} \longrightarrow \texttt{src.sar} \longrightarrow \texttt{src.routing}$$
   Moduły w `src/sar/` i `src/routing/` **nigdy** nie importują niczego z `src/core/`.
3. **Kod reszty zespołu, którego NIE zmieniamy / NIE usuwamy:**
   - `TerrainRoutingService.is_quad_accessible(origin, destination)` oraz `get_travel_time = get_total_time` w `src/routing/rescuer/terrain_routing.py`,
   - `_node_epsg2180_xy` oraz istniejące zasoby w `src/core/base.py`,
   - starsze prywatne metody `Bafciorza` w `src/core/dispatcher.py` (`_estimate_rescuer_eta`, `_estimate_group_eta`, `_find_fastest_rescuer`) oraz aliasy `get_travel_time = get_total_time` w `gorce_trails_network.py` i `mock_routing.py`.
4. **Inwarianty kompatybilności wstecznej (testy `pytest`):**
   - `MockRoutingService` nie ma atrybutu `.graph` — wszystkie estymacje energii i geometrii muszą mieć bezpieczny fallback płaskiej krawędzi (`graph is None`).
   - Tryb abstrakcyjny `all(r.base is None)` (np. `test_team_coordination.py`) pomija blokadę magazynową `AED`/`noszy`, by uniknąć zakleszczenia (*deadlock*) na `equipment_ready_event`.
   - Dla krótkich misji ($E / E_{\max} \ge 0{,}30$) musi zachodzić $K_{\text{fatigue}} = 1{,}0$ (zerowy dryft w testach dokładnego czasu, np. `assert env.now == 49.0` w `test_rescuer.py`).
   - `incident.is_resolved = True` i `resolved_time` ustawiamy na końcu `ON_SCENE` (przed `EVACUATING`), a transport kończy się zapisem `is_evacuated = True` i `evacuation_completed_time`.
   - W Fazie 5 należy zaktualizować test `test_search_manager_choose_search_step_prefers_unvisited_valleys` w `tests/test_lpb_and_search.py` z usuniętego `SearchManager.choose_search_step` na `DrainageSearchTactic.choose_next_node`.

---

## FAZA 1 — Backbone energetyczny i obciążenie sprzętowe (`src/core/energy/`, `src/core/equipment/`, `Rescuer`, `PatrolGroup`)

### 1.1. `src/core/equipment/equipment_policy.py` (`GOPREquipmentRequirementPolicy`)
- **`compute_extra_load_per_rescuer_kg(has_aed, has_empty_stretcher, is_evacuating_stretcher, team_size) -> float`**
  - Zwraca masę dodatkowego sprzętu ponad `base_pack_kg` (`13.6 kg`):
    - `+ aed_mass_kg` (`2.5 kg`), jeśli `has_aed == True`,
    - jeśli `is_evacuating_stretcher == True`: `+ (casualty_mass_kg + empty_stretcher_mass_kg) / max(1, team_size)` (`(75 + 14) / N`),
    - w przeciwnym razie, jeśli `has_empty_stretcher == True`: `+ empty_stretcher_mass_kg / max(1, team_size)` (lub `14.0 kg` dla `team_size == 1`).
  - *Wskazówka:* pozostałe 3 metody tej klasy (`required_equipment`, `missing_equipment_on_incident`, `equipment_accessible_to_unit`) kończymy w Fazie 3, ale można je od razu napisać prosto w Fazie 1, bo są krótkie i bezstanowe.

### 1.2. `src/core/energy/metabolic_model.py` (`PandolfRescuerMetabolicModel`)
- **`calculate_walking_energy_kj(geometry, duration_min, total_load_kg, weather) -> float`**
  - Jeśli `duration_min <= 0` lub `geometry.dist_3d_m <= 0` $\to$ `0.0`.
  - **Dla $G \ge 0$ (`geometry.delta_h_m >= 0`):** delegujemy do `self.base_pandolf_model.calculate_move_energy(...)` (Twój `PandolfEnergyModel`, bez powielania wzoru!).
  - **Dla $G < 0$ (`geometry.delta_h_m < 0`):** stosujemy **poprawkę zejścia USARIEM (Santee et al., 2001 / Looney et al., 2019)**:
    - $M_{\text{flat}} = 1{,}5 W + 2{,}0(W+L)(L/W)^2 + \eta(W+L)(1{,}5 v^2)$,
    - $G_{\%} = (\Delta h / D_{2D}) \cdot 100$ (ujemne), $\alpha = \text{atan}(|\Delta h| / D_{2D})$ w stopniach,
    - człon zejścia USARIEM: $C_{\text{down}} = \eta \cdot \left[ \frac{G_{\%} (W+L) v}{3{,}5} - \frac{(W+L)(G_{\%} + 6)^2}{W} + (25 - v^2) \right]$ (przy czym dla prostoty i stabilności numerycznej ograniczamy moc z dołu kosztem stania z obciążeniem $M_{\text{stand}} = 1{,}5 W + 2{,}0(W+L)(L/W)^2$, a dla stromych zejść $> 12\%$ energia rośnie z powodu hamowania ekscentrycznego zgodnie ze Santee 2001!),
    - uwaga na śnieg w `weather` (`snow_cm > 0`): dodać czynnik grzęźnięcia Pandolf/Givoni (`1.0 + 0.014 * snow_cm` lub wykorzystać wyższe `eta` z pogody).
  - Przeliczenie na kilodżule: $\Delta E = (M \cdot \Delta t_{\text{min}} \cdot 60) / 1000$.
- **`calculate_atv_riding_energy_kj(duration_min, weather) -> float`**
  - Wzór (Burr et al., 2010): $M_{\text{ATV}} = \text{atv\_riding\_met} \cdot \text{met\_to\_w\_per\_kg} \cdot W = 3{,}46 \cdot 1{,}162 \cdot W$ [W].
  - Przy wychłodzeniu wietrznym/deszczowym opcjonalnie łagodny mnożnik termoregulacji z `weather` (np. $+10\%$ przy wietrze $> 50\text{ km/h}$ lub ulewie), następnie $(M_{\text{ATV}} \cdot 60 \cdot \Delta t) / 1000$.
- **`calculate_stationary_work_energy_kj(duration_min, activity_mode, weather) -> float`**
  - Mapowanie `RescuerActivityMode` $\to$ MET:
    - `ON_SCENE_CPR_SOLO` $\to$ `cpr_solo_met` (`7.0 MET`, Baubin et al., 1996),
    - `ON_SCENE_CPR_TEAM` $\to$ `cpr_team_met` (`5.5 MET`, Baubin et al., 1996),
    - `ON_SCENE_TRAUMA_CARE` $\to$ `trauma_care_met` (`3.5 MET`, Ainsworth et al., 2011),
    - `IDLE_BASE_RECOVERY` $\to$ `0.0`.
  - $\Delta E = (\text{MET} \cdot 1{,}162 \cdot W \cdot 60 \cdot \Delta t) / 1000$.

### 1.3. `src/core/energy/energy_tracker.py` (`RescuerEnergyTracker`)
- **`current_energy_kj(now_min) -> float`**
  - Leniwa regeneracja bez budzenia procesów SimPy: jeśli `_idle_since_min is not None` i `now_min > _idle_since_min`:
    $$\text{recovered} = (\text{now\_min} - \text{\_idle\_since\_min}) \cdot \text{base\_recovery\_kj\_per\_min}$$
    zwracamy `min(max_glycogen_kj, _energy_kj + recovered)` (bez mutowania stanu przy samym odczycie!).
- **`energy_ratio(now_min) -> float`** $\to$ `clip(current_energy_kj(now_min) / max_glycogen_kj, 0.0, 1.0)`.
- **`speed_fatigue_modifier(now_min) -> float`**
  - Jeśli $r \ge \text{fatigue\_threshold\_ratio}$ (`0.30`) $\to$ `1.0`.
  - W przeciwnym razie liniowa interpolacja: `min_mod + (1.0 - min_mod) * (r / threshold)` (`[0.85, 1.0]`, Wu & Wang 2002).
- **`mark_idle_in_base(now_min) -> None`**
  - Zatwierdza bieżący poziom energii i ustawia `_idle_since_min = float(now_min)`.
- **`mark_active_departure(now_min) -> None`**
  - Zapisuje `_energy_kj = current_energy_kj(now_min)` i ustawia `_idle_since_min = None`.
- **`consume_kj(energy_kj, now_min) -> float`**
  - Jeśli był w trybie idle, najpierw wywołuje `mark_active_departure(now_min)`.
  - Odejmuje `spent = min(self._energy_kj, max(0.0, float(energy_kj)))`, aktualizuje `self._energy_kj -= spent` i zwraca `spent`.
- **`can_afford_kj(now_min, required_kj, min_reserve_ratio=None) -> bool`**
  - `ratio = physiology.min_mission_reserve_ratio if min_reserve_ratio is None else min_reserve_ratio`.
  - Zwraca `(current_energy_kj(now_min) - max(0.0, required_kj)) >= (ratio * physiology.max_glycogen_kj)`.

### 1.4. `src/core/energy/mission_energy_estimator.py` (`MissionEnergyEstimator`)
- **`_resolve_edge_geometry(u, v, duration_min, routing_service, fraction) -> EdgeGeometry`**
  - Jeśli `getattr(routing_service, "graph", None)` istnieje i ma krawędź `(u, v)`: wywołuje `extract_edge_geometry(graph, u, v)` i skaluje `dist_2d_m`, `dist_3d_m`, `delta_h_m` przez `fraction` (dla `0 < fraction <= 1`).
  - **Fallback dla `MockRoutingService` (`graph is None`):** `d = nominal_flat_speed_m_s * (duration_min * fraction * 60.0)`, zwraca `EdgeGeometry(dist_2d_m=d, dist_3d_m=d, delta_h_m=0.0, on_path=True, eta_roughness=1.0)`.
- **`calculate_edge_traversal_kj(u, v, duration_min, routing_service, total_load_kg, is_quad_mounted, weather, fraction) -> float`**
  - `eff_dur = max(0.0, duration_min * fraction)`.
  - Jeśli `is_quad_mounted`: deleguje do `metabolic_model.calculate_atv_riding_energy_kj(eff_dur, weather)`.
  - W przeciwnym razie: bierze `geom = _resolve_edge_geometry(...)` i woła `metabolic_model.calculate_walking_energy_kj(geom, eff_dur, total_load_kg, weather)`.
- **`estimate_path_kj(...) -> float`**
  - Sumuje `calculate_edge_traversal_kj` po parach `(u, v)` w `path`, biorąc `t_edge = routing_service.get_edge_travel_time(u, v, speed_factor=speed_factor, weather=weather, is_quad=is_quad_mounted)`.
- **`estimate_return_to_base_kj(...) -> float`**
  - Jeśli `parked_quad_node is not None`: `estimate_path_kj(current -> parked, foot)` + `estimate_path_kj(parked -> home_base, quad)`.
  - W przeciwnym razie: `estimate_path_kj(current -> home_base, is_quad_mounted=is_currently_mounted)`.
- **`estimate_full_mission_kj(...) -> float`**
  - Suma 4 etapów: dojście (`start -> target`), praca `ON_SCENE` (`calculate_stationary_work_energy_kj`), ewentualna ewakuacja (`target -> handoff_base` z `evacuation_load_kg` i `evacuation_speed_factor`) oraz powrót do `home_base_node`.

### 1.5. Integracja Fazy 1 w `src/core/patrol.py` i `src/core/rescuer.py`
- **`PatrolGroup.effective_group_speed_factor(now_min, include_fatigue) -> float`**:
  - Jeśli `not self.members`: zwraca `1.0`.
  - Dla każdego `r in self.members`: `base = float(r.foot_speed_factor)` (lub `r.speed_factor`), a jeśli `include_fatigue` i `r.energy_tracker is not None`: `t = r.env.now if now_min is None else now_min`, mnoży przez `r.energy_tracker.speed_fatigue_modifier(t)`. Zwraca `min(...)` po wszystkich członkach grupy!
  - W `PatrolGroup.group_speed_factor`: delegować do `self.effective_group_speed_factor(now_min=None, include_fatigue=True)`.
- **`Rescuer` (`src/core/rescuer.py`)**:
  - Domyślnie tworzyć `RescuerEnergyTracker()` w `__init__` (jeśli `energy_tracker is None`), oraz wspólny `MissionEnergyEstimator()` (lekki, bezstanowy — można współdzielić lub wstrzykiwać).
  - W `_travel_to` i `_resolve_mid_edge`:
    1. **Wyliczać `eff_speed` na każdej krawędzi `(u, v)` wewnątrz pętli `for`**, a nie raz przed pętlą (żeby $K_{\text{fatigue}}$ aktualizował się na długich 60-krawędziowych marszach DEM i utrzymywał grupę w równym kroku!).
    2. Przy zakończeniu krawędzi pobierać `consume_kj(full_edge_kj, self.env.now)`.
    3. W `except simpy.Interrupt`: pobrać dokładnie ułamek `frac` energii krawędzi (`fraction=frac`) — ścisłe zachowanie bilansu energii!
  - Przy wyjściu z bazy wywołać `energy_tracker.mark_active_departure(self.env.now)`, a po wejściu w `RescuerState.IDLE` w `base_node` wywołać `energy_tracker.mark_idle_in_base(self.env.now)`.
  - W `ON_SCENE` po `yield self.env.timeout(incident.rescue_duration)` pobrać energię pracy przez `calculate_stationary_work_energy_kj`.

---

## FAZA 2 — Mobilność Quada na `quad_accessible == True` i „Park & Hike”

### 2.1. Warstwa trasowania (`src/routing/`)
- **`AbstractRoutingService.is_quad_accessible(origin, destination) -> bool`** (`src/routing/routing_interface.py`):
  - Domyślny fallback dla niestandardowych implementacji bez własnego nadpisania: jeśli brak `self.graph` $\to$ `True`; jeśli `origin == destination` $\to$ `True`; sprawdza `get_path(origin, destination, is_quad=True)` i weryfikuje `quad_accessible` (fallback `on_path`) na krawędziach.
- **`GorceTrailRoutingService`** (`src/routing/gorce_trails_network.py`):
  - W `build_gorce_trails_graph()` dodać na każdej krawędzi `"quad_accessible": bool(edge["on_path"])`.
  - W `GorceTrailRoutingService.get_path(..., is_quad: bool = False)` odfiltrowywać krawędzie z `quad_accessible == False` (zwracając `nx.NetworkXNoPath` przy `is_quad=True`, spójnie z `TerrainRoutingService`!).
  - **`GorceTrailRoutingService.is_quad_accessible(origin, destination) -> bool`**: sprawdza istnienie ścieżki wyłącznie po krawędziach `quad_accessible == True`.
- **`QuadRoutePlanner`** (`src/routing/rescuer/quad_route_planner.py`):
  - **`_find_best_dismount_node(origin, destination, routing_service, quad_speed_factor, foot_speed_factor, weather) -> Optional[NodeId]`**:
    - Jeśli `routing_service.is_quad_accessible(origin, destination)` $\to$ zwraca `destination`.
    - Jeśli `not self.config.allow_park_and_hike` lub brak `graph` $\to$ zwraca `None`.
    - **Wskazówka wydajnościowa dla grafu 95 tys. węzłów DEM:** zbudować (i zcache'ować per `id(graph)`) drzewo `scipy.spatial.cKDTree` węzłów posiadających incydentną krawędź `quad_accessible == True`, wybrać np. `k = 12` najbliższych węzłów w promieniu `candidate_search_radius_m` wokół `destination`, dla każdego sprawdzić `is_quad_accessible(origin, cand)` i zminimalizować $T_{\text{quad}}(\text{origin} \to d) + T_{\text{foot}}(d \to \text{destination})$.
  - **`plan_route(...) -> QuadRoutePlan`**:
    - Liczy $T_{\text{foot}}(\text{origin} \to \text{destination})$.
    - Wywołuje `_find_best_dismount_node`. Jeśli zwrócił `d*`: liczy `quad_leg` i `foot_leg`.
    - Zwraca `QuadRoutePlan(use_quad=True, dismount_node=d*, ...)` tylko gdy `d* == destination` (i quad jest szybszy) ALBO `T_foot - (quad_leg + foot_leg) >= config.min_park_and_hike_gain_min` (`2.0 min`).

### 2.2. `src/core/mobility/quad_controller.py` (`QuadMobilityController`)
- **`required_quads_for_group(group_size) -> int`** $\to$ `math.ceil(max(1, group_size) / max(1, garage_config.quad_capacity))` (`1` dla 1–2 os., `2` dla 3–4 os.).
- **`try_checkout_for_group(base, group_size, route_plan, disable_quads) -> bool`**:
  - Jeśli `disable_quads` lub `not route_plan.use_quad` lub `base is None`: zwraca `False`.
  - Jeśli już ma wypożyczone quady lub `has_permanent_quad`: ustawia `_is_mounted = True` i zwraca `True`.
  - Oblicza `req = required_quads_for_group(group_size)`. Jeśli `base.available_quads < req` $\to$ zwraca `False` (**zero rozrywania grupy!**).
  - Atomowo wywołuje `req` razy `base.checkout_quad()`, ustawia `_checked_out_quads = req`, `_is_mounted = True`, `_parked_at_node = None`, zwraca `True`.
- **`park_quad(node_id) -> None`**: jeśli `_is_mounted`: ustawia `_is_mounted = False`, `_parked_at_node = node_id`.
- **`remount_quad(current_node) -> bool`**: jeśli `_parked_at_node == current_node` i (`_checked_out_quads > 0` lub `has_permanent_quad`): ustawia `_is_mounted = True`, `_parked_at_node = None`, zwraca `True`; inaczej `False`.
- **`return_quads_to_home_base(base, current_node, home_base_node) -> int`**:
  - Zwraca quady **wyłącznie** gdy `current_node == home_base_node` i `_parked_at_node is None`!
  - Wywołuje `_checked_out_quads` razy `base.return_quad()`, zeruje licznik i `_is_mounted = has_permanent_quad`, zwraca liczbę zwróconych quadów.

### 2.3. Integracja Fazy 2 w `PatrolGroup` i `Rescuer`
- **`PatrolGroup.estimate_eta(destination, sync_departure=True) -> float`**:
  - Liczy wspólną mobilizację grupy (5 min, jeśli w grupie jest wolny ochotnik w bazie i `sync_departure=True`), wspólne `effective_group_speed_factor`, uwzględnia potencjalny `QuadRoutePlan` (jeśli grupa stoi w bazie z `available_quads >= required_quads_for_group`) oraz wariant odbioru zaparkowanego quada (`parked_at_node`) i zwraca `max` ETA członków grupy.
- **`Rescuer._travel_to(destination)`**:
  - Jeśli `active_quad_controller` ma `is_mounted == True` i `destination` nie jest osiągalny w 100% po `quad_accessible`, planuje `dismount_node` przez `route_planner.plan_route`, jedzie odcinek 1 (`is_quad=True`) do `dismount_node`, woła `park_quad(dismount_node)` (tylko lider grupy w `PatrolGroup`!), i maszeruje odcinek 2 pieszo (`is_quad=False`) do `destination`.
- **`Rescuer._execute_return_phase()`**:
  - Jeśli `active_quad_controller` ma `parked_at_node is not None`: najpierw `_travel_to(parked_at_node)` pieszo, po dotarciu `remount_quad(current_node)`, potem `_travel_to(self.base_node)` quadem; przy przerwaniu (`Interrupt`) zwraca `False`.
  - Dopiero w `self.base_node` (gdy `_mid_edge is None`) zwraca sprzęt i quady do macierzystej stacji (`return_quads_to_home_base` + `_return_base_equipment`).

---

## FAZA 3 — Walidacja w `Dispatcher`, role misyjne i `First Responder` + `Equipment Support`

### 3.1. `src/core/equipment/equipment_policy.py` (`GOPREquipmentRequirementPolicy`)
- **`required_equipment(incident) -> Set[EquipmentItem]`**:
  - `MAJOR_TRAUMA` / `Priority.HIGH` $\to$ `{EquipmentItem.STRETCHER}`,
  - `CRITICAL_CARDIAC` / `Priority.CRITICAL` $\to$ `{EquipmentItem.AED}` (nosze dodatkowo, jeśli dostępne),
  - `MINOR_INJURY` / `SEARCH` $\to$ `set()`.
- **`missing_equipment_on_incident(incident, assigned_rescuers) -> Set[EquipmentItem]`**:
  - Od `required_equipment(incident)` odejmuje sprzęt posiadany przez `assigned_rescuers` (`r.has_stretcher`, `r.has_aed`) lub możliwy do pobrania przez przypisanych stojących jeszcze w bazie (`IDLE` / `MOBILIZING` w `base_node`).
- **`equipment_accessible_to_unit(unit) -> Set[EquipmentItem]`**:
  - Zbiór sprzętu, który członkowie `unit` już niosą (`has_stretcher`, `has_aed`) $\cup$ sprzęt dostępny w magazynie `r.base` (`available_stretchers > 0`, `available_aed > 0`), jeśli dany ratownik stoi w macierzystej bazie (`current_node == base_node`, `_mid_edge is None`).

### 3.2. `src/core/dispatch/eligibility_evaluator.py` (`DispatchEligibilityEvaluator`)
- **`fleet_manages_equipment(fleet) -> bool`** $\to$ `any(r.base is not None for r in fleet)`.
- **`_verify_unit_energy_budget(unit, incident, routing_service, now_min, weather) -> tuple[bool, float]`**:
  - Dla każdego członka `r in unit` wylicza `est_kj = energy_estimator.estimate_full_mission_kj(...)` i sprawdza `r.energy_tracker.can_afford_kj(now_min, est_kj)`. Zwraca `(all_ok, max_kj)`.
  - *Uwaga dla ratowników w bazie (`IDLE` w `base_node`):* sprawdzamy próg tylko dla ratowników przekierowywanych **ze szlaku** (lub opcjonalnie także w bazie z bezpiecznym fallbackiem, gdy nikt w całej flocie nie ma pełnego zapasu).
- **`evaluate_candidate_unit(unit, unit_eta_min, incident, fleet, routing_service, now_min, best_equipped_base_eta_min, weather) -> EligibilityVerdict`**:
  1. Jeśli `config.enforce_energy_threshold` i zespół jest w terenie (`any(r.state != RescuerState.IDLE)`): wywołuje `_verify_unit_energy_budget`; przy `False` $\to$ `REJECT_INSUFFICIENT_ENERGY`.
  2. Jeśli `not config.enforce_equipment_check` lub `not fleet_manages_equipment(fleet)` $\to$ `DISPATCH_FULL` (`MissionRole.FULL_ASSIGNMENT`).
  3. Oblicza `req = equipment_policy.required_equipment(incident)` i `avail = equipment_policy.equipment_accessible_to_unit(unit)`, `missing = req - avail`.
  4. Jeśli `not missing` $\to$ `DISPATCH_FULL` (`MissionRole.FULL_ASSIGNMENT`).
  5. Jeśli `missing` niepusty (patrol ze szlaku bez AED/noszy):
     - Jeśli `best_equipped_base_eta_min is not None` i `(best_equipped_base_eta_min - unit_eta_min) >= config.first_responder_min_eta_gain_min`:
       zwraca `DISPATCH_AS_FIRST_RESPONDER` (`MissionRole.FIRST_RESPONDER`, `missing_equipment=frozenset(missing)`).
     - W przeciwnym razie $\to$ `SKIP_KEEP_RETURNING_NO_EQUIPMENT`.

### 3.3. `src/core/incident.py`, `src/core/dispatcher.py` i `src/core/rescuer.py`
- **`Incident`**:
  - **`ensure_equipment_ready_event(env, already_satisfied=False) -> simpy.Event`**: tworzy `self.equipment_ready_event = env.event()` (jeśli `None`); jeśli `already_satisfied` i nie wywołane $\to$ `.succeed()`.
  - **`mark_equipment_ready(env) -> None`**: zapewnia event i wywołuje `.succeed()`, jeśli jeszcze nie triggered.
  - **`release_preempted_rescuer(rescuer_id) -> None`**: usuwa `rescuer_id` z `assigned_rescuers`, `rescuer_roles`, zeruje `stretcher_holder`/`aed_holder` jeśli pasuje; jeśli był w `_rescuer_arrival_map` (przed `ON_SCENE`), usuwa go i odtwarza niewyzwolony slot w `arrival_events`.
- **`Dispatcher`**:
  - **`get_operating_bases() -> List[RescueBase]`**: zwraca unikalne `r.base` z `self.rescuers`, dla których `r.base is not None and r.base.is_active`.
  - **`_evaluate_candidate_clusters(available, incident)`**: grupuje po `_location_key(r)`, wyznacza `best_equipped_base_eta_min` wśród klastrów w bazach posiadających wymagany sprzęt, i ocenia każdy klaster przez `eligibility_evaluator.evaluate_candidate_unit`.
  - **`_dispatch_first_responder_and_equipment_team(trail_unit, equipped_base_unit, incident) -> int`**:
    - przypisuje `trail_unit` z `incident.rescuer_roles[r.agent_id] = MissionRole.FIRST_RESPONDER`,
    - inicjalizuje niewyzwolony `incident.ensure_equipment_ready_event(self.env, already_satisfied=False)`,
    - równolegle formuje i wysyła `equipped_base_unit` z `MissionRole.EQUIPMENT_SUPPORT` (pobierając sprzęt w bazie!).
  - W `_try_preemption`: nigdy nie wywłaszcza ze stanów `{ON_SCENE, EVACUATING}`; przy odpinaniu woła `old_incident.release_preempted_rescuer(r.agent_id)` i zwalnia `search_context.release_group_claim(old_group_id)`.
- **`Rescuer._execute_on_scene_phase(incident)`**:
  - Rejestruje przybycie `incident.register_arrival(self.env, self.agent_id)`.
  - Jeśli niesie wymagany sprzęt (`has_aed` / `has_stretcher`) lub rola != `FIRST_RESPONDER` w trybie pełnym: woła `incident.mark_equipment_ready(self.env)`.
  - Jeśli jest `FIRST_RESPONDER` i `equipment_ready_event` nie jest jeszcze spełniony: mierzy `t_wait_start = self.env.now`, `yield incident.equipment_ready_event`, pobiera energię RKO/stabilizacji (`ON_SCENE_CPR_SOLO` lub `ON_SCENE_TRAUMA_CARE`) za czas `self.env.now - t_wait_start`!
  - Czeka na barierę `yield incident.get_team_assembly_condition(self.env)`, wykonuje `yield self.env.timeout(incident.rescue_duration)`, pobiera energię `ON_SCENE`, ustawia `incident.is_resolved = True` i `incident.resolved_time = self.env.now`.

---

## FAZA 4 — Ewakuacja poszkodowanego (`EVACUATING`) vs powrót (`RETURNING`)

### 4.1. `src/core/evacuation/evacuation_policy.py` (`EvacuationPolicy`)
- **`_classify_mode(incident) -> EvacuationMode`**:
  - `MAJOR_TRAUMA` (`HIGH`) lub `CRITICAL_CARDIAC` (`CRITICAL`) $\to$ `EvacuationMode.STRETCHER`.
  - `SEARCH`: sprawdza `lp = incident.lost_person`:
    - jeśli `lp is None` $\to$ `EvacuationMode.NONE`,
    - jeśli `not lp.is_mobile` lub `lp.energy <= 0.0` lub `lp.injury in {MODERATE, SEVERE}` $\to$ `EvacuationMode.STRETCHER`,
    - w przeciwnym razie $\to$ `EvacuationMode.ASSISTED_WALK`.
  - `MINOR_INJURY` (`LOW`) $\to$ `EvacuationMode.NONE`.
- **`_select_operating_ambulance_base(origin_node, home_base_node, operating_bases, routing_service, evacuation_speed_factor, weather) -> tuple[NodeId, Optional[str]]`**:
  - **Ścisła reguła 7.2:** filtruje wyłącznie **działające (`b.is_active == True`)** bazy z `operating_bases`, które mają `b.has_ambulance_access == True` i poprawny `b.node_id`.
  - Wybiera bazę minimalizującą `routing_service.get_total_time(origin_node, b.node_id, speed_factor=evacuation_speed_factor, weather=weather, is_quad=False)`.
  - Jeśli lista działających baz z karetką jest pusta $\to$ fallback `(home_base_node, None)`.
- **`build_evacuation_plan(...) -> EvacuationPlan`**:
  - Woła `_classify_mode(incident)`. Dla `NONE` zwraca `EvacuationPlan(mode=EvacuationMode.NONE)`.
  - Dla `STRETCHER`: `speed_mult = kinematics.stretcher_flat_speed_ratio` (`0.47`), `extra_load = equipment_policy.compute_extra_load_per_rescuer_kg(is_evacuating_stretcher=True, team_size=team_size)`.
  - Dla `ASSISTED_WALK`: `speed_mult = min(1.0, lp.speed_factor / max(base_team_speed_factor, 1e-6))`, `extra_load = 0.0`.
  - Wyznacza cel przez `_select_operating_ambulance_base(...)` i zwraca `EvacuationPlan`.
- **`edge_evacuation_speed_factor(u, v, base_team_speed_factor, plan, routing_service) -> float`**:
  - Jeśli `plan.mode == EvacuationMode.STRETCHER` i w `graph` krawędź `(u, v)` ma `abs(extract_edge_geometry(graph, u, v).slope_ratio) > kinematics.steep_slope_threshold` (`0.27`):
    zwraca `base_team_speed_factor * kinematics.stretcher_steep_speed_ratio` (`0.35`).
  - W przeciwnym razie: `base_team_speed_factor * plan.speed_multiplier`.

### 4.2. Integracja Fazy 4 w `Rescuer._execute_evacuation_phase(incident)`
- Buduje `plan = evacuation_policy.build_evacuation_plan(...)` z `operating_bases = dispatcher.get_operating_bases()` (gdy `dispatcher` istnieje).
- Jeśli `not plan.requires_evacuation` $\to$ zwraca `False` (patrol od razu wolny / `RETURNING`).
- Ustawia `self.state = RescuerState.EVACUATING` (nieprzerywalny w `Dispatcher`).
- Maszeruje (zawsze pieszo przy `STRETCHER` w terenie `quad_accessible == False`, z `edge_evacuation_speed_factor` i `extra_load_per_rescuer_kg` w `consume_kj`) do `plan.destination_node`.
- Po dotarciu do bazy przekazania PRM ustawia `incident.is_evacuated = True` i `incident.evacuation_completed_time = self.env.now`.
- **Zasada zachowania sprzętu:** NIE zwraca sprzętu w obcej bazie przekazania! Zespół zachowuje nosze/AED, czyści `current_incident = None`, sprawdza kolejkę i wraca przez `_execute_return_phase()` (po zaparkowanego quada i do `self.base_node`).

---

## FAZA 5 — Tryb B WiSAR, Search Teamy i 6 kategorii `LostPerson`

### 5.1. Specyfikacja zaginionego i samplery (`src/sar/coordination/lost_person_spec.py` + `stochastic_generator.py` + `simulation_runner.py`)
- **`LostPersonSpec.to_dict()` / `from_dict(data)`**: prosta serializacja/deserializacja pól (`category.value`, `initial_injury.value`, `has_flashlight`, `report_delay_min`, `initial_energy_kj`, `lpb_seed`).
- **`ISRIDLostPersonProfileSampler.sample_profile(sim_time_minutes, rng)`**:
  - Domyślne wagi 6 kategorii górskich ISRID (np. `HIKER: 0.42`, `GATHERER: 0.22`, `TRAIL_RUNNER: 0.12`, `CHILD: 0.10`, `DEMENTIA: 0.08`, `BACKCOUNTRY_SKIER: 0.06` — konfigurowalne przez konstruktor).
  - Losuje `category`, `has_flashlight` (`rng.random() < flashlight_probability`), `report_delay_min` z rozkładu trójkątnego `(30, 90, 240)` oraz `lpb_seed = int(rng.integers(0, 2**31 - 1))`.
- **`ISRIDLostPersonProfileSampler.derive_deterministic_profile(incident_key, dataset_seed, fallback_report_delay_min)`**:
  - Deterministyczny hash (`hashlib.blake2b` na `f"{dataset_seed}:{incident_key}"` — **nigdy Pythonowy `hash()`**, bo zmienia się między uruchomieniami procesu!) karmiący lokalne `np.random.default_rng(seed)` $\to$ 100% powtarzalności CRN dla starych plików JSON.
- W `StochasticIncidentGenerator.generate_incident()`: gdy `type_spec.name == "SEARCH"`, wywołuje `self.lost_person_sampler.sample_profile(sim_time_minutes, self.rng)` i zapisuje `lost_person_spec` + `report_delay_min` na `Incident`.
- W `BenchmarkDataset.save_to_json()` / `load_from_json()`: zapisuje i odczytuje `report_delay_min` oraz `lost_person_spec` (z opcjonalnym brakiem klucza dla starszych plików JSON).

### 5.2. Model Bayesa `POA` (`src/sar/poa/bayesian_poa_model.py`)
- **`initialize_from_lpb(..., num_samples=64, ...)`**:
  - Wywołuje `num_samples` razy `lpb_simulator.predict_final_location(...)` na deterministycznym `rng`, zlicza histogram węzłów końcowych (+ lekkie wygładzenie sąsiedztwa 1-hop) i normalizuje do $\sum_v \text{POA}(v) = 1{,}0$.
- **`apply_negative_observation(node_id, effective_pod) -> float`**:
  - Zgodnie z twierdzeniem Bayesa (Koopman / Koester):
    $$\text{POA}_{\text{new}}(v) = \frac{\text{POA}_{\text{old}}(v) \cdot (1 - \text{POD}_{\text{eff}})}{1 - \text{POA}_{\text{old}}(v) \cdot \text{POD}_{\text{eff}}}$$
    a dla pozostałych węzłów $u \neq v$: $\text{POA}_{\text{new}}(u) = \text{POA}_{\text{old}}(u) / (1 - \text{POA}_{\text{old}}(v) \cdot \text{POD}_{\text{eff}})$.
- **`get_node_poa(node_id)`** $\to$ `self._poa_map.get(node_id, 0.0)`.
- **`top_candidate_nodes(limit=10)`** $\to$ `heapq.nlargest(limit, self._poa_map.items(), key=lambda kv: kv[1])`.

### 5.3. Koordynacja zespołu i tablicy (`group_step_coordinator.py` + `search_context.py`)
- **`GroupStepCoordinator`**:
  - **`publish_step(step)`**: tworzy lub pobiera `self._step_events[step.step_index]` i wywołuje `.succeed(step)` (jeśli nie triggered).
  - **`wait_for_step(step_index)`**: tworzy/pobiera event `ev = self._step_events.setdefault(step_index, self.env.event())`; w bloku `try: return (yield ev)` / `except simpy.Interrupt: return None` (kluczowe dla odporności na wywłaszczenie Triage!).
  - **`cancel_pending(reason)`**: wszystkie nietriggerowane eventy kończy bezpiecznie `.succeed(None)` i czyści słownik (żaden skrzydłowy nigdy nie zawiśnie bez końca!).
- **`SearchOperationContext`**:
  - **`ensure_initialized(env, elapsed_since_report_min, routing_service, lpb_simulator, weather)`**:
    - Idempotentne (`if self.is_lpb_resolved: return self.lost_person`).
    - Tworzy `self.found_event = env.event()`.
    - Buduje `LPBLostPersonSimulator(routing_service=routing_service)` (gdy `lpb_simulator is None`), tworzy `LostPerson` z `self.spec` i wywołuje **raz** `resolve_final_location(time_until_patrol_min=spec.report_delay_min + elapsed_since_report_min, ...)` (*One-Shot LPB*).
    - Jeśli `self.poa_model is None`, tworzy `BayesianPOAModel()` i wywołuje `initialize_from_lpb(...)`.
  - **`allocate_patrol_ordinal(group_id) -> int`**: zwraca stały indeks `0, 1, 2, ...` per `group_id`.
  - **`try_claim_target(group_id, node_id) -> bool`**: jeśli `node_id` widnieje w `claimed_targets.values()` pod innym kluczem niż `group_id` $\to$ `False`; inaczej zapisuje `claimed_targets[group_id] = node_id` i zwraca `True`.
  - **`release_group_claim(group_id)`**: `self.claimed_targets.pop(group_id, None)`.
  - **`record_searched_step(u, v, effective_pod)`**: dodaje `v` do `visited_nodes`, inkrementuje `edge_visit_counts[(u, v)]`, woła `poa_model.apply_negative_observation(v, effective_pod)`.
  - **`mark_found(finder_group_id, found_node)`**: ustawia `lost_person.is_found = True`, `self.finder_group_id`, `self.found_at_node` i jeśli `found_event` nie triggered $\to$ `found_event.succeed(finder_group_id)`.

### 5.4. Detekcja (`src/sar/search_manager.py`) i 4 taktyki (`src/sar/tactics/`)
- **`SearchManager.compute_effective_detection_params(...) -> tuple[float, float]`**:
  - `base_r = self.get_detection_radius_m(weather)`, `is_low_vis = (visibility_m < visibility_threshold_m)`.
  - Jeśli `respect_responsiveness`:
    - nieresponsywny (`category in {DEMENTIA, CHILD}` lub `injury == SEVERE` lub `energy <= 0`): w dzień `r = min(base_r, config.unresponsive_day_radius_m)` (`120 m`), w mgle/nocy `r = 0.8 * base_r` (`80 m`), brak bonusu latarki dla `DEMENTIA` / nieprzytomnego,
    - responsywny z `has_flashlight == True` przy `is_low_vis`: `r = max(base_r, config.flashlight_night_radius_m)` (`180 m`) oraz `bonus = config.flashlight_pod_bonus` (`+0.15`).
  - `effective_pod = clip(base_pod * vis_factor * (1 / sqrt(eta)) * pod_multiplier + bonus, 0.05, 0.99)`.
  - Przepiąć `check_detection(...)` tak, by wywoływał `compute_effective_detection_params(...)` (jedno źródło prawdy!).
- **`TacticPipeline`**:
  - `choose_next_node(...)`: w pętli dopóki `_active_index < len(_stages)`: jeśli aktualny etap nie jest wyczerpany i zwraca węzeł != `None` $\to$ zwraca ten węzeł; inaczej inkrementuje `_active_index` i przechodzi płynnie do kolejnej fazy!
- **4 taktyki (`TrailHasty`, `Drainage`, `SectorSweep`, `BayesianPOA`):**
  - *Wspólna zasada:* odfiltrować sąsiadów zajętych przez inne grupy (`node in context.claimed_targets.values()` dla `other_group != group_id`), preferować nieodwiedzone (`not in context.visited_nodes`), a gdy lokalni sąsiedzi są już wyczerpani — wyznaczyć krótki dojazd A\* (`routing_service.get_path`) do najbliższego nieodwiedzonego kandydata w promieniu taktyki (albo zgłosić `is_exhausted() == True`, aby `TacticPipeline` przełączył się w `BayesianPOASearchTactic`!).
  - **`TrailHastySearchTactic`**: priorytet dla krawędzi `on_path == True` (i `quad_accessible == True`, gdy patrol ma quada), skrzyżowań stopnia $\ge 3$ oraz mostów `edge_type == "bridge"` w promieniu `max_radius_m` od LKP.
  - **`DrainageSearchTactic`**: priorytet dla `delta_h < -1.0` oraz cieków wodnych (`is_stream` / `near_water` / `water_proximity > 0`) w promieniu `max_radius_m` — **zastępuje stare `SearchManager.choose_search_step`**.
  - **`SectorSweepTactic`**: przeszukuje kolejne pierścienie odległości `ring_radii_m` wokół LKP (opcjonalnie z preferencją `not on_path` i `forest_density > 0.3` dla `GATHERER` oraz ograniczeniem sektora kątowego).
  - **`BayesianPOASearchTactic`**: wybiera węzeł spośród `context.poa_model.top_candidate_nodes(limit=20)` nieodwiedzony i niezarezerwowany, maksymalizujący `POA(v) / (1.0 + dist_m / 200.0)` (z premią dla węzłów `near_water` przy `emphasize_water_barriers=True` dla `DEMENTIA`) i zwraca pierwszy krok ścieżki A\* w jego kierunku.
- **`ProfileTacticSelector`**:
  - Domyślny rejestr dla wszystkich 6 kategorii ISRID z promieniami z `ISRID_MOUNTAIN_QUARTILES` (dokładnie wg Sekcji 3.2 planu):
    - `TRAIL_RUNNER`: Patrol 0 $\to$ `[TrailHasty(8900, prefer_downhill_trails=True), BayesianPOA()]`; Patrol 1 $\to$ `[TrailHasty(8900), Drainage(8900), BayesianPOA()]`; 2+ $\to$ `[BayesianPOA()]`.
    - `HIKER`: Patrol 0 $\to$ `[TrailHasty(5800), BayesianPOA()]`; Patrol 1 $\to$ `[Drainage(5800), BayesianPOA()]`; 2+ $\to$ `[SectorSweep((1100, 3100)), BayesianPOA()]`.
    - `GATHERER`: Patrol 0 $\to$ `[SectorSweep((800, 1800), prefer_off_path_forest=True), BayesianPOA()]`; Patrol 1 $\to$ `[Drainage(3200), BayesianPOA()]`; 2+ $\to$ `[BayesianPOA()]`.
    - `CHILD`: Patrol 0 $\to$ `[SectorSweep((800, 1600), thorough_visual=True), BayesianPOA()]`; Patrol 1 $\to$ `[Drainage(3200), BayesianPOA()]`; 2+ $\to$ `[TrailHasty(1600), BayesianPOA()]`.
    - `DEMENTIA`: Patrol 0 $\to$ `[SectorSweep((300, 800), thorough_visual=True), BayesianPOA()]`; Patrol 1 $\to$ `[BayesianPOA(emphasize_water_barriers=True)]`; 2+ $\to$ `[TrailHasty(1000, thorough_roadside=True), BayesianPOA()]`.
    - `BACKCOUNTRY_SKIER`: Patrol 0 $\to$ `[Drainage(8000), BayesianPOA()]`; Patrol 1 $\to$ `[TrailHasty(8000, valley_containment=True), BayesianPOA()]`; 2+ $\to$ `[BayesianPOA()]`.

### 5.5. Domknięcie pętli `SEARCHING` i *shift handover* (`Incident`, `PatrolGroup`, `Dispatcher`, `Rescuer`)
- **`Incident.register_victim_found(now_min)`**: ustawia `self.first_arrival_time = now_min` (jeśli `None`). W `Incident.register_arrival(env, rescuer_id)`: dla `incident_type == "SEARCH"` zapisuje `self.lkp_arrival_time = env.now` zamiast `self.first_arrival_time`!
- **`PatrolGroup.all_members_can_return_safely(now_min, energy_estimator, routing_service, weather) -> bool`**:
  - Dla każdego `r in self.members` szacuje jego indywidualny koszt powrotu `ret_kj = energy_estimator.estimate_return_to_base_kj(...)` (z jego własnym obciążeniem sprzętowym!) i sprawdza `r.energy_tracker.can_afford_kj(now_min, ret_kj)`.
- **`Dispatcher.request_search_shift_handover(incident, departing_group)`**:
  - Odpina członków `departing_group` z `incident` (przez `release_preempted_rescuer`), zwalnia `search_context.release_group_claim(departing_group.group_id)`, odkłada `incident` do `pending_incidents` i próbuje od razu zadysponować świeży patrol z bazy (`handle_incident(incident)`).
- **`Rescuer._execute_search_phase(incident)`**:
  - Po dotarciu do LKP inicjalizuje `incident.search_context` (`ensure_initialized`) i `GroupStepCoordinator` na `PatrolGroup`.
  - **Lider (`group.leader is self` lub solo):**
    1. Sprawdza detekcję już w LKP; w pętli dopóki `not context.found_event.triggered`:
    2. Sprawdza rezerwę powrotu (`all_members_can_return_safely`); jeśli `False` $\to$ publikuje `PatrolStep(..., to_node=None, abort_for_shift_handover=True)`, woła `dispatcher.request_search_shift_handover(incident, group)` i zwraca `False`.
    3. Wybiera `next_node = pipeline.choose_next_node(...)`, jeśli `requires_foot` lub `not routing.is_quad_accessible(curr, next_node)` $\to$ `quad_controller.park_quad(curr)`.
    4. Wylicza wspólny `t_edge`, publikuje `PatrolStep`, wykonuje `yield self.env.timeout(t_edge)` (w `try ... except simpy.Interrupt` — zapis `_mid_edge`, ułamek energii, `coordinator.cancel_pending()`, `context.release_group_claim()`!).
    5. Po przejściu do `v` wykonuje **jeden rzut detekcji** z `pod_multiplier = group.search_pod_multiplier * pipeline.pod_modifier` i `respect_responsiveness=True`.
    6. Jeśli wykryto $\to$ `context.mark_found(group_id, v)`, `incident.register_victim_found(self.env.now)`, zwraca `True` (przejście do `ON_SCENE` $\to$ `EVACUATING`).
  - **Skrzydłowy (`self in group.flankers`):**
    1. W pętli oczekuje `step = yield from coordinator.wait_for_step(k)`; jeśli `step is None` lub `step.to_node is None` $\to$ wychodzi.
    2. Wykonuje `yield self.env.timeout(step.t_edge)` (w `try ... except simpy.Interrupt` z ułamkiem energii i `_mid_edge`), aktualizuje `self.current_node = step.to_node` i pobiera własną energię krawędzi.
  - **Gdy zaginionego znalazł INNY zespół (`context.finder_group_id != group_id`):** grupa przerywa czesanie i zwraca `False` $\to$ natychmiastowe przejście do `RETURNING` (chyba że potrzebne jest wsparcie noszowe).

---

## Checklista pułapek technicznych do pilnowania podczas kodowania

1. **Brak wyścigu SimPy na starcie tej samej grupy w `SEARCHING`:** lider i skrzydłowi muszą najpierw zameldować się na wspólnej barierze zbiórki w LKP (albo wystartować z identycznym `step_index = 0` przez `GroupStepCoordinator`), zanim lider wykona pierwszy krok.
2. **Brak nieobsłużonego `simpy.Interrupt`:** **każdy** `yield` w fazach `EN_ROUTE`, `MOBILIZING`, `SEARCHING` i `RETURNING` musi być w `try ... except simpy.Interrupt` (z wyjątkiem nieprzerywalnych `ON_SCENE` i `EVACUATING`).
3. **Wydajność pod optymalizator (setki ewaluacji `SimulationRunner`):**
   - w `QuadRoutePlanner._find_best_dismount_node` cache'ować `cKDTree` węzłów `quad_accessible` per graf,
   - w `BayesianPOAModel.initialize_from_lpb` nie przesadzać z `num_samples` (domyślnie `48–64` próbek wystarcza dla gładkiego rozkładu POA bez spowalniania optymalizatora),
   - w `RescuerEnergyTracker` regeneracja w `IDLE` jest w 100% **leniwa** ($O(1)$ bez żadnych procesów `env.timeout` w tle).
4. **Testy po każdej fazie:** każdą fazę zamykamy dedykowanym plikiem testowym w `tests/` (`test_rescuer_energy.py`, `test_quad_park_and_hike.py`, `test_dispatch_eligibility.py`, `test_evacuation.py`, `test_wisar_search_teams.py`) + weryfikacją pełnego `pytest`.
