# TODO — Poszukiwania WiSAR (`SEARCH`) do decyzji i dopracowania (Wiktor)

> Ten dokument zbiera wszystko, co wyszło w diagnostyce pełnego grafu DEM `gorce_terrain_grid.pkl` (`seed=42`, `40` wypadków) dla modułu poszukiwań osób zaginionych (`SEARCH` / WiSAR).
> Zgodnie z ustaleniami **żadne zmiany w `src/sar/` ani w logice `SEARCH` nie zostały wprowadzone** — poniższe punkty i warianty zostają do Twojej decyzji.

---

## 1. Co już zostało naprawione poza modułem poszukiwań

Po stronie rdzenia DES i konfiguracji poprawione zostały problemy dotyczące klasycznych akcji i kolejkowania:
- **Brak głodzenia `HIGH` / `CRITICAL` podczas regeneracji baz** ([src/core/dispatcher.py](src/core/dispatcher.py)): bazy z regenerującymi się ratownikami (`< 85%` glikogenu) są rezerwowane pod oczekujące zgłoszenia `HIGH`/`CRITICAL`, dla których mają wymagany sprzęt (nosze/AED).
- **Budzenie uśpionych ratowników w `IDLE`** ([src/core/rescuer.py](src/core/rescuer.py), [src/core/dispatcher.py](src/core/dispatcher.py)): wydzielono `_wait_for_base_recovery_if_pending()` i `ensure_idle_recovery_watcher()`, a `_dispatch_rescuer` natychmiast przerywa uśpiony proces `IDLE` (brak czekania do końca 10-min kroku).
- **Realistyczna kalibracja domyślnego scenariusza** ([config/simulation_config.json](config/simulation_config.json)):
  - `arrival_process.peak_mean_min`: `60.0` → `120.0`, `off_peak_mean_min`: `240.0` → `480.0` (~`5.25` zgłoszeń/dobę zamiast ~`15`/dobę, $\rho < 1.0$),
  - `weather_profiles.default`: `snow_cm`: `5.0` → `0.0`, `wind_kmh`: `20.0` → `15.0` (profile `winter` i `winter_blizzard` bez zmian),
  - `simulation.tail_buffer_min`: `240.0` → `720.0` (12 h bufora końcowego na domknięcie późnych ewakuacji).
- Budżet `6/6/0`, `max_active_bases = 4` i profil `gopr_standard` pozostały bez zmian (pełna zgodność z `results/optimized_bases.json`).

---

## 2. Diagnostyka obecnego zachowania `SEARCH` na pełnym DEM (`seed=42`)

Dane zebrane **przed** zmianą `config/simulation_config.json` na `data/graphs/gorce_terrain_grid.pkl` (`102,630` węzłów, `833,206` krawędzi, `wody: 0`):
- Parametry siatki:
  - `terrain_d2d_avg = 119.6 m`, `t_const_avg = 6.86 min`
  - `trail_d2d_avg = 97.8 m`, `tr_const_avg = 1.46 min`
- Skuteczność poszukiwań w kampanii Monte Carlo (`N=10`, `40` wypadków/rep, `seed=42..51`):
  - `Status Quo GOPR`: `search_found_rate = 6.90%` (`± 5.84%`)
  - `Losowe bazy (budżet)`: `search_found_rate = 5.52%` (`± 6.01%`)
  - `Bazy zoptymalizowane`: `search_found_rate = 12.98%` (`± 6.62%`)
- Konkretne przykłady nieodnalezionych zgłoszeń na `seed=42` (`Bazy zoptymalizowane`):
  - `BENCH_004` (`BACKCOUNTRY_SKIER`): `disps = 3`, `steps = 6`, `visited = 6`, `poa_sz = 286`, `d_lkp_lp = 1351 m`, `min_d = 1300 m`, `r_eff = 120 m`, `poa250 = 0.000`, `stages = ['DrainageSearch', 'TrailHastySearch (SPD)']` (ani razu nie weszło w `BayesianPOASearch`).
  - `BENCH_022` (`GATHERER`): `disps = 8`, `steps = 23`, `visited = 19`, `poa_sz = 198`, `d_lkp_lp = 396 m`, `min_d = 224 m`, `r_eff = 120 m`, `poa250 = 0.034`, `stages = ['BayesianPOASearch', 'DrainageSearch', 'SectorSweep (STP)']` — **8 zmian dało łącznie tylko 23 kroki** (~3 kroki/zmianę), a przy `min_d = 224 m` patrol minął zaginionego, bo po spadku energii zaginionego `r_eff` spadł do `120 m`.
  - W `Status Quo` (`BENCH_033`, `GATHERER`): `disps = 2`, `steps = 5`, `visited = 5`, `d_lkp_lp = 368 m`, `min_d = 361 m`, `r_eff = 120 m`, `poa250 = 0.041`.
- **Po urealnieniu `config/simulation_config.json` (`120/480 min`, `default` bez śniegu, `tail_buffer_min = 720 min`):** pojedyncza nieodnaleziona akcja `SEARCH` (`BENCH_002` w `Status Quo`, `seed=42`) potrafi trwać od `t = 298.9` do `t = 5391.1+ min` (> **3.5 doby**) i wygenerować **ponad 20 zmian `HANDOVER`**, stale absorbując patrole i wielokrotnie wydłużając czas całej symulacji (zob. Tematy 1–5 poniżej).

---

## 3. Pięć tematów do Twojej decyzji

### Temat 1 — Obszar pasa detekcji `R_eff` zamiast pojedynczego węzła `v` *(największy wpływ)*
- **Pliki:** [src/sar/coordination/search_context.py](src/sar/coordination/search_context.py), [src/sar/poa/bayesian_poa_model.py](src/sar/poa/bayesian_poa_model.py), [src/core/rescuer.py](src/core/rescuer.py)
- **Problem:** Średnia odległość między węzłami siatki DEM to `~120 m`, a promień detekcji patrolu to `120–250 m` (w jednym kroku patrol faktycznie „widzi” ~5–20 węzłów siatki). Obecnie `record_searched_step(u, v, effective_pod)` oznacza jako odwiedzony i aktualizuje Bayesem **wyłącznie 1 węzeł `v`**.
- **Propozycja:** Przeszukiwać i aktualizować w `visited_nodes` / `poa_model` wszystkie przechodnie węzły w promieniu `R_eff` (ew. z malejącym `POD` wraz z dystansem od `v`).
- **WAŻNA UWAGA (wizualizator 3D):** Zmiana reguły aktualizacji Bayesa wymaga synchronizacji z rekonstrukcją wykonywaną po stronie wizualizatora 3D w [src/visualization/replay_3d_builder.py](src/visualization/replay_3d_builder.py) oraz testu [tests/test_simulation_recorder.py](tests/test_simulation_recorder.py) (`test_recorder_wisar_bayesian_poa_exact_reconstruction`).

### Temat 2 — Limity fazy odruchowej (*Reflex Tasking*) i przejście na `BayesianPOASearchTactic`
- **Pliki:** [src/sar/tactics/profile_selector.py](src/sar/tactics/profile_selector.py), [src/sar/tactics/trail_hasty_tactic.py](src/sar/tactics/trail_hasty_tactic.py), [src/sar/tactics/drainage_tactic.py](src/sar/tactics/drainage_tactic.py), [src/sar/tactics/sector_sweep_tactic.py](src/sar/tactics/sector_sweep_tactic.py)
- **Problem:** Fazy wstępne (`DrainageSearch` do `q75 = 8 km`, `SectorSweep` do `q50 = 1800 m`) nie mają limitu kroków ani budżetu fazy odruchowej, więc na gęstej siatce DEM nigdy się nie wyczerpują — pierwszy patrol praktycznie nie przechodzi w `TacticPipeline` do `BayesianPOASearchTactic` (na `BENCH_004`: 0 kroków `BayesianPOA`).
- **Propozycja do rozważenia:** Dodać np. limit kroków/czasu dla fazy wstępnej w `TacticPipeline` albo zmniejszyć zasięg fazy odruchowej tak, żeby po szybkim sprawdzeniu szlaku/doliny wokół LKP patrole realnie przechodziły do kierowania mapą POA.

### Temat 3 — 1-krokowy ping-pong energetyczny na `SEARCH` i spójny cel POA przy dysponowaniu
- **Pliki:** [src/core/dispatch/eligibility_evaluator.py](src/core/dispatch/eligibility_evaluator.py), [src/core/dispatcher.py](src/core/dispatcher.py), [src/core/rescuer.py](src/core/rescuer.py)
- **Problem:**
  1. W `eligibility_evaluator.py` bramka wyjścia z bazy dla `SEARCH` sprawdza obecnie tylko `(avail_kj - e_outbound_kj) >= 0.25 * e_max`. Przy asymetrii terenu (`Hala_Dluga 1210 m → Dolina Kamienicy ~750 m` tanie zejście, drogi powrót pod górę) patrole wychodzą przy `~32.9%` energii, wykonują 1–3 kroki i natychmiast robią `SHIFT HANDOVER` (stąd np. 8 zmian i tylko 23 kroki na `BENCH_022`).
  2. `eligibility_evaluator.py` i `dispatcher.py` liczą koszt dojścia / ETA zawsze do `incident.target_node` (LKP), podczas gdy `rescuer.py` (`_mission_lifecycle`) po przeszukaniu LKP kieruje kolejną zmianę bezpośrednio do nieodwiedzonego węzła z `poa_model.top_candidate_nodes(limit=12)`.
- **Gotowy pomysł (został wycofany z kodu, żebyś sam zdecydował):**
  - Wspólna funkcja `resolve_incident_dispatch_target(incident, exclude_group_id=None)` używana w `rescuer.py`, `dispatcher.py` i `eligibility_evaluator.py`.
  - Dla `inc_type == "SEARCH"` przy `e_ratio < 0.85` doliczyć `e_return_kj = estimate_return_to_base_kj(...)` z celu dysponowania i wymagać np.:
    ```python
    (avail_kj - e_outbound_kj) >= (0.25 * e_max - 1e-9)
    and (avail_kj - (e_outbound_kj + e_return_kj)) >= (reserve_kj + 0.10 * e_max - 1e-9)
    ```
  - Uwaga kompatybilnościowa: na lekkim grafie `Schronisko_Turbacz <-> Hala_Dluga` przy `32%` glikogenu zostaje `26.1% >= 25.0%` (`reserve 15% + 10%`), więc test `test_simpy_search_shift_handover_on_low_energy_preserves_blackboard` powinien przechodzić bez zmian (warto to jednak potwierdzić po zmianie progu).

### Temat 4 — Gęstość mapy `BayesianPOAModel`, responsywność przy `energy <= 0` i brakujące warstwy geo
- **Pliki:** [src/sar/poa/bayesian_poa_model.py](src/sar/poa/bayesian_poa_model.py), [src/sar/search_manager.py](src/sar/search_manager.py), [config/simulation_config.json](config/simulation_config.json)
- **Obserwacje:**
  - `poa_num_samples = 48` rozrzuca próbki punktowo po ponad `102,000` węzłach — dla szybkiego narciarza (`BENCH_004`) dawało to `poa250 = 0.000` wokół faktycznego miejsca zaginionego. Do rozważenia: większe `poa_num_samples` i/lub szersze wygładzenie przestrzenne (kernel/Gaussian/2-hop) zamiast samego `1-hop`.
  - Kiedy zaginiony wyczerpie energię (`energy <= 0.0`), `SearchManager.compute_effective_detection_params` traktuje go jak nieresponsywnego i zmniejsza promień detekcji z `250 m` na `120 m` (dlatego na `BENCH_022` patrol w odległości `224 m` go nie wykrył). Warto sprawdzić, czy to jest dokładnie zamierzone, czy np. dla `HIKER` wyczerpany turysta nadal może odpowiadać głosem / gwizdkiem.
  - Lokalny plik `data/graphs/gorce_terrain_grid.pkl` został zbudowany bez opcjonalnych plików `data/geo/gorce_water.geojson` i `data/geo/gorce_worldcover.tif` (`wody: 0`, jednolity opór `4.0x` poza szlakiem) — jeśli chcesz realnie testować `DrainageSearch` po potokach, warto je pobrać/dołączyć przed finalną kalibracją.

### Temat 5 — Decyzja projektowa: jak domykać najdłuższe poszukiwania `SEARCH`
Wybierz podejście najlepiej pasujące do raportu i modelu:
- **Wariant A (konserwatywny):** poprawa samego WiSAR (Tematy 1–4) + obecny `tail_buffer_min = 720 min`.
- **Wariant B (tryb *drain*):** po ostatnim zgłoszeniu symulacja biegnie aż do domknięcia otwartych akcji z bezpiecznym górnym limitem (np. `48–72 h`).
- **Wariant C (realistyczna eskalacja GOPR):** po przekroczeniu progu czasu bez wykrycia (np. `6–8 h` od `lkp_arrival_time`) następuje eskalacja (pies ratowniczy / dron z termowizją / posiłki z sąsiedniej grupy GOPR), co zwiększa `R_eff` i/lub `POD`, odzwierciedlając realne procedury i domykając ~`100%` poszukiwań.

---

## 4. Przydatne komendy do weryfikacji

```powershell
# Testy WiSAR i spójności rejestratora 3D:
pytest tests/test_wisar_search_teams.py tests/test_simulation_recorder.py

# Pełna kampania Eksperymentu 1 na grafie DEM:
python experiments/run_experiments.py --experiments bases --replications 10 --incidents 40 --seed 42 --optimized-bases results/optimized_bases.json
```
