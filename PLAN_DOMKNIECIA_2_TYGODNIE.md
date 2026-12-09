# PLAN DOMKNIĘCIA PROJEKTU — NAJBLIŻSZE 2 TYGODNIE (SPRINT ZAMYKAJĄCY)
**Data przeglądu repozytorium:** 2026-12-08  
**Cel na koniec tych 2 tygodni:** W pełni spięty, działający od A do Z symulator na dużym grafie terenu (`.pkl` + A\*), z chodzeniem ratowników w grupach, podłączonym poszukiwaniem `SEARCHING` w SimPy oraz działającym optymalizatorem lokalizacji i obsady baz.

---

## 1. SZYBKI BILANS: CO JEST JUŻ ZROBIONE, A CZEGO BRAKUJE

### Co już mamy w `main` (ok. 75% klocków gotowe):
* **Jakub (ZROBIONE):** Pełny rdzeń DES z przerwaniem w połowie krawędzi (brak teleportacji), ścisły NHPP (Lewis-Shedler), klasa `RescueBase` i `RescueBaseCatalog` (14 kandydatów w `config/candidate_bases.json`), magazyn sprzętu w bazach (`quads`, `stretchers`, `aed` pobierane i zwracane przez ratowników) oraz losowanie konfiguracji baz do benchmarków.
* **Wiktor (ZROBIONE W 85%):** Rozbudowany symulator zachowania zaginionego `LPBLostPersonSimulator` (`lpb_simulator.py` – profile Koestera, energia Pandolfa, przyciąganie do potoków), stała czasowa krawędzi `edge_time_constant_min` oraz klasa `SearchManager` (`src/sar/search_manager.py` – promień wykrycia 250 m / 100 m, POD, wybór kroków w dół dolin i wzdłuż potoków).
* **Tomek (CZĘŚCIOWO):** Rozbudował generator grafu o pełną warstwę hydrograficzną (rzeki, potoki, jeziora, mosty z OSM w `terrain_mapper.py` + `edge_time_constant_min` + wizualizacja 3D).

### Czego FIZYCZNIE BRAKUJE do spięcia całości (4 luki):
1. **Brak `.pkl` i brak A\* w `TerrainRoutingService` (zaległość Tomka):** Graf nadal zapisuje się tylko do wolnego `.graphml`, a w `src/routing/rescuer/terrain_routing.py` metody `get_path()` oraz `get_total_time()` nadal mają wpisane `pass`! Przez to symulacja w SimPy nie może jeszcze chodzić po dużym grafie DEM.
2. **Brak optymalizatora `base_optimizer.py` (działka Tomka):** Nie ma jeszcze algorytmu wybierającego najlepsze bazy i ich obsadę pod funkcję celu $J$.
3. **Brak wpięcia `SearchManager` + `LostPerson` w cykl życia `Rescuer` w SimPy (końcówka Wiktora):** `Rescuer._mission_lifecycle()` jeszcze nie używa `RescuerState.SEARCHING` ani `SearchManager` (nadal stoi na zwykłym `timeout(rescue_duration)`).
4. **Nowe wymaganie operacyjne — Chodzenie w grupach (`min_group_size`) + Eksperymenty końcowe (Jakub):** Parametryzacja minimalnej liczebności patrolu wychodzącego w teren (np. dwójki ratownicze zamiast chodzenia w pojedynkę) i wspólny ruch grupy.

---

## 2. KONKRETNY PODZIAŁ ZADAŃ NA NAJBLIŻSZE 2 TYGODNIE

---

### OSOBA 1 — TOMASZ CHMIELOWSKI
**Priorytet:** Dokończyć zaległy szybki odczyt grafu + A\*, a potem zamknąć algorytm optymalizatora baz.  
**Pliki:** `data/mappers/terrain_mapper.py`, `src/routing/rescuer/terrain_routing.py`, `src/optimization/base_optimizer.py`

#### Tydzień 1 (MUSI być gotowe w pierwszych dniach, bo odblokowuje duży graf!):
- [ ] **1. Zapis i odczyt grafu z pliku binarnego `.pkl` (`pickle`):**
  * Dodać w `TerrainGraphMapper` metody `save_pickle(G, path)` i `load_pickle(path)` oraz zapis domyślny do `data/trails/gorce_terrain_grid.pkl` w `build_terrain_graph.py` (ładowanie w `< 1 s` zamiast parsowania kilkuset MB `.graphml`).
  * Obsłużyć w `TerrainRoutingService.__init__` bezpośrednie wczytywanie `.pkl`.
- [ ] **2. Implementacja A\* z `@lru_cache` w `TerrainRoutingService`:**
  * Wypełnić puste `get_path(origin, destination, is_quad=False, ...)` i `get_total_time(...)`.
  * Użyć `nx.astar_path` po gotowej wadze `edge_time_constant_min` z heurystyką **w minutach**: `hypot(x_v - x_u, y_v - y_u) / 85.0`.
  * Dodać ograniczenie dla quada (`is_quad=True`): blokada wjazdu na krawędzie poza szlakiem (`on_path == False`) i zbyt strome stoki.
  * Opakować wyznaczanie trasy w `@lru_cache(maxsize=50000)`, żeby w optymalizatorze trasy liczyły się tylko raz.

#### Tydzień 2 (Główne zadanie optymalizacyjne):
- [ ] **3. Moduł optymalizacji baz (`src/optimization/base_optimizer.py`):**
  * Zaimplementować algorytm optymalizacyjny (np. **Symulowane Wyżarzanie** lub **Algorytm Genetyczny** — wystarczy czysta, solidna implementacja bez przekombinowania), który:
    1. wybiera podzbiór maksymalnie $P_{\max}$ aktywnych baz (np. $P_{\max} = 3$ lub $4$) z 14 kandydatów w `RescueBaseCatalog`,
    2. rozdziela stały budżet zasobów (np. `6 zawodowców, 6 ochotników, 2 quady`) pomiędzy wybrane bazy z poszanowaniem `clamp_allocation()` / `validate_allocation()`,
    3. minimalizuje wartość `results.compute_fitness()` z `run_simulation_evaluation()` (porównując wynik z układem *Status Quo* 4 obecnych baz GOPR oraz losowym wyborem baz).
- [ ] **4. Testy i zapis wyniku optymalizacji:** Test w `tests/test_optimizer.py` + zrzut najlepszej znalezionej konfiguracji i wykresu zbieżności funkcji kosztu $J$ w kolejnych iteracjach.

---

### OSOBA 2 — JAKUB BAFIA
**Priorytet:** Wdrożenie mechaniki chodzenia w grupach (`min_group_size` / patrole wieloosobowe), konfiguracja pod walidację danymi GOPR oraz kampania eksperymentalna domykająca projekt.  
**Pliki:** `src/core/incident.py`, `src/core/dispatcher.py`, `src/core/rescuer.py`, `config/simulation_config.json`, `experiments/run_experiments.py`

#### Tydzień 1 (Chodzenie w grupach / Patrolach GOPR — ZREALIZOWANE + start optymalizatora):
- [x] **1–3. Model patroli GOPR (`src/core/patrol.py`: `PatrolPolicy` + `PatrolGroup`) i testy (`tests/test_patrol_groups.py`):**
  * Wdrożone realne procedury Grupy Podhalańskiej GOPR: **Dwójka ratownicza** (`min_patrol_size=2`, zakaz wyjść solo), **Szybka Trójka Poszukiwawcza STP** (`search_team_size=3`), **zespół noszowy** (`stretcher_team_size=4`, parametryzowalny), wspólna zbiórka w bazie, wspólne tempo najwolniejszego członka, niepodzielne wywłaszczanie par w Triage oraz opcja `disable_quads=True` (tymczasowe odstawienie quadów).
- [ ] **4. Przejęcie startu algorytmu optymalizacyjnego (`src/optimization/base_optimizer.py`):**
  * Jakub rozpoczyna budowę optymalizatora wyboru lokalizacji baz z `RescueBaseCatalog` + rozdziału obsady pieszej pod funkcję celu $J$ (Tomek po domknięciu `.pkl` i A\* może pomagać przy poszukiwaniach / dashboardzie).
- [ ] *(Opcjonalnie / wsparcie dla Wiktora)* **Przejęcie modułu taktyk poszukiwawczych (`src/sar/search_tactics.py`):** W razie potrzeby Jakub może wziąć na siebie zakodowanie taktyk poszukiwawczych (*Hasty Search*, *Drainage Search*, *Sector Sweep*, *Bayesian POA*) i spiąć je bezpośrednio z przydziałem dla grup ratowniczych.

#### Tydzień 2 (Domknięcie eksperymentów i konfiguracji walidacyjnej):
- [ ] **4. Zewnętrzny plik konfiguracji scenariusza (`config/simulation_config.json`) + skrypt walidacyjny:**
  * Wyciągnięcie parametrów symulacji (budżet ratowników, `min_group_size`, pogoda, rozkłady) do jednego JSON-a + krótki skrypt porównujący czasy przejścia A\* na grafie z tabelką czasów z GOPR (gotowy na wklejenie próbki 20–30 akcji, jak tylko Naczelnik odpisze).
- [ ] **5. Skrypt głównych eksperymentów do raportu końcowego (`experiments/run_experiments.py`):**
  * Automatyczne porównanie Monte Carlo (z wykresami PNG):
    1. *Status Quo GOPR* vs *Losowe bazy* vs *Bazy zoptymalizowane przez algorytm Tomka*,
    2. *Wpływ zasady BHP chodzenia w parach (`min_group_size=1` vs `min_group_size=2`)* na bezpieczeństwo i czasy oczekiwania w kolejce,
    3. *Warunki letnie vs zimowe*.

---

### OSOBA 3 — WIKTOR BUKOWSKI
**Priorytet:** Zaimplementować taktyki poszukiwawcze GOPR/WiSAR (Strategy Pattern), wpiąć `SearchManager` i `LPBLostPersonSimulator` bezpośrednio w żywą symulację SimPy (wraz z podziałem taktyk na grupy poszukiwawcze!) i zrobić wizualizację akcji SAR.  
**Pliki:** `src/sar/search_tactics.py`, `src/sar/search_manager.py`, `src/core/rescuer.py`, `src/core/stochastic_generator.py`, `tests/test_sar_simpy_integration.py`

#### Tydzień 1 (Taktyki poszukiwawcze WiSAR + integracja `SEARCHING` w SimPy):
> **Uwaga organizacyjna:** Moduł taktyk poszukiwawczych (`src/sar/search_tactics.py` — Punkt 1 poniżej) w razie dużego obłożenia przy integracji SimPy/LPB **może ewentualnie przejąć i ogarnąć Jakub Bafia** (naturalnie łączy się to z jego mechaniką dysponowania grup/patroli `min_group_size`).

- [ ] **1. Implementacja taktyk poszukiwawczych GOPR (`src/sar/search_tactics.py` — Wzorzec Strategii `AbstractSearchTactic`, Wiktor lub ewentualnie Jakub):**
  Zamiast jednego prostego losowania sąsiada, zaimplementować zestaw realnych taktyk ratownictwa górskiego przydzielanych kolejnym patrolom (grupom) wysyłanym do akcji `SEARCH`:
  * **Taktyka A — *Hasty Search* (`TrailHastySearchTactic`, „szybki patrol szlakowy”):** pierwsza wysłana grupa (piesza lub na quadzie) błyskawicznie sprawdza rozwidlenia głównych szlaków i ścieżek (`on_path == True`) wychodzących z punktu LKP.
  * **Taktyka B — *Drainage / Stream Search* (`DrainageSearchTactic`, „przeszukiwanie cieków i żlebów”):** grupa schodzi od LKP zgodnie ze spadkiem wysokości (`elevation_change < 0`) do najbliższych potoków (`is_stream == True` / `near_water == True`) i czesze liniowo wzdłuż potoków w dół doliny.
  * **Taktyka C — *Sector / Expanding Ring Sweep* (`SectorSweepTactic`, „tyraliera sektorowa / pierścienie Koestera”):** podział obszaru wokół LKP na sektory kątowe (np. N/E/S/W) i koncentryczne pierścienie odległości (`0–500 m`, `500–1000 m`, `1000–2000 m`), tak aby każda grupa ratownicza czesała swój własny sektor bez dublowania tras innych grup.
  * **Taktyka D — *POA / Bayesian Heatmap Search* (`BayesianPOASearchTactic`, „mapa prawdopodobieństwa POA”):** wykorzystuje `LPBLostPersonSimulator` do wygenerowania na starcie szybkiej mapy gęstości POA wokół LKP (na czas opóźnienia zgłoszenia `report_delay_min`), kieruje patrol w węzły o najwyższym POA i po każdym pustym sprawdzeniu obniża prawdopodobieństwo węzła wg wzoru Bayesa: $\text{POA}_{\text{new}} = \text{POA}_{\text{old}} \cdot (1 - \text{POD})$.
- [ ] **2. Automatyczne tworzenie `LostPerson` dla wezwań `SEARCH` (`resolve_final_location`):**
  * W generatorze stochastycznym / inicjalizacji symulacji: gdy `incident.incident_type == "SEARCH"`, utworzyć obiekt `LostPerson` w punkcie LKP (na szlaku!) i wyznaczyć jego położenie metodą `resolve_final_location` / `LPBLostPersonSimulator.predict_final_location(lkp_node, time_until_patrol_min)` (z opcjonalnym dalszym ruchem `wander_process`, jeśli w chwili dotarcia patrolu `is_mobile == True`), dzięki czemu zaginiony znajduje się już w realistycznym punkcie w dół terenu/potoków.
- [ ] **3. Uruchomienie `RescuerState.SEARCHING` i koordynacji taktyk w `Rescuer._mission_lifecycle()`:**
  * Gdy `incident.lost_person is not None`:
    1. Grupa poszukiwawcza najpierw dociera po szlaku do punktu LKP (`incident.target_node`) i otrzymuje od `SearchManager` przydział taktyki/sektora (np. 1. grupa $\to$ *Hasty Search* po szlakach, 2. grupa $\to$ *Drainage Search* wzdłuż potoków, 3. grupa $\to$ *Sector Sweep / Bayesian POA*).
    2. Po dotarciu do LKP patrol przechodzi w stan **`RescuerState.SEARCHING`**: w pętli wybiera kolejny krok wg przydzielonej taktyki (współdzieląc odwiedzone węzły i mapę POA na obiekcie `incident`), przechodzi krawędź (`yield env.timeout(t_edge)` z pełną obsługą `simpy.Interrupt`!) i sprawdza `SearchManager.check_detection(...)` w promieniu `250 m / 100 m`.
    3. W chwili wykrycia: `lost_person.is_found = True`, wszystkie grupy przypisane do tych poszukiwań kończą czesanie sektorów, przechodzą do zaopatrzenia (`ON_SCENE`) i zamykają akcję (`incident.is_resolved = True`).

#### Tydzień 2 (Porównanie skuteczności taktyk SAR i wizualizacja do raportu/obrony):
- [ ] **4. Testy integracyjne i porównanie taktyk SAR (`tests/test_sar_simpy_integration.py`):**
  * Test pełnej akcji w SimPy dla poszczególnych taktyk (*Hasty*, *Drainage*, *Sector*, *Bayesian POA*) oraz test przerwania `Interrupt` w trakcie `SEARCHING` przy alarmie `CRITICAL`.
  * Krótkie zestawienie skuteczności taktyk (średni czas odnalezienia zaginionego dla losowego chodzenia vs kombinacja taktyk GOPR: *Hasty + Drainage + POA*).
- [ ] **5. Wizualizacja przebiegu akcji poszukiwawczej (mapa HTML / wykres PNG):**
  * Skrypt rysujący na fragmencie grafu Gorców (ze szlakami i potokami!) trajektorię zaginionego (LKP $\to$ zejście do potoku + wykres spadku energii Pandolfa), sektory/ścieżki poszczególnych taktyk patroli oraz okrąg promienia wykrycia $R_{\text{detect}}$.

---

## 3. PUNKT KONTROLNY (ZA TYDZIEŃ I ZA 2 TYGODNIE)
* **Za 7 dni (15.12):** Duży graf ładuje się z `.pkl` i chodzi na nim A\* (Tomek), ratownicy chodzą w grupach `min_group_size` (Jakub), a `RescuerState.SEARCHING` fizycznie znajduje `LostPerson` w SimPy (Wiktor). Merge wszystkich 3 gałęzi do `main`.
* **Za 14 dni (22.12 — zamknięcie kodu przed Świętami!):** Optymalizator Tomka wypluwa najlepszy układ baz, skrypt eksperymentów Jakuba generuje wykresy porównawcze, a wizualizacja Wiktora pokazuje akcję poszukiwawczą. Po Świętach zostaje już tylko czyste złożenie raportu końcowego i slajdów (plus ewentualne podpięcie CSV z GOPR, jeśli przyjdzie).
