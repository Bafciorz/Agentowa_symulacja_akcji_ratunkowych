# DECYZJE ARCHITEKTONICZNE I WSKAZÓWKI PROJEKTOWE (KOMPENDIUM ZESPOŁU)
**Projekt:** Agentowa Symulacja Górskich Akcji Ratowniczych GOPR w Pasmie Gorców (DES SimPy + ABM)  
**Zespół:** Jakub Bafia, Wiktor Bukowski, Tomasz Chmielowski  
**Ostatnia aktualizacja:** 2026-12-03

> Ten dokument stanowi **jedyne źródło prawdy** o tym, w którą stronę idzie projekt, jakie założenia są zamrożone oraz jakich pułapek technicznych unikać przy implementacji poszczególnych modułów.

---

## 1. Wizja Końcowa Projektu (Co dokładnie badamy i optymalizujemy?)
Projekt nie jest prostą wizualizacją chodzenia po grafie, lecz pełnym studium **Simulation-Optimization** dla Grupy Podhalańskiej GOPR w Gorcach:
1. **Strumień zdarzeń jest mieszany:**
   - **70–80% to zdarzenia wypadkowe/medyczne o znanej lokalizacji** (`LOW` – drobne urazy, `HIGH` – ciężkie urazy wymagające min. 2 ratowników i noszy z synchronizacją `simpy.AllOf`, `CRITICAL` – NZK/głęboka hipotermia uruchamiające wywłaszczenie Triage `simpy.Interrupt`),
   - **20–30% to poszukiwania osób zaginionych (`SEARCH` – WiSAR)**, gdzie dyspozytor zna wyłącznie ostatni znany punkt (**LKP**), a końcowe położenie i stan zaginionego na moment wyruszenia patrolu (`time_until_patrol_min`) wyznacza jednorazowo model LPB z uwzględnieniem terenu, wody, kontuzji oraz budżetu energetycznego.
2. **Problem optymalizacyjny to *Joint Facility Location & Staffing*:**
   - Nie wybieramy baz w losowych krzakach na siatce 95 tys. punktów. Tworzymy **katalog ~12–20 realnych lokalizacji kandydujących** (istniejące stacje GOPR + sensowne miejsca na dyżurki sezonowe/kontenerowe: przełęcze drogowe, wyloty dolin, schroniska, górne stacje wyciągów).
   - Przy stałym limicie zasobów (np. maks. $P = 3\text{--}4$ otwarte bazy jednocześnie, pula np. 6 zawodowców, 6 ochotników, 2 quady) optymalizator szuka **najlepszego rozmieszczenia baz ORAZ najlepszego podziału ludzi i sprzętu**, minimalizując wskaźnik $J$ (średni czas dotarcia + $1.5 \cdot P_{95}$ dla stanów `CRITICAL` + kary za nieobsłużone wezwania).

---

## 2. DECYZJA 1: Graf Terenu (`100 m`), Zapis `.pkl` i Szybkie Trasowanie A\*

### Założenia
* **Zostajemy przy pełnej rozdzielczości siatki DEM `100 m`** (94 750 węzłów, 754 230 krawędzi z `data/dem/terrain_points.json` i `data/trails/gorce_trails.geojson`).
* **Format binarny `.pkl` zamiast `.graphml`:** Plik XML `.graphml` (366 MB) ładuje się kilkanaście sekund i służy wyłącznie do zewnętrznego eksportu 3D. Na potrzeby symulacji i optymalizatora zapisujemy/ładujemy gotowy obiekt grafu przez `pickle` (`data/trails/gorce_terrain_grid.pkl`, czas odczytu `< 1 s`).
* **Statyczne wagi krawędzi i geometria wyliczane raz (bez pogody):**  
  Rezygnujemy z liczenia kątów i krzywej Lorentza od zera w trakcie działania SimPy. Na wierzchołkach przechowujemy `x_metric`, `y_metric` (z fallbackiem `x`, `y`) oraz `z`, natomiast na krawędzi `(u, v)` zapisujemy:
  * `distance_2d`, `distance_3d`, `elevation_change` ($\Delta h$ w metrach) oraz `slope_ratio` ($S = \Delta h / D_{2D}$),
  * `on_path: bool` (`True` na szlaku/drodze, `False` poza szlakiem — **ujednolicona nazwa w całym repozytorium!**),
  * `eta_roughness: float` (`1.0` na szlaku, wyższy opór w lesie/wiatrołomach) i `steep_slope_factor: float` (domyślnie `1.0`),
  * **`edge_time_constant_min: float`** (w planach także jako `base_time_min`) — stała czasowa przejścia pieszego [min] z krzywej Lorentza / Campbella-Sullivana dla `k_env = 1.0` i `speed_factor = 1.0` (`TerrainRoutingService.precompute_edge_constant`),
  * **`quad_accessible: bool`** — `True` tylko na szlakach/drogach przejezdnych o umiarkowanym nachyleniu; `False` poza szlakiem w lesie.
* **Pogoda i prędkość ratownika doliczane w locie ($O(1)$):**
  $$t_{\text{real}}(u, v) = \min\left(\frac{\text{edge\_time\_constant\_min}(u, v)}{\text{weather.env\_modifier} \cdot \text{speed\_factor}},\ \frac{D_{3D}}{3.0}\right)$$
  *(gdzie `weather` i `speed_factor` są podawane dynamicznie w runtime).*

### Wskazówki implementacyjne i pułapki
1. **Jednostki w heurystyce A\*:** Wagi krawędzi są w **minutach**, więc funkcja heurystyczna $h(u, \text{cel})$ w `nx.astar_path` również **musi zwracać minuty, a nie metry**:
   ```python
   h_min = math.hypot(x_cel - x_u, y_cel - y_u) / 85.0  # ~85 m/min to maks. prędkość bazowa na lekkim zejściu
   ```
   *(Podanie samych metrów bez dzielenia zepsuje optymalność ścieżek A\*!).*
2. **Obowiązkowe `@lru_cache` nad wyznaczaniem ścieżki:** Ponieważ `base_time_min` na krawędziach nie zmienia się między iteracjami optymalizatora, dekorator `@lru_cache(maxsize=50000)` nad `get_path(u, v, is_quad)` sprawia, że A\* liczy daną trasę tylko raz, a w kolejnych setkach symulacji zwraca wynik natychmiastowo.

---

## 3. DECYZJA 2: Klasa Bazy Ratunkowej (`RescueBase` w `src/core/base.py`)

### Założenia
* Zastępujemy luźne nazwy węzłów obiektem `RescueBase`, który przechowuje lokalizację, zasoby i reguły logistyczne danej stacji.
* **Katalog kandydatów (`config/candidate_bases.json`):** Zawiera ~12–20 rzeczywistych punktów w Gorcach (np. *Schronisko Turbacz, Stare Wierchy, Kowaniec, CSR Rabka, Przełęcz Knurowska, Koninki, Tobołów, Rzeki, Przełęcz Przysłop, Ochotnica Górna, Hala Długa, Polana pod Gorcem, Lubań*).
* **Automatyczne przypinanie do siatki `100 m`:** Przy starcie każda baza z katalogu jest przypinana po swoich współrzędnych (`lat`, `lon` $\to$ EPSG:2180) do najbliższego węzła szlakowego na siatce `100 m` za pomocą drzewa `cKDTree`.
* **Reguły fizyczne lokalizacji (ograniczenia dla optymalizatora):**
  * `allow_volunteers: bool` — `True` w dolinach i miejscowościach z dojazdem, `False` na graniach i szczytach (ochotnik nie zamelduje się w 5 min z domu na szczycie Turbacza!).
  * `allow_quads: bool` — czy stacja może dysponować quadem/skuterem.
  * `has_ambulance_access: bool` — czy do punktu dojeżdża karetka PRM (punkt docelowy ewakuacji ciężko rannych z gór).
  * `max_staff: int` oraz opcjonalny `fixed_cost: float` (koszt utrzymania otwartej bazy).
* **Zasoby sprzętowe bazy w SimPy:** Baza przechowuje liczbę przypisanych ratowników (`professionals`, `volunteers`) oraz pulę sprzętu w garażu (`quads`, `stretchers`, `aed`). Ratownik ruszający z bazy pobiera wolnego quada (jeśli jest dostępny i cel jest osiągalny po `quad_accessible`), a po powrocie oddaje go do puli bazy.

---

## 4. DECYZJA 3: Integracja `LostPerson` (LPB) i Poszukiwań (`SearchManager` / `RescuerState.SEARCHING`)

### Założenia
* **`LostPerson` nie korzysta z A\*:** Porusza się lokalnie po sąsiadach w grafie, korzystając ze statycznych atrybutów krawędzi (`on_path`, `elevation_change`, `distance_2d`, `distance_3d`, `eta_roughness`, `edge_time_constant_min`, `is_stream`), budżetu energetycznego **Pandolfa (1977)** [kJ] (`PandolfEnergyModel`) oraz maszyny stanów Markowa LPB.
* **Jednorazowe wyznaczenie położenia końcowego (`LPBLostPersonSimulator.predict_final_location`):**
  * Dla wezwania `SEARCH` zamiast ciągłej symulacji w trakcie marszu patrolu wywołujemy **raz** `predict_final_location(starting_node, time_until_patrol_min, ...)` (lub fasadę `LostPerson.resolve_final_location(...)`), gdzie `time_until_patrol_min` oznacza czas od wypadku do wyruszenia patrolu.
  * Wewnątrz funkcja wykonuje pętlę kroków aż do osiągnięcia `time_until_patrol_min` (z proporcjonalnym przycinaniem ostatniego kroku pod budżet czasu lub resztę energii — bez przekroczenia limitu) lub wcześniejszego uziemienia (`is_mobile = False`, `IMMOBILIZED`).
  * Dotychczasowe API ciągłe (`RescueeRoutingService.simulate_pre_report_movement` i `wander_process`) zostaje zachowane równolegle do scenariuszy SimPy.
* **Kategorie LPB, stany behawioralne i woda (`src/routing/rescuee/`):**
  * Obsługiwane kategorie `LostPersonCategory` (`HIKER`, `GATHERER`, `TRAIL_RUNNER`, `DEMENTIA`, `BACKCOUNTRY_SKIER`, `CHILD`) są sparametryzowane centralnie w słowniku `CATEGORY_PROFILES` (`CategoryProfile`: tempo bazowe, trzymanie szlaku, bezwładność kierunku CRW, relacja do wody, ryzyko urazu).
  * Stany `RescueeBehaviorState`: `ROUTE_TRAVELING`, `OFF_PATH_WANDERING`, `DRAINAGE_FOLLOWING`, `VIEW_ENHANCING`, `STAYING_PUT`, `IMMOBILIZED` (oraz zarezerwowane w enumie `DIRECTION_TRAVELING`).
  * Flaga `is_on_trail` zachowuje pamięć przebywania na szlaku podczas tymczasowego postoju `STAYING_PUT`; brak latarki (`has_flashlight=False`) przy widoczności `< 50 m` kieruje osobę głównie w `STAYING_PUT`, a śnieg (`snow_cm > 10–15 cm`) zwiększa utratę szlaku i wydatek Pandolfa.
  * Krawędzie i węzły z wodą (`is_stream` / `near_water` / `water_proximity`) przyciągają w trybie `DRAINAGE_FOLLOWING` i aktualizują `state.near_water`; dla `DEMENTIA` cieki działają jako bariera (`0.35`).
* **Kontuzje i wyczerpanie energii:**
  * Na każdej pokonanej krawędzi funkcja hazardu (`evaluate_injury_risk`: dystans 3D, `eta_roughness`, nachylenie, `env_modifier`, ciek wodny $\gamma_{\text{stream}} = 2.5$, zmęczenie, ciemność bez latarki) losuje `InjurySeverity` (`NONE`, `MINOR`, `MODERATE`, `SEVERE`).
  * `apply_injury` działa idempotentnie i monotonicznie względem `base_speed_factor`: `MINOR` obniża tempo (`0.55`) i blokuje `VIEW_ENHANCING`, `MODERATE` obniża tempo (`0.22`) i ogranicza ruch do łagodnego zejścia / postoju, a `SEVERE` oraz `energy <= 0.0` natychmiast unieruchamiają osobę w miejscu (`is_mobile = False`, `IMMOBILIZED`).
* **Wykrywanie i przeszukiwanie (`SearchManager` w `src/sar/search_manager.py`):**
  * Na siatce `100 m` wykrycie nie wymaga dokładnej równości węzłów — sprawdzamy dystans euklidesowy na `x_metric`, `y_metric`:
    $$\text{dist\_m} = \sqrt{(x_r - x_l)^2 + (y_r - y_l)^2} \le R_{\text{detect}}(\text{weather})$$
    gdzie $R_{\text{detect}}$ wynosi `250 m` (widoczność $\ge 50\text{ m}$) lub `100 m` (mgła/noc $< 50\text{ m}$), z probabilistycznym testem `POD` (`base_pod = 0.85` skalowanym widocznością i szorstkością terenu).
  * `choose_search_step` wybiera kolejne węzły dla patrolu, preferując nieodwiedzonych sąsiadów, zejście w dół dolin, cieki wodne i bliskość LKP.
  * Pola `Incident.lost_person` oraz `Incident.report_delay_min` przygotowano pod integrację z `Rescuer._mission_lifecycle` (`RescuerState.SEARCHING`), która stanowi kolejny krok wdrożenia.
* **Taktyki poszukiwawcze GOPR / WiSAR (`src/sar/search_tactics.py` – Wzorzec Strategii `AbstractSearchTactic`):**
  * Kolejne grupy ratownicze zadysponowane do zdarzenia `SEARCH` otrzymują komplementarne taktyki zamiast dublować tę samą trasę:
    1. **Hasty Search (`TrailHastySearchTactic`):** szybkie sprawdzenie głównych szlaków i rozwidleń (`on_path == True`) wychodzących z LKP.
    2. **Drainage / Stream Search (`DrainageSearchTactic`):** zejście od LKP po spadku terenu (`elevation_change < 0`) do cieków wodnych (`is_stream` / `near_water`) i przeszukanie koryta potoku w dół doliny.
    3. **Sector / Expanding Ring Sweep (`SectorSweepTactic`):** podział obszaru wokół LKP na sektory kątowe i pierścienie odległości Koestera (`0–500 m`, `500–1000 m`, `1000–2000 m`).
    4. **Bayesian POA Search (`BayesianPOASearchTactic`):** estymacja mapy gęstości POA z szybkich próbek Monte Carlo `LPBLostPersonSimulator` oraz aktualizacja Bayesa po pustym przejściu: $\text{POA}_{\text{new}} = \text{POA}_{\text{old}} \cdot (1 - \text{POD})$.
* **Chodzenie ratowników w grupach / patrolach (`src/core/patrol.py`: `PatrolPolicy`, `PatrolGroup`):**
  * Oparte na rzeczywistych procedurach **Grupy Podhalańskiej GOPR**:
    1. **Dwójka ratownicza (`min_patrol_size = 2`, `allow_solo_departure = False`):** ratownicy nie wychodzą w góry w pojedynkę (asekuracja i BHP); przy wywłaszczaniu Triage dyspozytor nie rozrywa pary, tylko przekierowuje całą spójną grupę.
    2. **Szybka Trójka Poszukiwawcza STP (`search_team_size = 3`):** opracowana przez Grupę Podhalańską GOPR metoda przeszukiwania sektorów (1 nawigator GPS + 2 ratowników bocznych co 10–15 m $\to$ mnożnik detekcji `search_pod_multiplier = 1.30x`).
    3. **Zespół transportowy / noszowy (`stretcher_team_size = 4`, konfigurowalny):** minimum operacyjne do znoszenia poszkodowanego w noszach koszowych (80–120 kg) w terenie górskim.
    4. **Spójność patrolu:** preferowanie kompletowania zespołu z jednej bazy, wspólna zbiórka w bazie przy udziale ochotnika (`sync_group_departure = True`) oraz wspólne tempo marszu najwolniejszego członka zespołu (`sync_group_speed = True`).
  * **Quady tymczasowo wyłączone z głównego zakresu (`disable_quads = True` w profilach pieszych):** kod garażu w `RescueBase` pozostaje zachowany dla kompatybilności wstecznej, ale główne eksperymenty i optymalizacja baz pracują w czystym modelu pieszym (uproszczenie A\* i łatwiejsza walidacja czasami pieszymi z GOPR).

---

## 5. DECYZJA 4: Odporność na Późne Dane z GOPR i Gwarancje Rdzenia DES

### 5.1. Zasada jednego pliku konfiguracyjnego (`config/`)
* Dane z Grupy Podhalańskiej GOPR mogą przyjść na tydzień przed oddaniem projektu (lub wcale).
* Żadne rozkłady godzin szczytu, proporcje kategorii urazów, wagi popularności rejonów ani czasy opatrywania nie mogą być „zabetonowane” w logice silnika — wczytujemy je ze słownika/pliku JSON w `config/`. Gdy przyjdzie Excel z GOPR, prosty skrypt konwertujący wygeneruje nowy plik JSON bez ruszania kodu symulacji.

### 5.2. Gwarancje matematyczne w rdzeniu DES (Już wdrożone — nie psuć przy refaktoringu!)
* **Brak teleportacji przy `simpy.Interrupt` (`Rescuer._mid_edge`):** Ratownik przerwany w połowie krawędzi pamięta ułamek przebytej drogi `(u, v, frac)` i fizycznie odczekuje czas dojścia do `v` lub zawrócenia do `u`.
* **Ścisły NHPP z przerzedzaniem Lewisa-Shedlera (`PoissonArrivalProcess`):** Eliminuje przeskakiwanie godzin szczytu przy losowaniu tuż przed `10:00`.
* **Wieloosobowy Triage po najkrótszym ETA (`Dispatcher._try_preemption`):** Pętla `while needed > 0` wywłaszcza komplet wymaganych ratowników, wybierając najniższy priorytet, a przy remisie najkrótsze rzeczywiste `estimate_eta()`.
* **Korekta cenzurowania prawostronnego w metrykach (`simulation_runner.py`):** Nieobsłużone do końca symulacji wezwania obciążają średnią i $P_{95}$ rzeczywistym czasem oczekiwania w kolejce (`>= 240 min`).
