# Plan Implementacji Ruchu, Budżetu Energetycznego, Heurystyk Decyzyjnych i Cyklu Życia Ratownika (`Rescuer`) w Symulacji DES (GOPR)

**Data opracowania i audytu:** 2026-12-11  
**Bazowe dokumenty teoretyczne i projektowe:**
- [literature/FIZJOLOGIA_ENERGIA_ZMECZENIE_I_QUAD_RATOWNIKA.md](literature/FIZJOLOGIA_ENERGIA_ZMECZENIE_I_QUAD_RATOWNIKA.md) (zweryfikowane artykuły naukowe dot. metabolizmu, glikogenu, RKO, jazdy quadem ATV, prędkości zespołów i zmęczenia)
- `kompendium_modelowania_i_symulacji_ratownictwa_g_rskiego_wisar.md` (modele prędkości Campbella-Sullivana 10./25./50./80. centyl, równanie metaboliczne Pandolfa 1977, modyfikatory środowiskowe)
- `kompendium_lost_person_behavior_lpb_w_ratownictwie_g_rskim.md` (statystyki kwartylowe ISRID dla gór, 6 kategorii zaginionych, 10 strategii LPB, wpływ kontuzji i nocy)
- [TAKTYKI_POSZUKIWAWCZE_WISAR_GOPR.md](TAKTYKI_POSZUKIWAWCZE_WISAR_GOPR.md) (doktryna Grupy Podhalańskiej GOPR: STP, SPD, Model Koła Rowerowego Koestera, wzór Koopmana i aktualizacja Bayesa)
- [DECYZJE_ARCHITEKTONICZNE.md](DECYZJE_ARCHITEKTONICZNE.md) oraz aktualny kod na gałęzi `main` (`rescuer.py`, `dispatcher.py`, `patrol.py`, `base.py`, `incident.py`, `simulation_runner.py`, `stochastic_generator.py`, `terrain_routing.py`, `gorce_trails_network.py`, `terrain_mapper.py`, `lpb_simulator.py`, `search_manager.py`).

> **Zatwierdzone decyzje projektowe i standard kodu (zamrożone po audycie 2026-12-11):**
> 1. **Zero wymyślonych wartości (*no magic numbers*) + obowiązkowe źródła w `docstring`:** wszystkie parametry metaboliczne, progi zmęczenia, tempo regeneracji i koszt jazdy quadem pochodzą wyłącznie z publikacji zebranych w katalogu [`literature/`](literature/README.md). Każda klasa, stała i wzór w kodzie **musi** w swoim `docstring` wskazywać konkretny artykuł źródłowy (Autor, Rok, Czasopismo).
> 2. **Energia i zmęczenie ratownika (Faza 1 — Backbone):** równanie Pandolfa (1977) z poprawką na zejścia USARIEM (Santee et al., 2001 / Looney et al., 2019), koszt jazdy ATV w MET wg Burr et al. (2010), koszt RKO wg Baubin et al. (1996), regeneracja glikogenu w bazie wg Jentjens & Jeukendrup (2003) oraz płynne spowolnienie marszu poniżej $30\%$ energii maks. do `0.85x` (`-15%`, bez zatrzymywania ratownika w polu), synchronizowane wspólnie dla całego `PatrolGroup`.
> 3. **Szlaki quadowe (`quad_accessible == True`), „Park & Hike” i grupy na quadach:** quady poruszają się **wyłącznie po krawędziach `quad_accessible == True`** (z opcją pozostawienia pojazdu w węźle `dismount_node` / `parked_at_node` i dalszego marszu pieszego), a piesi ratownicy chodzą po całym grafie lądowym. Odblokowujemy obsługę quadów w `PatrolPolicy` (`disable_quads = False` domyślnie, aktywne gdy baza ma `quads > 0`), z pojemnością `quad_capacity = 2` ratowników na 1 quada ATV (brak rozrywania par BHP).
> 4. **Przekierowanie ze szlaku bez sprzętu (`First Responder` + Zespół Sprzętowy):** gdy patrol wracający ze szlaku nie ma wymaganego AED/noszy, ale spełnia próg energetyczny i dotrze wyraźnie szybciej niż baza ($\ge 5{,}0\text{ min}$), rusza jako `FIRST_RESPONDER` (stabilizacja/RKO), a `Dispatcher` równolegle wysyła z bazy zespół `EQUIPMENT_SUPPORT` ze sprzętem (rozdzielenie obsady osobowej od zapotrzebowania sprzętowego).
> 5. **Ewakuacja (`EVACUATING`) vs powrót (`RETURNING`) i metryki:** `incident.is_resolved = True` oraz `resolved_time` ustawiamy po zakończeniu zaopatrzenia medycznego `ON_SCENE` (100% kompatybilności z dotychczasowymi testami i optymalizatorem), po czym zespół wymagający transportu przechodzi w nieprzerywalny stan `EVACUATING` do **najbliższej aktywnej bazy z dojazdem karetki** (`has_ambulance_access == True`, fallback: `base_node`), rejestrując `is_evacuated = True` i `evacuation_completed_time`. Następnie w stanie `RETURNING` wraca do macierzystej bazy `base_node` (odbierając po drodze ewentualnego quada z `parked_at_node`) i dopiero tam oddaje sprzęt do magazynu/garażu.
> 6. **Poszukiwania `SEARCH` (WiSAR) i Search Teamy:** pozycję zaginionego wyznaczamy **jednorazowo (*one-shot LPB*)** przez `LPBLostPersonSimulator.predict_final_location` dla czasu `report_delay_min + travel_time_to_lkp` (podczas `SEARCHING` zaginiony oczekuje w wyznaczonym węźle końcowym). Czas dotarcia do LKP zapisujemy w `lkp_arrival_time`, a właściwy `first_arrival_time` (napędzający funkcję celu $J$) dopiero w chwili fizycznego odnalezienia zaginionego (`is_found = True`).

---

## 1. Architektura dysponowania (`start_node` $\to$ `target_node`), powrót ze szlaku i bilans sprzętu

### 1.1. Scenariusz A — Start z bazy (`start_node == base_node`) i grupowe pobieranie sprzętu
Rozszerzamy przebieg w `Rescuer._mission_lifecycle()` (`src/core/rescuer.py:402–453`) tak, aby wyeliminować wyścigi między członkami tego samego `PatrolGroup`:

1. **Zbiórka i mobilizacja (`MOBILIZING`):** jeśli w patrolu startującym z bazy jest ochotnik (`is_volunteer == True`), cały zespół (`PatrolGroup` przy `sync_group_departure == True`) odczekuje `5.0 min` (z obsługą przerwania `simpy.Interrupt` i zapamiętaniem `_remaining_mobilization`).
2. **Zespołowe pobranie sprzętu z magazynu i garażu bazy (`_checkout_base_equipment`):**
   - Wykonywane wyłącznie w macierzystej bazie (`current_node == base_node` i `_mid_edge is None`), **atomowo na poziomie `PatrolGroup`** (przez lidera grupy lub pojedynczego ratownika w trybie `solo_legacy`), co naprawia dotychczasowy błąd rozrywania pary przy pojedynczym quadzie w garażu:
     - **Quady ATV (`quad_capacity = 2` ratowników na 1 pojazd — kierowca + nawigator jak w patrolach SPD GOPR):**
       - Liczba quadów potrzebnych dla spójnego patrolu o rozmiarze $N$ wynosi $k_{\text{quad}} = \lceil N / 2 \rceil$ (`1 quad` dla 1–2 ratowników, `2 quady` dla 3-osobowej trójki STP lub 4-osobowego zespołu).
       - Patrol pobiera quady **tylko wtedy**, gdy: (a) `not disable_quads`, (b) `base.available_quads >= k_quad`, oraz (c) `QuadMobilityController` wykaże przejezdność do celu lub zysk czasowy wariantu *Park & Hike* ($\ge 2{,}0\text{ min}$). W przeciwnym razie **cały patrol idzie razem pieszo** — nigdy nie rozdzielamy członków tej samej grupy na „jadącego quadem” i „biegnącego pieszo”.
     - **Nosze alpejskie (`checkout_stretcher()`):** pobierane (1 komplet na zespół, oznaczany przez `incident.stretcher_holder = leader.agent_id`), gdy zgłoszenie wymaga noszy (`MAJOR_TRAUMA` / `Priority.HIGH`, `CRITICAL_CARDIAC` z ewakuacją lub wsparcie ewakuacyjne `SEARCH`), o ile żaden zadysponowany już ratownik nie niesie noszy dla tego incydentu.
     - **Defibrylator AED (`checkout_aed()`):** pobierany (1 szt. na zespół, `incident.aed_holder = leader.agent_id`), gdy `incident.priority == Priority.CRITICAL` (`CRITICAL_CARDIAC`) i incydent nie ma jeszcze przypisanego nosiciela AED.
3. **Marsz lub przejazd dwuetapowy „Park & Hike” (`EN_ROUTE`):** dotarcie do `incident.target_node` najkrótszą czasowo ścieżką A\* (Sekcja 2).

---

### 1.2. Scenariusz B — Start ze szlaku: wszystkie 3 ścieżki przechwycenia ratownika w SimPy
W silniku istnieją **trzy momenty**, w których ratownik będący poza bazą macierzystą może otrzymać nowe wezwanie:

1. **Przechwycenie natychmiast po zakończeniu misji (z węzła wypadku po `MINOR_INJURY` lub z bazy przekazania karetce po `EVACUATING`):**
   - Ratownik ustawia `current_incident = None` i wywołuje `dispatcher.notify_rescuer_available(self)`.
   - **Kluczowa zasada zachowania sprzętu:** dopóki ratownik nie wrócił fizycznie do swojej macierzystej bazy `self.base_node`, **nadal posiada przy sobie sprzęt pobrany z tej bazy** (`has_stretcher`, `has_aed`, ewentualnie quad pod sobą lub zaparkowany w `parked_at_node`). Dzięki temu, jeśli wracając np. z punktu przekazania karetce w *Koninkach* na *Turbacz* otrzyma nowe wezwanie `MAJOR_TRAUMA`, ma już nosze przy sobie i może podjąć akcję od razu jako `FULL_ASSIGNMENT`!
2. **Przechwycenie w trakcie marszu powrotnego (`RescuerState.RETURNING`):**
   - Ratownik wraca krawędź po krawędzi do `self.base_node` (zahaczając najpierw o `parked_at_node`, jeśli zostawił tam quada).
   - Przy przekierowaniu `_dispatch_rescuer` wysyła `rescuer.process.interrupt(...)`, a `_travel_to` wylicza dokładny ułamek przebytej krawędzi `frac = dt / t_edge`, pobiera proporcjonalny ułamek energii za przebyty odcinek i zapisuje `_mid_edge = (u, v, frac)` (**gwarancja braku teleportacji i ścisłego bilansu energii**).
   - Na starcie nowego `_travel_to(new_target)`, metoda `_resolve_mid_edge` wybiera szybszy wariant (`via_v` vs `via_u`) i fizycznie odczekuje czas dojścia do węzła przed wejściem na nową ścieżkę A\*.
3. **Wywłaszczenie Triage z aktywnej akcji o niższym priorytecie (`EN_ROUTE`, `MOBILIZING`, `SEARCHING`):**
   - Wykonywane przez `Dispatcher._try_preemption` dla zgłoszeń `>= Priority.HIGH` (nigdy nie wywłaszczamy ratowników ze stanów `ON_SCENE` ani `EVACUATING`!).
   - W trybie grupowym (`allow_solo_departure == False`) przekierowywana jest atomowo cała spójna grupa (lub bezpieczna podgrupa $\ge \text{min\_patrol\_size}$).
   - Przy odpinaniu wywłaszczonych ratowników od `old_incident`: czyścimy ich wpisy w `old_incident.assigned_rescuers`, `old_incident.rescuer_roles`, `stretcher_holder` / `aed_holder`, niezrealizowane sloty `_rescuer_arrival_map` oraz `claimed_targets` w `search_context` (zachowując jednak już przeszukane `visited_nodes` i zaktualizowaną mapę `poa_map` na `old_incident`!), po czym odkładamy `old_incident` do `pending_incidents`.

---

### 1.3. Walidacja sprzętu i energii w `Dispatcher`: `DispatchEligibilityEvaluator` (`src/core/dispatch_eligibility.py`)
Wydzielamy czysty komponent decyzyjny **`DispatchEligibilityEvaluator`** (zgodny z **SRP** i **OCP**) oraz rozbudowujemy `Incident` o jawne śledzenie ról i sprzętu, aby uniknąć przekłamania licznika `needed_rescuers`:

#### A. Nowe pola koordynacyjne na `Incident` (`src/core/incident.py`)
- `MissionRole(str, enum.Enum)`: `FULL_ASSIGNMENT`, `FIRST_RESPONDER`, `EQUIPMENT_SUPPORT`.
- `rescuer_roles: Dict[str, MissionRole]` — rola każdego przypisanego `agent_id`.
- `required_equipment: Set[str]` — wyliczane z typu/priorytetu zgłoszenia:
  - `MINOR_INJURY` (`LOW`) oraz `SEARCH` (`MEDIUM`): `set()` (wystarcza standardowy plecak ratowniczy + GPS),
  - `MAJOR_TRAUMA` (`HIGH`): `{"stretcher"}`,
  - `CRITICAL_CARDIAC` (`CRITICAL`): `{"aed"}` (oraz `"stretcher"`, jeśli w bazie dostępne są nosze do późniejszej ewakuacji).
- `equipment_ready_event: Optional[simpy.Event]` — zdarzenie wyzwalane (`succeed()`), gdy na miejsce (`ON_SCENE`) dotrze ratownik posiadający wymagany sprzęt (lub natychmiast, gdy zgłoszenie nie wymaga sprzętu dodatkowego albo symulacja działa w trybie abstrakcyjnym bez obiektów `RescueBase`).

> **Zabezpieczenie kompatybilności wstecznej (tryb abstrakcyjny `base is None`):**  
> W testach kinematycznych i uruchomieniach słownikowych `BaseStaffing`, w których żaden ratownik nie ma przypisanego obiektu `RescueBase` (`all(r.base is None for r in dispatcher.rescuers)`), system nie śledzi magazynów sprzętowych — `DispatchEligibilityEvaluator` traktuje wówczas każdy patrol jako posiadający standardowe wyposażenie (`FULL_ASSIGNMENT`, `equipment_ready_event` od razu spełniony). Eliminuje to ryzyko zakleszczenia (*deadlock*) w istniejących testach `test_team_coordination.py` i `test_simulation_runner.py`.

#### B. Dwustopniowa kwalifikacja kandydata/patrolu ze szlaku
Przed przekierowaniem patrolu będącego w terenie (`RETURNING` lub po zakończeniu poprzedniej akcji) ewaluator sprawdza:

1. **Krok 1 — Budżet energetyczny (Sekcja 4):**
   - Wyliczamy szacowany koszt energetyczny nowej misji:
     $$E_{\text{req}} = E_{\text{dojście}}(\text{start} \to \text{target}) + E_{\text{on\_scene}} + E_{\text{ewakuacja/powrót}}(\text{target} \to \text{handoff} \to \text{home\_base})$$
   - Jeśli którykolwiek członek patrolu nie spełnia `energy_tracker.can_accept_mission(env.now, E_req)` (energia po wykonaniu zadania spadłaby poniżej bezpiecznej rezerwy `min_reserve_ratio = 0.15`), patrol ze szlaku **jest odrzucany** i kontynuuje `RETURNING` do bazy na regenerację.
2. **Krok 2 — Wymagany sprzęt (`stretcher` / `aed`):**
   - **Przypadek 2a:** zgłoszenie nie wymaga sprzętu z bazy (`LOW`, `SEARCH`) **LUB** patrol na szlaku ma już wymagany sprzęt przy sobie $\to$ patrol otrzymuje rolę **`MissionRole.FULL_ASSIGNMENT`** (zaspokaja zarówno obsadę osobową `required_rescuers`, jak i sprzętową).
   - **Przypadek 2b:** patrol na szlaku **NIE posiada** wymaganego `AED`/`noszy`:
     - Ewaluator wyznacza `ETA_trail` tego patrolu oraz `ETA_base` najszybszego wolnego zespołu z bazy posiadającej brakujący sprzęt w magazynie:
     - **Wariant `SKIP_KEEP_RETURNING`:** gdy `ETA_base - ETA_trail < first_responder_min_gain_min` (domyślnie `5.0 min`) $\to$ nie przerywamy powrotu patrolowi bez sprzętu; dysponujemy od razu pełny zespół ze sprzętem z bazy.
     - **Wariant `FIRST_RESPONDER` + `EQUIPMENT_SUPPORT`:** gdy `ETA_base - ETA_trail >= 5.0 min` (patrol na szlaku jest tuż obok ciężkiego wypadku lub NZK!):
       1. Patrol ze szlaku rusza natychmiast z rolą **`MissionRole.FIRST_RESPONDER`**: po dotarciu zatrzymuje zegar `incident.first_arrival_time` i rozpoczyna RKO / tamowanie krwotoku / stabilizację na miejscu, oczekując na `yield incident.equipment_ready_event`.
       2. **Brak przekłamania `needed`:** przypisanie `FIRST_RESPONDER` **nie zamyka** zapotrzebowania sprzętowego `incident.missing_required_equipment()`. `Dispatcher` w tym samym wywołaniu `handle_incident` dysponuje z najbliższej bazy ze sprzętem zespół **`MissionRole.EQUIPMENT_SUPPORT`** ($\ge \text{min\_patrol\_size}$).
       3. Gdy zespół `EQUIPMENT_SUPPORT` dociera na miejsce, wyzwala `equipment_ready_event.succeed()`, kompletuje obsadę do właściwego `rescue_duration` i przejmuje ewakuację (`EVACUATING`), a ewentualni nadmiarowi ratownicy `FIRST_RESPONDER` (ponad docelowy `stretcher_team_size`) są zwalniani do `RETURNING`.

---

## 2. Mobilność Quada: Ruch po szlakach quadowych (`quad_accessible == True`), pojemność 2-osobowa i „Park & Hike”

### 2.1. Założenia domenowe i spójność między serwisami trasowania
1. **Ruch wyłącznie po sieci `quad_accessible == True`:**
   - W głównym grafie siatki DEM `100 m` (`TerrainRoutingService` + `data/mappers/terrain_mapper.py`) korzystamy bezpośrednio z prekomputowanego i oczyszczonego z odciętych wysp atrybutu **`quad_accessible == True`** (szlaki, drogi leśne, mosty i połączone łagodne polany $\le 15^\circ$ poza gęstym lasem; potoki, rzeki, strome stoki i las mają `quad_accessible == False`).
   - W lekkim grafie topologicznym `GorceTrailRoutingService` (`src/routing/gorce_trails_network.py`, używanym m.in. jako domyślny graf w części testów `SimulationRunner`) ujednolicamy zachowanie: dodajemy na krawędziach `quad_accessible = bool(edge["on_path"])` oraz filtrowanie `is_quad=True` w `get_path()` (rzucające `nx.NetworkXNoPath` dla krawędzi `quad_accessible == False`, identycznie jak w `TerrainRoutingService`).
   - **Piesi ratownicy (`is_quad=False`)** poruszają się po całym grafie lądowym (zarówno po krawędziach `quad_accessible == True`, jak i `quad_accessible == False`).
2. **Odblokowanie quadów w `PatrolPolicy` (`src/core/patrol.py`):**
   - Zmieniamy domyślny parametr `disable_quads: bool = False` w `PatrolPolicy.gopr_standard()` oraz `PatrolPolicy.gopr_pairs()` — jeśli w danym eksperymencie baza ma `quads == 0`, zachowanie pozostaje w 100% piesze; jeśli baza ma `quads > 0`, patrole automatycznie wykorzystują quady.
3. **Rozdzielenie prędkości pieszej (`foot_speed_factor`) od prędkości quada (`quad_speed_factor`) na `Rescuer`:**
   - W obecnym `simulation_runner.py` (`linie 353–368, 489–500`) dedykowane jednostki `GOPR_Quad_*` były tworzone ze `speed_factor = quad_speed_factor` (`2.6`). Gdyby taki ratownik zsiadł z quada w `dismount_node`, nie może iść pieszo przez las z prędkością `2.6x`!
   - W `Rescuer` przechowujemy jawnie `foot_speed_factor: float` (dla `GOPR_Quad_*` równe bazowemu tempu ratownika zawodowego `1.15`, a `has_permanent_quad = True`) oraz `quad_speed_factor: float = 2.6`. Gdy `is_mounted == False`, ratownik zawsze porusza się z `foot_speed_factor * K_fatigue * load_modifier`.

---

### 2.2. Komponent `QuadMobilityController` (`src/core/quad_mobility.py`)
Wydzielamy dedykowany kontroler stanu pojazdu (przypięty do ratownika / współdzielony przez `PatrolGroup`):

- **Parametry i pola stanu:**
  - `quad_capacity: int = 2` — maks. liczba ratowników na jednym quadzie ATV (kierowca + nawigator),
  - `allow_park_and_hike: bool = True` — flaga zezwalająca na dojazd częściowy do `dismount_node` i dalszy marsz pieszy (możliwa do wyłączenia w izolowanych testach wymagających 100% przejezdności do samego celu),
  - `min_park_and_hike_gain_min: float = 2.0` — minimalny zysk czasowy względem pełnego marszu pieszego uzasadniający wyprowadzenie quada z garażu,
  - `checked_out_quads: int = 0` — liczba quadów pobranych z macierzystej `RescueBase` (zasób garażu pozostaje zajęty aż do powrotu do `self.base_node`),
  - `is_mounted: bool = False` — czy zespół aktualnie jedzie na quadzie (`True` $\to$ prędkość `quad_speed_factor`, wydatek energii ATV wg Burr et al. 2010; `False` $\to$ prędkość piesza, wydatek Pandolfa),
  - `parked_at_node: Optional[NodeId] = None` — węzeł sieci quadowej, w którym zaparkowano pojazd(y) po zejściu w teren `quad_accessible == False`.

- **Wyznaczanie punktu przesiadkowego `find_best_quad_dismount_node`:**
  1. Jeśli `routing.is_quad_accessible(start_node, target_node)` jest `True` $\to$ `dismount_node = target_node` (dojazd quadem pod sam punkt wypadku / LKP).
  2. Jeśli cel leży poza siecią quadową (`quad_accessible == False`) i `allow_park_and_hike == True`:
     - Wyszukujemy w otoczeniu `target_node` węzły posiadające incydentne krawędzie `quad_accessible == True` osiągalne z `start_node` (szybkie zawężenie kandydatów po odległości euklidesowej / `cKDTree`, bez wielokrotnego pełnego A\* po całym grafie 95 tys. węzłów) i wybieramy węzeł $d^*$ minimalizujący:
       $$T_{\text{total}}(d) = T_{\text{quad}}(\text{start} \to d) + T_{\text{foot}}(d \to \text{target})$$
     - Jeśli $T_{\text{foot}}(\text{start} \to \text{target}) - T_{\text{total}}(d^*) \ge 2{,}0\text{ min}$, patrol pobiera $k_{\text{quad}} = \lceil N / 2 \rceil$ quadów i realizuje wariant **„Park & Hike”**.

- **Pełny cykl życia quada („Park & Hike”):**
  1. **`EN_ROUTE`:** przejazd `start_node -> dismount_node` (`is_mounted = True`, `is_quad=True`); jeśli `dismount_node != target_node`, wywołanie `park_quad(dismount_node)` (`is_mounted = False`, `parked_at_node = dismount_node`) i dojście piesze `dismount_node -> target_node` (`is_quad=False`).
  2. **`SEARCHING`:** w taktyce szlakowej `TrailHastySearchTactic` (SPD) patrol porusza się na quadzie dopóki wybierane krawędzie mają `quad_accessible == True`; przed wejściem na pierwszą krawędź `quad_accessible == False` (lub w taktykach `requires_foot == True`: `Drainage`, `SectorSweep`) parkuje quada w bieżącym węźle (`park_quad(current_node)`).
  3. **`EVACUATING`:**
     - Przy ewakuacji noszowej (`EvacuationMode.STRETCHER`): jeśli cała trasa z miejsca odnalezienia/wypadku do bazy przekazania karetce jest przejezdna po `quad_accessible == True`, a zespół ma quada z przyczepką/platformą w tym węźle (`is_mounted` lub `parked_at_node == current_node`) — możliwy powolny zjazd po szlaku; w terenie `quad_accessible == False` zespół zawsze niesie nosze pieszo (10. centyl prędkości), a pozostawiony quad czeka w `parked_at_node` na odbiór w fazie `RETURNING`.
  4. **`RETURNING` i `estimate_eta` przy przekierowaniu ze szlaku:**
     - Gdy `parked_at_node is not None`, w fazie `RETURNING` zespół najpierw idzie pieszo do `parked_at_node`, wykonuje `remount_quad()` (`is_mounted = True`, `parked_at_node = None`), jedzie quadem po `quad_accessible == True` do `self.base_node` i zwraca `checked_out_quads` pojazdów do garażu macierzystej bazy.
     - Przy szacowaniu `estimate_eta(new_target)` w trakcie powrotu kontroler porównuje bezpośrednie dojście piesze `T_foot(current -> new_target)` z powrotem po quada `T_foot(current -> parked) + T_quad(parked -> new_dismount) + T_foot(new_dismount -> new_target)` i wybiera wariant szybszy (z gwarancją odbioru quada z `parked_at_node` przed ostatecznym przejściem w `IDLE`).

---

## 3. Dwie heurystyki ruchu w `_mission_lifecycle`: Tryb A vs Tryb B (WiSAR i Search Teamy)

### 3.1. Tryb A — Misja ratunkowa ze znaną lokalizacją (`incident_type != "SEARCH"`)

Trzy kategorie zgłoszeń w Trybie A (`GOPRTriageSampler.default_gopr` w `src/core/stochastic_generator.py:252–275`):

| Typ zgłoszenia (`incident_type`) | Priorytet | Domyślna waga | Obsada (`solo_legacy` / `gopr_standard`) | Wymagany sprzęt z bazy | Czas `ON_SCENE` (`rescue_duration`) | Faza po zakończeniu `ON_SCENE` |
| :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| **`MINOR_INJURY`** | `LOW` (1) | 40% | 1 / **2 (dwójka BHP)** | Plecak bazowy (+ opcj. quad) | `triangular(10, 15, 25)` min | `is_resolved = True` $\to$ kolejka lub **`RETURNING`** |
| **`MAJOR_TRAUMA`** | `HIGH` (3) | 30% | 2 / **4 (zespół noszowy)** | **Nosze alpejskie** (+ opcj. quad) | `triangular(20, 30, 45)` min | `is_resolved = True` $\to$ **`EVACUATING`** (nosze) $\to$ **`RETURNING`** |
| **`CRITICAL_CARDIAC`** | `CRITICAL` (4) | 10% | 1 / **2+ (Triage)** | **Defibrylator AED** (+ nosze do ewakuacji) | `triangular(25, 40, 60)` min | `is_resolved = True` $\to$ **`EVACUATING`** (transport PRM) $\to$ **`RETURNING`** |

**Dokładny przebieg Trybu A w `_mission_lifecycle`:**
1. **`EN_ROUTE`:** dojazd quadem / *Park & Hike* / marsz pieszy po ścieżce A\* do `incident.target_node` (z aktualizacją energii i prędkości $K_{\text{fatigue}}$ na każdej krawędzi).
2. **`ON_SCENE`:**
   - Rejestracja przybycia (`incident.register_arrival(env, agent_id)` $\to$ ustawia `incident.first_arrival_time` dla pierwszego przybyłego, w tym `FIRST_RESPONDER`a!).
   - Jeśli przybyły to `FIRST_RESPONDER` oczekujący na dowiezienie sprzętu: prowadzi ciągłą stabilizację / RKO (z poborem mocy metabolicznej RKO wg Baubin et al., 1996) aż do spełnienia `yield incident.equipment_ready_event` oraz `yield incident.get_team_assembly_condition(env)`.
   - Wspólne zaopatrzenie medyczne i przygotowanie do transportu przez `incident.rescue_duration` (z poborem energii `consume_on_scene`).
   - Ustawienie `incident.is_resolved = True` oraz `incident.resolved_time = env.now` (pełna zgodność z testami `test_team_coordination.py` i funkcją celu `SimulationRunner`).
3. **Po `ON_SCENE`:**
   - Jeśli `EvacuationPolicy.requires_evacuation(incident)` zwraca `True` (`MAJOR_TRAUMA`, `CRITICAL_CARDIAC`) $\to$ zespół transportowy przechodzi w nieprzerywalny stan **`RescuerState.EVACUATING`** (Sekcja 5), a ewentualni nadmiarowi ratownicy `FIRST_RESPONDER` przechodzą w `RETURNING`.
   - Jeśli `False` (`MINOR_INJURY`) $\to$ sprawdzenie `notify_rescuer_available` lub powrót **`RescuerState.RETURNING`**.

---

### 3.2. Tryb B — Poszukiwania osoby zaginionej (`incident_type == "SEARCH"` / WiSAR)

#### Krok 1: Deterministyczna specyfikacja `LostPersonSpec`, dotarcie do LKP i *One-Shot LPB*
Aby zachować 100% powtarzalności (CRN — *Common Random Numbers*) przy klonowaniu zbiorów w optymalizatorze (`BenchmarkDataset.clone()`) oraz pełną kompatybilność z plikami JSON (`benchmark_100_incidents.json`):
1. **Serializowalny `LostPersonSpec` na `Incident`:**
   - Przechowuje parametry losowane w `StochasticIncidentGenerator.generate_incident()` dla `SEARCH` (lub wyliczane leniwie i deterministycznie z ziarna `(dataset_seed, incident.incident_id)`, gdy `incident` pochodzi ze starego pliku JSON z `lost_person is None`):
     - `category: LostPersonCategory` (rozkład wagowy 6 kategorii ISRID w górach, konfigurowalny z `config/`),
     - `has_flashlight: bool`,
     - `report_delay_min: float` (opóźnienie zgłoszenia zaginięcia, np. `triangular(30, 90, 240)` min),
     - `initial_energy_kj: float = 2500.0`,
     - `lpb_seed: int`.
   - `BenchmarkDataset.save_to_json()`, `load_from_json()` oraz `clone()` kopiują `report_delay_min` i `lost_person_spec` bez utraty danych między przebiegami optymalizatora.
2. **Dotarcie do LKP (`EN_ROUTE`) i rozdzielenie `lkp_arrival_time` od `first_arrival_time`:**
   - Węzeł `incident.target_node` oznacza **LKP (Last Known Point)**.
   - Gdy pierwszy patrol dociera do LKP, zapisujemy **`incident.lkp_arrival_time = env.now`**, ale **NIE ustawiamy jeszcze `incident.first_arrival_time`!**
   - Właściwy **`incident.first_arrival_time`** (z którego `Incident.response_time` liczy funkcję celu $J$ w `SimulationRunner`) jest ustawiany **dopiero w momencie fizycznego wykrycia zaginionego (`is_found = True`)**. Dzięki temu lepsze rozmieszczenie baz, szybsze STP i trafniejsze taktyki poszukiwawcze bezpośrednio obniżają wartość $J$, a nieodnaleziony do `sim_until` zaginiony prawidłowo otrzymuje karę *right-censoring* (`>= 240 min`).
3. **Jednorazowe wyznaczenie pozycji zaginionego (*One-Shot LPB* — Zatwierdzona Decyzja A2):**
   - Przy inicjalizacji `SearchOperationContext` (najpóźniej w chwili dotarcia pierwszego patrolu do LKP w czasie $t_{\text{LKP}}$) wywołujemy **dokładnie raz** `LPBLostPersonSimulator.predict_final_location(...)` dla horyzontu czasu:
     $$\Delta t_{\text{LPB}} = \text{incident.report\_delay\_min} + (t_{\text{LKP}} - \text{incident.created\_at})$$
   - Zaginiony przemieszcza się z LKP zgodnie ze swoim profilem ISRID, topografią, wodą, budżetem Pandolfa, ciemnością i hazardem urazu do wyznaczonego węzła końcowego `rescuee_state.current_node` (z wynikowym stanem `energy`, `injury`, `is_mobile`, `behavior_state`) i **oczekuje w tym węźle w trakcie fazy `SEARCHING`**.

---

#### Krok 2: Dobór taktyk `RescuerState.SEARCHING` dla 6 kategorii `LostPersonCategory`
Zgodnie z `kompendium_lost_person_behavior_lpb_w_ratownictwie_g_rskim.md` oraz [TAKTYKI_POSZUKIWAWCZE_WISAR_GOPR.md](TAKTYKI_POSZUKIWAWCZE_WISAR_GOPR.md), deklaratywny rejestr **`ProfileTacticSelector`** przydziela kolejnym patrolom (`patrol_ordinal = 0, 1, 2, ...`) wieloetapowe potoki `TacticPipeline`:

1. **`TRAIL_RUNNER` (Biegacz górski — ISRID góry: Q1=`2,4 km`, Q2=`4,8 km`, Q3=`8,9 km`, 95%=`21,0 km`):**
   - Silne trzymanie szlaku (`trail_stickiness = 4.0`, `speed_factor = 1.05`, `direction_inertia = 2.2`), ryzyko kontuzji na stromych zbiegach.
   - **Patrol #1:** `[TrailHastySearchTactic(max_radius_m=8900, prefer_downhill_trails=True), BayesianPOASearchTactic()]` (możliwy szybki zwiad quadem SPD po `quad_accessible == True`).
   - **Patrol #2:** `[TrailHastySearchTactic(max_radius_m=8900, alternate_branch=True), DrainageSearchTactic(max_radius_m=8900), BayesianPOASearchTactic()]`.
   - **Patrol #3+:** `[BayesianPOASearchTactic()]`.

2. **`HIKER` (Turysta pieszy — ISRID góry: Q1=`1,1 km`, Q2=`3,1 km`, Q3=`5,8 km`, 95%=`18,3 km`):**
   - Klasyczny Model Koła Rowerowego Koestera (50–60% blisko cech liniowych, 50–55% w dół zlewni *Drainage Following*, 25–30% *View Enhancing*, w nocy bez latarki >70% *Staying Put*).
   - **Patrol #1:** `[TrailHastySearchTactic(max_radius_m=5800), BayesianPOASearchTactic()]` (szlaki, węzły decyzyjne stopnia $\ge 3$, mosty).
   - **Patrol #2:** `[DrainageSearchTactic(max_radius_m=5800), BayesianPOASearchTactic()]` (zejście po spadku `elevation_change < 0` do potoków `is_stream` / `near_water`).
   - **Patrol #3+ (STP):** `[SectorSweepTactic(ring_radii_m=(1100, 3100)), BayesianPOASearchTactic()]`.

3. **`GATHERER` (Zbieracz / grzybiarz — ISRID: Q1=`0,8 km`, Q2=`1,8 km`, Q3=`3,2 km`, 95%=`8,5 km`):**
   - Celowe zejście ze szlaku w las (`OFF_PATH_WANDERING`, `trail_stickiness = 0.8`, `direction_inertia = 0.65`).
   - **Patrol #1 (STP):** `[SectorSweepTactic(ring_radii_m=(800, 1800), prefer_off_path_forest=True), BayesianPOASearchTactic()]`.
   - **Patrol #2:** `[DrainageSearchTactic(max_radius_m=3200), BayesianPOASearchTactic()]`.
   - **Patrol #3+:** `[BayesianPOASearchTactic()]`.

4. **`CHILD` (Dziecko 7–12 lat — ISRID: Q1=`0,8 km`, Q2=`1,6 km`, Q3=`3,2 km`, 95%=`8,0 km`):**
   - Wolne tempo (`0.40`), chowanie się w gęstwinie/wiatach (`p_dark_stop = 0.85`), obniżona responsywność głosowa (wymagane dokładne czesanie wizualne o wyższym pokryciu $C$).
   - **Patrol #1 (STP):** `[SectorSweepTactic(ring_radii_m=(800, 1600), thorough_visual=True), BayesianPOASearchTactic()]`.
   - **Patrol #2:** `[DrainageSearchTactic(max_radius_m=3200), BayesianPOASearchTactic()]`.
   - **Patrol #3+:** `[TrailHastySearchTactic(max_radius_m=1600), BayesianPOASearchTactic()]`.

5. **`DEMENTIA` (Osoba z demencją — ISRID: Q1=`0,3 km`, Q2=`0,8 km`, Q3=`1,9 km`, 95%=`5,1 km`; *Track Offset* 50%=`15 m`, 75%=`71 m`, 95%=`307 m`):**
   - **Brak reakcji na wołanie** (wyłącznie detekcja wzrokowa!), brak bezwładności (`0.30`), utknięcie w krzakach i **przed barierami wodnymi** (`drainage_affinity = 0.35`).
   - **Patrol #1 (STP):** `[SectorSweepTactic(ring_radii_m=(300, 800), thorough_visual=True), BayesianPOASearchTactic()]` (ciasny *Hub* wokół LKP i bufor *Track Offset* wzdłuż ścieżek).
   - **Patrol #2:** `[BayesianPOASearchTactic(emphasize_water_barriers=True)]` (priorytet krawędzi przed ciekami `near_water=True` i gęstym podszytem do `1,9 km`).
   - **Patrol #3+:** `[TrailHastySearchTactic(max_radius_m=1000, thorough_roadside=True), BayesianPOASearchTactic()]`.

6. **`BACKCOUNTRY_SKIER` (Narciarz pozatrasowy / skitourowiec — wysoka prędkość `0.85`, dominujące `DRAINAGE_FOLLOWING` `1.35`):**
   - Zjazd w świeży śnieg i uwięzienie grawitacyjne w żlebie/dolinie potoku poniżej grzbietu.
   - **Patrol #1:** `[DrainageSearchTactic(max_radius_m=8000), BayesianPOASearchTactic()]` (natychmiastowe wejście w żleby i cieki schodzące z LKP).
   - **Patrol #2:** `[TrailHastySearchTactic(max_radius_m=8000, valley_containment=True), BayesianPOASearchTactic()]` (przecięcie dróg dolinnych i mostów poniżej wylotów zlewni).
   - **Patrol #3+:** `[BayesianPOASearchTactic()]`.

---

#### Krok 3: Warunek odnalezienia (`SearchManager.check_detection` — kompatybilne rozszerzenie)
Zachowujemy dotychczasową sygnaturę domyślną `SearchManager.check_detection(rescuer_node, rescuee_state, graph, weather=None, rng=None, ...)` (wszystkie istniejące testy w `tests/test_lpb_and_search.py` przechodzą bez zmian!), dodając opcjonalne parametry kontekstowe (`pod_multiplier: float = 1.0`, `respect_responsiveness: bool = False`):

1. **Promień detekcji $R_{\text{eff}}$ (metry na `x_metric, y_metric`):**
   - Bazowy promień z `SearchConfig`: `250 m` przy `visibility_m >= 50 m` (*dzień*), `100 m` przy `visibility_m < 50 m` (*mgła / noc*).
   - Gdy `respect_responsiveness == True` (w aktywnym cyklu WiSAR):
     - Dla osób **nieresponsywnych głosowo** (`category in {DEMENTIA, CHILD}` lub `injury == SEVERE` i `energy <= 0`): brak *Sound Sweep* w dzień obniża zasięg czysto wzrokowy do `120 m` (w gęstym lesie / mgle `80 m`).
     - Dla osób **przytomnych ze sprawną latarką w nocy/mgle** (`visibility_m < 50 m`, `has_flashlight == True`, `category != DEMENTIA`): kontrast sygnału świetlnego w ciemnym lesie podnosi promień wykrycia ze `100 m` do `180 m` oraz daje bonus `+0.15` do `POD`.
2. **Skuteczne prawdopodobieństwo wykrycia $\text{POD}_{\text{eff}}$ (Koopman / Koester et al., 2014):**
   $$\text{POD}_{\text{eff}} = \text{clip}\left(\text{base\_pod} \cdot f_{\text{vis}} \cdot \frac{1}{\sqrt{\eta_{\text{target}}}} \cdot M_{\text{group}} \cdot M_{\text{tactic}} + \Delta_{\text{flashlight}},\ 0{,}05,\ 0{,}99\right)$$
   gdzie $M_{\text{group}} = \text{patrol\_group.search\_pod\_multiplier}$ (`1.00` solo, `1.15` dwójka, `1.30` trójka STP), a $M_{\text{tactic}} = \text{tactic.pod\_modifier}$ (np. `1.15` dla dokładnego *SectorSweep*, `0.85` dla szybkiego przejazdu *Hasty*).

---

### 3.3. Architektura Search Teamów i rozszerzalność wg SOLID (`src/sar/search_context.py` i `src/sar/search_tactics.py`)

#### 1) Poziom 1 — Koordynacja wewnątrz jednego Search Teamu (`PatrolGroup` + `GroupStepCoordinator`)
Każdy ratownik w `PatrolGroup` (`[R1, R2]` lub trójka STP `[R1, R2, R3]`) działa we własnym procesie SimPy, ale cały zespół porusza się w **jednym zwartym szyku**:
- **Dowódca / Nawigator (`group.leader = group.members[0]`):**
  - jako jedyny odpytuje `tactic_pipeline.choose_next_node(...)`, rezerwuje cel kroku w `context.claimed_targets[group_id] = next_node`, sprawdza czy krawędź wymaga zejścia z quada (`park_quad`), wylicza wspólny czas przejścia krawędzi `t_edge` dla całej grupy z `group.effective_group_speed_factor(env.now)` i publikuje obiekt `PatrolStep(u, v, t_edge, is_quad)` dla skrzydłowych.
  - po dotarciu do węzła `v` wykonuje **jeden wspólny rzut detekcji** `check_detection(..., pod_multiplier=group.search_pod_multiplier * tactic.pod_modifier)`, aktualizuje `visited_nodes` oraz mapę Bayesa `poa_map`.
- **Skrzydłowi (`group.flankers = group.members[1:]`):**
  - oczekują na decyzję lidera na barierze krokowej `step = yield coordinator.wait_for_step(step_idx)`, po czym wykonują dokładnie ten sam `yield env.timeout(step.t_edge)` i zużywają własną energię metaboliczną na krawędzi `(u, v)`.
- **Pełna odporność na `simpy.Interrupt` i rotację zmęczeniową (*shift handover*):**
  - Zarówno oczekiwanie na `wait_for_step(step_idx)`, jak i `yield env.timeout(t_edge)` w pętli `SEARCHING` są opakowane w `try ... except simpy.Interrupt` (brak nieobsłużonych wyjątków przy wywłaszczeniu Triage!). Przy przerwaniu w połowie krawędzi każdy członek grupy zapisuje swój `_mid_edge = (u, v, frac)` i zużywa `frac` energii krawędzi.
  - Przed każdym kolejnym krokiem w `SEARCHING` lider sprawdza **warunek bezpiecznego powrotu** dla wszystkich członków grupy:
    $$E_i(t) > E_{\text{return\_to\_home}}(v \to \text{parked\_quad} \to \text{base\_node}) + 0{,}15 \cdot E_{\max}$$
    Jeśli którykolwiek ratownik osiągnie rezerwę powrotną przed odnalezieniem zaginionego, lider wykonuje **podmianę zmiany (*shift handover*)**: zwalnia `claimed_targets[group_id]`, odpina grupę od aktywnego czesania i zgłasza incydent z powrotem do `Dispatcher`a po świeży patrol z bazy, a zmęczona grupa bezpiecznie przechodzi w `RETURNING`.

#### 2) Poziom 2 — Współpraca wielu Search Teamów na jednej akcji (`SearchOperationContext` na `Incident`)
Wszystkie grupy szukające tego samego zaginionego współdzielą `incident.search_context`:
- `visited_nodes: Set[NodeId]` oraz `edge_visit_counts: Dict[Tuple[NodeId, NodeId], int]` (zakaz jałowego powtarzania świeżo sprawdzonych szlaków),
- `claimed_targets: Dict[str, NodeId]` (eliminacja wchodzenia dwóch zespołów na ten sam węzeł w tej samej chwili),
- `poa_map: Dict[NodeId, float]` (wspólna znormalizowana mapa prawdopodobieństwa Bayesa aktualizowana po każdym pustym przejściu przez dowolny zespół: $\text{POA}(v) \leftarrow \text{POA}(v)\cdot(1 - \text{POD}_{\text{eff}})$),
- `found_event: simpy.Event`: wyzwolenie `found_event.succeed(finder_group_id)` natychmiast przerywa czesanie pozostałych patroli — zespół odnajdujący (wraz z ewentualnym wsparciem do `stretcher_team_size`, jeśli poszkodowany wymaga noszy) przechodzi do węzła odnalezionego na `ON_SCENE` $\to$ `EVACUATING`, a nadmiarowe grupy poszukiwawcze od razu przechodzą w `RETURNING`.

#### 3) Kontrakt rozszerzalności wg SOLID (`AbstractSearchTactic` + `TacticPipeline` + `ProfileTacticSelector`)
- `AbstractSearchTactic` (`Strategy Pattern`): metody `choose_next_node(...)`, `is_exhausted(...)` oraz właściwości `pod_modifier` i `requires_foot`.
- `TacticPipeline` (`Composite / Chain of Strategies`): automatycznie przełącza zespół do kolejnej fazy (np. ze sprawdzenia szlaków `TrailHastySearchTactic` do czesania obszarowego `BayesianPOASearchTactic`), gdy bieżąca taktyka zgłosi `is_exhausted() == True`.
- `ProfileTacticSelector`: czysty słownik/rejestr fabryk `PROFILE_TACTIC_REGISTRY` — dodanie w przyszłości nowej taktyki (np. psa K9, drona z kamerą termowizyjną) nie wymaga edycji ani jednej linijki w `Rescuer` ani `Dispatcher` (**100% Open/Closed Principle**).

---

## 4. Budżet energetyczny ratownika — Faza 1 (Backbone architektury wg SOLID)

### 4.1. Model fizjologiczny ze zweryfikowanych źródeł literaturowych
Wszystkie równania i stałe pochodzą z publikacji udokumentowanych w [literature/FIZJOLOGIA_ENERGIA_ZMECZENIE_I_QUAD_RATOWNIKA.md](literature/FIZJOLOGIA_ENERGIA_ZMECZENIE_I_QUAD_RATOWNIKA.md):

1. **Parametry bazowe ratownika i obciążenia sprzętowego ($W, E_{\max}, L$):**
   - Masa ciała ratownika $W = 80{,}0\text{ kg}$ oraz bazowy plecak ratowniczy (~17% masy ciała) $L_{\text{base}} = 13{,}6\text{ kg}$ (*Callender, Ellerton & MacDonald, 2012, Emergency Medicine Journal*).
   - Całkowity użyteczny zapas energii glikogenu mięśniowego i wątrobowego (~500 g węglowodanów): **$E_{\max} = 8370{,}0\text{ kJ}$** (*Jentjens & Jeukendrup, 2003, Sports Medicine*).
   - Dynamiczna masa dodatkowego sprzętu $L_{\text{extra}}$:
     - defibrylator AED (`has_aed == True`): `+2.5 kg`,
     - puste nosze alpejskie w drodze do wypadku (`has_stretcher == True`, przed załadunkiem pacjenta): `+14.0 kg` na nosiciela (lub dzielone na parę; tempo marszu z pustymi noszami skalowane do **25. centyla Campbella-Sullivana** = `0.77x`, *Campbell et al., 2019*),
     - transport poszkodowanego w noszach (`EVACUATING` w trybie `STRETCHER`): `+(75.0 kg pacjenta + 14.0 kg noszy) / rozmiar_zespołu_ewakuacyjnego` na każdego członka zespołu niosącego.

2. **Pobór mocy metabolicznej w poszczególnych stanach:**
   - **Marsz pieszy (`EN_ROUTE`, `SEARCHING`, `EVACUATING`, `RETURNING` przy `is_mounted == False`):**
     - Równanie **Pandolfa, Givoniego i Goldmana (1977)** dla terenu płaskiego i podejść ($G \ge 0$) uzupełnione o **poprawkę USARIEM na zejścia w dół ($G < 0$ wg Santee et al., 2001 / Looney et al., 2019)** z ograniczeniem dolnym do kosztu stania z obciążeniem $M \ge M_{\text{stand}}$ oraz mnożnikiem grzęźnięcia w śniegu.
     - *Kompatybilność z grafami abstrakcyjnymi (`MockRoutingService`, gdzie `graph is None`):* gdy serwis trasowania nie posiada obiektu `nx.DiGraph`, dystans krawędzi estymujemy z czasu przejścia i bazowej prędkości płaskiej Lorentza $v_0 = 1{,}333\text{ m/s}$ ($\Delta h = 0, \eta = 1{,}0$), co gwarantuje działanie budżetu energii również we wszystkich testach z `MockRoutingService`.
   - **Jazda na quadzie ATV (`is_mounted == True`):**
     - Bezpośredni pomiar kosztu metabolicznego prowadzenia quada terenowego **$\dot{V}\text{O}_2 = 12{,}1\text{ mL}\cdot\text{kg}^{-1}\cdot\text{min}^{-1} \approx 3{,}46\text{ MET}$** (*Burr, Jamnik, Shaw & Gledhill, 2010, Med. Sci. Sports Exerc.*; por. `4.0 MET` w *Ainsworth et al., 2011*):
       $$M_{\text{ATV}}(W) = 3{,}46 \cdot 1{,}162 \cdot W \quad [\text{W}] \quad (\approx 322\text{ W} \approx 19{,}3\text{ kJ/min dla } 80\text{ kg})$$
   - **Praca medyczna na miejscu (`ON_SCENE`):**
     - Resuscytacja krążeniowo-oddechowa (`CRITICAL_CARDIAC`): **`5.5 MET`** w zespole ze zmianami co 2 min (`~511 W`) lub **`7.0 MET`** dla pojedynczego ratownika przed dotarciem wsparcia (*Baubin et al., 1996, Resuscitation*),
     - Zaopatrzenie urazowe / pakowanie w nosze (`MINOR_INJURY`, `MAJOR_TRAUMA`, `SEARCH`): **`3.5 MET`** (`~325 W`, *Ainsworth et al., 2011*).
   - **Regeneracja w bazie (`RescuerState.IDLE` w `base_node`):**
     - Resynteza glikogenu `1.0–1.2 g/kg/h` $\implies$ **`24.5 kJ/min`** dla 80 kg (*Jentjens & Jeukendrup, 2003, Sports Medicine*), wyliczana **leniwie** na znacznikach czasu `env.now` (bez budzenia uśpionych procesów SimPy!).

3. **Wpływ zmęczenia na prędkość grupy ($K_{\text{fatigue}}$) i aktualizacja per-krawędź:**
   - Zgodnie z modelem samoregulacji tempa (*Wu & Wang, 2002, Ergonomics — MAWD*) oraz spadkiem siły mięśniowej `-10%` do `-15%` w długotrwałym marszu z obciążeniem, poniżej $r = E / E_{\max} < 0{,}30$:
     $$K_{\text{fatigue}}(r) = \begin{cases} 1{,}0, & r \ge 0{,}30 \\ 0{,}85 + 0{,}15 \cdot \dfrac{r}{0{,}30}, & 0 \le r < 0{,}30 \end{cases}$$
   - **Kluczowa poprawka w `Rescuer._travel_to` i `PatrolGroup`:** prędkość efektywna **nie jest zamrażana raz przed pętlą `for u, v in path`**, lecz wyliczana na każdej krawędzi przez `PatrolGroup.effective_group_speed_factor(env.now, mode)` (minimum po wszystkich członkach grupy z uwzględnieniem ich bieżącego $K_{\text{fatigue}}$). Zapewnia to:
     1. zerowy dryft czasowy w krótkich i średnich akcjach ($r \ge 0{,}30 \implies K_{\text{fatigue}} = 1{,}0$, wszystkie istniejące testy dokładnego czasu np. `assert env.now == 49.0` w `test_rescuer.py` przechodzą bez zmian!),
     2. realistyczne spowolnienie w wielogodzinnych akcjach bez rozrywania grupy w SimPy.

### 4.2. Podział klas wg SOLID (`src/core/rescuer_energy.py`)
- `RescuerEnergyConfig` (`@dataclass(frozen=True)`): komplet stałych fizjologicznych z referencjami w `docstring`.
- `AbstractRescuerEnergyTracker` (ABC): interfejs wstrzykiwany do `Rescuer` i odpytywany przez `DispatchEligibilityEvaluator` (**DIP**).
- `PandolfRescuerEnergyTracker`: konkretna implementacja z metodami `current_energy_kj(now)`, `energy_ratio(now)`, `mark_idle_start(now)`, `mark_active_start(now)`, `consume_edge_movement(...)`, `consume_on_scene(...)`, `estimate_mission_energy(...)`, `can_accept_mission(now, estimated_kj)` oraz `speed_fatigue_modifier(now)`.

---

## 5. Ewakuacja poszkodowanego (`EVACUATING`) vs powrót bez poszkodowanego (`RETURNING`)

### 5.1. Nowy stan `RescuerState.EVACUATING` i komponent `EvacuationPolicy` (`src/core/evacuation.py`)
Dodajemy do `RescuerState` stan **`EVACUATING = "EVACUATING"`** oraz czysty obiekt reguł **`EvacuationPolicy`**:

1. **Klasyfikacja trybu powrotu po zakończeniu `ON_SCENE`:**
   - **`EvacuationMode.NONE` $\to$ od razu dostępność dla kolejki / `RescuerState.RETURNING`:**
     - `MINOR_INJURY` (`LOW` — zaopatrzenie na szlaku),
     - nadmiarowe grupy poszukiwawcze odwołane z sektorów po `found_event` oraz nadmiarowi ratownicy `FIRST_RESPONDER` zwolnieni po przejęciu pacjenta przez zespół noszowy.
   - **`EvacuationMode.STRETCHER` $\to$ `RescuerState.EVACUATING` (transport w noszach):**
     - `MAJOR_TRAUMA` (`HIGH`) oraz `CRITICAL_CARDIAC` (`CRITICAL`),
     - `SEARCH`, gdy odnaleziony `LostPerson` jest niezdolny do samodzielnego marszu (`not lost_person.is_mobile`, `energy <= 0` lub `injury in {MODERATE, SEVERE}`).
     - **Kinematyka i fizjologia noszy:** prędkość piesza zgodna z **10. centylem Campbella-Sullivana (`EvacuationTeam`, Campbell et al., 2019; Sullivan et al., 2020)** — mnożnik **`0.47x`** na terenie łagodnym ($0{,}63 / 1{,}33\text{ m/s}$) oraz **`0.35x` na stromych stokach $|S| > 0{,}27$ ($> 15^\circ$)** (asekuracja linowa noszy); w równaniu Pandolfa doliczamy `(75 kg + 14 kg) / team_size` na ratownika.
   - **`EvacuationMode.ASSISTED_WALK` $\to$ `RescuerState.EVACUATING` (sprowadzenie piesze):**
     - `SEARCH`, gdy odnaleziony `LostPerson` jest mobilny (`is_mobile == True` oraz `injury in {NONE, MINOR}`): zespół sprowadza poszkodowanego w tempie ograniczonym od góry przez `lost_person.speed_factor`, bez obciążenia noszowego `75 kg`.

### 5.2. Wybór bazy z dojazdem karetki, zwrot sprzętu w bazie macierzystej i metryki
1. **Cel ewakuacji (`select_evacuation_base`):**
   - Spośród aktywnych baz (`RescueBase`) w bieżącej symulacji wybieramy węzeł bazy posiadającej **`has_ambulance_access == True`** o **najkrótszym czasie dotarcia z miejsca wypadku/odnalezienia** (np. *CSR Rabka*, *Przełęcz Knurowska*, *Koninki*, *Kowaniec*).
   - Fallback (gdy żadna aktywna baza w danym scenariuszu nie ma `has_ambulance_access == True` lub w trybie abstrakcyjnym `base is None`): ewakuacja do macierzystej bazy `self.base_node`.
2. **Blokada wywłaszczeń podczas `EVACUATING`:**
   - Ratownik w `EVACUATING` nie należy ani do `available` (`[IDLE, RETURNING]`), ani do `preemptible_states` (`{EN_ROUTE, MOBILIZING, SEARCHING}`) — patrol niosący pacjenta w noszach nigdy nie porzuca poszkodowanego w lesie.
3. **Przekazanie pacjenta karetce $\to$ `RETURNING` po quada i do bazy macierzystej:**
   - W chwili dotarcia zespołu do bazy ewakuacyjnej ustawiamy **`incident.is_evacuated = True`** oraz **`incident.evacuation_completed_time = env.now`** (przy czym `incident.is_resolved = True` i `resolved_time` zostały już ustawione po zakończeniu `ON_SCENE` — zgodnie z Zatwierdzoną Decyzją A3).
   - Po przekazaniu pacjenta karetce zespół ma `current_incident = None`:
     - jeśli już znajduje się w swojej macierzystej stacji (`current_node == self.base_node`) i nie ma pozostawionego w górach quada (`parked_at_node is None`) $\to$ oddaje sprzęt (`_return_base_equipment()`) i przechodzi w `IDLE` (lub podejmuje kolejne zgłoszenie z kolejki),
     - jeśli znajduje się w obcej bazie przekazania (np. patrol z *Turbacza* zszedł z noszami do *Koninek*) lub zostawił quada na szlaku w `parked_at_node` $\to$ zachowuje pobrane nosze/AED, sprawdza `notify_rescuer_available`, a w braku pilnych zadań wchodzi w **`RescuerState.RETURNING`**: idzie po quada w `parked_at_node`, wraca do macierzystego `self.base_node` i **dopiero tam** wywołuje `_return_base_equipment()` (**100% zachowania bilansu sprzętu w każdej bazie**).

---

## 6. Macierz spójności zmian w plikach projektu (Architektura warstwowa `src.core -> src.sar -> src.routing`)

| Pakiet / Moduł | Rodzaj zmiany | Odpowiedzialność biznesowa (SOLID: SRP / ISP / DIP) |
| :--- | :---: | :--- |
| `src/routing/terrain_geometry.py` & `routing_interface.py` | **NOWY / Rozsz.** | Wspólna geometria krawędzi `EdgeGeometry` dla całej fizyki terenu oraz kontrakt `is_edge_quad_accessible` / `is_quad_accessible` w `AbstractRoutingService` (eliminacja `hasattr`). |
| `src/routing/rescuer/quad_route_planner.py` | **NOWY** | `AbstractQuadRoutePlanner`, `QuadRoutePlanner`, `QuadRoutePlan` — jedno źródło prawdy dla wyznaczania węzła przesiadkowego `dismount_node` („Park & Hike”). |
| `src/core/equipment/` (`equipment_interface.py`, `equipment_policy.py`) | **NOWY pakiet** | `EquipmentItem`, `EquipmentLoadSpec` (jedno źródło mas plecaka, AED, noszy i pacjenta) oraz `GOPREquipmentRequirementPolicy` (zdejmuje reguły sprzętowe z encji `Incident`). |
| `src/core/energy/` (`energy_interface.py`, `metabolic_model.py`, `energy_tracker.py`, `mission_energy_estimator.py`) | **NOWY pakiet** | Trójdzielna architektura energii: 1) bezstanowy `PandolfRescuerMetabolicModel`, 2) lekki stanowy `RescuerEnergyTracker` (bez wiedzy o grafach i A\*), 3) `MissionEnergyEstimator` (koszt ścieżek i misji z fallbackiem dla `MockRoutingService`). |
| `src/core/mobility/` (`quad_interface.py`, `quad_controller.py`) | **NOWY pakiet** | `QuadGaragePolicyConfig` (`quad_capacity = 2`), `QuadMobilityController` współdzielony jako jedno źródło prawdy na poziomie `PatrolGroup`. |
| `src/core/evacuation/` (`evacuation_interface.py`, `evacuation_policy.py`) | **NOWY pakiet** | `EvacuationMode`, `EvacuationKinematicsConfig` (10. i 25. centyl Campbella-Sullivana), `EvacuationPolicy` kierująca wyłącznie do **działających (`is_active == True`)** stacji z `has_ambulance_access == True`. |
| `src/core/dispatch/` (`eligibility_interface.py`, `eligibility_evaluator.py`) | **NOWY pakiet** | `MissionRole`, `CandidateDispatchDecision`, `EligibilityVerdict`, `DispatchEligibilityEvaluator` (komponuje politykę sprzętową, estymator energii i autorytatywne ETA z `Rescuer`/`PatrolGroup`). |
| `src/sar/poa/` (`poa_interface.py`, `bayesian_poa_model.py`) | **NOWY pakiet** | `AbstractPOAModel`, `BayesianPOAModel` — estymacja Monte Carlo LPB i bayesowska aktualizacja mapy `POA` odseparowana od tablicy koordynacyjnej. |
| `src/sar/coordination/` (`lost_person_spec.py`, `group_step_coordinator.py`, `search_context.py`) | **NOWY pakiet** | `LostPersonSpec`, `ISRIDLostPersonProfileSampler`, `GroupStepCoordinator` oraz czysta tablica `SearchOperationContext` (**zero importów z `src.core`**). |
| `src/sar/tactics/` (`tactic_interface.py`, 4 pliki taktyk, `profile_selector.py`) | **NOWY pakiet** | `AbstractSearchTactic`, `TacticPipeline`, osobne moduły 4 taktyk (`TrailHasty`, `Drainage`, `SectorSweep`, `BayesianPOA`) i rejestr `ProfileTacticSelector` (Open/Closed). |
| `src/core/incident.py`, `patrol.py`, `rescuer.py`, `dispatcher.py`, `stochastic_generator.py` | Integracja | Czysta encja `Incident` (tylko zegary i bariery SimPy), współdzielony `quad_controller` i autorytatywne `estimate_eta` na `PatrolGroup`, `get_operating_bases()` w `Dispatcher`, 4. oś `lost_person_sampler` w generatorze. |

---

## 7. Kolejność implementacji (Roadmap 5 Faz — każda faza domykana testami)

1. **Faza 1 (NA STARCIE — Backbone energetyczny ratownika):**
   - Implementacja `src/core/rescuer_energy.py` z pełnymi cytowaniami literaturowymi w `docstring`.
   - Integracja z `Rescuer` (`_travel_to`, `_resolve_mid_edge`, `ON_SCENE`, leniwa regeneracja w `IDLE`, ułamkowy pobór energii przy `simpy.Interrupt`) oraz `PatrolGroup.effective_group_speed_factor(now)`.
   - Weryfikacja, że wszystkie dotychczasowe testy (`pytest`) przechodzą bez regresji + nowe testy jednostkowe bilansu energii, zmęczenia $K_{\text{fatigue}}$ i regeneracji w bazie.
2. **Faza 2 (Mobilność Quada na `quad_accessible == True` + „Park & Hike”):**
   - Implementacja `src/core/quad_mobility.py` (`quad_capacity = 2`, `Park & Hike`, `parked_at_node`), `find_best_quad_dismount_node` w serwisach trasowania, rozdzielenie `foot_speed_factor` / `quad_speed_factor` oraz `disable_quads = False` w `PatrolPolicy`.
   - Testy jednostkowe dojazdu dwuetapowego, nierozrywania pary BHP przy 1 quadzie i odbioru zaparkowanego quada w drodze powrotnej.
3. **Faza 3 (Walidacja w `Dispatcher` — Energia + Sprzęt + `First Responder` / `Equipment Support`):**
   - Implementacja `src/core/dispatch_eligibility.py` oraz ról i `equipment_ready_event` na `Incident` + integracja z `Dispatcher`.
   - Testy odrzucania wyczerpanego ratownika ze szlaku, odrzucania przekierowania bez sprzętu przy małym zysku ETA oraz równoległego wysłania `FIRST_RESPONDER` + `EQUIPMENT_SUPPORT` przy dużym zysku ETA.
4. **Faza 4 (Ewakuacja poszkodowanego `EVACUATING` vs `RETURNING`):**
   - Implementacja `src/core/evacuation.py` (`EvacuationPolicy`, 10. centyl prędkości noszowej, `ASSISTED_WALK`, wybór najbliższej aktywnej bazy z `has_ambulance_access`, blokada wywłaszczania, powrót ze sprzętem i po quada do macierzystej stacji `base_node`).
   - Testy ewakuacji do bazy z karetką, bilansu sprzętu macierzystej stacji i zachowania `is_resolved` / `evacuation_completed_time`.
5. **Faza 5 (Tryb B: Search Teamy, `RescuerState.SEARCHING` i taktyki dla 6 kategorii `LostPerson`):**
   - Implementacja `src/sar/search_context.py` (`LostPersonSpec`, `SearchOperationContext`, *One-Shot LPB*, `GroupStepCoordinator`, *shift handover*, rozdział `lkp_arrival_time` vs `first_arrival_time`) oraz `src/sar/search_tactics.py` (`AbstractSearchTactic`, `TacticPipeline`, 4 taktyki, `ProfileTacticSelector` dla 6 profili ISRID).
   - Rozszerzenie `SearchManager.check_detection`, `StochasticIncidentGenerator` i `BenchmarkDataset.clone()`/`save_to_json()`/`load_from_json()`.
   - Testy jednostkowe i integracyjne SimPy dla wszystkich 6 kategorii zaginionych, wielozespołowego czesania STP/SPD, wywłaszczenia Triage podczas `SEARCHING` oraz powtarzalności CRN w `SimulationRunner`.
