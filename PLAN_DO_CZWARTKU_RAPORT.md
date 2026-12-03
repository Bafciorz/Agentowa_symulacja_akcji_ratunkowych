# SZYBKI PLAN DZIAŁANIA DO PIĄTKU (DEADLINE RAPORTU: CZWARTEK 24:00)
**Czas realizacji:** Środa + Czwartek (48h)  
**Cel główny na Czwartek 24:00:** Gotowy do wysłania raport z postępu prac pokazujący spięty system: graf `100 m` z `.pkl` i A*, klasę baz `RescueBase` z pulą kandydatów pod optymalizację oraz żywą akcję poszukiwawczą `LostPerson` w SimPy.

---

## OSOBA 1 (Tomek): Graf 100 m do `.pkl` + A* z `@lru_cache`
**Cel:** Sprawić, żeby pełny graf Gorców (94 750 węzłów) ładował się w < 1 sekundę i wyznaczał trasy w milisekundach.

### Zadania (Środa – Czwartek południe):
- [ ] **1. Przebudowa zapisu grafu na `.pkl` (`data/mappers/terrain_mapper.py` + `build_terrain_graph.py`):**
  * Ujednolicenie nazw atrybutów na każdej krawędzi `(u, v)`: `distance_2d`, `distance_3d`, `elevation_change`, `on_path: bool` (zamiast samego `is_trail`), `eta_roughness: float`.
  * Wpisanie na stałe w każdą krawędź wyliczonego czasu bazowego **`base_time_min`** (wg funkcji przekazanej przez Osobę 3 — bez mnożnika pogody!) oraz flagi **`quad_accessible: bool`** (`True` na szlakach o rozsądnym nachyleniu, `False` poza szlakiem w lesie).
  * Dodanie metod `save_pickle(G, "data/trails/gorce_terrain_grid.pkl")` i `load_pickle(...)`.
- [ ] **2. Implementacja A\* w `src/routing/rescuer/terrain_routing.py`:**
  * Uzupełnienie pustych metod `get_path(origin, destination, is_quad=False)` oraz `get_total_time(...)`.
  * Zastosowanie `nx.astar_path` po wadze `base_time_min` z heurystyką w minutach: `hypot(dx, dy) / 85.0` oraz blokadą krawędzi bez `quad_accessible` dla quada.
  * Opakowanie wyznaczania ścieżki dekoratorem **`@lru_cache(maxsize=50000)`**, a w `get_edge_travel_time` proste dzielenie gotowego `base_time_min` przez `(weather.env_modifier * speed_factor)`.
- [ ] **3. Test w `pytest`:** Krótki test sprawdzający, że A* prowadzi ratownika po szlaku (omijając drogi las) i że quad nie wjeżdża poza szlak.

---

## OSOBA 2 (Jakub): Klasa `RescueBase` + Katalog Kandydatów na Bazy + Złożenie Raportu
**Cel:** Zbudować model stacji GOPR z zasobami, przygotować realne lokalizacje pod optymalizację położenia baz i złożyć czwartkowy raport.

### Zadania (Środa – Czwartek wieczór):
- [x] **1. Klasa `RescueBase` (`src/core/base.py`):**
  * Atrybuty lokalizacji: `base_id`, `name`, `lat`, `lon` (`x_metric`, `y_metric`) oraz `node_id` + funkcja automatycznie przypinająca bazę po współrzędnych GPS do najbliższego węzła szlakowego na siatce `100 m` (KDTree).
  * Ograniczenia pod optymalizator: `allow_volunteers` (doliny = `True`, szczyty = `False`), `allow_quads`, `has_ambulance_access`, `max_staff`.
  * Zasoby stacji: przypisana obsada (`professionals`, `volunteers`) oraz sprzęt w garażu (`quads`, `stretchers`, `aed`) pobierany przez ratownika przy wyjściu z bazy i zwracany po powrocie.
- [x] **2. Katalog potencjalnych lokalizacji baz (`config/candidate_bases.json` lub moduł w `src/core/`):**
  * Zdefiniowanie ok. **12–15 prawdziwych punktów kandydujących w Gorcach** (obecne: *Turbacz, Stare Wierchy, Kowaniec, Rabka* + potencjalne nowe dyżurki: *Przełęcz Knurowska, Koninki, Tobołów, Rzeki, Przełęcz Przysłop, Ochotnica Górna, Hala Długa, Polana pod Gorcem, Lubań*).
  * Przystosowanie `simulation_runner.py`, aby przyjmował podzbiór wybranych obiektów `RescueBase` z tej puli kandydatów (gotowe wejście pod przyszły optymalizator wybierający np. najlepsze 3–4 lokalizacje z 15!).
- [ ] **3. Spinanie raportu w Czwartek wieczorem (`raport.tex`):**
  * Aktualizacja `raport.tex` o: opis siatki 100 m z `.pkl` i A*, model baz kandydujących `RescueBase`, nowe poprawki rdzenia DES (brak teleportacji, NHPP Thinning) oraz sekcję/wykres od Osoby 3 (ruch zaginionego).

---

## OSOBA 3 (Wiktor): Wzór Krawędzi dla Osoby 1 + Integracja Poszukiwań `SEARCH` w SimPy + Wykres do Raportu
**Cel:** Dostarczyć Osobie 1 dokładną funkcję wagi bazowej krawędzi, a następnie wpiąć gotowego już `LostPerson` w żywą akcję ratunkową w SimPy (żeby nie leżał osobno poza symulacją!).

### Zadania (Środa – Czwartek popołudnie):
- [ ] **1. (PRIORYTET NA ŚRODĘ RANO – 30 min, żeby nie blokować Osoby 1!):**
  * Wydzielenie czystej funkcji pomocniczej `compute_static_edge_metrics(dist_2d, delta_h, on_path, eta_roughness) -> (base_time_min, quad_accessible)` opartej na krzywej Lorentza/Campbella-Sullivana (bez pogody!), tak aby Osoba 1 wstawiła ją bezpośrednio przy generowaniu pliku `.pkl` (oraz żeby `RescueeRoutingService` korzystał z tych samych atrybutów krawędzi).
- [ ] **2. Podłączenie `LostPerson` do `Incident` i `RescuerState.SEARCHING` (`src/core/incident.py`, `src/core/rescuer.py`, `src/sar/`):**
  * Dodanie pola `lost_person: Optional[LostPerson] = None` do klasy `Incident` (przy generowaniu wezwania `SEARCH` tworzony jest `LostPerson` w węźle LKP i odpalane jest jego `simulate_pre_report_movement(delay_min=60)`).
  * Obsługa stanu `RescuerState.SEARCHING` u ratownika: gdy ratownik dotrze do punktu LKP, w tle startuje `env.process(lost_person.wander_process(env))`, a ratownik przechodzi po sąsiednich węzłach wokół LKP (preferując nieodwiedzone węzły schodzące w dół dolin).
  * **Warunek odnalezienia z odległości (`hypot`):** sprawdzenie dystansu w metrach między ratownikiem a zaginionym (`dist_m <= detection_radius`, zależne od `WeatherConditions.visibility_m`, np. `250 m` w dzień / `100 m` we mgle) $\to$ po wykryciu `lost_person.is_found = True` i przejście do `ON_SCENE` (opatrzenie).
- [ ] **3. Wykres pokazowy do czwartkowego raportu (`generate_wisar_plot.png`):**
  * Prosty skrypt generujący 1 czytelny rysunek PNG na siatce terenu pokazujący: punkt LKP $\to$ ścieżkę schodzenia zaginionego przed i po zgłoszeniu (z malejącą energią Pandolfa) $\to$ ścieżkę ratownika i punkt odnalezienia. (Świetny materiał wizualny do czwartkowego `raport.tex`!).

---

## OŚ CZASU I SYNCHRONIZACJA (ŻEBY ZDĄŻYĆ BEZ NERWÓW)

1. **Środa rano:** Osoba 3 wrzuca funkcję bazowej wagi krawędzi $\to$ wszyscy mają jasny kontrakt i pracują równolegle na osobnych plikach (zero konfliktów w Gicie!).
2. **Środa wieczór / Czwartek 15:00:** Każdy kończy swój kod + unit-testy (`pytest tests/` musi świecić na zielono).
3. **Czwartek 17:00 – 20:00:** Merge zmian do `main`, odpalenie wspólnego przebiegu symulacji na grafie `.pkl` z bazami `RescueBase` i akcją `SEARCH`, wygenerowanie logów i wykresu WiSAR.
4. **Czwartek 20:00 – 22:30:** Wklejenie świeżych logów, opisu nowej architektury i wykresów do `raport.tex`, kompilacja do PDF w Overleafie (z 1.5h zapasu przed północą!).
