# Symulacja Akcji Ratunkowych GOPR - Model Terenu i Agentów

## Szybki start – uruchamianie symulacji i testów

### 1. Aktywacja środowiska Conda
```bash
conda activate gopr_sim
```
*(Jeśli tworzysz środowisko od zera na podstawie `environment.yml`: `conda env create -f environment.yml`.)*

### 2. Uruchomienie głównej symulacji na szlakach Gorców
```bash
python run_simulation.py
```
*(równoważnie: `python run_gorce_trails_simulation.py`)*

Uruchamia pełny dyżur operacyjny GOPR w SimPy (niejednorodny proces Poissona, Triage, koordynacja noszowa `simpy.AllOf`, fizyka terenu Campbell–Sullivan, warunki pogodowe) oraz generuje interaktywną mapę topograficzną `data/visualizations/gorce_rescue_map.html` do otwarcia w przeglądarce.

### 3. Prosty scenariusz testowy (węzły 0..8)
```bash
python run_simulation.py --mock
```

### 4. Uruchomienie ewaluatora z katalogiem baz `RescueBase` (pojedynczo i wielokrotnie)
Bazy kandydujące są zdefiniowane w `config/candidate_bases.json` i automatycznie przypinane do najbliższego węzła szlakowego grafu (`node_id` przez `cKDTree` w EPSG:2180).

Pojedyncza ewaluacja z linii poleceń:
```bash
python -c "from src.core import RescueBaseCatalog; from src.metrics.simulation_runner import BenchmarkDataset, run_simulation_evaluation; cat = RescueBaseCatalog.load_default(); bases = cat.build_configuration({'Schronisko_Turbacz': {'professionals': 2, 'quads': 1}, 'Kowaniec_NowyTarg': {'professionals': 1, 'volunteers': 1, 'quads': 1}}); res = run_simulation_evaluation(bases, BenchmarkDataset.generate(20, seed=42)); print(res.summary_dict())"
```

Seria kilku stochastycznych replikacji dla wybranej konfiguracji baz (w Pythonie):
```python
from src.core import RescueBaseCatalog
from src.metrics.simulation_runner import BenchmarkDataset, run_simulation_evaluation

catalog = RescueBaseCatalog.load_default()
bases = catalog.build_configuration({
    "Schronisko_Turbacz": {"professionals": 2, "quads": 1},
    "Kowaniec_NowyTarg": {"professionals": 1, "volunteers": 1, "quads": 1},
})

for seed in [1, 2, 3, 4, 5]:
    dataset = BenchmarkDataset.generate(num_incidents=30, seed=seed)
    res = run_simulation_evaluation(allocation=bases, benchmark_incidents=dataset)
    print(seed, res.mean_response_time, res.p95_critical_response_time, res.compute_fitness())
```

### 5. Uruchomienie testów jednostkowych
```bash
pytest tests/ -v
```

---

## Kontrakty plików JSON (Konfiguracja Plug-and-Play)

Wszystkie parametry symulacji są odseparowane od logiki silnika w plikach JSON w katalogu `config/`. Dzięki temu podmiana danych syntetycznych na dane empiryczne GOPR lub zmiana scenariusza eksperymentu sprowadza się do edycji/podmiany JSON-a bez modyfikacji kodu Pythona.

### 1. Główna konfiguracja symulacji: `config/simulation_config.json`
Wczytywana przez `SimulationConfig.load_default()` lub `SimulationConfig.from_json("sciezka.json")` z modułu `src/core/config.py`.

| Sekcja JSON | Klucze i typy | Reguły walidacji / uwagi |
|---|---|---|
| `metadata` | `version: str`, `region: str`, `data_source: str`, `description: str` | Informacyjne metadane scenariusza / źródła danych. |
| `paths` | `candidate_bases: str`, `terrain_graph_pkl: str`, `terrain_graph_graphml: str`, `use_terrain_graph: bool` | Ścieżki względne są rozwiązywane względem katalogu głównego projektu. |
| `arrival_process` | `type: "poisson_nhpp" \| "constant"`, `start_hour: float`, `peak_start: float`, `peak_end: float`, `peak_mean_min: float`, `off_peak_mean_min: float`, `constant_interval_min: float` | `start_hour ∈ [0, 24)`, `peak_start/peak_end ∈ [0, 24]`, średnie i interwał `> 0`. |
| `incident_types[]` | Lista obiektów: `name: str`, `category_code: str`, `priority: "LOW"\|"MEDIUM"\|"HIGH"\|"CRITICAL"`, `weight: float`, `required_rescuers: int`, `duration_triangular_min: [min, mode, max]`, `report_delay_triangular_min: [min, mode, max] \| null`, `description: str` | Lista niepusta, suma `weight > 0`, `required_rescuers >= 1`, rozkład trójkątny musi spełniać `0 <= min <= mode <= max`. Pole `report_delay_triangular_min` (np. dla `SEARCH`) zasila `Incident.report_delay_min`. |
| `spatial` | `trail_node_weights: dict[str, float]`, `search_node_weights: dict[str, float]`, `terrain_hotspots: { background_trail_probability: float, trail_incidents: Hotspot[], search_lkp: Hotspot[] }` | `background_trail_probability ∈ [0, 1]`. Każdy `Hotspot`: `{ name: str, lat: float, lon: float, weight: float >= 0, radius_m: float >= 0 }`. |
| `weather_profiles` + `default_weather_profile` | Słownik nazw profili (`default`, `summer`, `summer_rain`, `winter`, `winter_blizzard`) → `{ rain_mm_h, snow_cm, wind_kmh, visibility_m }` (`float`) | `default_weather_profile` musi istnieć jako klucz w `weather_profiles`. `get_weather()` zwraca kopię `WeatherConditions`. |
| `patrol_profiles` + `default_patrol_profile` | Słownik nazw profili (`solo_legacy`, `gopr_pairs`, `gopr_standard`, `gopr_standard_quads`) → `{ min_patrol_size: int, search_team_size: int \| null, stretcher_team_size: int \| null, allow_solo_departure: bool, prefer_same_base: bool, sync_group_departure: bool, sync_group_speed: bool, disable_quads: bool }` | `default_patrol_profile` musi istnieć w `patrol_profiles`; `min_patrol_size >= 1`, a rozmiary `search_team_size` i `stretcher_team_size` (jeśli nie `null`) nie mogą być mniejsze niż `min_patrol_size`. Profil `gopr_standard_quads` odblokowuje taktykę „Park & Hike” z `quad_capacity=2`. |
| `staffing` | `max_active_bases: int`, `budget: { professionals, volunteers, quads }`, `speeds: { professional_speed_factor, volunteer_speed_factor, quad_speed_factor }`, `status_quo_allocation`, `status_quo_quads_allocation` | `max_active_bases >= 1`, liczby w `budget >= 0`, prędkości `> 0`. Metoda `validate_staffing_against_budget(bases)` sprawdza budżet globalny oraz ograniczenia każdej bazy. |
| `search` | `day_detection_radius_m`, `unresponsive_day_radius_m`, `fog_detection_radius_m`, `flashlight_night_radius_m`, `flashlight_pod_bonus`, `visibility_threshold_m`, `base_pod`, `poa_num_samples`, `poa_seed_offset`, `max_search_steps` | Parametry detekcji i poszukiwań WiSAR (`SearchConfig` / `SearchManager`): promienie `> 0`, `base_pod ∈ [0, 1]`, `poa_num_samples >= 1`, `max_search_steps >= 1`. |
| `dispatch` | `first_responder_min_eta_gain_min: float`, `enforce_energy_threshold: bool`, `enforce_equipment_check: bool` | Parametry `DispatchEligibilityConfig` (przekierowanie patrolu ze szlaku jako `FIRST_RESPONDER` oraz kontrola glikogenu i sprzętu). |
| `simulation` | `default_seed: int`, `default_num_incidents: int`, `tail_buffer_min: float`, `fitness_w_critical: float`, `unresolved_penalty: float` | `default_num_incidents >= 1`, pozostałe wartości `>= 0`. |

Przykład użycia `SimulationConfig` w Pythonie:
```python
from src.core import SimulationConfig
from src.metrics.simulation_runner import BenchmarkDataset, run_simulation_evaluation

cfg = SimulationConfig.load_default()  # lub SimulationConfig.from_json("config/moje_dane_gopr.json")
dataset = BenchmarkDataset.generate(num_incidents=30, seed=42, config=cfg)
bases = cfg.build_status_quo_bases()

res = run_simulation_evaluation(
    allocation=bases,
    benchmark_incidents=dataset,
    config=cfg,
    weather_profile="winter",
    patrol_profile="gopr_standard",
)
print(res.summary_dict())
```

### 2. Katalog lokalizacji kandydujących baz: `config/candidate_bases.json`
Wczytywany przez `RescueBaseCatalog.load_default()` / `RescueBaseCatalog.from_json(path)` z modułu `src/core/base.py`.

```json
{
  "metadata": { "region": "...", "crs_wgs84": "EPSG:4326", "crs_metric": "EPSG:2180" },
  "candidate_bases": [
    {
      "base_id": "Schronisko_Turbacz",
      "name": "Schronisko PTTK Turbacz",
      "lat": 49.5428,
      "lon": 20.1116,
      "elevation_m": 1283.0,
      "is_current_gopr_base": true,
      "allow_volunteers": false,
      "allow_quads": true,
      "has_ambulance_access": false,
      "max_staff": 6,
      "max_quads": 2,
      "fixed_cost": 15.0,
      "stretchers": 3,
      "aed_units": 2,
      "description": "..."
    }
  ]
}
```
* **Wymagane pola bazy:** `base_id`, `lat`, `lon` (pozostałe mają wartości domyślne w `RescueBase.from_dict()`).
* **Ograniczenia pod optymalizator:** `allow_volunteers` (wyłącza ochotników na szczytach), `allow_quads`, `max_staff`, `max_quads`, `fixed_cost`, `has_ambulance_access`. Współrzędne `x_metric`/`y_metric` (EPSG:2180) i `node_id` są wyliczane automatycznie przy wczytaniu i przypięciu do grafu (`snap_all_to_graph`).

### 3. Zapisywany zbiór benchmarkowy wypadków (`BenchmarkDataset`)
Eksportowany i wczytywany przez `BenchmarkDataset.save_to_json(path)` / `BenchmarkDataset.load_from_json(path)` (`src/metrics/simulation_runner.py`):

```json
{
  "seed": 42,
  "metadata": { "num_incidents": 100, "seed": 42, "start_hour": 8.0, "total_span_minutes": 9540.5 },
  "incidents": [
    {
      "incident_id": "BENCH_001",
      "target_node": "Schronisko_Turbacz",
      "priority": 3,
      "required_rescuers": 2,
      "rescue_duration": 31.4,
      "created_at": 45.2,
      "incident_type": "MAJOR_TRAUMA",
      "description": "...",
      "report_delay_min": 0.0
    }
  ]
}
```
*(Priorytety liczbowe: `1=LOW`, `2=MEDIUM`, `3=HIGH`, `4=CRITICAL`.)*

### 4. Wynik optymalizatora baz (`optimized_bases.json` → `experiments/run_experiments.py`)
`JsonAllocationProvider` (używany przez `--optimized-bases`) akceptuje dowolny z 3 formatów:
```json
{
  "Schronisko_Turbacz": {"professionals": 4, "volunteers": 0, "quads": 0},
  "Kowaniec_NowyTarg": {"professionals": 1, "volunteers": 3, "quads": 0},
  "Lubomierz_Rzeki": {"professionals": 1, "volunteers": 3, "quads": 0}
}
```
*(równoważnie: obiekt opakowany w `{"allocation": {...}, "metadata": {...}}` albo lista `[b.to_dict() for b in best_bases]`.)*

Uruchomienie kampanii eksperymentalnej Monte Carlo (tabele JSON/CSV + wykresy PNG 300 DPI):
```bash
# Szybki przebieg na lekkim grafie (3 replikacje po 15 wypadków):
python experiments/run_experiments.py --light-graph --replications 3 --incidents 15

# Pełna kampania na grafie DEM .pkl z wynikiem optymalizatora:
python experiments/run_experiments.py --replications 30 --incidents 50 --optimized-bases results/optimized_bases.json
```

---

## Moduł Topografii, Siatki Terenu 3D i Szlaków Turystycznych

Wszystkie narzędzia związane z pozyskiwaniem danych, budową siatki terenu, integracją szlaków oraz wizualizacją 3D znajdują się wyłącznie w podkatalogach katalogu `data/`:

```text
               Krok 1                                    Krok 2                                     Krok 3
┌──────────────────────────────────────┐     ┌────────────────────────────────────┐     ┌────────────────────────────────────────┐
│ data/downloaders/                    │     │ data/mappers/                      │     │ data/visualizers/                      │
│ - download_terrain_data.py (NMT/DEM) │     │ build_terrain_graph.py             │     │ visualize_terrain_3d.py                │
│ - download_trails_data.py  (Szlaki)  │     │                                    │     │                                        │
│                                      │     │ - Wczytuje DEM JSON i szlaki       │     │ - Wczytuje GraphML (OFFLINE)           │
│ - Granice z OSM (GeoJSON)            │────>│ - Buduje graf 2D/3D (8 kierunków)  │────>│ - Interaktywny model WebGL 3D (HTML)   │
│ - Siatka w układzie PUWG 1992        │     │ - Rzutuje szlaki na siatkę terenu  │     │ - Podświetlenie szlaków na CZERWONO    │
│ - Rzędne DEM (Copernicus 30m)        │     │ - Liczy wagi Toblera + opór terenu │     │ - Swobodny obrót 360°, zoom, wireframe │
│ - Szlaki i drogi leśne z OSM         │     │ - Zapisuje .graphml                │     │                                        │
└──────────────────────────────────────┘     └────────────────────────────────────┘     └────────────────────────────────────────┘
```

---

### Instrukcja uruchomienia krok po kroku

#### Krok 0. (Zalecany) Błyskawiczny satelitarny raster DEM (`data/downloaders/download_dem_raster.py`)
Pobiera publiczne kafelki numerycznego modelu terenu **Copernicus DEM 30m (GLO-30)** z rejestru AWS Open Data / ESA, łączy je i przycina do terenu Gorców jako plik `data/geo/gorce_dem.tif`.
* **Koniec z limitami HTTP 429**: Pobranie kafelków GeoTIFF zajmuje ~5-10 sekund (brak jakichkolwiek limitów zapytań).
* **Błyskawiczne próbkowanie**: Program do budowy siatki terenu automatycznie wykrywa `data/geo/gorce_dem.tif` i próbkuje nawet **95 000 punktów wysokościowych w ułamku sekundy** całkowicie offline za pomocą biblioteki `rasterio`.

```bash
# Jednorazowe pobranie rastra satelitarnego dla całych Gorców:
python data/downloaders/download_dem_raster.py
```

#### 1a. Pobieranie siatki wysokościowej terenu (`data/downloaders/download_terrain_data.py`)
Generuje regularną siatkę punktów dla **całego rejonu operacyjnego GOPR w Gorcach** (od Rabki po Krościenko i od Mszany po Nowy Targ) oraz przypisuje rzędne wysokościowe z modelu satelitarnego Copernicus DEM 30m (`data/geo/gorce_dem.tif`).

```bash
# Domyślne pobranie całego terenu operacyjnego GOPR (siatka co 100 m):
python data/downloaders/download_terrain_data.py --step 100

# Opcja lżejszej siatki (np. co 200 m dla szybszego przetestowania):
python data/downloaders/download_terrain_data.py --step 200
```

#### 1b. Pobieranie szlaków turystycznych i dróg leśnych (`data/downloaders/download_trails_data.py`)
Pobiera rzeczywistą sieć szlaków turystycznych (pieszych, górskich i dróg leśnych) z bazy OpenStreetMap (OSM) i transformuje je do układu metrycznego EPSG:2180.

```bash
# Pobranie szlaków dla profilu Gorców (do pliku data/geo/gorce_trails.geojson):
python data/downloaders/download_trails_data.py
```

#### 1c. Pobieranie sieci rzecznej, potoków, zbiorników wodnych i mostów (`data/downloaders/download_water_data.py`)
Pobiera z OpenStreetMap rzeki (`waterway=river/canal`), potoki górskie (`waterway=stream/brook/ditch/drain`), zbiorniki wodne (`natural=water`) oraz mosty i brody (`bridge=*`, `ford=yes`) i zapisuje w układzie metrycznym `EPSG:2180` jako `data/geo/gorce_water.geojson`.

```bash
python data/downloaders/download_water_data.py
```

#### 1d. Pobieranie satelitarnego pokrycia terenu ESA WorldCover 10m (`data/downloaders/download_landcover_raster.py`)
Pobiera wycinek mapy zalesienia i pokrycia terenu ESA WorldCover 10m jako `data/geo/gorce_worldcover.tif`.

```bash
python data/downloaders/download_landcover_raster.py
```

#### 2. Budowa grafu rzeźby terenu, szlaków i sieci hydrograficznej (`data/mappers/build_terrain_graph.py`)
Działa **w 100% offline**. Wczytuje punkty siatki `data/geo/terrain_points.json`, szlaki `data/geo/gorce_trails.geojson`, wody `data/geo/gorce_water.geojson` oraz pokrycie terenu `data/geo/gorce_worldcover.tif` i buduje **wielowarstwowy graf topograficzny** zapisywany do `data/graphs/gorce_terrain_grid.pkl` (oraz opcjonalnie `data/graphs/gorce_terrain_grid.graphml`):
1. **Warstwa terenu (`node_type="terrain"`, `edge_type="terrain"`):** regularna siatka punktów o 8-kierunkowym sąsiedztwie z oporem pozaszlakowym (`4.0x`).
2. **Warstwa szlaków (`node_type="trail"`, `edge_type="trail"`):** punkty szlaków są dodawane do grafu **na ich dokładnych oryginalnych współrzędnych** (z ciągłą interpolacją dwuliniową wysokości z rastra `gorce_dem.tif` lub IDW) i łączone wzdłuż przebiegu szlaku (`on_path=True`, opór `1.0x`). Odizolowane fragmenty ścieżek wewnątrz mapy niepołączone z główną siecią szlaków są automatycznie odfiltrowywane (zachowywana jest główna sieć oraz szlaki brzegowe o długości $\ge 500\text{ m}$; można to wyłączyć flagą `--keep-isolated-trails`).
3. **Warstwa hydrograficzna i mostowa (`node_type="water"` / `"bridge"`):**
   * **Potoki (`water_type="stream"`, `edge_type="stream"`):** dodawane na oryginalnych współrzędnych jako przechodnie cieki (`is_stream=True`) z gęstymi łącznikami do $k=4$ najbliższych węzłów siatki po obu stronach. Krawędzie terenowe przecinające potok są usuwane, dzięki czemu każde przekroczenie potoku poza szlakiem przechodzi przez węzeł potoku.
   * **Rzeki i zbiorniki (`water_type="river"` / `"water_body"`):** dodawane na oryginalnych współrzędnych (bez łączników z siatką). Krawędzie ruchu przecinające rzeki i zbiorniki są fizycznie usuwane z grafu — przejście przez rzekę jest możliwe wyłącznie po szlakach oraz mostach/brodach (`edge_type="bridge"`).
4. **Łączniki (`edge_type="connector"`):** łączą punkty szlaków, potoków i przyczółki mostów z najbliższymi węzłami siatki terenu (bez przekraczania rzek).

Dla każdego węzła i krawędzi wyliczane są atrybuty fizyczne oraz hydrograficzne:
* `distance_2d` [m], `elevation_change` [m], `distance_3d` [m], `slope_degrees` [°]
* `on_path` – flaga logiczna (czy odcinek biegnie po szlaku / moście)
* `edge_type` – typ krawędzi (`"terrain"`, `"trail"`, `"stream"`, `"river"`, `"water_body"`, `"bridge"`, `"connector"`)
* `eta_roughness` – współczynnik szorstkości/oporu podłoża (używany m.in. w modelu energetycznym Pandolfa)
* `edge_time_constant_min` – prekomputowana stała czasowa krawędzi [min] wg modelu Lorentza (**Campbell & Sullivan**), wykorzystywana bezpośrednio przez `TerrainRoutingService`
* `is_stream` – flaga logiczna oznaczająca odcinek/węzeł wzdłuż potoku
* `near_water` – bezpośrednie sąsiedztwo cieku ($d \le 50\text{ m}$)
* `water_proximity` – ciągła bliskość wody w $[0.0, 1.0]$ od prostopadłej odległości $d$: $1.0$ dla $d \le 50\text{ m}$, $\exp(-(d-50)/100)$ dla $50\text{ m} < d \le 250\text{ m}$, $0.0$ dla $d > 250\text{ m}$

```bash
# Domyślna budowa ze szlakami i siecią wodną:
python data/mappers/build_terrain_graph.py

# Opcjonalne parametry (domyślne uproszczenie: szlaki 15 m, wody 25 m):
python data/mappers/build_terrain_graph.py --trail-connect-k 4 --water-connect-k 4 --trail-simplify 15.0 --water-simplify 25.0
```

#### 3. Wizualizacja i eksploracja 3D ze szlakami i wodami (`data/visualizers/visualize_terrain_3d.py`)
Działa **w 100% offline**. Wczytuje wygenerowany graf `data/graphs/gorce_terrain_grid.graphml` (lub `.pkl`) i tworzy **interaktywny model 3D WebGL (`data/visualizations/gorce_terrain_3d.html`)**:
* **Szlaki i mosty na czerwono**: Oryginalne węzły i odcinki szlaków są wyraźnie wyróżnione **czerwonym kolorem** nad rzeźbą terenu.
* **Rzeki, zbiorniki i potoki na niebiesko**: Nieprzekraczalne rzeki i zbiorniki renderowane są w głębokim błękicie, a potoki górskie w jasnym błękicie (z osobnym przełącznikiem w panelu UI).
* **Podgląd łączników**: Przycisk w panelu pozwala włączyć podgląd bursztynowych krawędzi łączących szlaki i potoki z siatką terenu.
* Samodzielny plik HTML do otwarcia w dowolnej przeglądarce internetowej (Chrome, Edge, Firefox).
* Umożliwia swobodny obrót myszką 360°, płynny zoom rolką, przesuwanie kamery oraz przełączanie siatki krawędzi (Wireframe), linii szlaków, węzłów szlaków oraz łączników.
* Zawiera zwijany panel informacyjny z parametrami terenu i statystykami wszystkich warstw grafu.

```bash
# Generuje interaktywny model HTML:
python data/visualizers/visualize_terrain_3d.py
```

---

## Struktura Katalogów Projektu

```text
Agentowa_symulacja_akcji_ratunkowych/
├── config/                      # Pliki konfiguracyjne symulacji (JSON)
│   ├── candidate_bases.json     # Katalog 14 lokalizacji kandydujących baz GOPR w Gorcach
│   └── simulation_config.json   # Centralna konfiguracja symulacji (NHPP, Triage, pogoda, patrole, budżet)
├── data/                        # Wszystkie dane GIS, grafy, wizualizacje oraz narzędzia przetwarzania terenu
│   ├── geo/                     # Surowe i przetworzone dane geograficzne (NMT, pokrycie terenu, wektory OSM)
│   │   ├── gorce_dem.tif              # Sklejony i przycięty satelitarny raster GeoTIFF (Copernicus DEM 30m)
│   │   ├── gorce_worldcover.tif       # Satelitarna mapa zalesienia i pokrycia terenu (ESA WorldCover 10m)
│   │   ├── terrain_points.json        # Punkty siatki terenu z rzędnymi (x, y, z)
│   │   ├── gopr_boundary.geojson      # Granice obszaru operacyjnego GOPR
│   │   ├── gorce_trails.geojson       # Geometrie szlaków turystycznych i ścieżek górskich z OSM
│   │   ├── gorce_water.geojson        # Rzeki, potoki górskie, zbiorniki wodne i mosty/brody z OSM
│   │   └── cache_tiles/               # Lokalna pamięć podręczna pobranych kafelków GeoTIFF
│   ├── graphs/                  # Zbudowane grafy topograficzne terenu
│   │   ├── gorce_terrain_grid.pkl     # Szybki binarny graf topograficzny terenu (pickle)
│   │   └── gorce_terrain_grid.graphml # Eksport grafu topograficznego w formacie XML GraphML
│   ├── visualizations/          # Wygenerowane interaktywne mapy i wizualizacje HTML
│   │   ├── gorce_terrain_3d.html      # Interaktywny model 3D WebGL ze szlakami i siecią wodną
│   │   └── gorce_rescue_map.html      # Interaktywna mapa topograficzna akcji ratunkowych (Leaflet)
│   ├── benchmarks/              # Wzorcowe zbiory testowe zdarzeń ratunkowych
│   │   └── benchmark_100_incidents.json # Zbiór benchmarkowy 100 wypadków
│   ├── downloaders/             # Narzędzia pobierania danych (Program 1)
│   │   ├── download_dem_raster.py       # Pobieracz satelitarnego rastra GeoTIFF (Copernicus DEM)
│   │   ├── download_landcover_raster.py # Pobieracz rastra pokrycia terenu (ESA WorldCover 10m)
│   │   ├── terrain_downloader.py        # Klasa TerrainDownloader
│   │   ├── download_terrain_data.py     # Skrypt CLI siatki wysokościowej terenu
│   │   ├── download_trails_data.py      # Skrypt CLI pobierania szlaków turystycznych z OSM
│   │   └── download_water_data.py       # Skrypt CLI pobierania sieci wodnej i mostów z OSM
│   ├── mappers/                 # Narzędzia budowy grafu (Program 2)
│   │   ├── terrain_mapper.py          # Klasa TerrainGraphMapper (siatka + szlaki + wody + Campbell-Sullivan)
│   │   └── build_terrain_graph.py     # Skrypt CLI budowy grafu (.pkl oraz .graphml)
│   └── visualizers/             # Narzędzia wizualizacji 3D (Program 3)
│       ├── terrain_visualizer.py      # Moduł renderujący Three.js (szlaki podświetlone na czerwono)
│       └── visualize_terrain_3d.py    # Skrypt uruchomieniowy CLI wizualizacji 3D
├── experiments/                 # Kampania eksperymentalna Monte Carlo (framework, raportowanie PNG/CSV/JSON, CLI)
├── notebooks/                   # Notatniki Jupyter (.ipynb)
├── src/                         # Moduły symulacji
│   ├── core/                    # Silnik DES + ABM w SimPy (config, patrole, bazy RescueBase, ratownicy, dyspozytor, incydenty, generator stochastyczny)
│   ├── routing/                 # Warstwa trasowania ratowników i zaginionego (szlaki Gorców, DEM, LPB)
│   ├── sar/                     # Poszukiwania Search & Rescue (LostPerson, SearchManager)
│   └── metrics/                 # Ewaluator symulacji, BenchmarkDataset i metryki (simulation_runner.py)
├── tests/                       # Testy jednostkowe (pytest)
├── run_simulation.py            # Główny punkt wejścia (szlaki Gorców / --mock)
├── run_gorce_trails_simulation.py # Scenariusz na szlakach Gorców z generowaniem mapy HTML
├── environment.yml              # Konfiguracja środowiska Conda
└── README.md                    # Dokumentacja projektu
```
