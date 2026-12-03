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

Uruchamia pełny dyżur operacyjny GOPR w SimPy (niejednorodny proces Poissona, Triage, koordynacja noszowa `simpy.AllOf`, fizyka terenu Campbell–Sullivan, warunki pogodowe) oraz generuje interaktywną mapę topograficzną `gorce_rescue_map.html` do otwarcia w przeglądarce.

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
Pobiera publiczne kafelki numerycznego modelu terenu **Copernicus DEM 30m (GLO-30)** z rejestru AWS Open Data / ESA, łączy je i przycina do terenu Gorców jako plik `data/dem/gorce_dem.tif`.
* **Koniec z limitami HTTP 429**: Pobranie kafelków GeoTIFF zajmuje ~5-10 sekund (brak jakichkolwiek limitów zapytań).
* **Błyskawiczne próbkowanie**: Program do budowy siatki terenu automatycznie wykrywa `data/dem/gorce_dem.tif` i próbkuje nawet **95 000 punktów wysokościowych w ułamku sekundy** całkowicie offline za pomocą biblioteki `rasterio`.

```bash
# Jednorazowe pobranie rastra satelitarnego dla całych Gorców:
python data/downloaders/download_dem_raster.py
```

#### 1a. Pobieranie siatki wysokościowej terenu (`data/downloaders/download_terrain_data.py`)
Generuje regularną siatkę punktów dla **całego rejonu operacyjnego GOPR w Gorcach** (od Rabki po Krościenko i od Mszany po Nowy Targ) oraz przypisuje rzędne wysokościowe z modelu satelitarnego Copernicus DEM 30m (`data/dem/gorce_dem.tif`).

```bash
# Domyślne pobranie całego terenu operacyjnego GOPR (siatka co 100 m):
python data/downloaders/download_terrain_data.py --step 100

# Opcja lżejszej siatki (np. co 200 m dla szybszego przetestowania):
python data/downloaders/download_terrain_data.py --step 200
```

#### 1b. Pobieranie szlaków turystycznych i dróg leśnych (`data/downloaders/download_trails_data.py`)
Pobiera rzeczywistą sieć szlaków turystycznych (pieszych, górskich i dróg leśnych) z bazy OpenStreetMap (OSM) za pomocą biblioteki `osmnx` i transformuje je do układu metrycznego EPSG:2180.

```bash
# Pobranie szlaków dla profilu Gorców (do pliku data/trails/gorce_trails.geojson):
python data/downloaders/download_trails_data.py
```

#### 1c. Pobieranie sieci rzecznej, potoków, zbiorników wodnych i mostów (`data/downloaders/download_water_data.py`)
Pobiera z OpenStreetMap rzeki (`waterway=river/canal`), potoki górskie (`waterway=stream/brook/ditch/drain`), zbiorniki wodne (`natural=water`) oraz mosty i brody (`bridge=*`, `ford=yes`) i zapisuje w układzie metrycznym `EPSG:2180` jako `data/water/gorce_water.geojson`.

```bash
python data/downloaders/download_water_data.py
```

#### 2. Budowa grafu rzeźby terenu, szlaków i sieci hydrograficznej (`data/mappers/build_terrain_graph.py`)
Działa **w 100% offline**. Wczytuje punkty siatki `data/dem/terrain_points.json`, szlaki `data/trails/gorce_trails.geojson` oraz wody `data/water/gorce_water.geojson` i buduje **wielowarstwowy graf topograficzny**:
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
Działa **w 100% offline**. Wczytuje wygenerowany graf `data/trails/gorce_terrain_grid.graphml` i tworzy **interaktywny model 3D WebGL (`data/trails/gorce_terrain_3d.html`)**:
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
├── config/                      # Pliki konfiguracyjne symulacji (YAML / JSON)
│   └── candidate_bases.json     # Katalog 14 lokalizacji kandydujących baz GOPR w Gorcach
├── data/                        # Wszystkie dane GIS oraz narzędzia przetwarzania terenu
│   ├── dem/                     # Rzędne wysokościowe i raster
│   │   ├── gorce_dem.tif        # Sklejony i przycięty satelitarny raster GeoTIFF (Copernicus DEM 30m)
│   │   └── terrain_points.json  # Punkty terenu z rzędnymi (x, y, z)
│   ├── trails/                  # Wygenerowane grafy i wizualizacje
│   │   ├── gorce_trails.geojson       # Geometrie szlaków turystycznych i dróg leśnych z OSM
│   │   ├── gorce_terrain_grid.graphml # Graf topograficzny terenu ze szlakami i wagami Toblera
│   │   ├── gorce_terrain_3d.html      # Interaktywny model 3D WebGL z czerwonymi szlakami
│   │   └── gopr_boundary.geojson      # Granice obszaru operacyjnego GOPR
│   ├── downloaders/             # Narzędzia pobierania danych (Program 1)
│   │   ├── download_dem_raster.py     # Pobieracz satelitarnego rastra GeoTIFF (Copernicus DEM)
│   │   ├── terrain_downloader.py      # Klasa TerrainDownloader
│   │   ├── download_terrain_data.py   # Skrypt CLI siatki wysokościowej terenu
│   │   └── download_trails_data.py    # Skrypt CLI pobierania szlaków turystycznych z OSM
│   ├── mappers/                 # Narzędzia budowy grafu (Program 2)
│   │   ├── terrain_mapper.py          # Klasa TerrainGraphMapper (siatka + szlaki + Tobler)
│   │   └── build_terrain_graph.py     # Skrypt CLI budowy grafu z oporem podłoża
│   └── visualizers/             # Narzędzia wizualizacji 3D (Program 3)
│       ├── terrain_visualizer.py      # Moduł renderujący Three.js (szlaki podświetlone na czerwono)
│       └── visualize_terrain_3d.py    # Skrypt uruchomieniowy CLI wizualizacji 3D
├── notebooks/                   # Notatniki Jupyter (.ipynb)
├── src/                         # Moduły symulacji
│   ├── core/                    # Silnik DES + ABM w SimPy (bazy RescueBase, ratownicy, dyspozytor, incydenty, generator stochastyczny)
│   ├── routing/                 # Warstwa trasowania ratowników i zaginionego (szlaki Gorców, DEM, LPB)
│   ├── sar/                     # Poszukiwania Search & Rescue (LostPerson, SearchManager)
│   └── metrics/                 # Ewaluator symulacji, BenchmarkDataset i metryki (simulation_runner.py)
├── tests/                       # Testy jednostkowe (pytest)
├── run_simulation.py            # Główny punkt wejścia (szlaki Gorców / --mock)
├── run_gorce_trails_simulation.py # Scenariusz na szlakach Gorców z generowaniem mapy HTML
├── environment.yml              # Konfiguracja środowiska Conda
└── README.md                    # Dokumentacja projektu
```
