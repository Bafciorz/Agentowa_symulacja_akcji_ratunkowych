# Taktyki poszukiwawcze w górskim ratownictwie (GOPR / WiSAR) — opracowanie badawcze dla symulatora w Gorcach

**Data opracowania:** 2026-12-10  
**Kontekst projektowy:** Agentowa symulacja górskich akcji ratowniczych w Pasmie Gorców (obszar działania **Grupy Podhalańskiej GOPR**), na siatce DEM `100 m` z warstwą szlaków, potoków, rzek i mostów (`data/mappers/terrain_mapper.py`) oraz symulatorem zachowania zaginionego `LPBLostPersonSimulator` (`src/routing/rescuee/lpb_simulator.py`).  
**Punkt odniesienia:** Zadania Wiktora Bukowskiego w [PLAN_DOMKNIECIA_2_TYGODNIE.md](PLAN_DOMKNIECIA_2_TYGODNIE.md) (moduł `src/sar/search_tactics.py`, `SearchManager`, integracja z `RescuerState.SEARCHING`).

---

## 1. Jak faktycznie wyglądają poszukiwania w górach (praktyka GOPR i standardy WiSAR)

Współczesne poszukiwania w terenie górskim i leśnym (WiSAR — *Wilderness Search and Rescue*) nie polegają na losowym przeczesywaniu lasu ani na natychmiastowym ustawianiu wielkiej tyraliery. Zarówno w polskiej praktyce **GOPR** (w tym pionierskich metodykach **Grupy Podhalańskiej GOPR**), jak i w międzynarodowych standardach **NASAR / NSARC** oraz pracach **Roberta J. Koestera** (twórcy bazy **ISRID** i książki *Lost Person Behavior*), akcja przebiega fazowo — od szybkich zadań odruchowych i ograniczenia ucieczki, przez sprawdzenie korytarzy o najwyższym prawdopodobieństwie, po metodyczne przeszukanie sektorów.

### 1.1. Fazy akcji i zadania odruchowe (*Reflex Tasks*)

Po przyjęciu zgłoszenia planista poszukiwań (szef sztabu / koordynator) realizuje sekwencję działań:

1. **Ustalenie i zabezpieczenie IPP / LKP / PLS** (*Initial Planning Point* / *Last Known Position* / *Point Last Seen*) oraz szybki wywiad profilujący zaginionego (kategoria wg ISRID: turysta, grzybiarz, biegacz, dziecko, osoba z demencją; ekwipunek, latarka, stan zdrowia, czas od zaginięcia).
2. **Izolacja obszaru (*Containment / Confinement*):** natychmiastowe zablokowanie lub patrolowanie obwodu (drogi, przełęcze, skrzyżowania szlaków, wyloty dolin, mosty), *sign cutting* (szukanie śladów na liniach kontrolnych), żeby osoba mobilna nie opuściła strefy niezauważona lub by wykryć kierunek jej wyjścia.
3. **Przyciąganie i przeszukanie dźwiękowe (*Attraction / Sound Sweep*):** w pierwszych godzinach akcji (gdy istnieje wysoka szansa, że zaginiony jest przytomny i responsywny) zespoły stosują skoordynowane nawoływania, gwizdki lub sygnały świetlne. W literaturze NASAR/Koestera podkreśla się, że *Sound Sweep* drastycznie rozszerza zasięg detekcji dwustronnej względem samego wzroku, szczególnie w gęstym lesie i nocą.
4. **Szybkie przeszukanie korytarzy wysokiego prawdopodobieństwa (*Hasty Search* / *SPD*):** wysłanie pierwszych mobilnych zespołów po szlakach, drogach leśnych, grzbietach, ciekach wodnych i do punktów atrakcyjnych/niebezpiecznych.
5. **Podział obszaru na strefy i sektory + przeszukanie systematyczne (*STP* / *Type II Sweep*):** wydzielenie mniejszych sektorów opartych o **naturalne granice terenowe** (potoki, drogi, grzbiety, linie lasu) i przydzielenie ich 3-osobowym zespołom z rejestracją śladu GPS w systemach GIS (w Polsce m.in. **SIRON**, **SZK Jaśmin**).
6. **Dynamiczna aktualizacja mapy prawdopodobieństwa (Bayes) i kolejne okresy operacyjne:** po powrocie patrolu bez znalezienia ślad GPS jest zgrywany w sztabie, ocenia się faktyczne pokrycie / $\text{POD}$, obniża prawdopodobieństwo ($\text{POA}$) sprawdzonego sektora i przesuwa wysiłek na kolejne obszary.

### 1.2. Model Koła Rowerowego Koestera (*Bicycle Wheel Model*)

W modelu operacyjnym spopularyzowanym przez Roberta Koestera (*Lost Person Behavior*, 2008) wczesną fazę poszukiwań mapuje się na strukturę koła rowerowego:

| Element modelu | Odpowiednik w terenie (Gorce) | Realna taktyka na starcie akcji |
| :--- | :--- | :--- |
| **Oś (*Axle*)** | Punkt **LKP / IPP** (np. schronisko, rozwidlenie szlaku) | Zabezpieczenie śladów, start psów tropiących (*trailing K9*), dokładne sprawdzenie bezpośredniego otoczenia. |
| **Piasta (*Hub*)** | Najbliższy pierścień wokół LKP (np. ~`300 m` lub kwartyl 25% ISRID) | Przeszukanie polan, szałasów, wiat, wykrotów i miejsc schronienia — szczególnie kluczowe dla osób starszych, dzieci i rannych. |
| **Szprychy (*Spokes*)** | Liniowe korytarze odchodzące od LKP: **szlaki, drogi leśne, granie, potoki i doliny (*drainages*)** | Natychmiastowe patrole *Hasty* / *SPD* z naciskiem na **punkty decyzyjne** (rozwidlenia, mostki, odejścia duktów). |
| **Obręcz (*Rim*)** | Obwód zewnętrzny (np. kwartyl 50–95% ISRID lub naturalne bariery: rzeki, drogi asfaltowe) | *Containment* — patrole na drogach i wylotach dolin, kontrola śladów na granicach zlewni. |
| **Odblaski (*Reflectors*)** | Punkty przyciągania i zagrożenia (*attractors / hazards*): szczyty, wieże widokowe, urwiska, potoki, bacówki | Celowane wysłanie szybkiego zespołu wprost do punktów, ku którym statystycznie ciąży dany profil zaginionego. |

### 1.3. Hierarchia metod terenowych: NASAR (Typ I–III) a doktryna Grupy Podhalańskiej GOPR

W ratownictwie górskim stosuje się ścisłą gradację metod — od najszybszych do najbardziej pracochłonnych:

1. **Typ I — *Hasty Search* (poszukiwanie szybkie) oraz polskie *SPD* (*Szczegółowe Przeszukanie Dróg*):**
   - Małe, szybkie patrole sprawdzają trasy o najwyższym prawdopodobieństwie (szlaki, dukty, grzbiety, brzegi potoków, punkty widokowe i miejsca niebezpieczne).
   - W Grupie Podhalańskiej GOPR opisano metodykę **SPD** (Rafał Chrustek) dedykowaną patrolom zmotoryzowanym (quad / ATV / pojazd terenowy): **2-osobowy zespół (kierowca + nawigator z GPS/GIS)** sprawdza sieć dróg i duktów w przydzielonym sektorze, traktując skrzyżowania jako punkty kontrolne i rejestrując ślad GPS do weryfikacji w sztabie.
   - Wysoka prędkość i zasięg, ale niższe $\text{POD}$ poza bezpośrednim pasem widoczności drogi (wg statystyk *Track Offset* ISRID wiele osób z demencją lub kontuzją leży zaledwie 4–15 m od drogi w krzakach).

2. **Typ II — *Sweep / Efficient Search* oraz polska *Szybka Trójka Poszukiwawcza (STP)*:**
   - **STP** to autorska metoda opracowana przez **Grupę Podhalańską GOPR** (przełom 1998/1999–2002, opisana przez Rafała Chrustka w 2015 r. oraz Tuśnia i Wolnego w *Zeszytach Naukowych SGSP* 2017), stanowiąca dziś standard GOPR, Policji, PSP i WOT.
   - **Skład:** dokładnie **3 ratowników** — **1 doświadczony nawigator** z odbiornikiem GPS (pilnuje granic sektora i rejestracji śladu) + **2 przeszukiwaczy bocznych**.
   - **Rozstaw i geometria:** ratownicy idą w linii lub lekkim wachlarzu w odstępach **10–15 m** (dostosowanych do gęstości lasu i **AMDR**), przeczesując sektor ruchem pasowym / **zygzakiem** (*boustrophedon*).
   - **Wielkość sektora:** w gęstym lesie podgórskim typowy sektor dla jednej STP to ok. **5 ha** (dla porównania: dla drona ~20 ha). Po zakończeniu sztab zgrywa ślad GPS (np. w **SIRON**) i weryfikuje realne pokrycie sektora (w badaniach praktycznych osiągające rzędu 40–83% w zależności od terenu i widoczności).
   - W ramach przeszukania Typu II stosuje się też warianty celowe:
     - ***Purposeful Wandering*** (celowe zbaczanie z prostej linii ku mikroschronieniom: skały, wykroty, gęste młodniki),
     - **Metoda Koła Wagonu / Koła Rowerowego** (promieniste sprawdzanie terenu wokół znalezionego śladu / „fanta”),
     - **Metoda Liścia** (łukowe pasy przeszukania w urozmaiconym, trudno dostępnym terenie).

3. **Typ III — *Closed / Tight Grid* (klasyczna ciasna tyraliera):**
   - Kilkunastu lub kilkudziesięciu ratowników idących w jednej linii w małych odstępach (ramię w ramię).
   - Zarówno w analizach GOPR (Chrustek 2015; Tuśnio & Wolny 2017), jak i w literaturze NASAR/Koestera klasyczna tyraliera w górach jest uznawana za **metodę ostateczności**: wymaga ogromnej liczby ludzi (niedostępnej w pierwszych godzinach), rwie szyk na stromych stokach i wiatrołomach, szybko męczy ratowników (spadek koncentracji) oraz niszczy delikatne ślady.

4. **Zasoby wspierające w realnych akcjach GOPR (kontekst dla przyszłych rozszerzeń):**
   - **Psy ratownicze (K9):** tropiące (*trailing*) od LKP oraz rewirowe (*air-scent*) przeczesujące całe sektory pod wiatr.
   - **Bezzałogowe statki powietrzne (UAV / drony):** termowizja i automatyczna detekcja ludzi na zdjęciach lotniczych — w polskich górach udokumentowana m.in. pierwszym na świecie skutecznym ratunkiem przez system **SARUAV** w akcji Bieszczadzkiej Grupy GOPR (Niedzielski i in., *Remote Sensing*, 2021).

---

## 2. Matematyczne podstawy teorii poszukiwań (Search Theory) i modeli WiSAR

Przełomem w unaukowieniu poszukiwań lądowych był raport USCG/NSARC **Coopera, Frosta i Robe'a (2003)** (*Compatibility of Land SAR Procedures with Search Theory*) oraz wydanie **Land Search and Rescue Addendum (NSARC, 2011)**, które przeniosły formalną teorię poszukiwań **Bernarda Koopmana** i **Lawrence'a Stone'a** z ratownictwa morskiego do operacji lądowych.

### 2.1. Podstawowe metryki: POA, POD i POS

- **$\text{POA}_i$ (*Probability of Area* / *Probability of Containment*):** prawdopodobieństwo, że zaginiony znajduje się w sektorze / komórce $i$. Dla kompletnego podziału przestrzeni (wraz z obszarem zewnętrznym *Rest of World*):
  $$\sum_{i} \text{POA}_i = 1$$
- **$\text{POD}_i$ (*Probability of Detection*):** prawdopodobieństwo wykrycia zaginionego w sektorze/komórce $i$ podczas danego przeszukania, **pod warunkiem**, że tam przebywa.
- **$\text{POS}_i$ (*Probability of Success*):** łączne prawdopodobieństwo odnalezienia w danym zadaniu:
  $$\text{POS}_i = \text{POA}_i \cdot \text{POD}_i$$

### 2.2. Szerokość pasa przeszukania ($W$), AMDR ($R_d$), pokrycie ($C$) i wzór Koopmana

Raporty **Coopera, Frosta i Robe'a (2003)** oraz **NSARC (2011)** wykazały, że subiektywne szacowanie $\text{POD}$ „na oko” przez dowódców zespołów terenowych jest silnie obciążone błędem. Zamiast zgadywać, teoria poszukiwań wiąże $\text{POD}$ z obiektywnym pokryciem terenu $C$:

$$C = \frac{W \cdot L}{A}, \qquad \text{POD} = 1 - e^{-C}$$

gdzie:
- $W$ — **efektywna szerokość pasa przeszukania** (*Effective Sweep Width*, ESW) w metrach,
- $L$ — łączna długość trasy przebytej przez wszystkich ratowników (lub $N \cdot v \cdot t$),
- $A$ — powierzchnia przeszukiwanego sektora/komórki [$\text{m}^2$].

Ponieważ pełne eksperymenty kalibracji $W$ są trudne w trakcie realnej akcji, **Koester, Chiacchia, Twardy, Cooper, Frost i Robe (2014)** (*Wilderness & Environmental Medicine*) na podstawie **10 terenowych eksperymentów detekcji w Ameryce Północnej** wykazali silną korelację ($R^2 = 0{,}827$) między szybkim terenowym pomiarem **zasięgu detekcji $R_d$ (AMDR — *Average Maximum Detection Range*)** a efektywną szerokością pasa $W$:

| Klasa widoczności celu (ubiór / kontrast / gęstość lasu) | Zależność empiryczna (Koester et al., 2014) | Dopasowanie $R^2$ |
| :--- | :--- | :---: |
| Średnio dla wszystkich prób | $W \approx 1{,}645 \cdot R_d$ | $0{,}827$ |
| **Wysoka widoczność** (np. jaskrawa kurtka, otwarty teren) | $W \approx 1{,}773 \cdot R_d$ | $0{,}867$ |
| **Średnia widoczność** | $W \approx 1{,}556 \cdot R_d$ | $0{,}560$ |
| **Niska widoczność** (np. ciemny ubiór, gęsty podszyt, leżący poszkodowany) | $W \approx 1{,}135 \cdot R_d$ | $0{,}319$ |

*(W tradycyjnej praktyce terenowej NASAR stosuje się ponadto regułę **Critical Separation** — rozstaw sąsiednich ratowników w linii równy ok. $2 \cdot R_d$ — jako szybkie przybliżenie w terenie).*

### 2.3. Poprawna aktualizacja bayesowska POA po nieudanym przeszukaniu (*Shifting POA*)

Gdy zespół sprawdził sektor/węzeł $j$ z efektywnym $\text{POD}_j$ i **nie znalazł zaginionego** (zdarzenie $D'$), zgodnie z twierdzeniem Bayesa (Frost 1999; Cooper, Frost & Robe 2003; Bourgault et al. 2003) prawdopodobieństwo obecności w $j$ spada, a w pozostałych nieprzeszukanych miejscach $i \neq j$ proporcjonalnie rośnie tak, aby suma nadal wynosiła $1$:

$$\text{POA}^{\text{new}}_j = \frac{\text{POA}^{\text{old}}_j \cdot (1 - \text{POD}_j)}{1 - \text{POA}^{\text{old}}_j \cdot \text{POD}_j}$$

$$\text{POA}^{\text{new}}_i = \frac{\text{POA}^{\text{old}}_i}{1 - \text{POA}^{\text{old}}_j \cdot \text{POD}_j} \qquad \text{dla } i \neq j$$

> **Ważna uwaga implementacyjna względem [PLAN_DOMKNIECIA_2_TYGODNIE.md](PLAN_DOMKNIECIA_2_TYGODNIE.md):**  
> W planie podano skrócony zapis $\text{POA}_{\text{new}} = \text{POA}_{\text{old}} \cdot (1 - \text{POD})$. Jest to **licznik** reguły Bayesa (rozkład nieznormalizowany). Do samego rankingu „który węzeł ma teraz najwyższe POA” wystarczy aktualizacja samego licznika, jednak dla poprawnej interpretacji probabilistycznej, liczenia skumulowanego $\text{POS}_{\text{cum}}$ oraz spójnego sterowania wieloma patrolami należy **renormalizować** mapę przez $Z = 1 - \text{POA}_j \cdot \text{POD}_j$ (lub w przypadku równoczesnej obserwacji wszystkich węzłów w promieniu $R_{\text{detect}}$: $p_k \leftarrow p_k (1 - \text{POD}_k)$, a następnie $p_i \leftarrow p_i / \sum_m p_m$).

Jeśli zaginiony **nadal porusza się** w trakcie poszukiwań (`is_mobile == True`), zgodnie z ramą **Stone'a (1975/2004)** i **Bourgaulta, Furukawy i Durrant-Whyte'a (2003)** mapa prawdopodobieństwa powinna działać jako rekurencyjny filtr bayesowski z dwoma krokami:
1. **Predykcja (*Prediction*):** okresowe przesunięcie/rozmycie masy POA na sąsiadów zgodnie z modelem ruchu LPB.
2. **Aktualizacja (*Update*):** zredukowanie POA w komórkach objętych negatywną obserwacją patrolu.

### 2.4. Jak buduje się początkową mapę POA i planuje trasy wieloagentowe w literaturze

W literaturze naukowej widać wyraźną ewolucję od prostych heurystyk ku symulacjom terenowo-agentowym:

1. **Konsensus ekspercki (*Mattson Consensus*, lata 70.):** grupa planistów rozdziela pulę 100 punktów między sektory, a średnia wyznacza początkowe $\text{POA}$.
2. **Pierścienie statystyczne ISRID (Koester 2008):** koncentryczne kwartyle odległości (25%, 50%, 75%, 95%) od IPP w funkcji kategorii zaginionego i ekoregionu (góry vs nizinny).
3. **Modele kosztów przejścia i cech terenu (Lin & Goodrich 2010; Doherty et al. 2014; Sava et al. 2016):** wykazano (m.in. na 11 latach danych z Parku Narodowego Yosemite w *Applied Geography*, 2014 oraz w benchmarku *MapScore* / *Transactions in GIS*, 2016), że czyste koła euklidesowe zawodzą w stromych górach; uwzględnienie **spadków terenu, szlaków, barier grzbietowych i zlewni potoków** istotnie poprawia precyzję mapy POA.
4. **Symulacje Monte Carlo ABM (Mohibullah & Julier 2013; Hashimoto, Heintzman, Koester & Abaid 2022, *Scientific Reports*):** uruchamianie setek/tysięcy trajektorii agenta ze zmiennym stanem wewnętrznym (zmęczenie, strategie reorientacji: szlak, ciek wodny, punkt widokowy, postój) generuje asymetryczną mapę gęstości POA dopasowaną dokładnie do lokalnej topografii.
5. **Optymalne planowanie tras poszukiwawczych (Stone 1975; Bourgault et al. 2003; Lin & Goodrich 2009):** zamiast ślepego losowania sąsiada planowanie maksymalizuje skumulowane prawdopodobieństwo wykrycia $P_d(t)$ albo minimalizuje **MTTD** (*Mean Time To Detection*). W systemach wieloagentowych kluczowa jest **decentralizowana lub współdzielona koordynacja** (wspólna mapa POA + unikanie dublowania ścieżek przez różne zespoły).

---

## 3. Przełożenie badań na nasz projekt w Gorcach (konkretne zalecenia architektoniczne)

Poniżej zestawiono założenia z [PLAN_DOMKNIECIA_2_TYGODNIE.md](PLAN_DOMKNIECIA_2_TYGODNIE.md) z faktami z badań GOPR/WiSAR oraz realnymi możliwościami naszego grafu w `data/mappers/terrain_mapper.py` (gdzie krawędzie mają już `edge_type` $\in \{\text{"terrain"}, \text{"trail"}, \text{"stream"}, \text{"river"}, \text{"water\_body"}, \text{"bridge"}, \text{"connector"}\}$, `on_path`, `is_stream`, `near_water`, `water_proximity`, `edge_time_constant_min`).

### 3.1. Kluczowe różnice między skalą terenu a uproszczeniami planu (na co uważać)

1. **Skala oczka siatki (`100 m × 100 m = 1 ha`) vs realny zasięg detekcji i STP:**
   - W gęstym gorczańskim lesie rzeczywiste wizualne $R_d$ (AMDR) dla nieprzytomnego/leżącego poszkodowanego wynosi typowo **10–40 m** (stąd rozstaw ratowników w STP to **10–15 m**), podczas gdy `250 m` w naszym `SearchConfig` odpowiada raczej **terenowi otwartemu / polanom** albo **efektywnemu zasięgowi dźwiękowemu (*Sound Sweep*)** dla przytomnego zaginionego.
   - **Rekomendacja do modelu:** uzależnić efektywne `POD` (i opcjonalnie zasięg) od **taktyki i stanu zaginionego**:
     - *Hasty / SPD*: wysoka prędkość poruszania się po szlaku, ale niższe $\text{POD}$ dla osób poza szlakiem / w gęstym lesie (wyższe dla osoby responsywnej przez *Sound Sweep*, niższe dla `IMMOBILIZED` / `SEVERE` poza drogą).
     - *STP / Sector Sweep*: niższa prędkość lub dodatkowy czas dokładnego czesania komórki `1 ha` (sektor 5 ha $\approx$ 5 węzłów siatki), ale wyraźnie wyższe pokrycie $C$ i $\text{POD} = 1 - e^{-C}$.
2. **Sektory nie powinny być wyłącznie sztywnym krzyżem N/E/S/W:**
   - W realnym GOPR granice sektorów wynikają z **naturalnych barier** (potoki, rzeki, szlaki, granie) i kwartyli odległości wokół LKP. Na grafie `100 m` praktycznym i czystym kompromisem jest podział na **pierścienie odległości od LKP** (np. Hub `0–400 m`, Ring 1 `400–1000 m`, Ring 2 `1000–2000 m`) i **niepokrywające się wycinki kątowe** (przydzielane kolejnym patrolom), ale z priorytetem węzłów w tej samej zlewni i poruszaniem się systematycznym (ciągły marsz po nieodwiedzonych węzłach sektora, a nie przypadkowe skoki).
3. **Wykorzystanie pełnej hydrografii z `terrain_mapper.py`:**
   - Ponieważ w `terrain_mapper.py` krawędzie przecinające potoki zostały usunięte (a przeprawy to `edge_type == "bridge"`), taktyka wodna (`DrainageSearchTactic`) powinna szukać dojścia po `near_water == True` / `water_proximity > 0` oraz krawędziach `is_stream == True`, a taktyka *Hasty / Containment* powinna priorytetyzować skrzyżowania szlaków (`on_path == True`) i **mosty (`edge_type == "bridge"`)**.
4. **Spójność z `LPBLostPersonSimulator`:**
   - Mamy już gotowy, szybki generator trajektorii Monte Carlo (`LPBLostPersonSimulator.predict_final_location`). Wygenerowanie początkowej mapy `POA` przez np. `N = 100–300` losowań z `LPBLostPersonSimulator` dla profilu zaginionego i `report_delay_min` jest **dokładnie tym samym podejściem**, które w *Scientific Reports* (Hashimoto et al., 2022) i *CMOT* (Lin & Goodrich, 2010) uznano za state-of-the-art — zamiast zgadywać mapę POA ręcznie, buduje ją model zachowania zaginionego na tej samej siatce Gorców!

### 3.2. Rekomendowany zestaw taktyk (`AbstractSearchTactic`) — porównanie

| Taktyka (klasa) | Odpowiednik GOPR / WiSAR | Zalecany patrol | Cel i logika ruchu na grafie | Siła i ograniczenia |
| :--- | :--- | :--- | :--- | :--- |
| **A. `TrailHastySearchTactic`** | **Hasty Search (Typ I)** + **SPD** (Chrustek) + *Spokes / Containment* Koestera | 1. patrol (dwójka piesza lub quad po `on_path`) | Szybkie sprawdzenie głównych szlaków (`on_path=True`), **rozwidleń (stopień $\ge 3$)**, schronisk/szczytów oraz mostów (`edge_type="bridge"`) odchodzących od LKP; opcjonalnie zasięg *Sound Sweep* dla przytomnego. | Błyskawicznie znajduje turystów na szlakach (*Route Travelers*, *Trail Runners*); słabe $\text{POD}$ dla osób głęboko poza szlakiem lub nieprzytomnych. |
| **B. `DrainageSearchTactic`** | **Drainage / Stream Corridor Search** (Koester *Spokes* wodne) | 2. patrol (dwójka lub trójka STP) | Zejście z LKP po spadku (`elevation_change < 0`) do najbliższego cieku (`is_stream` / `near_water` / `water_proximity > 0`), a następnie liniowe czesanie w dół doliny wzdłuż korytarza potoku. | Bardzo wysoka skuteczność dla zmęczonych/kontuzjowanych turystów i dzieci schodzących do wody; omija osoby, które zostały na grani (*View Enhancing* / *Staying Put* przy LKP). |
| **C. `SectorSweepTactic`** | **Szybka Trójka Poszukiwawcza (STP)** / **Type II Sweep** + *Hub & Rings* Koestera | Kolejne patrole (optymalnie 3-osobowe STP) | Podział otoczenia LKP na rozłączne sektory (pierścienie `0–500 m`, `500–1000 m`, `1000–2000 m` + wycinki kątowe/zlewnie). Systematyczne czesanie nieodwiedzonych węzłów sektora (z wyższym pokryciem $C$ i wyższym $\text{POD} = 1 - e^{-C}$, kosztem wolniejszego tempa). | Gwarantuje brak dublowania między zespołami i wysokie $\text{POD}$ dla nieprzytomnych/ukrytych osób w lesie; najwolniejsze pokrycie na $\text{km}^2$. |
| **D. `BayesianPOASearchTactic`** | **Optimal Bayesian Search** (Stone / Frost / Bourgault / Lin & Goodrich) | Dowolny patrol po fazie *Hasty* lub w trybie pełnego wsparcia GIS/SIRON | Inicjalizacja mapy $\text{POA}_0$ przez Monte Carlo z `LPBLostPersonSimulator`. Wybór celu o najwyższym $\frac{\text{POA}(v)\cdot\text{POD}(v)}{t_{\text{dojścia}} + t_{\text{przeszukania}}}$. Po pustym sprawdzeniu pełna aktualizacja bayesowska z normalizacją na współdzielonej mapie incydentu (z blokadą dublowania celów innych patroli). | Matematycznie najbliższe minimalizacji **MTTD**; naturalnie łączy wiedzę o profilu zaginionego, spadkach, szlakach i potokach; wymaga wspólnego stanu mapy POA między patrolami. |

### 3.3. Realistyczny schemat orkiestracji wielu grup w `Rescuer._mission_lifecycle()`

Aby zachować zgodność z prawdziwymi procedurami Grupy Podhalańskiej GOPR i modelem koła rowerowego Koestera:
1. **Patrol #1 (natychmiastowy / *Reflex*):** otrzymuje `TrailHastySearchTactic` (sprawdza piastę przy LKP i główne szprychy szlakowe / mosty). Po sprawdzeniu głównych odnóg w promieniu np. `1.5–2 km` **automatycznie przechodzi** do `BayesianPOASearchTactic` lub nieprzeszukanych sektorów STP (w realnych akcjach zespół po wykonaniu szybkiego rozpoznania nie wraca bezczynnie do bazy, tylko dostaje kolejny sektor!).
2. **Patrol #2:** otrzymuje `DrainageSearchTactic` (schodzi z LKP do potoków i czesze dolinę w dół).
3. **Patrol #3 i kolejne (w szczególności 3-osobowe STP):** dostają rozłączne sektory `SectorSweepTactic` albo pracują wspólnie na znormalizowanej mapie `BayesianPOASearchTactic` z rezerwacją celów (każdy patrol deklaruje bieżący sektor/węzeł docelowy, aby uniknąć nakładania się tras).
4. **Wspólny stan na `Incident`:** obiekt incydentu `SEARCH` powinien trzymać współdzielony kontekst poszukiwań (`visited_nodes`, `claimed_targets`, `poa_map`, `assigned_tactics`, `found_event`), a w chwili wykrycia przez dowolną grupę wszystkie pozostałe zespoły na tym samym incydencie przerywają `SEARCHING` i albo wspierają transport/nosze (`ON_SCENE`), albo wracają do dyspozycji dyspozytora.

---

## 4. Bibliografia — znalezione artykuły, raporty i źródła

### A. Polskie publikacje naukowe i opracowania metodyczne (GOPR / SAR)

1. **Chrustek, R. (2015).** *Poszukiwania osób zaginionych: Szybka trójka poszukiwawcza — metoda szczegółowego przeszukania terenu.* **ArcanaGIS / GIS Trendy**, nr 2, s. 33–37. *(Opracowanie ratownika i instruktora Grupy Podhalańskiej GOPR dotyczące metodyki STP oraz zastosowań GIS w poszukiwaniach górskich).*
2. **Tuśnio, N., & Wolny, P. (2017).** *Nowoczesne narzędzia i sprzęt wykorzystywane do poszukiwań osób zaginionych.* **Zeszyty Naukowe Szkoły Głównej Służby Pożarniczej (SGSP)**, nr 61(2). *(Przegląd polskich taktyk poszukiwawczych, w tym opracowanych w Grupie Podhalańskiej GOPR: Szybkiej Trójki Poszukiwawczej STP — rozstaw 10–15 m, nawigacja GPS, ruch zygzakiem — oraz metody SPD: Szczegółowego Przeszukania Dróg).*
3. **Jurecka, M., & Niedzielski, T.** *Poszukiwanie osób zaginionych w terenach otwartych. Przegląd stosowanych metod.* **Rozprawy Naukowe Instytutu Geografii i Rozwoju Regionalnego Uniwersytetu Wrocławskiego**, nr 47. *(Monografia przeglądowa dotycząca metodyki WiSAR, profilowania zachowań osób zaginionych, metod planistycznych POA/POD i narzędzi GIS).*
4. **Niedzielski, T., Jurecka, M., Miziński, B., Pawul, W., & Motyl, T. (2021).** *First Successful Rescue of a Lost Person Using the Human Detection System: A Case Study from Beskid Niski (SE Poland).* **Remote Sensing** (MDPI), 2021. *(Studium przypadku realnej akcji GOPR w Beskidzie Niskim z użyciem dronów i systemu detekcji ludzi SARUAV przy poszukiwaniu osoby z chorobą Alzheimera).*
5. **Materiały operacyjne i szkoleniowe polskich grup poszukiwawczych (GOPR / GPR Myślenice / SIRON / Przegląd Pożarniczy / Policja / WOT):** opisy podziału terenu na strefy i sektory (typowe sektory leśne ~5 ha dla STP i do ~20 ha dla UAV), metod *Szybka Trójka Poszukiwawcza (STP)*, *SPD*, *Koła Wagonu*, *Metody Liścia*, *Tyraliery* oraz koordynacji śladów GPS w czasie rzeczywistym w systemie **SIRON** (m.in. portale `poszukiwania.org`, `gprmyslenice.pl`, `ppoz.pl`, `zeszytynaukowe-sgsp.pl`).

### B. Międzynarodowe fundamenty teorii poszukiwań i standardy operacyjne WiSAR

6. **Stone, L. D. (1975; wyd. 2: 2004).** *Theory of Optimal Search.* Academic Press / INFORMS. *(Klasyczna monografia z badań operacyjnych dotycząca optymalnej alokacji wysiłku poszukiwawczego dla celów stacjonarnych i ruchomych na bazie rozkładu prawdopodobieństwa i wzoru Koopmana).*
7. **Frost, J. R. (1999–2000).** *Principles of Search Theory (Parts I–IV).* **Response! The Journal of the National Association for Search and Rescue (NASAR)**. *(Przystępna synteza teorii poszukiwań dla SAR: definicje POA, POD, POS, aktualizacja bayesowska „shifting POA” oraz optymalna alokacja zasobów).*
8. **Cooper, D. C., Frost, J. R., & Robe, R. Q. (2003).** *Compatibility of Land SAR Procedures with Search Theory.* Raport przygotowany dla **U.S. Coast Guard / National Search and Rescue Committee (NSARC)** (Potomac Management Group, 177 s.). *(Przełomowa ocena zgodności lądowych taktyk SAR z formalną teorią poszukiwań; wykazanie błędów subiektywnego szacowania POD i niekompatybilnych procedur).*
9. **Koester, R. J., Cooper, D. C., & Frost, J. R. (2004).** *Sweep Width Estimation for Ground Search and Rescue.* **U.S. Coast Guard Research and Development Center / Virginia Department of Emergency Management**. *(Przeniesienie efektywnej szerokości pasa przeszukania $W$, pokrycia $C$ i obiektywnego obliczania POD do lądowego SAR).*
10. **Koester, R. J. (2008).** *Lost Person Behavior: A Search and Rescue Guide on Where to Look — for Land, Air and Water.* dbS Productions LLC (na bazie bazy **ISRID**). *(Fundamentalne źródło statystyk zachowań zaginionych, kwartyli odległości, Track Offset, zadań odruchowych i Modelu Koła Rowerowego — Bicycle Wheel Model).*
11. **National Search and Rescue Committee — NSARC (2011).** *Land Search and Rescue Addendum to the National Search and Rescue Supplement (Version 1.0).* U.S. Coast Guard / NSARC. *(Oficjalna doktryna standaryzująca użycie wzoru Koopmana $\text{POD} = 1 - e^{-C}$, efektywnej szerokości pasa $W$ i formalnego planowania sektorowego w poszukiwaniach lądowych).*
12. **Koester, R. J., Chiacchia, K. B., Twardy, C. R., Cooper, D. C., Frost, J. R., & Robe, R. Q. (2014).** *Use of the Visual Range of Detection to Estimate Effective Sweep Width for Land Search and Rescue Based On 10 Detection Experiments in North America.* **Wilderness & Environmental Medicine**, 2014. *(Empiryczne współczynniki przeliczania zasięgu detekcji $R_d$ / AMDR na szerokość pasa $W$: $1{,}773$ / $1{,}556$ / $1{,}135 \cdot R_d$).*

### C. Artykuły naukowe o modelowaniu agentowym (ABM), mapach POA i planowaniu tras WiSAR

13. **Bourgault, F., Furukawa, T., & Durrant-Whyte, H. F. (2003).** *Optimal Search for a Lost Target in a Bayesian World* oraz *Coordinated Decentralized Search for a Lost Target in a Bayesian World.* **IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)** (Australian Centre for Field Robotics). *(Rekurencyjne filtrowanie bayesowskie mapy PDF dla celu stacjonarnego i ruchomego, maksymalizacja skumulowanego $P_d$, minimalizacja MTTD oraz zdecentralizowana koordynacja wielu agentów bez dublowania tras).*
14. **Lin, L., & Goodrich, M. A. (2009).** *UAV Intelligent Path Planning for Wilderness Search and Rescue.* **IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)**. *(Algorytmy planowania ścieżek przeszukania na mapach prawdopodobieństwa POA w warunkach ograniczonego budżetu czasu).*
15. **Lin, L., & Goodrich, M. A. (2010).** *A Bayesian Approach to Modeling Lost Person Behaviors Based on Terrain Features in Wilderness Search and Rescue.* **Computational and Mathematical Organization Theory**, Vol. 16(3), pp. 300–323. *(Bayesowskie modelowanie ruchu zaginionego na podstawie nachylenia, pokrycia terenu, szlaków i hydrografii w celu generowania dokładniejszych map POA).*
16. **Mohibullah, W., & Julier, S. J. (2011; 2013).** *Stigmergic Search for a Lost Target in Wilderness* (**Sensor Signal Processing for Defence — SSPD**, 2011) oraz *Developing an Agent Model of a Missing Person in the Wilderness* (**IEEE International Conference on Systems, Man, and Cybernetics — SMC**, 2013). *(Modelowanie agentowe zaginionych ze zmiennym stanem wewnętrznym — zmęczenie, panika, strategie reorientacji — oraz stygmergiczne/kooperacyjne przeszukiwanie).*
17. **Doherty, P. J., Guo, Q., Doke, J., & Ferguson, D. (2014).** *An analysis of probability of area techniques for missing persons in Yosemite National Park.* **Applied Geography**, 2014. *(Porównanie na 11 latach danych górskich modeli pierścieni euklidesowych i modeli kosztów przejścia uwzględniających topografię oraz szlaki).*
18. **Sava, E., Twardy, C., Koester, R., & Sonwalkar, M. (2016).** *Evaluating lost person behavior models.* **Transactions in GIS**, Vol. 20(1), pp. 38–53. *(Ocena skuteczności modeli map POA na historycznych danych ISRID za pomocą platformy MapScore — przewaga modeli terenowo-zlewniowych nad czystymi okręgami).*
19. **Hashimoto, A., Heintzman, L., Koester, R., & Abaid, N. (2022).** *An agent-based model reveals lost person behavior based on data from wilderness search and rescue.* **Scientific Reports**, kwiecień 2022. *(Współczesny model ABM walidowany na danych ISRID, generujący przez symulacje Monte Carlo realistyczne, asymetryczne mapy prawdopodobieństwa na podstawie strategii reorientacji w terenie).*
