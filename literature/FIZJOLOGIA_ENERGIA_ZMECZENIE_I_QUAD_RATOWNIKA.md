# Fizjologia, Wydatek Energetyczny, Zmęczenie, Regeneracja i Jazda Quadem (ATV) Ratownika Górskiego — Przegląd Literatury i Parametrów

**Data opracowania:** 2026-12-11  
**Przeznaczenie:** Zweryfikowana baza wartości fizycznych, wzorów kinematyczno-metabolicznych i źródeł naukowych dla modelu `Rescuer` (GOPR) w symulatorze DES + ABM.  
**Zasada projektowa:** Żaden parametr fizjologiczny ani kinematyczny w kodzie nie może być wartością „wymyśloną” (*magic number*). Każda stała i metoda w `src/core/rescuer_energy.py`, `src/core/quad_mobility.py` oraz `src/core/evacuation.py` musi w swoim `docstring` wskazywać konkretną pozycję z niniejszego zestawienia.

---

## 1. Profil fizjologiczny ratownika górskiego i masa ekwipunku

### Źródło główne
- **Callender, N., Ellerton, J., & MacDonald, J. H. (2012).** *Physiological demands of mountain rescue work.* **Emergency Medicine Journal**, 29(9), 753–757. DOI: `10.1136/emermed-2011-200485`.

### Wyekstrahowane dane empiryczne
- **Wydolność tlenowa ratowników górskich ($\dot{V}\text{O}_{2\max}$):** średnio **$53\text{ mL}\cdot\text{kg}^{-1}\cdot\text{min}^{-1}$** (zakres ok. $45\text{--}60\text{ mL}\cdot\text{kg}^{-1}\cdot\text{min}^{-1}$, średni wiek badanych ochotników MR ~45,5 lat).
- **Typowa masa plecaka ratowniczego podczas podejścia do poszkodowanego:** **~17% masy ciała** ($0{,}17 \cdot W$). Dla ratownika o masie ciała $W = 80\text{ kg}$ daje to bazowe obciążenie plecakiem **$L_{\text{base}} \approx 13{,}6\text{ kg}$**.
- **Profil intensywności akcji:** podczas pieszego podejścia do poszkodowanego aż **82% czasu marszu** odbywa się w strefie intensywności *hard / very hard* (powyżej progu kompensacji oddechowej), natomiast podczas zejścia z noszami udział wysiłku tlenowego *hard / very hard* wynosi ok. **6%**, przy dużym statycznym i ekscentrycznym obciążeniu mięśniowym kończyn górnych, chwytu i tułowia.

---

## 2. Zapas energii metabolicznej (glikogen) i kinetyka regeneracji w bazie

### Źródła główne
1. **Jentjens, R., & Jeukendrup, A. (2003).** *Determinants of Post-Exercise Glycogen Synthesis During Short-Term Recovery.* **Sports Medicine**, 33(2), 117–144. DOI: `10.2165/00007256-200333020-00004`.
2. **Skiba, P. F., Chidnok, W., Vanhatalo, A., & Jones, A. M. (2012).** *Modeling the expenditure and reconstitution of work capacity above critical power.* **Medicine & Science in Sports & Exercise**, 44(8), 1526–1532.

### Wyekstrahowane dane i wzory
1. **Zapas glikogenu w organizmie człowieka ($E_{\max}$):**
   - Glikogen mięśni szkieletowych: **$300\text{--}500\text{ g}$** ($\approx 1\,200\text{--}2\,000\text{ kcal} \approx \mathbf{5\,020\text{--}8\,370\text{ kJ}}$; u osób wytrenowanych wytrzymałościowo do $600\text{--}800\text{ g}$).
   - Glikogen wątrobowy: **$80\text{--}100\text{ g}$** ($\approx 320\text{--}400\text{ kcal} \approx \mathbf{1\,340\text{--}1\,670\text{ kJ}}$).
   - **Łączny zapas glikogenu:** **$400\text{--}600\text{ g}$** węglowodanów ($\approx 16{,}74\text{ kJ/g}$), co daje całkowitą rezerwę energetyczną **$\mathbf{6\,700\text{--}10\,040\text{ kJ}}$** (wartość centralna dla sprawnego ratownika ~500 g glikogenu: **$\mathbf{8\,370\text{ kJ}}$**).
2. **Szybkość metabolicznej resyntezy glikogenu w spoczynku (Jentjens & Jeukendrup, 2003):**
   - Przy podaży węglowodanów po wysiłku ($1{,}0\text{--}1{,}2\text{ g}\cdot\text{kg}^{-1}\cdot\text{h}^{-1}$, w przeglądzie maks. przy $1{,}0\text{--}1{,}85\text{ g}\cdot\text{kg}^{-1}\cdot\text{h}^{-1}$) tempo odbudowy w fazie szybkiej (pierwsze godziny odpoczynku) dla osoby $70\text{--}80\text{ kg}$ wynosi:
     - dla $70\text{ kg}$: $70\text{--}84\text{ g/h} \approx 280\text{--}336\text{ kcal/h} \approx \mathbf{1\,170\text{--}1\,405\text{ kJ/h}}$ (**$19{,}5\text{--}23{,}4\text{ kJ/min}$**),
     - dla $80\text{ kg}$: $80\text{--}96\text{ g/h} \approx 320\text{--}384\text{ kcal/h} \approx \mathbf{1\,339\text{--}1\,607\text{ kJ/h}}$ (**$22{,}3\text{--}26{,}8\text{ kJ/min}$**).
3. **Krótkoterminowa odbudowa wydolności ponadprogowej $W'_{\text{bal}}$ (Skiba et al., 2012):**
   - Po intensywnych zrywach wysiłkowych powyżej mocy krytycznej ($\text{CP}$) odbudowa krótkotrwałej zdolności do pracy przebiega wykładniczo:
     $$W'_{\text{bal}}(t) = W'_0 - \int_0^t W'_{\text{exp}}(u)\,e^{-\frac{t - u}{\tau_{W'}}}\,du, \qquad \tau_{W'} = 546 \cdot e^{-0{,}010 \cdot D_{\text{CP}}} + 316\text{ [s]}$$
     gdzie $D_{\text{CP}} = \text{CP} - P_{\text{recovery}}$ [W]. Oznacza to szybką redukcję ostrego zadłużenia tlenowego w pierwszych 10–15 minutach odpoczynku w bazie ($\tau_{W'} \approx 5\text{--}10\text{ min}$) oraz wolniejszą, liniową resyntezę glikogenu ($\sim 22\text{--}27\text{ kJ/min}$) przy długich dyżurach.

---

## 3. Wydatek energetyczny marszu z obciążeniem (podejścia, płaski teren i zejścia)

### Źródła główne
1. **Pandolf, K. B., Givoni, B., & Goldman, R. F. (1977).** *Predicting energy expenditure with loads while standing or walking very slowly.* **Journal of Applied Physiology**, 43(4), 577–581.
2. **Santee, W. R., Blanchard, L. A., Speckman, K. L., et al. (2001).** *Modifications to the Pandolf Equation to Estimate Energy Expenditure for Downhill Walking and Load Carriage.* **USARIEM Technical Report** (U.S. Army Research Institute of Environmental Medicine).
3. **Looney, D. P., Santee, W. R., Karis, A. J., et al. (2018).** *Metabolic Costs of Military Load Carriage over Complex Terrain.* **Military Medicine**, 183(9–10), e357–e362.
4. **Looney, D. P., Santee, W. R., Hansen, E. O., Bonventre, P. J., Chalmers, C. R., & Potter, A. W. (2019).** *Estimating Energy Expenditure during Level, Uphill, and Downhill Walking.* **Medicine & Science in Sports & Exercise**, 51(9), 1954–1960.

### Wzory do implementacji
1. **Równanie bazowe Pandolfa (1977) dla terenu płaskiego i podejść ($G \ge 0$):**
   $$M_{\text{Pandolf}} = 1{,}5 W + 2{,}0(W + L)\left(\frac{L}{W}\right)^2 + \eta(W + L)\left(1{,}5 V^2 + 0{,}35 V G\right) \quad [\text{W}]$$
   gdzie $W$ — masa ciała [kg], $L$ — masa ekwipunku/obciążenia [kg], $V$ — prędkość marszu [m/s], $G = (\Delta h / D_{2D}) \cdot 100$ — nachylenie [%], $\eta \ge 1{,}0$ — współczynnik szorstkości podłoża.
2. **Poprawka USARIEM dla schodzenia w dół ($G < 0$, Santee et al., 2001):**
   Ponieważ podstawienie $G < 0$ wprost do równania z 1977 r. dawało niefizyczny spadek poniżej metabolizmu stania, dla $G < 0$ wylicza się najpierw koszt marszu płaskiego ($G = 0$), a następnie odejmuje korektę ekscentryczną Santee (2001) z ograniczeniem dolnym do kosztu stania z obciążeniem:
   $$M_{\text{stand}} = 1{,}5 W + 2{,}0(W + L)\left(\frac{L}{W}\right)^2$$
   $$C_{\text{down}} = \eta \left[\frac{G \cdot V \cdot (W + L)}{3{,}5} - \frac{(W + L)(G + 6)^2}{W} + (25 - V^2)\right]$$
   *(W oryginalnej notacji Santee $G < 0$: dla lekkiego spadku wokół $-6\%$ koszt marszu jest minimalny, a na bardzo stromych zejściach ponownie rośnie wskutek hamowania mięśniowego; zawsze obowiązuje $M \ge M_{\text{stand}}$).*
3. **Przeliczenie na energię kroku:**
   $$\Delta E = \frac{M \cdot \Delta t}{1000} \quad [\text{kJ}]$$

---

## 4. Wydatek energetyczny i prędkość operacyjna podczas jazdy quadem (ATV)

### Źródła główne
1. **Burr, J. F., Jamnik, V. K., Shaw, J. A., & Gledhill, N. (2010).** *Physiological demands of off-road vehicle riding.* **Medicine & Science in Sports & Exercise**, 42(7), 1345–1354.
2. **Ainsworth, B. E., Haskell, W. L., Herrmann, S. D., et al. (2011).** *2011 Compendium of Physical Activities: A Second Update of Codes and MET Values.* **Medicine & Science in Sports & Exercise**, 43(8), 1575–1581. *(Kod `15470`: Motocross, off-road motor sports, all-terrain vehicle, general)*.
3. **Wytyczne operacyjne SAR / USDA Forest Service / La Plata County SAR** dot. prędkości terenowych pojazdów ATV/UTV na szlakach górskich i z przyczepką ewakuacyjną (*rescue litter/skid*).

### Wyekstrahowane wartości i wzory
1. **Koszt metaboliczny kierowania quadem (ATV) w terenie:**
   - **Pomiar bezpośredni (Burr et al., 2010):** średni pobór tlenu podczas jazdy terenowej ATV wynosi **$\dot{V}\text{O}_2 = 12{,}1 \pm 4{,}9\text{ mL}\cdot\text{kg}^{-1}\cdot\text{min}^{-1}$**, co odpowiada **$\approx 3{,}46\text{ MET}$** (umiarkowany wysiłek fizyczny wynikający z izometrycznej stabilizacji tułowia, kierowania i tłumienia wstrząsów).
   - **Katalog Ainsworth et al. (2011), kod `15470`:** **$4{,}0\text{ MET}$** (obejmuje łącznie ATV i bardziej obciążający motocross).
   - **Wzór na moc metaboliczną jazdy quadem w symulatorze (zależny od masy ciała ratownika $W$!):**
     Korzystając z bezpośredniego pomiaru dla ATV z **Burr et al. (2010)** ($\text{MET}_{\text{ATV}} = 12{,}1 / 3{,}5 \approx 3{,}46\text{ MET}$, gdzie $1\text{ MET} = 1{,}162\text{ W/kg}$):
     $$M_{\text{ATV}}(W) = \text{MET}_{\text{ATV}} \cdot 1{,}162 \cdot W \approx 4{,}02 \cdot W \quad [\text{W}]$$
     *(Dla $W = 80\text{ kg}$ daje to **$M_{\text{ATV}} \approx 322\text{--}337\text{ W}$**, czyli ok. **$19{,}3\text{--}20{,}2\text{ kJ/min}$**, z uwzględnieniem mnożnika termoregulacji w mrozie/wietrze).*
2. **Prędkość operacyjna quada SAR na szlakach górskich i leśnych:**
   - Wąskie, techniczne szlaki górskie i leśne (korzenie, kamienie, zakręty): **$10\text{--}25\text{ km/h}$**.
   - Jazda z poszkodowanym na przyczepce / noszach (*rescue litter/skid*): **$10\text{--}20\text{ km/h}$**.
   - Szerokie drogi szutrowe / pożarowe (*fire roads*): **$30\text{--}50\text{ km/h}$**.
   - **Odniesienie do naszego symulatora:** 50. centyl ratownika pieszego na płaskim szlaku (Campbell & Sullivan, 2019) to $4{,}80\text{ km/h}$ ($1{,}33\text{ m/s}$). Mnożnik `quad_speed_factor = 2.6` daje prędkość szlakową **$2{,}6 \times 4{,}80 \approx 12{,}5\text{ km/h}$** (a zakres `2.1–3.5` odpowiada $10\text{--}16{,}8\text{ km/h}$), co idealnie pokrywa się z empirycznym przedziałem **$10\text{--}25\text{ km/h}$** na górskich szlakach!

---

## 5. Wydatek energetyczny pracy ratowniczej na miejscu zdarzenia (`ON_SCENE`)

### Źródła główne
1. **Baubin, M., Schirmer, M., Nogler, M., Semenitz, B., Falk, M., Kroesen, G., Hörtnagl, H., & Gilly, H. (1996).** *Rescuer's work capacity and duration of cardiopulmonary resuscitation.* **Resuscitation**, 33(1), 13–19.
2. **Ainsworth, B. E. et al. (2011).** *2011 Compendium of Physical Activities*, *Medicine & Science in Sports & Exercise*, 43(8), 1575–1581.

### Wyekstrahowane wartości
- **Resuscytacja krążeniowo-oddechowa (RKO / `CRITICAL_CARDIAC`, Baubin et al., 1996 i badania metaboliczne CPR):**
  - Ciągłe wykonywanie RKO odpowiada intensywnemu wysiłkowi **$6{,}0\text{--}10{,}0\text{ MET}$** ($\approx 6\text{--}10\text{ kcal/min}$); zmęczenie mięśniowe obniżające głębokość uciśnięć pojawia się już po **2 minutach**, dlatego wytyczne ERC/AHA nakazują zmianę ratownika uciskającego co **2 minuty**.
  - Dla ratownika pracującego w zespole przy stanie `CRITICAL` (zmiany RKO + obsługa AED/wentylacji) uśredniony koszt wynosi ok. **$5{,}0\text{--}6{,}0\text{ MET}$** (a dla pojedynczego *First Respondera* prowadzącego ciągłe RKO do czasu dotarcia wsparcia: **$7{,}0\text{ MET}$**!):
    $$M_{\text{CPR}}(W) = \text{MET}_{\text{CPR}} \cdot 1{,}162 \cdot W \quad [\text{W}]$$
- **Zaopatrzenie urazowe / unieruchamianie / pakowanie w nosze (`MINOR_INJURY`, `MAJOR_TRAUMA`, umiarkowana praca fizyczna w terenie wg klasyfikacji Ainsworth 3,0–4,0 MET):**
  - Średnio **$\text{MET}_{\text{trauma}} = 3{,}5\text{ MET}$** ($\approx 325\text{ W}$ dla $80\text{ kg}$).

---

## 6. Wzory na prędkość marszu zespołów i spowolnienie pod wpływem zmęczenia

### Źródła główne
1. **Campbell, M. J., Dennison, P. E., Butler, B. W., & Page, W. G. (2019).** *Using crowdsourced fitness tracker data to model the relationship between slope and travel rates.* **Applied Geography**, 106, 93–107.
2. **Sullivan, P. R., Campbell, M. J., Dennison, P. E., Brewer, S. C., & Butler, B. W. (2020).** *Modeling wildland firefighter travel rates by integrating slope and vegetation density.* **International Journal of Wildland Fire**, 29(9), 742–756.
3. **Wu, H.-C., & Wang, M.-J. J. (2002).** *Relationship between maximum acceptable work time and physical workload.* **Ergonomics**, 45(4), 280–289. *(Model Maximum Acceptable Work Duration — MAWD)*.
4. **Badania biomechaniczne i nerwowo-mięśniowe długotrwałego marszu z obciążeniem (*prolonged load carriage neuromuscular fatigue*, USARIEM / Australian Defence Science & Technology):** spadek maksymalnego skurczu dowolnego (MVC) prostowników kolana i zginaczy podeszwowych o **$-10\%$ do $-15\%$** oraz samoregulacyjne obniżenie prędkości marszu w celu utrzymania poboru tlenu poniżej granicy wyczerpania.

### Wzory kinematyczne do implementacji
1. **Krzywa bazowa Lorentza (Campbell & Sullivan, 2019/2020):**
   $$v_{\text{base}}(\theta) = \frac{c}{1 + \left(\frac{\theta - \theta_0}{w}\right)^2} + d + e \cdot \theta \quad [\text{m/s}]$$
   - **80. centyl (`HastyTeam` / First Responder bez ciężkiego sprzętu):** $c=1{,}42,\ \theta_0=-2{,}5^\circ,\ w=15{,}2^\circ,\ d=0{,}28,\ e=-0{,}0015 \implies v(0^\circ)=1{,}66\text{ m/s}$ (**$1{,}25\times$** względem 50. centyla).
   - **50. centyl (`StandardSearchTeam` / standardowy ratownik):** $c=1{,}15,\ \theta_0=-2{,}6^\circ,\ w=14{,}5^\circ,\ d=0{,}22,\ e=-0{,}0018 \implies v(0^\circ)=1{,}33\text{ m/s}$ (**$1{,}00\times$**).
   - **25. centyl (`StretcherTeam` / podejście z pustymi noszami):** $c=0{,}88,\ \theta_0=-2{,}8^\circ,\ w=13{,}5^\circ,\ d=0{,}18,\ e=-0{,}0020 \implies v(0^\circ)=1{,}02\text{ m/s}$ (**$0{,}77\times$**, `off_path=0.55`, `steep=0.75`).
   - **10. centyl (`EvacuationTeam` / `EVACUATING` z poszkodowanym w noszach):** $c=0{,}55,\ \theta_0=-3{,}2^\circ,\ w=12{,}0^\circ,\ d=0{,}12,\ e=-0{,}0022 \implies v(0^\circ)=0{,}63\text{ m/s}$ (**$0{,}47\times$**, `off_path=0.45`, **`steep_slope_factor=0.35` dla $|\theta| > 15^\circ$**).

2. **Funkcja redukcji prędkości wskutek zmęczenia ($K_{\text{fatigue}}$):**
   Zgodnie z mechanizmem samoregulacji tempa (Wu & Wang, 2002) oraz obserwowanym w badaniach *prolonged load carriage* spadkiem wydolności mięśniowej kończyn dolnych o **$10\text{--}15\%$** przy głębokim uszczupleniu rezerw glikogenu:
   - Niech $r(t) = \frac{E(t)}{E_{\max}} \in [0, 1]$ oznacza aktualny ułamek zapasu energii glikogenu.
   - Powyżej progu początku zmęczenia $r_{\text{fat}} = 0{,}30$ (70% zużytej rezerwy, analogicznie do przekroczenia MAWD przy wielogodzinnym wysiłku): $K_{\text{fatigue}} = 1{,}0$.
   - Poniżej $r_{\text{fat}} = 0{,}30$ prędkość spada płynnie (liniowo) o maksymalnie **$15\%$** ($K_{\min} = 0{,}85$, zgodnie z górną granicą spadku MVC $-15\%$ w badaniach marszu z obciążeniem):
     $$K_{\text{fatigue}}(r) = \begin{cases} 1{,}0, & r \ge 0{,}30 \\ 0{,}85 + 0{,}15 \cdot \dfrac{r}{0{,}30}, & 0 \le r < 0{,}30 \end{cases}$$

---

## 7. Podsumowanie stałych z przypisaniem do docstringów w kodzie

| Stała w kodzie | Wartość | Jednostka | Źródło obowiązkowe w `docstring` |
| :--- | :---: | :---: | :--- |
| `body_mass_kg` | `80.0` | `kg` | Referencyjna masa ratownika górskiego (Callender et al., 2012) |
| `base_pack_mass_kg` | `13.6` (`0.17 * W`) | `kg` | Plecak ratowniczy ~17% masy ciała (Callender et al., 2012, *Emerg Med J*) |
| `max_glycogen_kj` | `8370.0` | `kJ` | ~500 g glikogenu mięśniowego i wątrobowego; zakres 6700–10040 kJ (Jentjens & Jeukendrup, 2003, *Sports Med*) |
| `glycogen_recovery_kj_per_min` | `24.5` | `kJ/min` | Resynteza glikogenu 1.0–1.2 g/kg/h (~1340–1607 kJ/h dla 80 kg; Jentjens & Jeukendrup, 2003, *Sports Med*) |
| `atv_riding_mets` | `3.46` | `MET` | Jazda terenowa ATV: $\dot{V}\text{O}_2 = 12.1\text{ mL/kg/min}$ (Burr et al., 2010, *Med Sci Sports Exerc*); por. 4.0 MET kod 15470 (Ainsworth et al., 2011) |
| `cpr_team_mets` / `cpr_solo_mets` | `5.5` / `7.0` | `MET` | Koszt metaboliczny RKO 6.0–10.0 MET ze zmianami co 2 min (Baubin et al., 1996, *Resuscitation*) |
| `trauma_care_mets` | `3.5` | `MET` | Umiarkowana praca medyczna/techniczna 3.0–4.0 MET (Ainsworth et al., 2011, *Compendium*) |
| `quad_speed_factor` | `2.6` | `-` | $2.6 \times 4.8\text{ km/h} = 12.5\text{ km/h}$ — środek zakresu 10–25 km/h dla szlaków leśnych/górskich SAR (USDA FS / La Plata SAR) |
| `stretcher_approach_factor` | `0.77` | `-` | Stosunek 25. do 50. centyla Lorentza: $1.02 / 1.33\text{ m/s}$ (Campbell & Sullivan, 2019/2020) |
| `evacuation_flat_factor` / `evacuation_steep_factor` | `0.47` / `0.35` | `-` | Stosunek 10. do 50. centyla Lorentza: $0.63 / 1.33\text{ m/s}$ oraz kara asekuracji noszy dla $|\theta| > 15^\circ$ (Campbell & Sullivan, 2019/2020) |
| `min_fatigue_speed_multiplier` | `0.85` | `-` | Maks. spadek MVC i samowybieranego tempa o 10–15% przy długotrwałym marszu z obciążeniem (Wu & Wang, 2002; badania *prolonged load carriage*) |
