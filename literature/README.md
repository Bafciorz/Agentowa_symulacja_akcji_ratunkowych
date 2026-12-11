# Katalog Literatury Naukowej i Źródeł Empirycznych Projektu

Ten folder gromadzi zweryfikowane artykuły naukowe, raporty techniczne oraz wyekstrahowane z nich wzory i stałe wykorzystywane w symulacji akcji ratunkowych GOPR w Pasmie Gorców.

> **Zasada implementacyjna projektu:**  
> Żadna stała fizyczna, metaboliczna, kinematyczna ani behawioralna w kodzie nie jest wartością wymyśloną (*magic number*). Każda klasa, pole konfiguracyjne i funkcja obliczeniowa musi w swoim `docstring` podawać źródło literaturowe z poniższych opracowań.

## Spis opracowań w repozytorium

1. **[FIZJOLOGIA_ENERGIA_ZMECZENIE_I_QUAD_RATOWNIKA.md](FIZJOLOGIA_ENERGIA_ZMECZENIE_I_QUAD_RATOWNIKA.md)**
   - Profil wydolnościowy ratowników górskich i masa plecaka ~17% masy ciała (*Callender, Ellerton & MacDonald, 2012, Emergency Medicine Journal*).
   - Zapas glikogenu (`6700–10040 kJ`) i szybkość resyntezy powysiłkowej `1.0–1.2 g/kg/h` (*Jentjens & Jeukendrup, 2003, Sports Medicine*) oraz kinetyka krótkoterminowej regeneracji $W'_{\text{bal}}$ (*Skiba et al., 2012, MSSE*).
   - Równanie wydatku energetycznego marszu z obciążeniem (*Pandolf, Givoni & Goldman, 1977, J Appl Physiol*) wraz z poprawką USARIEM na schodzenie w dół (*Santee et al., 2001; Looney et al., 2018, 2019, MSSE*).
   - Koszt metaboliczny jazdy terenowej quadem / ATV: $\dot{V}\text{O}_2 = 12.1\text{ mL/kg/min} \approx 3.46\text{ MET}$ (*Burr et al., 2010, MSSE*) i kod `15470` = `4.0 MET` (*Ainsworth et al., 2011, Compendium of Physical Activities*) oraz prędkości operacyjne ATV w SAR (`10–25 km/h` na szlakach górskich).
   - Koszt metaboliczny resuscytacji RKO `6.0–10.0 MET` (*Baubin et al., 1996, Resuscitation*).
   - Krzywe prędkości zespołów 10. / 25. / 50. / 80. centyla (*Campbell et al., 2019, Applied Geography; Sullivan et al., 2020, IJWF*) oraz spadek prędkości pod wpływem zmęczenia do `-15%` (*Wu & Wang, 2002, Ergonomics*; badania *prolonged load carriage*).

2. **[../TAKTYKI_POSZUKIWAWCZE_WISAR_GOPR.md](../TAKTYKI_POSZUKIWAWCZE_WISAR_GOPR.md)** *(opracowanie główne taktyk SAR — 19 pozycji bibliograficznych)*
   - Polskie metodyki Grupy Podhalańskiej GOPR: **STP** (*Szybka Trójka Poszukiwawcza*) oraz **SPD** (*Szczegółowe Przeszukanie Dróg*) (*Chrustek, 2015, ArcanaGIS; Tuśnio & Wolny, 2017, Zeszyty Naukowe SGSP; Jurecka & Niedzielski, UWr; Niedzielski et al., 2021, Remote Sensing*).
   - Formalna teoria poszukiwań, $\text{POD} = 1 - e^{-C}$, przeliczanie $R_d$ (AMDR) na efektywną szerokość pasa $W$ i pełna aktualizacja bayesowska $\text{POA}$ (*Stone, 1975/2004; Frost, 1999; Cooper, Frost & Robe, 2003; Koester, 2004, 2008, 2014; NSARC, 2011*).
   - Wieloagentowe i terenowe planowanie poszukiwań (*Bourgault, Furukawa & Durrant-Whyte, 2003; Lin & Goodrich, 2009, 2010; Mohibullah & Julier, 2011, 2013; Doherty et al., 2014; Sava et al., 2016; Hashimoto et al., 2022, Scientific Reports*).
