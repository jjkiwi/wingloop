# Poszukiwania w prawdziwej skali: dolina w Tatrach, 1 km², dwie platformy

Dotychczasowa arena była w skali 1:50: dron niecały metr nad ziemią i
kilka metrów zasięgu. Prawdziwe poszukiwania w górach to kilometr
kwadratowy z 30–120 m wysokości, z kamerą patrzącą w dół. Pakiet
`wingloop/dronomucha/teren/` symuluje właśnie to, dla quadrocoptera i dla
samolotu.

| moduł | co robi |
| --- | --- |
| `teren.py` | dolina w metrach (siatka 2 m, 1,6 × 1,6 km): wysokość, pokrycie, temperatura w słońcu |
| `obiekty.py` | ludzie w 4 pozach, kozice, lisy, nagrzane głazy, każdy z części dla grafiki 3D i dla termowizji |
| `kamera.py` | kamera termowizyjna w dół, mieszanie wewnątrz piksela, rozmycie optyki, szum; dalmierz |
| `wykrywanie.py` | gorące plamy zmierzone w metrach, 6 liczb, ocena przez ciało grzybkowate muchy |
| `lekcje.py` | lekcje z powietrza (12–110 m) nad obszarami, których dron potem nie przeszukuje |
| `lot.py` | lot obu platform: pasy, trzymanie wysokości nad terenem, zniżanie na potwierdzenie, powrót |
| `film.py` | film z widoku trzeciej osoby z liniami zasięgu kamery i dalmierza |

```
python -m wingloop.dronomucha teren szukaj --platforma samolot --kamera t256s --wysokosc 60 --obszary 3
python -m wingloop.dronomucha teren szukaj --platforma quad --kamera t256s --wysokosc 40
python -m wingloop.dronomucha teren film --platforma samolot --plik samolot.mp4
```

## Dolina

Nie jest to pomiar prawdziwej doliny, tylko dolina zbudowana tak, jak
zbudowane są tatrzańskie (`teren.dolina`):
- U-kształtne koryto polodowcowe opadające na północ, od około 1750 do
  1550 m;
- kocioł u góry ze stawem;
- grzbiety po bokach 400–600 m nad dnem, z przełęczami i żlebami;
- szlak od schroniska dnem doliny i zakosami na przełęcz.

Pokrycie zależy od wysokości i nachylenia. Śnieg leży powyżej około 1790 m
tam, gdzie może się utrzymać. Skała jest tam, gdzie za stromo dla śniegu,
piarg pod ścianami, a niżej kosodrzewina i hale.

**Pogoda:** chłodny jesienny dzień, powietrze −2 °C, słońce nisko od
południowego wschodu.
- Śnieg nie może być cieplejszy niż 0 °C.
- Skała zwrócona do słońca jest o 15–20 K cieplejsza niż w cieniu.
- Nagrzany głaz bywa więc tak ciepły jak kurtka człowieka. To prawdziwy
  przeciwnik poszukiwań termowizją.

Dalszy krok: prawdziwy numeryczny model terenu. GUGiK udostępnia bezpłatnie
NMT z lotniczego skanowania laserowego o rozdzielczości 1 m. Kod przyjmie go
bez zmian, wystarczy podmienić `teren.z`.

## Ciała

Każdy model to zestaw części (kapsuły i elipsoidy) w metrach. Każda część
ma kolor dla grafiki 3D i temperaturę powierzchni dla termowizji.

**Człowiek** (pozy: na plecach, na boku, siedzący, stojący):

| część | temperatura powierzchni |
| --- | --- |
| twarz | do 32 °C |
| czapka | powietrze + 8 K |
| kurtka | powietrze + 9–14 K |
| spodnie | powietrze + 6–9 K |
| buty | powietrze + 3 K |

Ktoś wychłodzony od godzin jest proporcjonalnie chłodniejszy. Leżący na
śniegu może być częściowo przysypany: nogi i część ciała znikają wtedy dla
kamery.

**Kozica** w zimowej sierści: powietrze + 6–10 K. **Lis:** mały i ciepły.
**Głaz:** 0,5–2,5 m, ciemna skała nagrzana słońcem.

**Słońce na bryłach** (od tury 9). Temperatura części to temperatura jej
wierzchu. Strona zwrócona do słońca jest cieplejsza, a odwrócona chłodniejsza,
proporcjonalnie do tego, ile światła pada na powierzchnię (Lambert):
- głaz: do około 15 K na jednostkę światła w czyste popołudnie; skała
  przewodzi część ciepła na stronę cienia (`obiekty.KAMIEN_PRZEWODZI`);
- ubrania i sierść: 6 K (`obiekty.SLONCE_TKANINA`);
- twarz: wcale, bo grzeje ją krew;
- w chmurach mniej (o 80% przy pełnym zachmurzeniu).

Wcześniej głaz był w całości jednej temperatury. Przez to cecha „równość
ciepła” (tura 9) miałaby zbyt łatwe zadanie.

## Kamera i dalmierz

Piksel kamery z wysokości obejmuje kawałek ziemi. Jego wartość to średnia
temperatura wszystkiego, co w nim jest: ziemi i części ciała w takim
udziale, w jakim je pokrywają (`kamera.zdjecie`, próbkowanie co około 8 cm).
Dlatego z wysoka człowiek „rozmywa się” w tle:

| kamera, wysokość | piksel | człowiek na plecach: nadwyżka nad tłem |
| --- | --- | --- |
| T256s, 40 m | 0,16 m | około 15 K, widać kształt |
| T256s, 100 m | 0,41 m | około 5 K |
| MLX90640 55°, 60 m | 1,9 m | około 1 K, ginie w szumie |

Dalmierz patrzy wzdłuż osi kamery i sięga tyle, ile jego model w dzień:
TF02-Pro 13,5 m, TF03-100 50 m, TF03-180 100 m.

## Lot

- **Trasa samolotu biegnie wzdłuż poziomic** (`lot.poziomice`). Na jednym pasie
  ziemia pod samolotem ma stałą wysokość, więc samolot nie musi się wznosić ani
  opadać razem ze zboczem. Poziomice pochodzą z terenu wygładzonego na 40 m, bo
  samolot nie zmieści ciaśniejszych zakrętów. Ich wysokości są dobrane tak, żeby
  w poziomie pasy leżały co 70% szerokości kadru.
- **Quadrocopter lata pasami północ–południe**, co 70% szerokości kadru.
  Zaczyna od pasów najbliżej szlaku i od końca bliższego bazy.
- **Wysokość nad terenem:** platforma patrzy na mapę terenu wzdłuż drogi, którą
  naprawdę poleci, i wznosi się z wyprzedzeniem, jak terrain following w
  ArduPilocie. Nic jej nie podnosi ponad możliwości: samolot wznosi się
  najwyżej 5 m/s. Gdy na swojej drodze nie utrzyma minimalnych 25 m nad
  ziemią, najpierw krąży i nabiera wysokości. Zetknięcie z ziemią to rozbicie
  i koniec lotu.
- **Zdjęcia:** jedno na sekundę. Kandydatem jest miejsce, które mózg polubił
  na dwóch kadrach. Pojedyncze polubienie to częściej szum niż człowiek.
- **Potwierdzanie:**
  - Quadrocopter zniża się nad kandydata na 15 m i ogląda go trzy razy w
    zawisie.
  - Samolot przelatuje nad nim wzdłuż poziomicy, schodząc do 35 m. Zdjęcie
    liczy się tylko poniżej 43 m i tylko wtedy, gdy miejsce jest w kadrze.
  - Tiltrotor zatrzymuje się w powietrzu jak quad (patrz `docs/osprey.md`).
  - Kandydat, którego nie udało się obejrzeć z bliska, zostaje „do
    sprawdzenia” dla operatora, a nie odrzucony.
- **Bateria:** pasy kończą się w 80% lotu, potwierdzanie trwa do 92%, a przez
  cały lot platforma pilnuje, żeby starczyło jej na drogę do bazy.

To kinematyka bez wiatru i bez fizyki lotu. Platforma leci tam, gdzie ją
skierować, nie szybciej, niż może się obracać i wznosić.

## Wyniki

Pomiary z listopada 2026, po poprawkach z przeglądu kodu. Wcześniejsze
liczby nie są porównywalne, bo symulacja jest teraz uczciwsza:
- promienie kamery trafiają w ziemię także na stromych zboczach;
- stojący człowiek na brzegu kadru jest widziany z boku;
- „przeszukane” liczy tylko ziemię widzianą pikselem do 0,5 m;
- mózg uczył się w trzech innych dolinach i przy losowej pogodzie, od mrozu
  do łagodnego dnia, a nie w dolinie i w dniu, w którym potem szuka.

Przeszukiwana dolina jest jedna, ale rozmieszczenie ludzi, zwierząt i głazów
na każdym obszarze inne. Główne konfiguracje: 50 obszarów (81 osób),
pozostałe: 20 obszarów (35 osób). W nawiasie 95% przedział ufności. Surowe
wyniki każdego lotu są w `docs/teren_pomiary.json`.

| platforma, kamera, wysokość | znalezieni | fałszywe alarmy na lot | przeszukane | 1. znalezisko |
| --- | --- | --- | --- | --- |
| **samolot, T256s, 60 m** | **53/81 = 65%** [55–75] | 0,72 | 96% | 3,3 min |
| **samolot, 384×288, 100 m** | **51/81 = 63%** [52–73] | **0,36** | 99% | 4,3 min |
| samolot, T256s, 100 m | 16/35 = 46% [30–62] | 0,30 | 80% | 3,1 min |
| samolot, Lepton 3.5, 60 m | 18/35 = 51% [36–67] | 1,05 | 85% | 4,6 min |
| samolot, T256s, 60 m, bez potwierdzania | 28/35 = 80% [64–90] | 4,70 | 98% | 4,6 min |
| samolot, T256s, 60 m, pasy północ–południe | 11/35 = 31% [19–48] | 0,15 | 40% | 13,6 min |
| samolot, MLX90640 55°, 60 m | 0/17 | 0 | 0% | – |
| quad, T256s, 60 m | 31/81 = 38% [28–49] | **0** | 16% | 5,6 min |
| quad, T256s, 40 m | 20/81 = 25% [17–35] | **0** | 11% | 5,2 min |
| quad, 384×288, 60 m | 14/35 = 40% [26–56] | 0,25 | 15% | 5,5 min |
| quad, Lepton 3.5, 40 m | 7/35 = 20% [10–36] | 0 | 11% | 7,1 min |
| quad, MLX90640 55°, 20 m | 0/17 | 0 | 1% | – |

**Inne dni** (mózg ich nie widział: „mróz” leży w zakresie lekcji, „lato” z
16 °C i słońcem 55° nad horyzontem poza nim):

| platforma, kamera | jesień | mróz | lato |
| --- | --- | --- | --- |
| samolot, T256s, 60 m | 65%, 0,72 alarmu/lot | 57%, **0** alarmów | **34%, 2,05 alarmu/lot** |
| samolot, 384×288, 100 m | 63%, 0,36 | 60%, 0,05 | **40%, 1,95** |
| quad, T256s, 40 m | 25%, 0 | 9%, 0 | **0%**, 0,25 |

Żaden z 460 lotów nie skończył się rozbiciem, wszystkie wróciły do bazy.

**Wnioski**

1. **Samolot znajduje około dwóch trzecich zaginionych** na jednym akumulatorze
   (T256s z 60 m albo 384×288 ze 100 m). Kamera 384×288 robi to z połową
   fałszywych alarmów, bo ze 100 m widzi tyle co T256s z 60 m, a obejmuje
   szerszy pas.
2. **Pasy po poziomicach są dla samolotu konieczne.** Na pasach
   północ–południe nie nadąża za zboczem: mediana wysokości to 193 m nad
   ziemią zamiast 60 m, przeszukuje 40% obszaru i znajduje połowę mniej.
3. **Potwierdzanie z bliska zamienia 4,7 fałszywego alarmu na lot w 0,7**
   kosztem 15 punktów procentowych znalezionych. Tych kandydatów warto
   pokazywać operatorowi zamiast ich odrzucać.
4. **Quadrocopter prawie się nie myli (0 fałszywych alarmów), ale przeszukuje
   11–16% obszaru.** Dobrze sprawdza okolice szlaku i potwierdza z bliska, ale
   nie przeszuka kilometra kwadratowego.
5. **Upał to słaby punkt mózgu.** W lecie nagrzane głazy są cieplejsze od
   człowieka, fałszywe alarmy rosną do 2 na lot, a znalezionych spada o
   połowę. Lekcje z cieplejszymi dniami to następny krok.
6. **Kogo gubimy:** leżący na dnie doliny, gdy jest za mały w kadrze, i
   siedzący lub stojący, którego głowa z góry wygląda jak kozica. Stojący
   człowiek widziany z boku na brzegu kadru jest teraz łatwiejszy niż w
   poprzedniej wersji symulacji.
7. **MLX90640 z wysokości nie widzi nikogo**, nawet z 20 m.

## Nauka: ciepłe dni (listopad 2026, tura 3)

Wniosek 5 mówił, że upał to słaby punkt mózgu. Mózg uczył się dalej w trzech
krokach:

1. **Lekcje od mrozu do upału.** Dni w lekcjach losowane są teraz od −12 °C do
   +25 °C, ze słońcem od 8° do 58° nad horyzontem (wcześniej do +12 °C i 50°).
   Dzień „lato” leży więc w zakresie lekcji. Doszedł dzień testowy „upał”
   (+27 °C, słońce 60°, bezchmurnie), który leży poza nim.
2. **3000 zdjęć zamiast 1500, połowa nad pustym terenem.** Przy samym
   poszerzeniu zakresu dni mózg w locie lubił trzy razy więcej plam:
   - głównie nagrzaną słońcem ziemię;
   - samolot potwierdzał wtedy przez 9 minut zamiast 2,5;
   - w lecie przeszukiwał 72% obszaru zamiast 95%.

   Lekcje były w 3/4 zdjęciami obiektów, a lot to prawie sama pusta ziemia.
   Połowa zdjęć nad pustym terenem oduczyła go większości tych pomyłek.
   (`lekcje.NAD_OBIEKTEM`, `lekcje.UJECIA`)
3. **Drugi przedział mózgu do potwierdzania** (`wykrywanie.Mozg.z_bliska`).
   Jest uczony tylko na plamach widzianych z bliska (piksel poniżej 20 cm).
   Z bliska człowiek jest wyraźnie większy od lisa, a mózg uczony na
   wszystkich wysokościach i dniach ważył to za słabo. W teście z bliska:
   - lisy uznawane za człowieka: 46% → 22%;
   - ludzie uznawani: bez zmian, około 85% jesienią.

**Co nie zadziałało:**
- *Bezwzględna temperatura plamy jako siódma cecha.* W zakresie lekcji
  pomagała odróżnić człowieka od głazu. W upale, czyli poza zakresem lekcji,
  mózg uznawał 2% ludzi.
- *Próg oceny powyżej zera.* Oceny ludzi leżą tuż nad zerem, więc nawet
  0,01 odcinało większość z nich.
- *5000 zdjęć.* Mózg znowu stawał się zbyt chętny.

Pomiar na tych samych 20 obszarach (35 osób), T256s. Samolot i tiltrotor
lecą na 60 m, quad na 40 m. Lekcje wersji 3 (przed) i 4 (po):

| platforma | dzień | przed | po | fałszywe alarmy na lot, przed → po |
| --- | --- | --- | --- | --- |
| samolot | jesień | 25/35 = 71% | 23/35 = 66% | 0,80 → 0,90 |
| samolot | mróz | 20/35 = 57% | 23/35 = 66% | 0 → 0,75 |
| samolot | lato | 12/35 = 34% | **16/35 = 46%** | 2,05 → 1,75 |
| samolot | upał | 7/35 = 20% | 10/35 = 29% | 2,80 → 2,45 |
| **tiltrotor** | jesień | 21/35 = 60% | 23/35 = 66% | 0,75 → 1,85 |
| **tiltrotor** | mróz | 18/35 = 51% | **28/35 = 80%** | 0,05 → 1,45 |
| **tiltrotor** | lato | 12/35 = 34% | 14/35 = 40% | 2,05 → 2,05 |
| **tiltrotor** | upał | 6/35 = 17% | **12/35 = 34%** | 3,20 → 2,80 |
| quad | jesień | 6/35 = 17% | 9/35 = 26% | 0 → 0,10 |
| quad | mróz | 3/35 = 9% | 6/35 = 17% | 0 → 0 |
| quad | lato | 0/35 | 6/35 = 17% | 0,25 → 0,45 |
| quad | upał | 0/35 | 2/35 = 6% | 0,60 → 0,60 |
| **razem** | | **130/420 = 31%** | **172/420 = 41%** | **1,05 → 1,26** |

Pojedyncze wiersze mają szerokie przedziały ufności (±15 punktów). Wiarygodna
jest suma: te same obszary, 420 osób, o 42 znalezionych więcej. Kosztuje to
0,2 fałszywego alarmu na lot więcej, głównie w zimne dni: kozice i lisy, które
nowy mózg częściej bierze za człowieka. Bez drugiego przedziału ludzi było
180, ale fałszywych alarmów 1,71 na lot.

Najwięcej zyskał tiltrotor: w mrozie 80% zamiast 51%, w upale dwa razy więcej
znalezionych. Upał nadal jest najtrudniejszy. Z 60 m plamą staje się tylko 24
z 35 osób (jesienią wszystkie 35):
- leżący: 14 z 17;
- siedzący: 5 z 5;
- na boku: 4 z 7;
- stojący: 1 z 6.

Reszty nie odróżnia od nagrzanej ziemi żadna lekcja. Znalezionych jest
jednak 10–12, a nie 24, więc większą część strat w upale nadal robi mózg.

Żaden z 480 lotów nie skończył się rozbiciem. Surowe wyniki są w
`docs/teren_pomiary_lekcje4.json`. Główne tabele w „Wyniki” pochodzą z lekcji
wersji 3.

## Nauka: własne loty (listopad 2026, tura 4)

Po turze 3 dron zgłaszał 1,26 fałszywego alarmu na lot. Tylko co trzecie
zgłoszenie było człowiekiem (172 ludzi i 303 pomyłki). Pomyłki to prawie
zawsze nagrzane słońcem głazy (221), a w zimne dni kozice (73).

Powód: zdjęcia do lekcji są losowe, więc rzadko pokazują to, co mózg w
locie bierze za człowieka. Dlatego dron uczy się teraz także na **własnych
poszukiwaniach** (`lekcje.loty`):
- 90 lotów, 2/3 samolotem i 1/3 tiltrotorem;
- loty nad dolinami do nauki (1–3), w losowe dni, z mózgiem uczonym na
  zdjęciach;
- każda oceniona plama dostaje etykietę: człowiek albo nie;
- z pustej ziemi zostaje co dziesiąta plama (`lekcje.TLO_Z_LOTOW`);
- razem 42 865 plam, w tym 1107 ludzi i 2580 spojrzeń z bliska.

Wśród nich są wszystkie głazy i kozice, do których mózg zniżał się, żeby
obejrzeć je z bliska. Tak uczy się mucha: dopamina przychodzi po tym, co
zrobiła, a nie po losowym obrazku.

Na lotach uczy się tylko **przedział potwierdzający**
(`wykrywanie.naucz(..., z_lotow=...)`, `lekcje.mozg`). Przedział
przeszukujący zostaje taki sam jak w turze 3.

Pomiar na tych samych 20 obszarach (35 osób), T256s, wysokości jak w turze 3:

| platforma | dzień | tura 3 | z lotami | fałszywe alarmy na lot |
| --- | --- | --- | --- | --- |
| samolot | jesień | 23/35 = 66% | 21/35 = 60% | 0,90 → 0,20 |
| samolot | mróz | 23/35 = 66% | 22/35 = 63% | 0,75 → 0,05 |
| samolot | lato | 16/35 = 46% | 12/35 = 34% | 1,75 → 1,25 |
| samolot | upał | 10/35 = 29% | 5/35 = 14% | 2,45 → 1,00 |
| **tiltrotor** | jesień | 23/35 = 66% | **27/35 = 77%** | 1,85 → **0,35** |
| **tiltrotor** | mróz | 28/35 = 80% | **29/35 = 83%** | 1,45 → **0,05** |
| **tiltrotor** | lato | 14/35 = 40% | 12/35 = 34% | 2,05 → 0,45 |
| **tiltrotor** | upał | 12/35 = 34% | 7/35 = 20% | 2,80 → 1,00 |
| quad | jesień | 9/35 = 26% | 8/35 = 23% | 0,10 → 0 |
| quad | mróz | 6/35 = 17% | 9/35 = 26% | 0 → 0 |
| quad | lato | 6/35 = 17% | 7/35 = 20% | 0,45 → 0 |
| quad | upał | 2/35 = 6% | 2/35 = 6% | 0,60 → 0,05 |
| **razem** | | **172/420 = 41%** | **161/420 = 38%** | **1,26 → 0,37** |

Fałszywych alarmów jest 3,4 razy mniej: głazów 221 → 59, kozic 73 → 6.
**Zgłoszenie jest teraz człowiekiem w 2 przypadkach na 3**, a nie w 1 na 3
(161 ludzi i 88 pomyłek).

Kosztuje to 11 znalezionych mniej, prawie wszystkich w upale i lecie:

| dzień | znalezieni, tura 3 → z lotami | pomyłki |
| --- | --- | --- |
| jesień | 55 → 56 | 57 → 11 |
| mróz | 57 → 60 | 44 → 2 |
| lato | 36 → 31 | 85 → 34 |
| upał | 24 → 14 | 117 → 41 |

Wszystkie zgubione osoby to kandydaci odrzuceni przy potwierdzaniu: 39
zamiast 28. Przedział przeszukujący jest ten sam, więc kandydatów jest tyle
samo. W upale człowiek i nagrzany głaz z bliska mają prawie te same cechy.
Mózg może je pomylić albo w jedną stronę, albo w drugą.

W chłodne dni zmiana to czysty zysk: tiltrotor jesienią i w mrozie znajduje
więcej i prawie się nie myli.

Żaden z 480 lotów nie skończył się rozbiciem. Pokrycie obszaru i czas
potwierdzania są bez zmian (średnio 66% razem z quadem, około 150 s).

**Co jeszcze sprawdziłem:**
- *Cały mózg uczony na lotach* (oba przedziały). Wynik: 152/420 = 36% i
  0,13 fałszywego alarmu na lot, czyli zgłoszenie jest człowiekiem w 83%.
  Przedział przeszukujący gubi jednak ludzi już przy wyborze kandydatów,
  także w chłodne dni (jesień 52, mróz 51). W upale znajduje 19, więcej niż
  wybrany wariant.
- *Średnia z obu przedziałów potwierdzających* (zdjęcia i loty). W teście
  na plamach z bliska w upale uznaje 50% ludzi i 81% zwierząt i głazów,
  czyli jest gorsza od obu przedziałów osobno.
- *Inne ustawienia uczenia*: 6 albo 10 przejść, cel 0,15 albo 0,5, gęstość
  kodu 5%, 4000 komórek Kenyona, wolniejsze uczenie. Wszystkie tylko
  przesuwają mózg wzdłuż tej samej krzywej: więcej ludzi i więcej pomyłek
  albo mniej jednego i drugiego.

**Lekcje z lotów:**
- są zapisane w `data/teren_<kamera>_loty.npz` dla czterech kamer;
- dla nowej kamery 90 lotów trwa około godziny na czterech rdzeniach;
- surowe wyniki: `docs/teren_pomiary_loty.json`.

## Nauka: granica sześciu cech (listopad 2026, tura 5)

Tura 5 nie zmienia mózgu. Mierzy, ile mózg może wyciągnąć z sześciu cech
plamy, i sprawdza pomysły na lepszy wynik. Żaden nie dał czystego zysku,
więc kod zostaje jak po turze 4.

**Granica cech.** Na spojrzeniach z bliska w upale (test z doliny 0) zwykły
klasyfikator (wzmacnianie gradientowe) uznaje 57% ludzi i 3% zwierząt i
głazów. Przedział potwierdzający uznaje 50% ludzi i 27% reszty. Mucha
wyciąga więc z cech mniej, niż w nich jest. Brakuje jej przede wszystkim
**kontekstu dnia**. W lekcjach plama dużo cieplejsza od powietrza to prawie
zawsze człowiek w mróz, a w upale tak samo wygląda nagrzany głaz.

**Pomysły sprawdzone bez lotów.** Wszystkie na plamach z bliska z czterech
dni, średnio z pięciu losowań okablowania:

| wariant | ludzie uznani | zwierzęta i głazy uznane |
| --- | --- | --- |
| obecnie | 76–77% | 12–15% |
| 8000 komórek Kenyona | 66% | 9% |
| dwa ciała grzybkowate, średnia | 72% | 10% |
| cztery ciała grzybkowate | 68% | 9% |
| wzmocnienie wejść 1 zamiast 4 | 70% | 13% |
| temperatura ×2 | 77% | 16% |
| temperatura ×3 | 76% | 27% |
| bez rozmiaru piksela | 71% | 13% |
| siódma cecha: ziemia względem powietrza | 66% | 12% |

Siódma cecha miała dać mózgowi kontekst dnia. Zamiast tego w lecie i upale
uznaje mniej ludzi (lato 71 → 51%, upał 63 → 44%).

Każdy wariant tylko przesuwa mózg po tej samej krzywej: mniej pomyłek
kosztem ludzi albo odwrotnie.

**Losowanie okablowania** waży więcej niż każdy z tych pomysłów. Obecne
okablowanie przedziału potwierdzającego uznaje 67% ludzi przy 14% pomyłek,
a średnia z pięciu losowań to 77% przy 15%. Wybór losowania pod wynik testu
byłby jednak dopasowaniem do testu, więc okablowanie zostaje.

**Niższy próg przy szukaniu.** W upale ludzie giną głównie przy szukaniu.
Z 70 osób (samolot i tiltrotor) 43 nie zostały nawet kandydatami. Ocena
przedziału przeszukującego jest blisko zera, a przedział potwierdzający od
tury 4 dobrze odsiewa głazy. Dlatego przeszukujący dostał chętniejszy próg:
plama jest ciekawa, gdy ocena > −0,01 albo > −0,02, a nie > 0. Na lotach nad
dolinami do nauki próg −0,01 podnosi odsetek zauważonych ludzi z 70 do 75%.

Pomiar na tych samych 20 obszarach, 480 lotów na próg:

| próg | znalezieni | fałszywe alarmy | zgłoszenie to człowiek | pokrycie | potwierdzanie |
| --- | --- | --- | --- | --- | --- |
| 0 (tura 4) | 161/420 = 38% | 88 | 65% | 66% | 151 s |
| −0,01 | 156/420 = 37% | 96 | 62% | 61% | 258 s |
| −0,02 | 162/420 = 39% | 103 | 61% | 49% | 377 s |

W upale znalezionych jest 14, 15 i 14, a osób, które nie zostały
kandydatami, prawie tyle samo: 43, 40 i 41. Kandydatów przybywa dwa–trzy
razy, ale to puste plamy ziemi (w upale 12,5 → 27,8 → 42,6 na lot). Dron
spędza czas na ich oglądaniu i przeszukuje mniej (w upale pokrycie 91% →
77% → 49%). Zgubieni ludzie nie leżą więc tuż pod progiem: mają ocenę
wyraźnie ujemną albo nie zostają zobaczeni dwa razy. Próg zostaje 0.

Surowe wyniki lotów: `docs/teren_pomiary_prog.json`.

## Nauka: dlaczego w upale ginie człowiek (listopad 2026, tura 6)

**Diagnoza.** 160 lotów T256s z 60 m (samolot i tiltrotor, po 20 obszarów
na dzień), mózg z tury 4. Dla każdego człowieka zapisane jest, w ilu
kadrach przeszukiwania był, jakie plamy były przy nim i jak ocenił je
przedział przeszukujący:

| dzień | kandydat | poza kadrem | w kadrze, bez plamy | plama z oceną ≤ 0 | polubiony raz |
| --- | --- | --- | --- | --- | --- |
| jesień | 56 | 6 | 0 | 4 | 4 |
| mróz | 56 | 4 | 0 | 6 | 4 |
| lato | 33 | 6 | 3 | 17 | 11 |
| upał | 27 | 7 | 13 | 16 | 7 |

To poprawia wniosek z tury 5. Zgubieni w upale i lecie to w większości
ludzie, którzy z 60 m są **plamą na granicy wykrycia**: o około 3 K
cieplejszą od ziemi (próg wykrycia to 2,5 K), na 1–2 pikselach. Mózg
ocenia ich na 0 albo −1/60, czyli jedną komórkę Kenyona od zera. Tak samo
ocenia tysiące identycznych plam pustej ziemi. Osobna grupa to ludzie przy
śniegu albo stawie, gdzie ziemia ma około 0 °C. Ich plama jest duża i
o 18–31 K cieplejsza od ziemi, ale nie od powietrza. Mózg odrzuca ją
zdecydowanie (−0,3): w lekcjach ze zdjęć na 244 takie plamy był jeden
człowiek, a w lekcjach z lotów na 1425 żaden. Reszta to puste plamy ziemi,
głazy i kozice.

Z 43 osób zgubionych w upale co najmniej 13 nie daje żadnej plamy, a
kilkanaście daje plamę, której nie da się odróżnić od ziemi. Tego żadne
uczenie nie naprawi. Pomóc może niższy lot, lepsza kamera albo szukanie o
świcie.

**Wyczucie dnia.** Lekcje obejmowały dni od −12 do 25 °C, a upał w teście
ma 27 °C. Nagrałem je od nowa z dniami do 32 °C i z zapisaną temperaturą
powietrza. Przedział przeszukujący uczył się tylko na lekcjach z dni o
powietrzu najwyżej 8 K od dzisiejszego (kontekst, jak u muchy, której
dopamina zależy od stanu).

Bez lotów, na plamach z lotów testowych, przy tej samej liczbie uznanych
plam pustej ziemi co obecny mózg, wyglądało to obiecująco:

| dzień | obecny: ludzie / głazy i zwierzęta | z wyczuciem dnia |
| --- | --- | --- |
| jesień | 77% / 13% | 88% / 22% |
| mróz | 66% / 13% | 74% / 15% |
| lato | 78% / 14% | 73% / 6% |
| upał | 76% / 18% | 76% / 3% |

W lotach, przy progu 0, na tych samych 20 obszarach:

| dzień | znalezieni, tura 4 → kontekst | fałszywe alarmy |
| --- | --- | --- |
| jesień | 56 → 50 | 11 → 17 |
| mróz | 60 → 52 | 2 → 1 |
| lato | 31 → 23 | 34 → 7 |
| upał | 14 → 13 | 41 → 1 |
| **razem** | **161 → 138** | **88 → 26** |

Zgłoszenie jest człowiekiem w 84% przypadków zamiast 65%. Znalezionych
jest jednak 23 mniej. To ten sam rodzaj wymiany co wariant A w turze 4.

Na koniec 60 lotów kalibracyjnych nad dolinami do nauki, w dni od −12 do
32 °C, rozstrzygnęło sprawę bez dotykania doliny testowej. Przy progu, przy
którym nowy przedział uznaje tyle samo pustej ziemi co obecny (−0,01 do
−0,015: 6,6–8,2‰ wobec 7,0‰), uznaje też tyle samo ludzi (71–76% wobec
75%) i niewiele mniej głazów i zwierząt (12–15% wobec 16%). W chłodne dni
jest trochę lepszy, w ciepłe trochę gorszy. Zysk z tabeli bez lotów był
więc w dużej części przypadkiem małego zbioru testowego (w upale 34 plamy
ludzi). Kontekst dnia nie przesuwa krzywej, tylko punkt na niej. Mózg
zostaje jak po turze 4.

Surowe wyniki (diagnoza i loty): `docs/teren_pomiary_kontekst.json`.

## Nauka: druga runda lotów (listopad 2026, tura 7)

Mózg z tury 4 uczył się na lotach, które latał mózg uczony tylko na
zdjęciach. Popełnia więc już inne pomyłki niż tamten. Tura 7 to druga runda
takiej nauki (`lekcje.RUNDY = 2`, `lekcje.loty(..., runda=2)`):
- 90 nowych lotów nad dolinami do nauki, na innych obszarach niż w rundzie 1
  (ziarna 90–179), znowu 2/3 samolotem i 1/3 tiltrotorem;
- lata mózg z tury 4, więc zniża się do tego, co on bierze za człowieka;
- dla T256s to 44 675 plam, w tym 1002 ludzi i 2109 spojrzeń z bliska
  (głazy 640, kozice 736, lisy 270, ludzie 407);
- przedział potwierdzający uczy się na obu rundach naraz, a przedział
  przeszukujący zostaje bez zmian.

**Bez lotów.** Przedział potwierdzający oceniał spojrzenia z bliska z połowy
lotów rundy 2, a uczył się na drugiej połowie. 5 losowań okablowania, obie
połowy na zmianę:

| | ludzie uznani | zwierzęta, głazy i ziemia uznane |
| --- | --- | --- |
| tura 4 | 84,9% | 8,1% |
| z rundą 2 | 85,9% | 7,2% |

Mniej pomyłek w 8 próbach z 10. Ubyło uznanych kozic (5,2 → 3,7%) i pustej
ziemi (3,7 → 2,1%). Głazów nie ubyło (16%).

**W lotach**, 480 na tych samych 20 obszarach, mózg z repo:

| dzień | znalezieni, tura 4 → runda 2 | fałszywe alarmy |
| --- | --- | --- |
| jesień | 56 → 56 | 11 → 15 |
| mróz | 60 → 62 | 2 → 3 |
| lato | 31 → 26 | 34 → 19 |
| upał | 14 → 17 | 41 → 34 |
| **razem** | **161 → 161** | **88 → 71** |

Zgłoszenie jest człowiekiem w 69% przypadków zamiast 65%. Fałszywych
alarmów jest o 17 mniej (95% przedział z losowania lotów: od 1 do 34 mniej),
a znalezionych tyle samo (od 11 mniej do 11 więcej). Ubyło głównie pustej
ziemi (22 → 10) i kozic (6 → 3). Głazy zostały: 59 → 57. Pokrycie (66%),
czas potwierdzania (151 s) i liczba kandydatów są bez zmian, bo przedział
przeszukujący jest ten sam. Żaden lot nie skończył się rozbiciem.

Pierwszy pomiar tego samego pomysłu (lekcje w innej kolejności) dał 162
znalezionych i 73 fałszywe alarmy, więc wynik nie zależy od przypadku
kolejności.

Zysk jest mały, ale idzie w tę samą stronę bez lotów i w lotach, i nic nie
kosztuje w locie. Mózg zostaje z drugą rundą. Głaz nagrzany słońcem z bliska
dalej wygląda jak człowiek: tego sześć cech nie rozróżnia (tura 5).

**Lekcje z lotów, runda 2:**
- są zapisane w `data/teren_<kamera>_loty2.npz` dla czterech kamer;
- MLX90640 z 60 m nie zniża się do żadnej plamy w żadnej z rund (piksel
  około 2 m), więc runda 2 nic mu nie daje;
- surowe wyniki: `docs/teren_pomiary_runda2.json`.

## Nauka: dopamina w obie strony (listopad 2026, tura 8, wynik negatywny)

W muszce dopamina nie tylko osłabia synapsy KC → MBON. Przez różne
receptory (DopR1, DopR2) potrafi je też wzmacniać (Handler i in., Cell
2019). Prace o uczeniu ciągłym na rzadkim kodzie KC (np. Fly-CL) używają
też odczytu liniowego, czyli regresji grzbietowej. Tura 8 sprawdzała, czy
któraś z tych reguł pomoże przedziałowi potwierdzającemu.

**Bez lotów.** 10 podziałów lotów do nauki (T256s). Liczono ludzi uznanych
przy tym samym odsetku uznanych nie-ludzi co obecna reguła:

| reguła | AUC | ludzie uznani |
| --- | --- | --- |
| obecna (tylko osłabianie, błąd przewidywania) | 0,941 | 86,6% |
| dopamina w obie strony (reguła delta, wagi ze znakiem) | 0,976 | 91,6% |
| odczyt grzbietowy (ridge) | 0,974 | 91,7% |
| wyrównana aktywność KC + obecna reguła | 0,940 | 81,6% |
| konsolidacja bramkowana przypomnieniem | 0,946 | 86,2% |
| granica: gradient boosting na 6 cechach | 0,985 | 95,7% |

Reguła delta i ridge dają około 5 punktów więcej ludzi bez lotów, ale łatwiej
uznają głazy.

**W lotach** z regułą delta, 480 lotów na tych samych 20 obszarach co w turze 7:

| | znalezieni | fałszywe alarmy | w tym głazy | zgłoszenie to człowiek |
| --- | --- | --- | --- | --- |
| tura 7 | 161 | 71 | 57 | 69% |
| delta, próg 0 | 187 | 196 | 168 | 49% |
| delta, próg skalibrowany | 177 | 192 | 167 | 48% |

W drugiej próbie próg dobrano na odłożonej 1/3 lotów rundy 2, w dolinach
do nauki. Ustawiono go tak, żeby nowa reguła myliła się tam tyle samo co
obecna. Tam dała 96,3% ludzi zamiast 88,2% przy 6,8% uznanych nie-ludzi.

W dolinie testowej ta kalibracja prawie nic nie zmieniła: przybyło 121
fałszywych alarmów (95% przedział: od 92 do 152), a tylko 16 znalezionych
(od 4 do 28). Najgorzej było w upale (+70 fałszywych) i latem (+42).

Reguła delta rysuje ostrzejszą granicę w dolinach do nauki, ale nagrzane
głazy doliny testowej lądują po stronie ludzi. Obecna reguła tylko osłabia
wagi, więc jej granica jest tępsza i lepiej znosi zmianę doliny. Mózg zostaje
przy niej. Wniosek jest ten sam co w turze 5: brakuje cechy, która odróżnia
głaz od człowieka, a nie lepszej reguły uczenia. Surowe wyniki są w
`docs/teren_pomiary_metody.json`.

## Nauka: równość ciepła (listopad 2026, tura 9)

Tury 5 i 8 pokazały, że z bliska brakuje cechy, która odróżnia nagrzany głaz
od człowieka. Sześć cech mówi, jak ciepła i jak duża jest plama, ale nic o
tym, co jest w środku. Z bliska widać to wyraźnie. Twarz jest
najcieplejszym punktem nad chłodniejszą kurtką, a spodnie i buty są jeszcze
chłodniejsze. Głaz grzeje się całą bryłą: strona do słońca jest cieplejsza,
ale ciepło rozkłada się łagodnie.

**Siódma cecha, `rownosc`:** średnia nadwyżka pikseli plamy nad tłem przez
nadwyżkę najcieplejszego piksela (`wykrywanie.plamy`). Z daleka plama ma
1–3 piksele i cecha jest bliska 1, więc mózg uczy się, że liczy się dopiero
z bliska.

**Najpierw fizyka.** Żeby cecha nie korzystała z uproszczenia symulatora,
głaz dostał stronę słoneczną i cienistą, a ubrania i sierść słabsze
nasłonecznienie (patrz „Słońce na bryłach”). Wszystkie lekcje i loty do
nauki zostały nagrane od nowa (`lekcje.WERSJA = 5`).

**Druga sprawdzona cecha** to miejsce najcieplejszej części względem słońca:
dron zna kierunek słońca z czasu i pozycji. U głazu najcieplejsze miejsce
leży od strony słońca (mediana 0,28 połowy długości), u człowieka nie
(mediana 0). Mimo to bez lotów obniżała odsetek uznanych ludzi z 81% do 75%.
Nie weszła do mózgu.

**Bez lotów.** 6000 zdjęć T256s w nowym świecie, 3597 plam z bliska, ocena
na zdjęciach z czwartego, odłożonego losowania i dwa okablowania. Przedział
potwierdzający, próg 0:

| cechy | AUC | ludzie | głazy | kozice | lisy |
| --- | --- | --- | --- | --- | --- |
| 6 cech | 0,934 | 81% | 15% | 35% | 46% |
| + równość ciepła | 0,949 | 82% | 4% | 20% | 39% |
| + strona słońca | 0,926 | 75% | 16% | 25% | 39% |
| obie | 0,932 | 75% | 7% | 25% | 36% |

**W lotach**, 240 lotów na tych samych 20 obszarach doliny testowej co w
turze 7, w nowym świecie. Oba mózgi uczyły się na tych samych lekcjach i
lotach do nauki; mózg z 6 cechami pomija siódmą kolumnę:

| dzień | znalezieni, 6 → 7 cech | fałszywe alarmy |
| --- | --- | --- |
| jesień | +7 | −14 |
| mróz | +9 | −2 |
| lato | −13 | −8 |
| upał | −9 | −7 |
| **razem** | **143 → 137** | **67 → 36** |

Fałszywych alarmów jest prawie o połowę mniej (95% przedział: od 14 do 50
mniej), głazów 49 → 21. Zgłoszenie jest człowiekiem w 79% przypadków zamiast
68%. Znalezionych jest o 6 mniej, ale to w granicach przypadku (od 24 mniej
do 12 więcej). Pokrycie spadło z 65% do 63%, a żaden lot nie skończył się
rozbiciem.

W chłodne dni zysk jest po obu stronach. W ciepłe znalezionych ubywa: twarz
jest tam ledwie cieplejsza od kurtki nagrzanej słońcem, więc człowiek też
wygląda równo.

Nowy świat jest trudniejszy: mózg z 6 cechami znajduje w nim 143 ludzi
zamiast 161 w turze 7. Głazy w cieniu i nasłonecznione ubrania zacierają
różnice. Liczb z tury 7 nie można więc wprost porównać z tymi.

Mózg zostaje z równością ciepła. Surowe wyniki są w
`docs/teren_pomiary_rownosc.json`.

## Nauka: wnętrze plamy i trzecia runda (grudzień 2026, tura 10, wynik negatywny)

Po turze 9 w ciepłe dni mózg tracił znalezionych. Sprawdzone były dwie drogi:
ósma cecha o tym, co jest w środku plamy, i trzecia runda lotów do nauki.
Żadna nie weszła do mózgu.

**Cztery kandydatki na ósmą cechę.** Człowiek to części o różnej
temperaturze, głaz to gładkie przejście od strony słonecznej do cienia.
Cechy mierzyły to na cztery sposoby, każda względem najcieplejszego piksela:

- **szorstkość:** średni skok między sąsiednimi pikselami plamy;
- **reszta:** to, czego nie oddaje gładka, kwadratowa powierzchnia
  dopasowana do plamy;
- **rdzeń:** udział pikseli cieplejszych niż 0,7 najcieplejszego;
- **drugie miejsce:** najcieplejszy piksel dalej niż 2 piksele od
  najcieplejszego.

Same rozkłady wyglądały obiecująco. U głazu „drugie miejsce” ma medianę
0,95, u człowieka 0,35 w zimne dni i 0,6 w ciepłe. Bez lotów (te same
założenia co w turze 9; „ciepło” to powietrze powyżej 12 °C) każda cecha
jednak pogorszyła wynik:

| cechy | AUC | ludzie | w ciepłe dni | głazy | kozice | lisy |
| --- | --- | --- | --- | --- | --- | --- |
| 7 cech | 0,949 | 82% | 75% | 4% | 20% | 39% |
| + szorstkość | 0,945 | 79% | 77% | 7% | 25% | 41% |
| + reszta | 0,936 | 77% | 77% | 7% | 21% | 41% |
| + rdzeń | 0,943 | 80% | 72% | 7% | 21% | 41% |
| + drugie miejsce | 0,945 | 79% | 71% | 9% | 17% | 42% |

Wiele plam ludzi z bliska to tylko kilka pikseli: sama twarz albo twarz i
kawałek kurtki. Taka plama nie ma drugiego miejsca, chropowatości ani
reszty. Wygląda wtedy jak lis, a mózg uczy się, że brak struktury to „nie
człowiek”. Szorstkość i reszta trochę pomagają w ciepłe dni, ale kosztują
więcej, niż dają w zimne.

**Trzecia runda lotów** (`RUNDY = 3`). Mózg z siedmioma cechami i dwiema
rundami przelatuje 90 nowych poszukiwań nad dolinami do nauki, a przedział
potwierdzający uczy się też na nich. W lotach mózg z trzema rundami
porównano z mózgiem z dwiema: najpierw na tych samych 240 lotach co w turze
9, potem na 240 lotach nad 20 kolejnymi obszarami doliny testowej:

| loty | znalezieni, 2 → 3 rundy | fałszywe alarmy | głazy | goła ziemia |
| --- | --- | --- | --- | --- |
| obszary 0–19 | 137 → 136 | 36 → 28 | 21 → 20 | 10 → 4 |
| obszary 20–39 | 119 → 116 | 24 → 22 | 11 → 15 | 6 → 1 |
| **razem, 480 lotów** | **256 → 252** | **60 → 50** | **32 → 35** | **16 → 5** |

Na pierwszych 240 lotach fałszywych alarmów było o 8 mniej, na kolejnych
240 już tylko o 2. Razem to 10 mniej (95% przedział: od 23 mniej do 3
więcej), a znalezionych 4 mniej (od 13 mniej do 6 więcej). Precyzja wzrosła
z 81% do 83%.

Trzecia runda uczy przede wszystkim gołej ziemi (16 → 5). Głazów nie
ubywa, choć w jej lotach mózg obejrzał z bliska 709 głazów. Po dwóch rundach
przedział potwierdzający zna ich już prawie 1500 i kolejne nie wnoszą nic
nowego. Głazy, które wciąż przechodzą, wyglądają z bliska jak człowiek
także w siedmiu cechach. Zysk mieści się w granicach przypadku, a dla każdej
kamery to kolejne 90 lotów do nauki. Zostają dwie rundy. Surowe wyniki są w
`docs/teren_pomiary_runda3.json`.

## Nauka: lato o świcie (grudzień 2026, tura 11)

**Gdzie giną ludzie w ciepłe dni.** W 480 lotach z tur 9 i 10 dron w ciepłe
dni zauważa ludzi z wysoka, ale odrzuca ich przy bliższym spojrzeniu:

| dzień | kandydaci-ludzie | potwierdzeni | odrzuceni |
| --- | --- | --- | --- |
| jesień i mróz | 226 | 217 | 6 |
| lato | 78 | 27 | 51 |
| upał | 51 | 12 | 38 |

W ciepły dzień nogi giną na tle ziemi nagrzanej słońcem. Z 35 m widać tylko
twarz i kurtkę: plamę około 0,9 × 0,45 m, około 10 K cieplejszą od
powietrza. Tak samo wygląda kozica. Przedział potwierdzający daje takiemu
człowiekowi średnio zero, czyli „nie wiem”, a zero liczy się jako
odrzucenie.

**Trzy próby naprawy w mózgu, wszystkie bez skutku.**

- **Dni lekcji z porą roku.** Wysokość słońca wynika z pory roku zgodnej
  z temperaturą (szerokość 49,3°), a temperatura sięga 30 °C. W obecnych
  lekcjach zdarza się −12 °C ze słońcem 58° nad horyzontem, czego w Tatrach
  nie ma. Bez lotów, na zdjęciach z dni z porą roku, mózg uczony na nich
  uznaje tyle samo ludzi co obecny: 78% wobec 80%, a w ciepłe, słoneczne
  dni 63% wobec 60% (tylko 20 osób).
- **Próg tylko w ciepłe dni.** Sprawdzony na 90 lotach nad dolinami do
  nauki: 851 kandydatów obejrzanych z bliska. W ciepłe dni ludzie mają
  medianę oceny 0,000, kozice −0,015, głazy −0,034. Próg −0,002 daje
  2 ludzi więcej (21 z 26) i 23 inne plamy więcej (30 z 204). Ludzie i
  kozice leżą za blisko siebie.
- **Bliżej.** Na zdjęciach z lekcji ciepły człowiek dostaje „nie wiem” przy
  każdym pikselu, od 0,03 do 0,2 m, czyli z 10–40 m. Kozica i lis często
  też.

W południe ciepłego dnia ta kamera nie daje mózgowi z czego odróżnić
człowieka od kozicy.

**Świt.** Dwa nowe dni testowe (`teren.DNI`) to te same lata o świcie:
`lato_rano` (9 °C, słońce 9° nad horyzontem na wschód-północny wschód) i
`upal_rano` (17 °C po upalnej nocy). Leci ten sam mózg nad tymi samymi 20
obszarami doliny testowej, 105 ludzi na dzień:

| dzień | znalezieni | fałszywe alarmy | kandydaci-ludzie odrzuceni |
| --- | --- | --- | --- |
| jesień | 62 | 16 | |
| mróz | 56 | 7 | |
| lato, południe | 14 | 5 | 26 z 40 |
| **lato, świt** | **48** | 16 | 7 z 55 |
| upał, południe | 5 | 8 | 21 z 26 |
| **upał, świt** | **43** | 10 | 16 z 59 |

O świcie dron znajduje latem trzy razy więcej ludzi, a w upał osiem razy
więcej, prawie tyle co jesienią. Różnica świt − południe wynosi +34
znalezionych (95% przedział od +26 do +43) latem i +38 (od +28 do +48) w
upał. Fałszywych alarmów jest o 11 więcej latem (od +2 do +22) i o 2 w
upał (od −7 do +12). Dodatkowe alarmy to prawie same głazy: latem +9
głazów i +2 plamy gołej ziemi, w upał +5 głazów, +1 lis i 4 plamy gołej
ziemi mniej.

Ten sam leżący człowiek z 35 m, nad tym samym miejscem:

| | nadwyżka nad tłem | pole plamy | długość | równość ciepła |
| --- | --- | --- | --- | --- |
| południe | 4,8 K | 0,3 m² | 0,74 m | 0,73 |
| świt | 10,0 K | 0,7 m² | 1,21 m | 0,49 |

O świcie widać całą sylwetkę, a twarz wyraźnie odstaje od kurtki. Każdy
dron zyskuje: samolot latem 6 → 21, tiltrotor 4 → 19, quad 4 → 8.

Fałszywe alarmy o świcie są raczej zawyżone. Głaz ma w symulatorze ciepło
popołudnia przez cały dzień, a w rzeczywistości o świcie jest najzimniejszy.
Ziemia nie stygnie też w nocy poniżej powietrza.

**Wniosek dla ratowników:** latem zlecać przeszukiwanie termowizją o
świcie, nie w ciągu dnia. W ciepły dzień w południe dron z T256s znajduje
co siódmą do co dwudziestej osoby, o świcie prawie połowę. Surowe wyniki są
w `docs/teren_pomiary_swit.json`.

## Nauka: wieczór i noc (grudzień 2026, tura 12)

**Noc i wieczór w modelu.** Ziemia i skała po zachodzie słońca oddają ciepło
niebu (`teren.WYPROMIENIOWANIE`: 3 K poniżej tego, co dałoby powietrze, mniej
pod chmurami; woda nie). Po słonecznym dniu trzymają część ciepła z
południa (`Pogoda.pamiec`): około połowy o zachodzie, piątą część o północy.
Cztery nowe dni testowe: `lato_wieczor` (18 °C, słońce 6° na zachodzie),
`upal_wieczor` (24 °C), `lato_noc` (11 °C) i `upal_noc` (19 °C). Dotychczasowe
dni i lekcje są co do bitu takie same jak przedtem. Latem o północy trawa
jest o 2,4 K chłodniejsza od powietrza, a głaz tylko o 0,4 K cieplejszy;
wieczorem głaz jest o 16 K cieplejszy od powietrza.

**Mózg uczony tylko w dzień.** Ten sam mózg co w turach 9–11, te same 20
obszarów doliny testowej, 105 ludzi na dzień:

| | znalezieni | fałszywe alarmy | w tym głazy | kandydaci z wysoka |
| --- | --- | --- | --- | --- |
| lato, wieczór | 31 | 80 | 75 | 590 |
| upał, wieczór | 37 | 98 | 91 | 563 |
| lato, noc | 26 | 0 | 0 | 129 |
| upał, noc | 15 | 0 | 0 | 130 |

Wieczorem bierze ciepłe po południu głazy za ludzi: nigdy takich nie
widział, bo w lekcjach nagrzany głaz zawsze miał słońce na niebie. Nocą
zgłoszenia są pewne, ale z wysoka zauważa pięć razy mniej plam niż o
świcie: zimna ziemia i chłodne kurtki dają cechy, których nie zna.

**Lekcje także wieczorem, o świcie i w nocy.** `lekcje.pogoda_lekcji`: jeden
dzień lekcji na sześć ma słońce nisko (2–12°), pół na wschodzie (świt), pół
na zachodzie z ciepłem dnia w skałach (`pamiec` 0,2–0,6). Jeden na sześć to
noc (słońce 5–25° pod horyzontem, `pamiec` 0–0,3). Reszta jak dotąd.
`lekcje.WERSJA` = 6, więc lekcje i obie rundy lotów do nauki nagrywają się
od nowa; zakresy obejmują dni testowe, ale ich nie powtarzają.

**Wynik.** Te same loty testowe co wyżej, mózg z nowymi lekcjami (T256s,
po 60 lotów na dzień: samolot, tiltrotor, quad, ziarna 0–19):

| dzień | znalezieni | fałszywe alarmy |
| --- | --- | --- |
| jesień | 62 → 63 | 16 → 22 |
| mróz | 56 → 60 | 7 → 11 |
| lato, południe | 14 → 14 | 5 → 14 |
| upał, południe | 5 → 12 | 8 → 5 |
| lato, świt | 48 → 57 | 16 → 16 |
| upał, świt | 43 → 55 | 10 → 17 |
| **lato, wieczór** | 31 → 36 | **80 → 15** |
| **upał, wieczór** | 37 → 35 | **98 → 12** |
| **lato, noc** | **26 → 52** | 0 → 1 |
| **upał, noc** | **15 → 37** | 0 → 0 |

Różnice z 95% przedziałami (bootstrap po lotach):

| pora | znalezieni | fałszywe alarmy | zgłoszenie to człowiek |
| --- | --- | --- | --- |
| dzień (4 dni) | +12 (od −4 do +28) | +16 (od +1 do +31) | 79% → 74% |
| świt | +21 (od +11 do +32) | +7 (od −5 do +19) | 78% → 77% |
| wieczór | +3 (od −6 do +13) | −151 (od −181 do −122) | 28% → 72% |
| noc | +48 (od +33 do +64) | +1 (od 0 do +3) | 100% → 99% |
| razem | +84 (od +57 do +110) | −127 (od −171 do −85) | 58% → 79% |

Wieczorem głazów branych za ludzi jest 166 → 5. Nocą mózg zauważa z wysoka
prawie dwa razy więcej plam (259 → 458) i znajduje dwa razy więcej ludzi,
prawie bez fałszywych alarmów. Koszt: w dzień fałszywych alarmów jest o 16
więcej (lisy, kozice i jesienią głazy), przy 12 znalezionych
więcej. Lekcji dziennych jest teraz o jedną trzecią mniej.

**Okno godzin dla ratowników (T256s, lato, 105 zaginionych):** noc 52, świt
57, wieczór 36, południe 14. W upał: noc 37, świt 55, wieczór 35, południe 12.
Latem przeszukiwać termowizją od zmroku do rana, nie w dzień. Surowe wyniki
są w `docs/teren_pomiary_noc.json`.

## Nauka: więcej lekcji (grudzień 2026, tura 13, wynik negatywny)

Pomysł: w turze 12 co trzeci dzień lekcji stał się świtem, wieczorem albo
nocą, a lekcji nie przybyło, więc dziennych było o jedną trzecią mniej. Może
stąd 16 fałszywych alarmów więcej w dzień. Próba: 4500 zdjęć zamiast 3000 i
135 lotów do nauki zamiast 90 w każdej z dwóch rund, czyli dziennych lekcji
znów tyle co przed turą 12.

Obecny mózg przeleciał jeszcze raz te same 600 lotów testowych (20 obszarów ×
3 platformy × 10 dni, T256s) w nowym kontenerze i dał co do sztuki te same
liczby co w turze 12, więc porównanie jest lot w lot. Różnice (95% przedziały,
bootstrap po lotach):

| pora | znalezieni | fałszywe alarmy | zgłoszenie to człowiek |
| --- | --- | --- | --- |
| dzień (4 dni) | 149 → 157, +8 (od −4 do +21) | 52 → 50, −2 (od −16 do +11) | 74% → 76% |
| świt | 112 → 116, +4 (od −4 do +12) | 33 → 34, +1 (od −10 do +12) | 77% → 77% |
| wieczór | 71 → 74, +3 (od −8 do +14) | 27 → 16, −11 (od −22 do −1) | 72% → 82% |
| noc | 89 → 81, −8 (od −20 do +4) | 1 → 2, +1 | 99% → 98% |
| razem | 421 → 428, +7 (od −15 do +30) | 113 → 102, −11 (od −32 do +9) | 79% → 81% |

Fałszywych alarmów w dzień nie ubyło (52 → 50), więc to nie liczba dziennych
lekcji je dodała. Mniej jest tylko wieczornych głazów i lisów; nocą ludzi
znajduje się trochę mniej. Wszystko poza wieczorem mieści się w granicach
przypadku, a nauka każdej kamery trwałaby półtora raza dłużej. Lekcje zostają
jak w turze 12. Liczby są w `docs/teren_pomiary_wiecej_lekcji.json`.

## Nauka: większy mózg (grudzień 2026, tura 14)

Najpierw trzy sprawdzenia bez lotów, na zdjęciach z dolin lekcji (nie z
doliny testowej):

- **Wysokość słońca jako ósma cecha:** gorzej wszędzie, nocą z wysoka AUC
  spada z 0,940 do 0,892. Odrzucona.
- **Czy nocne lekcje psują dzień:** nie. AUC dnia jest takie samo z nimi
  (0,936) i bez nich (0,935). Nocne lekcje przesuwają tylko punkt pracy:
  przepuszczają więcej ludzi i więcej innych plam.
- **Wielkość mózgu:** przegląd liczby komórek Kenyona, pazurów i rzadkości
  kodu. Najlepiej wypada 8000 komórek przy 7 pazurach i 3% aktywnych: AUC
  0,956 z wysoka i 0,962 z bliska wobec 0,935 i 0,936 przy 2000. Mniej
  pazurów (5) albo gęstszy kod (6%) jest gorszy.

Mózg z 8000 komórek przeleciał dwie rundy lotów do nauki i te same 600 lotów
testowych co w turze 13 (20 obszarów × 3 platformy × 10 dni, T256s). Żeby to
zmieściło się w czasie, komórka Kenyona sumuje teraz tylko swoje pazury
zamiast mnożyć całą macierz połączeń (`learning.py`): kod jest co do bitu ten
sam, a liczy się 10–60 razy szybciej. Mózg z 2000 komórek daje po tej zmianie
te same wyniki lotów.

**Przy progu zero** duży mózg mówi „nie” dużo częściej:

| pora | znalezieni | fałszywe alarmy |
| --- | --- | --- |
| dzień (4 dni) | 149 → 120 | 52 → 14 |
| świt | 112 → 94 | 33 → 16 |
| wieczór | 71 → 53 | 27 → 3 |
| noc | 89 → 82 | 1 → 0 |
| razem | 421 → 349, −72 (od −95 do −50) | 113 → 33, −80 (od −100 do −61) |

Przeoczony człowiek kosztuje więcej niż fałszywy alarm, więc tak go nie
przyjmuję. Na dolinach lekcji przy progu zero przepuszcza 73% ludzi z wysoka
(2000 komórek: 83%) i 61% z bliska (72%). Progi `PROG_SZUKAJ` = −0,004 i
`PROG_POTWIERDZ` = −0,002 przywracają tam te same odsetki ludzi, a innych plam
przepuszcza wtedy mniej niż mózg z 2000: z wysoka 6,3% zamiast 7,6%, z bliska
5,6% zamiast 7,6%.

**Ze skalibrowanymi progami**, te same 600 lotów (95% przedziały, bootstrap po
lotach):

| pora | znalezieni | fałszywe alarmy | zgłoszenie to człowiek |
| --- | --- | --- | --- |
| dzień (4 dni) | 149 → 144, −5 (od −17 do +7) | 52 → 36, −16 (od −31 do −1) | 74% → 80% |
| świt | 112 → 109, −3 (od −11 do +4) | 33 → 24, −9 (od −19 do +1) | 77% → 82% |
| wieczór | 71 → 68, −3 (od −11 do +5) | 27 → 7, −20 (od −31 do −10) | 72% → 91% |
| noc | 89 → 99, +10 (od +1 do +19) | 1 → 0 | 99% → 100% |
| razem | 421 → 420, −1 (od −21 do +18) | 113 → 67, −46 (od −67 do −25) | 79% → 86% |

Ludzi tyle samo, fałszywych alarmów o 40% mniej, najwięcej wieczorem i w
dzień. Jedyna strata to upał w południe: 12 → 4 znalezionych (od −14 do −3),
tam i tak granicą jest kamera. Mózg z 8000 komórek i tymi progami zostaje.

Te rundy lotów do nauki leciały jeszcze przy progu zero. Nagrane od nowa ze
skalibrowanymi progami, tak jak liczy kod (te same 600 lotów, w porównaniu z
mózgiem z 2000 komórek):

| pora | znalezieni | fałszywe alarmy | zgłoszenie to człowiek |
| --- | --- | --- | --- |
| dzień (4 dni) | 149 → 144, −5 (od −16 do +6) | 52 → 38, −14 (od −28 do 0) | 74% → 79% |
| świt | 112 → 112, 0 (od −8 do +8) | 33 → 33, 0 (od −12 do +12) | 77% → 77% |
| wieczór | 71 → 73, +2 (od −6 do +10) | 27 → 13, −14 (od −26 do −3) | 72% → 85% |
| noc | 89 → 101, +12 (od +2 do +22) | 1 → 1 | 99% → 99% |
| razem | 421 → 430, +9 (od −10 do +28) | 113 → 85, −28 (od −50 do −7) | 79% → 83% |

Wobec rund przy progu zero to o 10 znalezionych więcej (od 0 do +20) i o 18
fałszywych alarmów więcej (od +6 do +31), głównie o świcie: w rundach mózg
bierze więcej plam za ludzi i uczy się przepuszczać więcej. Zostają rundy z
progami, bo przeoczony człowiek kosztuje więcej, a kod nie potrzebuje
osobnego progu dla lotów do nauki. Liczby są w
`docs/teren_pomiary_wiekszy_mozg.json`.

## Filmy

- **Z widoku trzeciej osoby** (`film.film`): samolot z tyłu nad doliną.
  Żółte linie biegną od obiektywu do rogów kadru na ziemi, a obrys kadru
  leży na zboczu. Czerwona linia to wiązka dalmierza do ziemi. Żółta,
  gdy ziemia jest poza zasięgiem (TF03-180: 100 m), jest urwana na końcu
  zasięgu. Słupki to kandydaci (żółty czeka, zielony to potwierdzony
  człowiek, szary odrzucony). Do tego panel termowizji i mapa z trasą.
- **Przelot z kamery** (`film.przelot`): jeden pas nad człowiekiem, obraz
  termowizyjny na cały ekran w klasycznej palecie ironbow, w czasie
  rzeczywistym, przy człowieku zwolniony do ×0,3. Na obrazie są celownik z
  temperaturą, dalmierz, wysokość, rozmiar piksela i ramki gorących plam z
  oceną mózgu.

## Co dalej

- Świt: z dużym mózgiem tyle samo fałszywych alarmów co z małym (33), prawie
  same głazy (tura 14).
- Upał w południe: duży mózg znajduje 4 ludzi zamiast 12 (tura 14).
- W południe ciepłego dnia granicą jest kamera, nie mózg (tury 6, 10, 11).
  Sprawdzić kamerę 384 i to, ile pokrycia kosztuje.
- Wariant z wyczuciem dnia (84% zgłoszeń to ludzie, 138 znalezionych) jako
  tryb do wyboru, gdy operator ma mało czasu na fałszywe alarmy.
- Operator zamiast odrzucania: kandydaci odrzuceni z bliska albo
  nieobejrzani idą do człowieka z obrazem (`operator.py` już to umie w
  arenie).
- Druga i trzecia dolina do przeszukiwania, a nie tylko do nauki.
- Kamera pochylona do przodu przy potwierdzaniu.
- Prawdziwy NMT z GUGiK zamiast doliny z procedury.
- Wiatr i prawdziwa dynamika lotu (ArduPilot SITL).
