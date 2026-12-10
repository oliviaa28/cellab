# Interfata

Folderul `interface/` are paginile interfetei CelLab: se deschid direct in browser, fara server si fara
instalari. Internetul e necesar doar pentru fonturi si pentru imaginile picturilor.

## Pornire

Din folderul proiectului:

```powershell
python demo.py experiments/forest_fire_statement.json   # o rulare, salvata in runs/
python export_interface.py                              # o face vizibila in pagini
```

Apoi dublu-click pe `interface/index.html`. Rularea se vede la **Rulari salvate** (`interface/runs.html`).

| Pagina | Fisier | Ce face |
|---|---|---|
| Simulare | `index.html` | ruleaza un automat in pagina: viteza, pas cu pas, grafic de populatie, culori din picturi |
| Editor | `editor.html` | arata JSON-ul automatului, il verifica pe loc si explica regulile in cuvinte |
| Palete | `palettes.html` | cele 14 palete; cardul se intoarce si arata pictura |
| Intrebari | `questions.html` | cele 5 intrebari (`state_after`, `when_stable`, `find_configuration`, `count_after`, `find_cycle`) |
| Rulari salvate | `runs.html` | reda o rulare facuta de `demo.py` / `demo_cli.py`, generatie cu generatie |

"Set de date" (D3) apare in meniu, dar nu e facuta inca.

## Legatura cu codul Python

Paginile deschise din fisier nu pot citi singure folderul proiectului, asa ca `export_interface.py`
copiaza ce le trebuie in `interface/data/`:

| Fisier | Din ce | Cine il foloseste |
|---|---|---|
| `files.js` | `automata/*.json`, `experiments/*.json`, generatia 0 a experimentelor cu start aleator | toate paginile |
| `palettes.js` | `interface/painting_palettes.json` | toate paginile |
| `runs.js` | `runs/<folder>/` (citit cu `cellab.storage.load_run`) | Rulari salvate |

```powershell
python export_interface.py                         # cea mai noua rulare
python export_interface.py --last 5                # cele mai noi 5 rulari
python export_interface.py runs/<folder> runs/<alt folder>
python export_interface.py --no-runs               # doar automatele, experimentele si paletele
```

`files.js` si `palettes.js` sunt in git, ca paginile sa mearga imediat dupa clonare; dupa ce se
schimba un automat sau un experiment se ruleaza din nou scriptul. `runs.js` nu intra in git, la fel ca `runs/`.

**Rulari salvate** arata exact generatiile calculate de motoarele Python, deci merge pentru orice
automat: cu agenti (puncte colorate peste grila), 1D (fiecare generatie e un rand, sub cea anterioara)
si cu valori numerice (prima variabila, pe o scala de culori din pictura). Se vad doar generatiile
pastrate de `storage` (plus ultima); pentru rulari lungi e bine `"storage": {"mode": "every", "every": 10}`.
O rulare prea mare pentru pagina (peste 20 de milioane de celule in total) e sarita, cu un mesaj.
Link direct catre o rulare: `runs.html?rulare=<folderul rularii>`.

**Simulare, Editor si Intrebari** folosesc un motor mic in JavaScript (`app.js`), cu aceleasi reguli ca
`cellab/engine_cells.py` pentru cazurile simple: vecinatate Moore sau von Neumann, conditii `count`,
`min`/`max`/`in`, `all`/`any`/`not`, formule de tipul `count(A) > count(B)` si probabilitati.
Automatele cu agenti, cele 1D si cele cu valori numerice apar in lista ca "Doar in aplicatia Python";
pe acestea le arata pagina Rulari salvate.

Generatorul de numere aleatoare din JavaScript nu e cel din NumPy. Ca o pornire aleatoare sa fie
totusi aceeasi ca in Python, `export_interface.py` scrie in `files.js` si generatia 0 a fiecarui
experiment cu start `random`, facuta de `cellab/initial_state.py` cu seed-ul experimentului. Pagina o
foloseste cat timp marimea, seed-ul si proportiile sunt cele din experiment; daca se schimba vreuna,
grila se face in JavaScript. Astfel, la automatele cu reguli deterministe (de exemplu Brian's Brain,
Cyclic, Voter) simularea din pagina si raspunsurile la intrebari sunt aceleasi ca in Python, generatie
cu generatie. La regulile cu probabilitati, generatia 0 e aceeasi, dar pasii urmatori trag numere
aleatoare in JavaScript, deci se despart de rularea Python; pe acestea le arata exact Rulari salvate. Editorul foloseste aceleasi coduri de eroare ca
`cellab/validator.py`, dar verificarea completa (inclusiv schema) e doar in Python.

Ce se alege in pagini (culori, modificari din editor) ramane in browser (`localStorage`); fisierele
proiectului nu sunt modificate.

## Culorile

Fiecare automat primeste culorile unei picturi celebre (Van Gogh, Klimt, Monet, Hokusai si altele),
din `interface/painting_palettes.json`: `id`, nume, pictor, an, muzeu, 6 culori si linkul imaginii
(Wikimedia Commons, domeniu public).

1. Un automat fara alegere salvata primeste o pictura dupa numele lui, deci arata mereu la fel.
2. Din cele 6 culori se aleg cele mai diferite intre ele, cate stari are automatul (`pickDistinct`);
   starea cea mai inchisa ajunge de obicei fundalul.
3. In Simulare se poate alege alta pictura, culorile din fisierul automatului sau culoarea unei singure
   stari. O stare cu lacat isi pastreaza culoarea cand se schimba pictura.
4. Daca doua stari au culori prea apropiate, apare un avertisment.
5. Alegerea se pastreaza separat de automat, in forma:

   ```json
   { "Forest Fire": { "palette": "starry_night", "locked": { "FIRE": "#F4D35E" } } }
   ```

   Rulari salvate foloseste aceeasi alegere, deci un automat arata la fel in toate paginile.

Fundalul paginii si butoanele principale iau culoarea picturii alese; grila e pusa intr-o rama, cu
o eticheta de muzeu dedesubt (numele automatului, generatia, pictura).

## Linkuri utile

- `index.html?automat=automata/cyclic.json&pictura=the_maiden&gen=120`
- `index.html?pictura=starry_night&gen=60&deschide=TREE` (deschide alegerea culorii pentru TREE)
- `questions.html?experiment=experiments/forest_fire_statement.json&raspunde=1,2,3,4,5`
- `editor.html?fisier=automata/epidemic.json`
- `runs.html?rulare=Forest_Fire_20261209_001`
