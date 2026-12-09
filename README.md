# CelLab

Sistem pentru automate celulare: utilizatorul descrie un automat (lumea ca matrice, tipurile de celule,
regulile de evolutie), sistemul il valideaza, construieste starea initiala, simuleaza N generatii,
le afiseaza si le salveaza, iar o simulare salvata poate fi reluata exact de unde a ramas.
Celulele pot avea valori numerice (de ex. nisip, caldura), regulile pot folosi formule,
iar automatele pot avea agenti care se misca pe grila (furnici, oi, lupi, masini).
La final, sistemul raspunde la 5 intrebari despre simulare (vezi mai jos).

Automatele si experimentele sunt descrise in fisiere JSON (formatul 2.0), nu in cod.
Codul nu contine nimic specific unui anumit automat.

## Instalare

Necesar: Python 3.12.

```powershell
python -m pip install -r requirements.txt
```

`requirements.txt` fixeaza versiunea NumPy: cu alta versiune, acelasi `seed` poate da alte numere aleatoare,
deci instalati exact versiunea de acolo.

## Utilizare

Toate comenzile se ruleaza din folderul proiectului (cel cu `demo.py`).

Rularea unui experiment:

```powershell
python demo.py                                         # Forest Fire, starea initiala din enunt
python demo.py experiments/rule_30_center.json
python demo.py experiments/brians_brain_random.json
python demo.py experiments/sandpile_center.json
python demo.py experiments/langtons_ant_center.json
python demo.py experiments/predator_prey_random.json
```

Demo-ul:
1. valideaza experimentul si automatul (toate erorile sunt afisate; la eroare se opreste);
2. afiseaza automatul si parametrii experimentului;
3. construieste starea initiala si simuleaza generatiile;
4. afiseaza fiecare generatie salvata (numarul de celule pe stare si grila, daca e mica);
5. salveaza rularea completa in `runs/<nume>_<data>_<nr>/`;
6. face testul de recuperare: N pasi + salvare + reincarcare + M pasi == N + M pasi dintr-o data;
7. raspunde la cele 5 intrebari;
8. deseneaza generatiile (salvate si in `evolution.png` din folderul rularii); agentii apar ca puncte colorate.

Reluarea unei rulari salvate (continua cu acelasi generator aleator, deci rezultatul e identic
cu o rulare neintrerupta):

```powershell
python demo.py --resume runs/<folderul rularii> 10
```

Teste:

```powershell
python -m pytest
```

Viteza motoarelor (milisecunde pe generatie, pentru fiecare experiment):

```powershell
python benchmark.py
```

## Ce contine o rulare salvata

| Fisier | Continut |
|---|---|
| `automaton.json` | copia automatului |
| `experiment.json` | copia experimentului |
| `generations.npz` | generatiile pastrate (dupa `storage`) |
| `last_state.npz` | ultima stare (mereu) |
| `meta.json` | versiunea formatului, data, ultima generatie, generatiile pastrate, starea completa a generatorului aleator, amprentele starilor |
| `agents.json` | doar la automatele cu agenti: agentii fiecarei generatii pastrate si ai ultimei stari, `next_agent_id` |

## Structura proiectului

```
automata/       automatele (JSON 2.0)
experiments/    experimentele (JSON 2.0)
schema/         schemele JSON pentru automat si experiment
cellab/         pachetul Python
  conventions.py      conventii comune (ordinea vecinilor, directiile, radacina proiectului)
  datatypes.py        forma datelor dupa incarcare
  validator.py        verificarea fisierelor (forma + sens)
  loader.py           incarcarea fisierelor valide
  expressions.py      formulele: citire sigura (fara eval) si calcul
  engine_cells.py     motorul de reguli pentru celule (vectorizat, NumPy)
  engine_agents.py    motorul pentru agenti (agent cu agent, apoi regulile de celule)
  reference_engine.py motorul de referinta (celula cu celula), pentru verificare
  initial_state.py    starea initiala (celule, valori, agenti)
  simulation.py       simularea (pas cu pas / N generatii)
  storage.py          salvare, reincarcare, amprente
  questions.py        cele 5 intrebari
  random_automata.py  automate aleatoare (teste si set de date)
  dataset.py          setul de date pentru reteaua neuronala (D3): configurarea, generarea, formatul pe disc
  rule_encoding.py    regula unui automat D3 ca vector de lungime 2640
  behaviour.py        eticheta unui exemplu D3 (stable / cycle / no_repeat, proportiile finale)
  evaluation.py       evaluarea retelei D3
docs/           agents.md: formatul pentru agenti; d3.md: experimentul D3 si setul de date; interface.md: interfata
interface/      paginile interfetei (HTML, se deschid direct in browser); datele lor se scriu cu export_interface.py
tests/          teste; tests/invalid/ = fisiere gresite intentionat, cu eroarea asteptata
runs/           rulari salvate (nu intra in git)
datasets/       seturile de date pentru D3; datasets/generated/ nu intra in git (se regenereaza)
```

Un fisier trece prin trei pasi: **forma** (JSON Schema) → **sens** (validator) → **incarcare** (loader).
Fiecare eroare are un cod (de ex. `UNKNOWN_STATE`), locul exact din fisier (JSON Pointer) si un mesaj.

## Formatul 2.0, pe scurt

Automat:

```json
{
  "format_version": "2.0",
  "kind": "cells",
  "name": "Forest Fire",
  "states": [
    {"name": "EMPTY", "symbol": ".", "color": "#8B6F47"},
    {"name": "TREE",  "symbol": "T", "color": "#2E7D32"},
    {"name": "FIRE",  "symbol": "F", "color": "#E4572E"}
  ],
  "neighborhood": {"type": "moore", "radius": 1},
  "rules": [
    {"from": "TREE", "to": "FIRE",  "when": {"count": "FIRE", "min": 1}},
    {"from": "FIRE", "to": "EMPTY"}
  ]
}
```

- `neighborhood.type`: `moore` (8 vecini), `von_neumann` (4), `1d` (stanga, dreapta).
- Regulile se verifica in ordine; pentru fiecare celula se aplica **prima** regula potrivita.
  Daca are `probability` si tragerea nu reuseste, se incearca regula urmatoare. Fara regula potrivita,
  celula ramane neschimbata. Toate celulele se calculeaza din generatia anterioara (sincron).
- `from`: o stare, o lista de stari sau `"*"` (orice stare).
- Conditii (`when`):
  - `{"count": "FIRE", "min": 1}`, `{"count": "ALIVE", "in": [3, 6]}` — numarul de vecini intr-o stare;
  - `{"count": ["I1", "I2", "I3"], "min": 2}` — numarul de vecini aflati in oricare din stari;
  - `{"pattern": ["ON", "OFF", "OFF"]}` — doar 1D: [stanga, celula, dreapta];
  - `{"all": [...]}`, `{"any": [...]}`, `{"not": ...}` — combinatii.
  - `{"expr": "count(B) > count(A)"}` — o formula (vezi mai jos).
- `probability`: regula se aplica doar cu aceasta probabilitate (numar sau parametru).
- `parameters`: valori numerice cu nume, folosite in `min`, `max`, `in`, `probability` si in formule;
  un experiment le poate suprascrie.
- `variables`: valori numerice ale fiecarei celule (`int` sau `float`, cu o valoare initiala),
  schimbate de `set`:

```json
"variables": [{"name": "grains", "type": "int", "default": 0}],
"rules": [
  {"from": "*", "set": {"grains": "grains - 4 * (grains >= 4) + count_where(grains >= 4)"}}
]
```

### Formule

Formulele sunt texte scurte, citite cu modulul `ast` si verificate element cu element;
nu se ruleaza niciodata cu `eval`. Sunt permise:

| Element | Exemplu |
|---|---|
| numere, variabile, parametri | `4`, `grains`, `p` |
| aritmetica | `+ - * / // %` si paranteze |
| comparatii si logica | `== != < <= > >=`, `and or not` |
| `count(S)` | cati vecini sunt in starea `S` |
| `count_where(c)` | cati vecini fac adevarata conditia `c` (numele inseamna valorile vecinului) |
| `sum(x)`, `avg(x)`, `min(x)`, `max(x)` | peste valorile vecinilor |
| `random()`, `abs(x)`, `floor(x)` | |

O conditie (`expr`) trebuie sa dea adevarat/fals, o formula `set` un numar (`1 * (...)` transforma
adevarat/fals in 1/0). Toate celulele se calculeaza din generatia anterioara, deodata (NumPy).
O impartire la 0 e o eroare doar acolo unde rezultatul e folosit.
Pentru agenti exista in plus `near(T)` si `gap()` (vezi `docs/agents.md`).

Experiment:

```json
{
  "format_version": "2.0",
  "automaton": "automata/forest_fire_stochastic.json",
  "parameters": {"p": 0.05},
  "world": {"rows": 60, "cols": 60, "boundary": "toroidal"},
  "initial_state": {"cells": {"mode": "random", "proportions": {"TREE": 0.6, "EMPTY": 0.4}}},
  "generations": 200,
  "storage": {"mode": "every", "every": 10},
  "seed": 7
}
```

- `boundary`: `toroidal` (marginile se unesc) sau `fixed` (cu `outside`: starea din afara grilei).
- Starea initiala: `fill`, `random` (proportii care dau 1), `manual` (grila din simboluri),
  `pattern` (un model pe un fundal, la o pozitie).
- `storage`: `all`, `last` sau `every` (din k in k generatii).
- `values` (optional): valorile initiale ale variabilelor: `constant` (cu `points` optionale),
  `random` (intre `min` si `max`), `manual` (grila de numere).
- `agents` (optional, la automatele cu agenti): `list` sau `random` (vezi `docs/agents.md`).
- `seed` e obligatoriu daca ceva e aleator; aceeasi valoare da mereu aceeasi simulare.

## Automate cu agenti

Un automat cu `"kind": "agents"` are tipuri de agenti (`agent_types`), ordinea in care actioneaza
(`agent_order`) si regulile lor (`agent_rules`): o conditie (`cell`, `ahead`, `near`, `expr`...)
si o lista de actiuni (`turn`, `move`, `set_cell`, `set`, `eat`, `spawn`, `die`, `first_of`).
La fiecare pas agentii actioneaza pe rand, apoi se aplica regulile de celule.
Formatul complet: [docs/agents.md](docs/agents.md).

## Cele 5 intrebari

| Intrebare | Functia (`cellab/questions.py`) |
|---|---|
| Care e starea dupa N generatii? | `state_after` |
| Cand devine sistemul stabil? | `when_stable` |
| Apare vreodata o anumita configuratie? | `find_configuration` |
| Cate celule de tipul X sunt dupa N generatii? | `count_after` |
| Intra simularea intr-un ciclu? | `find_cycle` |

Fiecare stare are o amprenta (blake2b pe celule, valori si agenti). Cand o amprenta se repeta,
simularea a intrat intr-un ciclu, iar starea dupa N generatii se afla fara a simula toate cele N.
Daca automatul foloseste noroc in timpul rularii (probabilitati, `random()`, ordine `random`,
`random_free`...), raspunsurile despre cicluri si stabilitate sunt doar observate (`"certain": false`).

## D3: reteaua care prezice comportamentul

Primind regula unui automat 2D (Moore, 2–4 stari, determinist) si starea initiala, reteaua prezice
daca sistemul devine stabil, intra intr-un ciclu sau nu se repeta in 300 de generatii, si proportia
fiecarei stari la final. Setul de date se genereaza cu:

```
python make_dataset.py datasets/configs/main.json
```

Regulile aleatoare din `datasets/random_automata/` sunt facute cu `python make_random_rules.py`.

Detalii (familia de automate, impartirea pe reguli, formatul fisierelor): [docs/d3.md](docs/d3.md).

## Interfata

Paginile din `interface/` se deschid direct in browser (dublu-click pe `interface/index.html`).
Pagina **Rulari salvate** reda generatiile calculate de Python pentru o rulare a demo-ului:

```powershell
python demo.py experiments/forest_fire_statement.json
python export_interface.py
```

Detalii (paginile, ce date citesc, culorile din picturi): [docs/interface.md](docs/interface.md).

## Automate incluse

| Automat | Fisier | Experiment | Stare |
|---|---|---|---|
| Rule 30 | `rule_30.json` | `rule_30_center.json` | functioneaza |
| Brian's Brain | `brians_brain.json` | `brians_brain_random.json` | functioneaza |
| Cyclic | `cyclic.json` | `cyclic_random.json` | functioneaza |
| Forest Fire | `forest_fire.json` | `forest_fire_statement.json`, `forest_fire_manual.json` | functioneaza |
| Forest Fire probabilist | `forest_fire_stochastic.json` | `forest_fire_stochastic_random.json` | functioneaza |
| Traffic (Rule 184) | `traffic_184.json` | `traffic_184_road.json` | functioneaza |
| Epidemie determinista | `epidemic.json` | `epidemic_center.json` | functioneaza |
| Crystal Growth | `crystal_growth.json` | `crystal_growth_center.json`, `crystal_growth_at_least_one.json` | functioneaza |
| Epidemie probabilista | `epidemic_stochastic.json` | `epidemic_stochastic_random.json` | functioneaza |
| Voter | `voter.json` | `voter_random.json` | functioneaza (formule) |
| Sandpile | `sandpile.json` | `sandpile_center.json`, `sandpile_manual.json` | functioneaza (valori numerice) |
| Diffusion | `diffusion.json` | `diffusion_point.json` | functioneaza (valori numerice) |
| Langton's Ant | `langtons_ant.json` | `langtons_ant_center.json` | functioneaza (agenti) |
| Falling Sand | `falling_sand.json` | `falling_sand_pile.json` | functioneaza (agenti) |
| Schelling | `schelling.json` | `schelling_random.json` | functioneaza (agenti) |
| Predator-Prey | `predator_prey.json` | `predator_prey_random.json` | functioneaza (agenti) |
| Ecosystem | `ecosystem.json` | `ecosystem_random.json` | functioneaza (agenti + reguli de celule) |
| Traffic with Speeds | `traffic_speeds.json` | `traffic_speeds_road.json` | functioneaza (agenti) |

## Limite asumate

Grile 1D sau 2D patrate, timp discret, vecinatate de raza 1, regulile de celule depind doar de celula
si vecinii ei din generatia anterioara. Agentii actioneaza pe rand (nu toti deodata) si vad doar
vecinatatea lor. Nu sunt suportate: grile hexagonale sau grafuri, raza > 1, reguli care
depind de generatii mai vechi, agenti care ocupa mai multe celule sau mai multi agenti pe o celula.
