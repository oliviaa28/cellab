# Automate cu agenti (`"kind": "agents"`)

Un automat cu agenti are, pe langa grila de celule, **agenti**: entitati care stau pe cate o celula,
au un tip si atribute proprii si se misca. Exemple incluse: Langton's Ant, Falling Sand, Schelling,
Predator-Prey, Ecosystem, Traffic with Speeds.

Un agent, in starea simularii:

```json
{"id": 3, "type": "WOLF", "row": 5, "col": 7, "attributes": {"energy": 4}}
```

- `id` e unic in toata simularea si nu se refoloseste (un agent nou primeste `next_agent_id`,
  care se pastreaza in stare si la salvare);
- pe o celula sta cel mult un agent;
- atributele sunt numere, cu exceptia lui `direction`, care e una din cele 8 directii
  `N, NE, E, SE, S, SW, W, NW`.

## Ce se adauga in automat

```json
{
  "kind": "agents",
  "agent_types": [
    {"name": "WOLF", "symbol": "w", "color": "#3D3D3D",
     "can_enter": ["FIELD"],
     "attributes": {"energy": 6}}
  ],
  "agent_order": "random",
  "agent_rules": [
    {"agent": "WOLF", "when": {"expr": "energy <= 0"}, "do": [{"die": true}]},
    {"agent": "WOLF", "do": [{"set": {"energy": "energy - 1"}}, {"move": "random_free"}]}
  ],
  "rules": []
}
```

- `agent_types`: numele (diferit de numele starilor), simbolul (un caracter, diferit de simbolurile
  starilor), culoarea, `can_enter` (starile pe care poate sta: o lista sau `"*"`) si atributele cu
  valorile lor initiale.
- `agent_order`: ordinea in care actioneaza agentii la fiecare pas:
  - `fixed`: dupa `id`;
  - `random`: o ordine noua la fiecare pas (necesita `seed`);
  - `bottom_up`: de jos in sus (apoi dupa coloana, apoi dupa `id`), ca nisipul sa cada corect.
- `agent_rules`: regulile; fiecare agent foloseste **prima** regula a tipului lui a carei conditie
  e adevarata (sau care nu are conditie) si face actiunile ei, in ordine.
- `rules`: reguli de celule, ca la automatele obisnuite (de exemplu iarba care creste la loc).

## Un pas (o generatie)

1. Agentii actioneaza **pe rand**, in ordinea `agent_order`. Spre deosebire de celule, un agent
   vede ce au facut agentii dinaintea lui in acelasi pas: o celula tocmai eliberata e libera,
   o celula tocmai colorata are noua stare.
2. Un agent eliminat inainte de randul lui (mancat) nu mai actioneaza. Un agent nou (`spawn`)
   actioneaza abia de la pasul urmator.
3. Dupa agenti, regulile de celule se aplica o data, sincron, pe celulele lasate de agenti
   (acelasi motor ca la automatele de celule).
4. `generation` creste cu 1.

O celula este **libera** pentru un tip de agent daca e in grila (sau grila e toroidala), starea ei
e in `can_enter` si nu sta nimeni pe ea. In afara unei grile `fixed`, celula are starea `outside`
si nu e libera niciodata.

## Conditii (`when`)

| Conditie | Inseamna |
|---|---|
| `{"cell": "WHITE"}` sau `{"cell": ["A", "B"]}` | celula agentului e in una din stari |
| `{"ahead": "free"}` | celula din fata (dupa `direction`) e libera |
| `{"ahead": "WALL"}` sau o lista | celula din fata e in una din stari |
| `{"near": "SHEEP", "min": 1, "max": 3}` | cati agenti de tipul dat sunt in vecinatate (`min`/`max` pot fi parametri) |
| `{"expr": "energy > 2 and near(SHEEP) > 0"}` | o formula |
| `{"all": [...]}`, `{"any": [...]}`, `{"not": ...}` | combinatii |

Vecinatatea e cea a automatului (`moore`, `von_neumann` sau `1d`).

## Actiuni (`do`)

Fiecare actiune reuseste sau nu. O actiune nereusita nu le opreste pe celelalte (doar `die` le opreste).

| Actiune | Ce face | Nu reuseste daca |
|---|---|---|
| `{"turn": "left"}` / `"right"` / `"back"` | se roteste 90° / 90° / 180° | — |
| `{"move": "forward"}` | un pas in directia lui | celula din fata nu e libera |
| `{"move": "forward", "steps": "speed"}` | pana la `steps` pasi (o formula), se opreste la prima celula ocupata | voia sa mearga si n-a putut nici un pas |
| `{"move": "S"}` (orice directie) | un pas in directia data | celula nu e libera |
| `{"move": "random_free"}` | pe o celula vecina libera, la intamplare | nu are vecini liberi |
| `{"move": "anywhere"}` | pe o celula libera oarecare din grila | grila e plina |
| `{"move": "toward", "target": "SHEEP"}` | pe vecinul liber cel mai apropiat de un agent tinta (distanta in pasi de rege) | nu exista tinte sau nu se poate apropia |
| `{"set_cell": "BLACK"}` | schimba starea celulei lui, imediat | — |
| `{"set": {"energy": "energy - 1"}}` | calculeaza atributele, pe rand | — |
| `{"eat": "SHEEP"}` | elimina primul agent de acel tip din vecinatate | nu are un astfel de vecin |
| `{"spawn": "WOLF", "attributes": {"energy": "energy / 2"}}` | pune un agent nou pe o celula vecina libera, la intamplare | nu are vecini liberi |
| `{"die": true}` | agentul dispare; restul actiunilor nu se mai fac | — |
| `{"first_of": [optiune, ...]}` | face prima optiune care reuseste | nicio optiune nu reuseste |

O optiune din `first_of` este o actiune sau o lista de actiuni. Optiunea "reuseste" daca reuseste
prima ei actiune; atunci se fac si celelalte. Exemplu (un lup se inmulteste doar daca are loc
pentru pui, si abia atunci isi injumatateste energia):

```json
{"first_of": [[{"spawn": "WOLF", "attributes": {"energy": "floor(energy / 2)"}},
               {"set": {"energy": "floor(energy / 2)"}}]]}
```

## Formule pentru agenti

Aceleasi formule ca la celule (vezi README), calculate pentru un singur agent. Numele sunt
atributele numerice ale agentului si parametrii automatului. In plus:

- `count(S)`: cate celule din jurul agentului sunt in starea `S`;
- `near(T)`: cati agenti de tipul `T` sunt in jurul agentului;
- `gap()`: cate celule libere sunt in fata agentului, una dupa alta.

`count_where`, `sum`, `avg`, `min`, `max` nu au sens pentru un agent si sunt refuzate.
`random()` da un numar nou de fiecare data cand formula se calculeaza.

## Agentii initiali (in experiment)

```json
"initial_state": {
  "cells": {"mode": "fill", "state": "WHITE"},
  "agents": {"mode": "list", "agents": [
    {"type": "ANT", "position": [40, 40], "attributes": {"direction": "N"}}
  ]}
}
```

sau, la intamplare (necesita `seed`):

```json
"agents": {"mode": "random", "counts": {"SHEEP": 200, "WOLF": 3}}
```

- `list`: agentii primesc `id` 0, 1, 2... in ordinea din lista; atributele nescrise iau valorile
  din tipul lor.
- `random`: tipurile se pun in ordinea scrisa, fiecare pe celule diferite, alese la intamplare
  dintre cele libere pe care le poate ocupa.

## Ce verifica validatorul

| Cod | Exemplu |
|---|---|
| `UNKNOWN_AGENT_TYPE` | o regula, `near`, `eat`, `spawn`, `target` sau un agent initial folosesc un tip nedefinit |
| `UNKNOWN_STATE` | o stare nedefinita in `can_enter`, `cell`, `ahead`, `set_cell` |
| `UNKNOWN_VARIABLE` | `set` sau un agent initial foloseste un atribut nedeclarat |
| `BAD_ATTRIBUTE` | `direction` invalid; `turn`/`move: forward`/`ahead` fara `direction`; `direction` schimbat cu `set` |
| `AGENT_PLACEMENT` | doi agenti initiali pe aceeasi celula; mai multi agenti decat celule |
| `OUT_OF_BOUNDS` | un agent initial in afara lumii |
| `MISSING_SEED` | ordine `random`, `random_free`, `anywhere`, `spawn`, `random()` sau agenti initiali `random` fara `seed` |
| `IMPOSSIBLE_COUNT` | `near` cu `min`/`max` imposibil (de ex. 9 vecini in Moore) |
| `SCHEMA` | o actiune scrisa gresit; `toward` fara `target`; agenti intr-un automat `cells` |

Un agent initial pus pe o celula pe care nu o poate ocupa e semnalat la crearea starii initiale,
fiindca starea celulelor poate fi aleatoare.

## Salvare

Pentru automatele cu agenti, rularea salvata are in plus `agents.json`: agentii fiecarei generatii
pastrate, agentii ultimei stari si `next_agent_id`. Reluarea continua exact ca o rulare neintrerupta.
