"""demo.py – Demonstration script (Phases 1, 2 and 3).

Shows:
1. All configuration details (automaton parameters, world rules, initial state).
2. Generation-by-generation evolution (in console with counts/grid + Matplotlib plots).
   Automata with numeric values (Sandpile, Diffusion) also show their values;
   agent automata (Langton's Ant, Predator-Prey...) show their agents on the grid.
3. Storage: the full run is saved in runs/<name>_<date>_<nr>/.
4. The 10+10=20 state recovery test.
5. The answers to the 5 questions (state after N, stability, a configuration, counts, cycles).

Usage:
    python demo.py
    python demo.py experiments/brians_brain_random.json
    python demo.py experiments/rule_30_center.json
    python demo.py experiments/sandpile_center.json
    python demo.py experiments/predator_prey_random.json
    python demo.py --resume runs/<run folder> 10     (continue a saved run for 10 more generations)
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import Any

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

from cellab.expressions import ExpressionRuntimeError
from cellab.initial_state import create_initial_state
from cellab.loader import load_automaton, load_experiment, load_files, read_json, safe_path
from cellab.questions import count_all, find_configuration, find_cycle, state_after, when_stable
from cellab.simulation import run
from cellab.storage import load_run, save_run
from cellab.validator import has_errors, validate_automaton, validate_experiment

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_EXPERIMENT = "experiments/forest_fire_statement.json"
MAX_GENERATIONS = 100_000
QUESTION_LIMIT = 2_000      # how many generations the questions may look at
FAR_LIMIT = 20_000          # the farthest generation asked in question 1
LINE = "=" * 70


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def _print_issues(issues: list[dict[str, Any]]) -> None:
    """Print every validation issue (errors and warnings)."""
    for issue in issues:
        print(f"  [{issue['level']}] [{issue['code']}] {issue['where']}: {issue['message']}")


def _load_config(exp_path: str) -> tuple[dict, dict, dict, dict]:
    """Validate and load an experiment and its automaton with cellab.loader.load_files.

    Returns (automaton, experiment, raw_automaton, raw_experiment).
    Prints every issue found. Stops the demo if there is any error.
    """
    res = load_files(exp_path, project_root=PROJECT_ROOT)
    _print_issues(res["automaton_issues"] + res["experiment_issues"])
    if res["automaton"] is None or res["experiment"] is None:
        raise ValueError("Validation failed")
    print("✓ Schema and rule validation: OK (0 errors)")

    # load_files already checked both files; read them again, raw, for printing and saving
    raw_exp, _ = read_json(exp_path, PROJECT_ROOT)
    raw_aut, _ = read_json(raw_exp["automaton"], PROJECT_ROOT)
    return res["automaton"], res["experiment"], raw_aut, raw_exp


def _load_saved_files(raw_aut: dict, raw_exp: dict) -> tuple[dict, dict]:
    """Validate and load the automaton and experiment copies stored in a saved run."""
    issues = validate_automaton(raw_aut)
    if not has_errors(issues):
        issues = issues + validate_experiment(raw_exp, raw_aut)
    _print_issues(issues)
    if has_errors(issues):
        raise ValueError("The saved run contains invalid files")

    automaton = load_automaton(raw_aut, raw_exp)
    experiment = load_experiment(raw_exp, automaton)
    return automaton, experiment


def _code_to_symbol(automaton: dict[str, Any]) -> dict[int, str]:
    """Return a mapping from state code to its symbol character."""
    result: dict[int, str] = {}
    for symbol, code in automaton["symbols"].items():
        result[code] = symbol
    return result


def _seed_of(experiment: dict[str, Any]) -> int:
    """The experiment seed (0 for deterministic experiments without a seed)."""
    if experiment["seed"] is None:
        return 0
    return int(experiment["seed"])


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------

def _print_cell_rules(raw_aut: dict[str, Any]) -> None:
    """Print cell rules and numeric variables."""
    print(f"• Rules ({len(raw_aut['rules'])} rules):")
    for i, r in enumerate(raw_aut['rules'], 1):
        when_str = f" when {r['when']}" if "when" in r else ""
        prob_str = f" (probability {r['probability']})" if "probability" in r else ""
        set_str = f" set {r['set']}" if "set" in r else ""
        print(f"   [{i}] From '{r.get('from')}' -> '{r.get('to', '(same)')}'{when_str}{prob_str}{set_str}")
    for variable in raw_aut.get("variables", []):
        print(f"• Variable          : {variable['name']} ({variable['type']}, default {variable['default']})")


def _print_agent_details(raw_aut: dict[str, Any]) -> None:
    """Print agent types, execution order, and agent rules."""
    for agent_type in raw_aut.get("agent_types", []):
        print(f"• Agent type        : {agent_type['name']} (symbol '{agent_type['symbol']}', "
              f"can enter {agent_type['can_enter']}, attributes {agent_type.get('attributes', {})})")
    if raw_aut.get("kind") == "agents":
        print(f"• Agent order       : {raw_aut.get('agent_order', 'fixed')}")
        print(f"• Agent rules ({len(raw_aut['agent_rules'])} rules):")
        for i, r in enumerate(raw_aut["agent_rules"], 1):
            when_str = f" when {r['when']}" if "when" in r else ""
            print(f"   [{i}] {r['agent']}{when_str} do {r['do']}")


def _print_details(raw_aut: dict[str, Any], raw_exp: dict[str, Any]) -> None:
    """Print the automaton and the experiment settings."""
    print(LINE)
    print("              EXPERIMENT AND AUTOMATON DETAILS")
    print(LINE)
    print(f"• Automaton name    : {raw_aut['name']}")
    if raw_aut.get("description"):
        print(f"• Description       : {raw_aut['description']}")
    print(f"• World kind        : {raw_aut.get('kind', 'cells')}")
    print(f"• Neighborhood      : {raw_aut['neighborhood']['type']} (radius={raw_aut['neighborhood'].get('radius', 1)})")
    st_info = [f"{s['name']} (symbol '{s['symbol']}', color {s.get('color', 'N/A')})" for s in raw_aut['states']]
    print(f"• Available states  : {', '.join(st_info)}")

    if raw_aut.get("parameters") or raw_exp.get("parameters"):
        params = dict(raw_aut.get("parameters", {}))
        params.update(raw_exp.get("parameters", {}))
        print(f"• Active parameters : {params}")

    _print_cell_rules(raw_aut)
    _print_agent_details(raw_aut)

    world_cfg = raw_exp["world"]
    print(f"• Grid dimensions   : {world_cfg['rows']} rows x {world_cfg['cols']} cols")
    boundary_info = world_cfg["boundary"]
    if boundary_info == "fixed" and "outside" in world_cfg:
        boundary_info += f" (outside state: {world_cfg['outside'].get('state')})"
    print(f"• Boundary type     : {boundary_info}")

    init_cfg = raw_exp["initial_state"]["cells"]
    print(f"• Initial state     : mode '{init_cfg['mode']}'")
    agents_cfg = raw_exp["initial_state"].get("agents")
    if agents_cfg is not None:
        print(f"• Initial agents    : mode '{agents_cfg['mode']}'")
    print(f"• Total generations : {raw_exp['generations']}")
    print(f"• Storage mode      : {raw_exp.get('storage', {'mode': 'all'})}")
    if "seed" in raw_exp:
        print(f"• Random seed       : {raw_exp['seed']}")
    print(LINE)
    print()


def _print_small_grid(
    state: dict[str, Any],
    automaton: dict[str, Any],
    code_to_sym: dict[int, str],
) -> None:
    """Print the ASCII grid with agent symbols overlaid when the grid is small."""
    cells = state["cells"]
    cell_rows, cell_cols = cells.shape
    if automaton["variable_types"]:
        return    # the values say more than a grid with a single state
    if (cell_rows <= 10 and cell_cols <= 30) or cell_rows == 1:
        # an agent is drawn with its symbol over the cell it stands on
        on_cell = {(agent["row"], agent["col"]): automaton["agent_symbols"][agent["type"]]
                   for agent in state.get("agents", [])}
        for r in range(cell_rows):
            line = "".join(on_cell.get((r, c), code_to_sym.get(int(cells[r, c]), "?"))
                           for c in range(cell_cols))
            print(f"   {line}")


def _print_states(states: list[dict[str, Any]], automaton: dict[str, Any]) -> None:
    """Print the cell counts of every stored generation, and the grid if it is small."""
    print("\n" + LINE)
    print(f"         GENERATION EVOLUTION (Total stored: {len(states)})")
    print(LINE)

    code_to_sym = _code_to_symbol(automaton)
    for st in states:
        cells = st["cells"]
        counts = []
        for sname, scode in automaton["state_codes"].items():
            cnt = int(np.sum(cells == scode))
            if cnt > 0:
                counts.append(f"{sname}={cnt}")
        print(f"\n▶ Generation {st['generation']:2d} | Cell counts: {', '.join(counts)}")
        if automaton["kind"] == "agents":
            print(f"   Agents: {_agent_counts_text(st) or 'none'}")
        _print_values(st)
        _print_small_grid(st, automaton, code_to_sym)

def _agent_counts_text(state: dict[str, Any]) -> str:
    """"SHEEP=40, WOLF=6": how many agents of each type."""
    counts: dict[str, int] = {}
    for agent in state.get("agents", []):
        counts[agent["type"]] = counts.get(agent["type"], 0) + 1
    return ", ".join(f"{name}={count}" for name, count in counts.items())


def _print_values(state: dict[str, Any]) -> None:
    """Total, minimum and maximum of each variable; the whole grid if it is small."""
    for name, matrix in state.get("values", {}).items():
        print(f"   {name}: total {matrix.sum():g}, min {matrix.min():g}, max {matrix.max():g}")
        if matrix.shape[0] <= 6 and matrix.shape[1] <= 8:
            for row in matrix:
                print("      " + " ".join(f"{value:7.3g}" for value in row))


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def show_evolution(
    states: list[dict[str, Any]],
    automaton: dict[str, Any],
    max_plots: int = 12,
    save_path: Path | None = None,
) -> None:
    """Display multiple intermediate generations side by side in Matplotlib."""
    n_states = len(automaton["state_names"])
    hex_colors = [automaton["colors"][i] or "#888888" for i in range(n_states)]
    cmap = mcolors.ListedColormap(hex_colors)

    # Pick a representative sample of generations to display
    total_stored = len(states)
    if total_stored <= max_plots:
        selected = states
    else:
        indices = np.linspace(0, total_stored - 1, max_plots, dtype=int)
        selected = [states[i] for i in indices]

    num_to_show = len(selected)
    cols = min(4, num_to_show)
    rows = (num_to_show + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(3.5 * cols, 3.5 * rows))
    if num_to_show == 1:
        axes = np.array([axes])
    axes = np.ravel(axes)

    # With numeric values (Sandpile, Diffusion), show the first variable instead of the states.
    variable = next(iter(automaton["variable_types"]), None)
    if variable is not None:
        top = max(float(np.max(st["values"][variable])) for st in selected) or 1.0

    for idx, st in enumerate(selected):
        ax = axes[idx]
        if variable is not None:
            ax.imshow(st["values"][variable], cmap="viridis", vmin=0, vmax=top, interpolation="nearest")
        else:
            cells = np.asarray(st["cells"])
            ax.imshow(cells, cmap=cmap, vmin=0, vmax=n_states - 1, interpolation="nearest")
        _draw_agents(ax, st, automaton)
        gen_num = st.get("generation", idx)
        ax.set_title(f"Generation {gen_num}", fontsize=11, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

    for idx in range(num_to_show, len(axes)):
        axes[idx].axis("off")

    plt.suptitle(f"Automaton Evolution: {automaton['name']}", fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=150)
        print(f"• Plot image saved to: {save_path}")

    if plt.get_backend().lower() not in ("agg", "template", "ps", "pdf", "svg"):
        plt.show()  # Keeps window open until closed by user
    else:
        plt.close(fig)


def _draw_agents(ax, state: dict[str, Any], automaton: dict[str, Any]) -> None:
    """Every agent as a dot of its type's color, on top of the grid."""
    for name in automaton.get("agent_type_codes", {}):
        mine = [agent for agent in state.get("agents", []) if agent["type"] == name]
        if mine:
            ax.scatter([agent["col"] for agent in mine], [agent["row"] for agent in mine],
                       s=12, c=automaton["agent_colors"][name] or "#000000", marker="s",
                       edgecolors="none", label=name)


# ---------------------------------------------------------------------------
# Recovery test
# ---------------------------------------------------------------------------

def _recovery_test(automaton: dict, experiment: dict, raw_aut: dict, raw_exp: dict) -> None:
    """Run N steps, save, reload, run M more steps and compare with N+M steps in one go."""
    print("\n" + LINE)
    print("             RECOVERY TEST (SAVE, RELOAD, CONTINUE)")
    print(LINE)
    generations = int(experiment["generations"])
    storage = experiment["storage"]
    # 10 + 10 when there are enough generations, otherwise about half and half
    half = min(10, max(1, generations // 2))
    rest = min(10, generations - half)

    rng_split = np.random.default_rng(_seed_of(experiment))
    s0_split = create_initial_state(automaton, experiment, rng_split)
    res_half = run(automaton, s0_split, half, storage, rng=rng_split)
    half_dir = save_run(name=raw_aut["name"] + "_half", automaton_raw=raw_aut,
                        experiment_raw=raw_exp, run_result=res_half)

    loaded = load_run(half_dir)
    print(f"• {half} steps saved and reloaded (last saved generation = {loaded['meta']['last_generation']})")
    res_continued = run(automaton, loaded["last_state"], rest, storage, rng=loaded["rng"])
    shutil.rmtree(half_dir, ignore_errors=True)

    rng_cont = np.random.default_rng(_seed_of(experiment))
    s0_cont = create_initial_state(automaton, experiment, rng_cont)
    res_direct = run(automaton, s0_cont, half + rest, storage, rng=rng_cont)

    continued, direct = res_continued["last_state"], res_direct["last_state"]
    match = np.array_equal(continued["cells"], direct["cells"])
    for name, matrix in direct.get("values", {}).items():
        match = match and np.array_equal(continued["values"][name], matrix)
    match = match and continued.get("agents", []) == direct.get("agents", [])
    print(f"• Recovery test result ({half} + {rest} == {half + rest}): {'PASS ✓' if match else 'FAIL ✗'}")


# ---------------------------------------------------------------------------
# The 5 questions
# ---------------------------------------------------------------------------

def ask_questions(automaton: dict, experiment: dict) -> None:
    """Answer the 5 questions for this experiment, each from a fresh start (same seed)."""
    print("\n" + LINE)
    print("                      THE 5 QUESTIONS")
    print(LINE)

    def fresh_start():
        rng = np.random.default_rng(_seed_of(experiment))
        return create_initial_state(automaton, experiment, rng), rng

    generations = int(experiment["generations"])
    far = min(generations * 100, FAR_LIMIT)
    limit = QUESTION_LIMIT
    if automaton["kind"] == "agents":
        # agents act one by one, so every step costs more: look less far
        far = generations * 2
        limit = min(QUESTION_LIMIT, max(generations, 100))

    state0, rng = fresh_start()
    answer = state_after(automaton, state0, far, rng)
    how = (f"only {answer['simulated']} computed, thanks to the cycle" if answer["shortcut"]
           else f"all {answer['simulated']} computed")
    print(f"1. State after {far} generations: {_counts_text(automaton, answer['state'])}  ({how})")

    state0, rng = fresh_start()
    stable = when_stable(automaton, state0, rng, limit)
    sure = "" if stable["certain"] else " (observed; randomness could change it)"
    if stable["stable"]:
        print(f"2. Stable from generation {stable['generation']}{sure}.")
    else:
        print(f"2. Not stable: {stable['reason']}.")

    state0, rng = fresh_start()
    first_state = automaton["state_names"][0]
    target = np.zeros_like(state0["cells"])
    found = find_configuration(automaton, state0, target, rng, limit)
    if len(automaton["state_names"]) == 1:
        print("3. Not useful here: this automaton has a single state (only its values or agents change).")
    elif found["found"]:
        print(f"3. The whole grid is '{first_state}' at generation {found['generation']}.")
    else:
        never = "never (every future state was checked)" if found["certain"] else f"not in {limit} generations"
        print(f"3. The whole grid '{first_state}': {never}.")

    state0, rng = fresh_start()
    answer = state_after(automaton, state0, generations, rng)
    print(f"4. After {generations} generations: {_counts_text(automaton, answer['state'])}")

    state0, rng = fresh_start()
    cycle = find_cycle(automaton, state0, rng, limit)
    if cycle["cycle"]:
        sure = "" if cycle["certain"] else " (a repeated grid; with randomness this is not a sure cycle)"
        print(f"5. Cycle of length {cycle['length']} from generation {cycle['start']}{sure}.")
    else:
        print(f"5. No repeated state in {cycle['checked']} generations.")


def _counts_text(automaton: dict, state: dict) -> str:
    parts = []
    for name, count in count_all(automaton, state).items():
        if count > 0:
            parts.append(f"{name}={count}")
    for name, matrix in state.get("values", {}).items():
        parts.append(f"{name} total {matrix.sum():g} (max {matrix.max():g})")
    if automaton["kind"] == "agents":
        parts.append(f"agents: {_agent_counts_text(state) or 'none'}")
    return ", ".join(parts)


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def run_experiment(exp_path: str) -> None:
    """Load an experiment, simulate it, save the full run and run the recovery test."""
    automaton, experiment, raw_aut, raw_exp = _load_config(exp_path)
    _print_details(raw_aut, raw_exp)

    generations = int(experiment["generations"])
    if not 0 <= generations <= MAX_GENERATIONS:
        raise ValueError(f"generations out of bounds [0, {MAX_GENERATIONS}]: {generations}")

    rng = np.random.default_rng(_seed_of(experiment))
    state0 = create_initial_state(automaton, experiment, rng)
    print(f"✓ Initial state created (Generation 0, shape {state0['cells'].shape}).")
    result = run(automaton, state0, generations, experiment["storage"], rng=rng)
    _print_states(result["states"], automaton)

    run_dir = save_run(name=raw_aut["name"], automaton_raw=raw_aut,
                       experiment_raw=raw_exp, run_result=result)
    print(f"\n• Full run ({generations} generations) saved to:\n  {run_dir}")
    print(f"  Continue it with: python demo.py --resume {run_dir.relative_to(PROJECT_ROOT).as_posix()} 10")

    _recovery_test(automaton, experiment, raw_aut, raw_exp)
    ask_questions(automaton, experiment)

    print("\nOpening panel displaying intermediate generations evolution...")
    show_evolution(result["states"], automaton, max_plots=12, save_path=run_dir / "evolution.png")
    print("Demo completed successfully!\n")


def resume_experiment(run_dir: str, extra_generations: int) -> None:
    """Reload a saved run and simulate more generations from its last state."""
    run_path = safe_path(run_dir, PROJECT_ROOT)
    if run_path is None:
        raise ValueError(f"The run folder '{run_dir}' must be inside the project folder")
    loaded = load_run(run_path)
    automaton, experiment = _load_saved_files(loaded["automaton_raw"], loaded["experiment_raw"])
    _print_details(loaded["automaton_raw"], loaded["experiment_raw"])

    start = loaded["last_state"]["generation"]
    print(f"✓ Reloaded {run_dir} at generation {start}; simulating {extra_generations} more.")
    result = run(automaton, loaded["last_state"], extra_generations, experiment["storage"], rng=loaded["rng"])
    _print_states(result["states"], automaton)

    new_dir = save_run(name=loaded["automaton_raw"]["name"], automaton_raw=loaded["automaton_raw"],
                       experiment_raw=loaded["experiment_raw"], run_result=result)
    print(f"\n• Continued run (generations {start}..{start + extra_generations}) saved to:\n  {new_dir}")
    show_evolution(result["states"], automaton, max_plots=12, save_path=new_dir / "evolution.png")


def main(argv: list[str]) -> int:
    """Command line entry point. Returns the exit code."""
    try:
        if len(argv) >= 1 and argv[0] == "--resume":
            if len(argv) != 3:
                print("Usage: python demo.py --resume runs/<run folder> <generations>")
                return 2
            resume_experiment(argv[1], int(argv[2]))
        elif len(argv) <= 1:
            run_experiment(argv[0] if argv else DEFAULT_EXPERIMENT)
        else:
            print("Usage: python demo.py [experiments/<file>.json]")
            return 2
    except NotImplementedError as error:
        print(f"\nNot supported yet: {error}")
        return 1
    except (ValueError, FileNotFoundError, ExpressionRuntimeError) as error:
        print(f"\nStopped: {error}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
