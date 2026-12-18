"""
Test del tetto di capacità sui pesi delle opzioni (workflow/specs/option-capacity-weights.md, Task 3): ogni istanza si
risolve due volte con il metodo attuale (repair elastico, finestre fisse M*, average linkage con M dentro le unioni), con la
similarità attuale (sim_capacity_cap = False) e con quella nuova (True). Solo euristica: il file dell'istanza (opzioni già
estese dal modello completo) si copia dalla cartella della campagna A, il valore del modello completo si legge da lì.

Istanze (48, decise con il leader il 18/12/2026), dove la correzione agisce:
- CPA A3 (domanda 1-9): q = 4 e 9, 6 offset, repliche 0 e 1 -> 24;
- SS-CFL A2 con r = 2: q = 4, 6 offset, repliche 0 e 1 -> 12;
- SS-CFL A1 (r = 3): q = 4 e 9, 6 offset, replica 0 -> 12.
Un'istanza senza file nella cartella della campagna si salta (e si dice). Scrive in una cartella propria, una per macchina;
rilanciando riprende dai run non ancora fatti. Il riepilogo è in analysis/capacity_cap_test.py.

    python code/capacity_cap_test.py             # CPA e SS-CFL, poi il riepilogo
    python code/capacity_cap_test.py ss          # un problema solo (cpa, ss)
"""
import argparse
import os
from dataclasses import replace

import main as cpa
import main_cfl as cfl
import partition_test as pt
from stress_test import MACHINE, THREADS, check_license, save_machine_info


OUT = f"results/capacity_cap_test_{MACHINE}"
PROBLEMS = ("cpa", "ss")
SOURCE = {"cpa": cpa.OUT_A, "ss": cfl.OUT_A["ss"]}
# versioni: similarità attuale e nuova (tetto di capacità), una dopo l'altra sulla stessa istanza
VERSIONS = {"current": False, "cap": True}


def current_method(problem: str) -> dict:
    """Metodo attuale: lotto a finestre con le finestre fisse M* (regola 1, H36) e l'average linkage con M* (H35)."""
    window = cpa.WINDOW_METHOD if problem == "cpa" else cfl.WINDOW_METHOD
    return dict(window, improve_mode="fixed_window", partitioner="average_capped")


def test_settings(problem: str) -> list:
    if problem == "cpa":
        base = cpa._independent_seeds([cpa._quadrant_settings(q, o, s, demand_min=1, demand_max=9)
                                       for q in (4, 9) for o in cpa.OFFSETS for s in (0, 1)])
    else:
        base = (cfl._independent_seeds([cfl._quadrant_settings("ss", 4, f, s, capacity_ratio=2.0)
                                        for f in cfl.OFFSETS for s in (0, 1)])
                + cfl._independent_seeds([cfl._quadrant_settings("ss", q, f, 0) for q in (4, 9) for f in cfl.OFFSETS]))
    return [replace(st, **current_method(problem)) for st in base]


def run_problem(problem: str, settings: list, out_dir: str, threads: int, source: str):
    pt.check_threads(out_dir, threads)
    save_machine_info(out_dir, threads)
    available = [st for st in settings if os.path.isfile(os.path.join(source, "instances", f"{st.instance_id}.json.gz"))]
    if len(available) < len(settings):
        print(f"{problem}: {len(settings) - len(available)} istanze senza file in {source}, saltate")
    runner = pt.make_runner(problem, out_dir, threads)
    for i, st in enumerate(available, start=1):
        pt.prepare_instance(runner, st, source)
        for version, cap in VERSIONS.items():   # una dopo l'altra: se il test si interrompe le coppie fatte sono complete
            runner.run(replace(st, sim_capacity_cap=cap), run_global=False,
                       label=f"{problem} {version} q={st.n_quadrants} offset={st.offset}  {i}/{len(available)}")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))    # i percorsi dei risultati sono relativi a code/
    parser = argparse.ArgumentParser(description="Test del tetto di capacità sui pesi delle opzioni (solo euristica)")
    parser.add_argument("problems", nargs="*", help="problemi (cpa, ss); default: tutti e due")
    parser.add_argument("--threads", type=int, default=THREADS, help=f"thread di Gurobi (default: {THREADS})")
    args = parser.parse_args()
    invalid = [p for p in args.problems if p not in PROBLEMS]
    if invalid:
        parser.error(f"problemi non validi: {invalid} (scegliere tra {', '.join(PROBLEMS)})")

    check_license()
    for problem in [p for p in PROBLEMS if p in args.problems] or PROBLEMS:
        run_problem(problem, test_settings(problem), os.path.join(OUT, problem), args.threads, SOURCE[problem])

    from analysis.capacity_cap_test import report
    report(OUT)
