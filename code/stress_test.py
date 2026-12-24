"""
Stress test per M* su una macchina nuova: tempo del modello completo al crescere della dimensione, per i tre problemi.

Usa le stesse funzioni e gli stessi parametri degli stress test di main.py e main_cfl.py, ma scrive in cartelle proprie
(una per macchina) e alla fine si ferma, senza lanciare campagne. Rilanciando riprende dai run non ancora fatti.

    python code/stress_test.py                  # SS-CFL, poi MS-CFL, poi CPA
    python code/stress_test.py ss               # un problema solo (ss, sd, cpa)
    python code/stress_test.py --threads 16 --short     # confronto tra thread: cartelle proprie, fino a poco oltre M*
    python code/stress_test.py cpa_het          # CPA con domanda 1-9 e capacità {4, 5} bilanciate (Task 12.3)
"""
import argparse
import json
import os
import platform

import matplotlib
matplotlib.use("Agg")       # grafici solo su file: con le finestre (Tk) il processo si interrompe dopo il primo grafico

import gurobipy as gp
import pandas as pd

import main as cpa
import main_cfl as cfl
from caps.cfl.scalability.cfl_runner import _git_version
from caps.cfl.scalability.cfl_stress_test import run_cfl_stress_test
from caps.mcpa.scalability.mcpa_stress_test import run_mcpa_stress_test


MACHINE = "i7-10700"        # entra nel nome delle cartelle: i tempi di macchine diverse non si mescolano
THREADS = 8                 # core fisici di questa macchina
CPA_CAPACITY = 5            # capacità base della campagna A (confermata dal leader il 15/12/2026)
# CPA eterogeneo (Task 12.3 di workflow/specs/scale-test.md, decisione del leader del 24/12/2026): domanda per coppia in
# [1, 9] (media 5) bilanciata per blocco, capacità dei nodi interni in {4, 5} bilanciata (media 4,5); stessa istanza
# della variante "het" di scale_regime.py
CPA_HET = dict(resources_capacity=4, capacity_max=5, demand_range=(1, 9))

OUT_DIRS = {
    "ss": f"results/cfl/ss/stress_test_r3_{MACHINE}",
    "sd": f"results/cfl/sd/stress_test_r3_{MACHINE}",
    "cpa": f"results/mcpa/stress_test_c{CPA_CAPACITY}_{MACHINE}",
    "cpa_het": f"results/mcpa/stress_test_het_{MACHINE}",
}

# --short: ultima dimensione da provare, poco oltre M* (l'ultima completa negli stress test a 8 thread del 15/12/2026)
SHORT_N_MAX = {"ss": 250, "sd": 500, "cpa": 150, "cpa_het": 150}


def out_dir_for(problem: str, threads: int) -> str:
    """Con un numero di thread diverso da quello della macchina si scrive in una cartella a parte."""
    return OUT_DIRS[problem] + (f"_t{threads}" if threads != THREADS else "")


def check_license():
    """Con la licenza ridotta di pip i run fallirebbero e verrebbero registrati come time limit: meglio fermarsi subito."""
    with gp.Env(params={"OutputFlag": 0}) as env, gp.Model(env=env) as m:
        m.addVars(2500, obj=1.0)    # oltre il limite di 2000 variabili della licenza ridotta
        m.optimize()


def check_threads(out_dir: str, threads: int):
    """I run già presenti nella cartella devono avere lo stesso numero di thread."""
    runs_file = os.path.join(out_dir, "stress_runs.csv")
    if os.path.isfile(runs_file):
        found = set(pd.read_csv(runs_file)["threads"])
        if found != {threads}:
            raise SystemExit(f"{runs_file} contiene run con thread {sorted(found)}, richiesti {threads}: non si mescolano.")


def save_machine_info(out_dir: str, threads: int):
    cpu = platform.processor()
    if os.path.isfile("/proc/cpuinfo"):
        with open("/proc/cpuinfo") as f:
            cpu = next((line.split(":", 1)[1].strip() for line in f if line.startswith("model name")), cpu)
    info = {"cpu": cpu, "logical_cpus": os.cpu_count(), "threads": threads, "system": platform.system(),
            "python": platform.python_version(), "gurobi": ".".join(map(str, gp.gurobi.version())),
            "code_version": _git_version()}
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "machine.json"), "w") as f:
        json.dump(info, f, indent=2)


def run_stress(problem: str, out_dir: str, threads: int, **overrides):
    """overrides: solo per le prove locali su istanze piccole (n_start, n_max, n_seeds, time_limit...)."""
    check_threads(out_dir, threads)
    save_machine_info(out_dir, threads)
    if problem in ("cpa", "cpa_het"):
        params = dict(resources_capacity=CPA_CAPACITY, grid_side=cpa.BASE_GRID_SIDE, k=cpa.K)
        if problem == "cpa_het":
            params.update(CPA_HET)
        return run_mcpa_stress_test(out_dir, threads=threads, **{**params, **overrides})
    cfg = cfl.STRESS[problem]
    params = dict(opening_cost_scale=cfl.OPENING_COST_SCALE, capacity_ratio=cfl.BASE_CAPACITY_RATIO, density=cfl.DENSITY,
                  clients_per_facility=cfl.CLIENTS_PER_FACILITY, k=cfl.K, n_start=cfg["n_start"], step=cfg["step"],
                  n_max=cfg["n_max"], **cfl.STRESS_STOP)
    return run_cfl_stress_test(problem, out_dir, threads=threads, **{**params, **overrides})


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))    # i percorsi dei risultati sono relativi a code/
    parser = argparse.ArgumentParser(description="Stress test per M* (senza campagne)")
    parser.add_argument("problem", nargs="*", default=["ss", "sd", "cpa"],
                        help="ss, sd, cpa, cpa_het (default: ss, sd, cpa, in quest'ordine)")
    parser.add_argument("--threads", type=int, default=THREADS, help=f"thread di Gurobi (default: {THREADS})")
    parser.add_argument("--short", action="store_true", help=f"si ferma poco oltre M*: {SHORT_N_MAX}")
    args = parser.parse_args()
    invalid = [p for p in args.problem if p not in OUT_DIRS]
    if invalid:
        parser.error(f"problemi non validi: {invalid} (scegliere tra {', '.join(OUT_DIRS)})")

    check_license()
    for problem in args.problem:
        out_dir = out_dir_for(problem, args.threads)
        print(f"\n===== stress test {problem}: {out_dir} ({args.threads} thread) =====", flush=True)
        run_stress(problem, out_dir, args.threads, **({"n_max": SHORT_N_MAX[problem]} if args.short else {}))
    print("\nStress test conclusi: scegliere M* dai grafici.")
