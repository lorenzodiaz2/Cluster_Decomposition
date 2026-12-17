"""
Confronto del passo di miglioramento a finestre fisse con quello attuale (Task 15 di
workflow/specs/improvement-neighbourhoods.md). Solo euristica, senza modello completo; partizione sempre con l'average
linkage con M dentro le unioni ("average_capped").

Versioni: "current" = passo attuale (zona intera, poi finestre con t*); "fixed" = finestre fisse M*, regola 1;
"fixed_new" = finestre fisse M*, regola 2 (prima le entità non ancora viste nel giro). Lotti:
- base: le 90 istanze di partition_test.py, tutte e tre le versioni; nel riepilogo anche "tree" = run già fatti lì
  (average linkage con albero e taglio, passo attuale), per separare l'effetto della partizione da quello del passo;
- scale: istanze di scala già risolte dal modello completo (CPA e MS-CFL offset casuali, SS-CFL offset fissi), solo le due
  regole delle finestre fisse.
Scrive in una cartella propria, una per macchina; rilanciando riprende dai run non ancora fatti.

    python code/window_test.py                   # base e poi scale, tutti i problemi, e il riepilogo
    python code/window_test.py base cpa          # un lotto e un problema
    python code/window_test.py --report          # solo il riepilogo dei run già fatti
"""
import argparse
import os
from dataclasses import replace

import pandas as pd

import main as cpa
import main_cfl as cfl
import partition_test as pt
from stress_test import MACHINE, THREADS, check_license, save_machine_info
from utils import implementation


OUT = f"results/window_test_{MACHINE}"
PROBLEMS = ("cpa", "ss", "sd")
M_STAR = {"cpa": cpa.M_STAR, **cfl.M_STAR}
IMPROVE_MODE = {"current": "window", "fixed": "fixed_window", "fixed_new": "fixed_window_new"}
VERSIONS = {"base": ("current", "fixed", "fixed_new"), "scale": ("fixed", "fixed_new")}
PAIRS = (("fixed_new", "fixed"), ("fixed", "current"), ("fixed_new", "current"), ("current", "tree"))
# cartelle da cui si copiano i file delle istanze; quelle con il modello completo danno anche il valore di riferimento
SOURCE = {"base": {"cpa": cpa.OUT_A, "ss": cfl.OUT_A["ss"], "sd": os.path.join(pt.OUT, "sd")},
          "scale": {"cpa": cpa.OUT_SCALE_RANDOM, "ss": cfl.OUT_SCALE["ss"], "sd": cfl.OUT_SCALE_RANDOM["sd"]}}


def test_settings(batch: str, problem: str) -> list:
    if batch == "base":
        settings = pt.test_settings(problem)
    elif problem == "cpa":
        settings = [replace(st, **cpa.WINDOW_METHOD) for st in cpa.campaign_scale_random()]
    else:
        base = cfl.campaign_scale(problem) if problem == "ss" else cfl.campaign_scale_random(problem)
        settings = [replace(st, **cfl.WINDOW_METHOD) for st in base]
    return [replace(st, partitioner="average_capped") for st in settings]


def run_batch(batch: str, problem: str, settings: list, out_dir: str, threads: int, source: str):
    pt.check_threads(out_dir, threads)
    save_machine_info(out_dir, threads)
    available = [st for st in settings
                 if os.path.isfile(os.path.join(source, "instances", f"{st.instance_id}.json.gz"))]
    if len(available) < len(settings):      # SS-CFL di scala: non tutte le istanze sono state risolte dal modello completo
        print(f"{batch} {problem}: {len(settings) - len(available)} istanze senza file in {source}, saltate")
    runner = pt.make_runner(problem, out_dir, threads)
    for i, st in enumerate(available, start=1):
        pt.prepare_instance(runner, st, source)
        for version in VERSIONS[batch]:     # una dopo l'altra: se la prova si interrompe i confronti fatti sono completi
            runner.run(replace(st, improve_mode=IMPROVE_MODE[version]), run_global=False,
                       label=f"{batch} {problem} {version} q={st.n_quadrants}  {i}/{len(available)}")


# ------------------------------------------------------------------ riepilogo

def run_record(r: dict, problem: str, reference: float | None) -> dict:
    """Le misure di un run usate nel riepilogo. ok = soluzione ammissibile, senza guardare il tempo."""
    ok = not r["error"] and bool(r.get("heuristic_feasible"))
    ub = r.get("heuristic_UB") if ok else None
    released = r.get("released_agents") if problem == "cpa" else r.get("released_clients")
    step = [r.get("improve_model_time"), r.get("improve_resolution_time")]
    return {"ok": ok, "UB": ub, "gap": 100 * (ub - reference) / reference if ok and reference else None,
            "time": r.get("heuristic_time"), "step_time": sum(t or 0 for t in step), "step_gurobi": step[1] or 0,
            "step_other": step[0] or 0, "stop": r.get("improve_stop_reason"),
            "windows": r.get("improve_n_subproblems"), "passes": r.get("improve_n_passes"),
            "window_max": (r.get("improve_size_max") or 0) / M_STAR[problem],
            "released": (released or 0) / M_STAR[problem], "error": r["error"]}


def build_table(out_root: str) -> pd.DataFrame:
    """Una riga per istanza e versione."""
    mode_to_version = {mode: version for version, mode in IMPROVE_MODE.items()}
    table = []
    for batch in VERSIONS:
        for problem in PROBLEMS:
            rows = [(mode_to_version[r["improve_mode"]], r) for r in pt.read_rows(os.path.join(out_root, batch, problem))]
            if not rows:
                continue
            done = {r["instance_id"] for _, r in rows}
            if batch == "base":
                rows += [("tree", r) for r in pt.read_rows(os.path.join(pt.OUT, problem))
                         if r["partitioner"] == "average" and r["instance_id"] in done]
            reference = pt.best_known(SOURCE[batch][problem])
            table += [{"batch": batch, "problem": problem, "instance_id": r["instance_id"], "q": r["n_quadrants"],
                       "offset": r["offset"], "version": version,
                       **run_record(r, problem, reference.get(r["instance_id"]))} for version, r in rows]
    return pd.DataFrame(table)


def print_report(table: pd.DataFrame):
    for (batch, problem), t in table.groupby(["batch", "problem"], sort=False):
        print(f"\n=== {batch} {problem}: {t['instance_id'].nunique()} istanze")
        summary = []
        for version, v in t.groupby("version", sort=False):
            gap = v["gap"].dropna().astype(float)
            summary.append({"versione": version, "run": len(v), "senza soluzione": int((~v["ok"]).sum()),
                            "oltre 1800 s": int((v["time"].astype(float) > 1800).sum()),
                            "gap mediano %": gap.median(), "gap max %": gap.max(),
                            "gap entro 10%": f"{int((gap <= 10).sum())}/{len(gap)}",
                            "tempo mediano": v["time"].astype(float).median(), "passo mediano": v["step_time"].median(),
                            "  di cui Gurobi": v["step_gurobi"].median(), "  di cui resto": v["step_other"].median(),
                            "passo max": v["step_time"].max(), "finestre": v["windows"].astype(float).median(),
                            "giri": v["passes"].astype(float).median(),
                            "fermati dal tempo": int((v["stop"] == "budget").sum()),
                            "finestra max / M*": v["window_max"].max(), "rilasciate max / M*": v["released"].max()})
        print(pd.DataFrame(summary).set_index("versione").round(2).T.to_string())
        cost = t[t["ok"]].pivot(index="instance_id", columns="version", values="UB").astype(float)
        for a, b in PAIRS:
            if a in cost and b in cost:
                both = cost[[a, b]].dropna()
                both = both[both[b] > 0]
                if len(both):
                    diff = 100 * (both[a] - both[b]) / both[b]
                    print(f"costo {a} rispetto a {b}: mediana {diff.median():+.2f}%, media {diff.mean():+.2f}%, da "
                          f"{diff.min():+.2f}% a {diff.max():+.2f}%  (migliore {(diff < 0).sum()}, uguale "
                          f"{(diff == 0).sum()}, peggiore {(diff > 0).sum()})")
        for error in t["error"].dropna().unique():
            print("errore:", error)


def report(out_root: str):
    table = build_table(out_root)
    if table.empty:
        print("Nessun run da riepilogare.")
        return
    table.to_csv(os.path.join(out_root, "runs.csv"), index=False)
    print_report(table)


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))    # i percorsi dei risultati sono relativi a code/
    parser = argparse.ArgumentParser(description="Confronto del passo a finestre fisse con quello attuale (solo euristica)")
    parser.add_argument("what", nargs="*", help="lotti (base, scale) e problemi (cpa, ss, sd); default: tutti")
    parser.add_argument("--threads", type=int, default=THREADS, help=f"thread di Gurobi (default: {THREADS})")
    parser.add_argument("--report", action="store_true", help="stampa solo il riepilogo dei run già fatti")
    args = parser.parse_args()
    invalid = [w for w in args.what if w not in VERSIONS and w not in PROBLEMS]
    if invalid:
        parser.error(f"argomenti non validi: {invalid} (scegliere tra {', '.join([*VERSIONS, *PROBLEMS])})")

    if not args.report:
        check_license()
        implementation.configure(fast_similarity=True)      # stessi valori della versione completa, solo più veloce
        for batch in [b for b in VERSIONS if b in args.what] or list(VERSIONS):
            for problem in [p for p in PROBLEMS if p in args.what] or PROBLEMS:
                run_batch(batch, problem, test_settings(batch, problem), os.path.join(OUT, batch, problem), args.threads,
                          SOURCE[batch][problem])
    report(OUT)
