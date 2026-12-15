"""
Confronto tra NJ e average linkage sul metodo completo (solo euristica, senza modello completo).

Istanze: configurazione base della campagna A con 4 e 9 blocchi, solo gli offset in cui le due partizioni sono diverse
(con i blocchi separati entrambe ritrovano i blocchi). Ogni istanza si risolve due volte, con le stesse opzioni: CPA e
SS-CFL usano quelle della campagna A (già estese se serviva al modello completo), MS-CFL quelle iniziali.
Scrive in una cartella propria, una per macchina; rilanciando riprende dai run non ancora fatti.

    python code/partition_test.py                # CPA, SS-CFL, MS-CFL e poi il riepilogo
    python code/partition_test.py ss             # un problema solo (cpa, ss, sd)
    python code/partition_test.py --report       # solo il riepilogo dei run già fatti
"""
import argparse
import gzip
import json
import os
import shutil
from dataclasses import replace

import pandas as pd

import main as cpa
import main_cfl as cfl
from caps.cfl.scalability.cfl_runner import CFL_Runner
from caps.mcpa.scalability.mcpa_runner import MCPA_Runner
from stress_test import MACHINE, THREADS, check_license, save_machine_info
from utils import implementation


OUT = f"results/partition_test_{MACHINE}"
PARTITIONERS = ("nj", "average")
Q = (4, 9)
OFFSETS = {"cpa": (0, 1, 2, 5), "ss": (-2, 0, 5), "sd": (0, 5)}
CAMPAIGN = {"cpa": cpa.OUT_A, "ss": cfl.OUT_A["ss"], "sd": None}     # istanze già risolte dal modello completo
TIME_LIMIT = 1800           # oltre, il run conta come fallito (regola del paper)
MAX_COST_DIFF = 0.5         # %, differenza mediana di costo accettata (decisa dal leader prima dei run, 15/12/2026)


def test_settings(problem: str) -> list:
    base = cpa.campaign_A_base() if problem == "cpa" else cfl.campaign_A_base(problem)
    method = cpa.WINDOW_METHOD if problem == "cpa" else cfl.WINDOW_METHOD
    return [replace(st, **method) for st in base if st.n_quadrants in Q and st.offset in OFFSETS[problem]]


def make_runner(problem: str, out_dir: str, threads: int):
    if problem == "cpa":
        return MCPA_Runner(out_dir, threads=threads, nb_max_size=cpa.M_STAR, nb_target_time=cpa.T_STAR)
    return CFL_Runner(out_dir, threads=threads, nb_max_size=cfl.M_STAR[problem], nb_target_time=cfl.T_STAR[problem])


def prepare_instance(runner, st, campaign_dir: str | None):
    """
    Mette il file dell'istanza nella cartella della prova: copiato dalla campagna A, oppure generato con le opzioni
    iniziali. Il riferimento vuoto dice al runner che il modello completo qui non c'è: le colonne global_* restano vuote.
    """
    name = f"{st.instance_id}.json.gz"
    path = os.path.join(runner.instances_dir, name)
    if not os.path.isfile(path):
        tmp = path + ".tmp"         # rinominato alla fine: un'interruzione non lascia un file a metà
        if campaign_dir:
            shutil.copyfile(os.path.join(campaign_dir, "instances", name), tmp)
        else:
            data = runner._instance_data(st, st.make_environment(), {})
            with gzip.open(tmp, "wt") as f:
                json.dump(data, f)
        os.replace(tmp, path)
    runner.global_references.setdefault(st.instance_id, {"id": None})


def check_threads(out_dir: str, threads: int):
    found = {r["threads"] for r in read_rows(out_dir)}
    if found - {threads}:
        raise SystemExit(f"{out_dir} contiene run con thread {sorted(found)}, richiesti {threads}: non si mescolano.")


def run_problem(problem: str, settings: list, out_dir: str, threads: int, campaign_dir: str | None):
    check_threads(out_dir, threads)
    save_machine_info(out_dir, threads)
    runner = make_runner(problem, out_dir, threads)
    for i, st in enumerate(settings, start=1):
        prepare_instance(runner, st, campaign_dir)
        for partitioner in PARTITIONERS:        # uno dopo l'altro: se la prova si interrompe le coppie fatte sono complete
            runner.run(replace(st, partitioner=partitioner), run_global=False,
                       label=f"{problem} {partitioner} q={st.n_quadrants} offset={st.offset}  {i}/{len(settings)}")


# ------------------------------------------------------------------ riepilogo

def read_rows(folder: str) -> list[dict]:
    path = os.path.join(folder, "results.jsonl")
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def best_known(campaign_dir: str | None) -> dict:
    """Miglior valore del modello completo nella campagna A: riferimento per la qualità, non per i tempi."""
    rows = read_rows(campaign_dir) if campaign_dir else []
    return {r["instance_id"]: r["global_UB"] for r in rows if r.get("global_reference") == r["id"] and r.get("global_UB")}


def pair_table(problem: str, out_dir: str, campaign_dir: str | None) -> pd.DataFrame:
    """Una riga per istanza risolta con entrambe le partizioni."""
    runs = {(r["instance_id"], r["partitioner"]): r for r in read_rows(out_dir)}
    reference = best_known(campaign_dir)
    table = []
    for instance_id in dict.fromkeys(i for i, _ in runs):
        pair = [runs.get((instance_id, p)) for p in PARTITIONERS]
        if None in pair:
            continue
        rec = {"problem": problem, "instance_id": instance_id, "q": pair[0]["n_quadrants"], "offset": pair[0]["offset"]}
        for p, r in zip(PARTITIONERS, pair):
            time_h = r.get("heuristic_time")
            ok = not r["error"] and bool(r.get("heuristic_feasible")) and time_h <= TIME_LIMIT
            ub, ref = r.get("heuristic_UB") if ok else None, reference.get(instance_id)
            rec.update({f"{p}_ok": ok, f"{p}_UB": ub, f"{p}_gap": 100 * (ub - ref) / ref if ok and ref else None,
                        f"{p}_error": r["error"], f"{p}_n_clusters": r.get("n_clusters"),
                        f"{p}_similarity_index": r.get("similarity_index"), f"{p}_partition_time": r.get("partition_time"),
                        f"{p}_clusters_time": r.get("clusters_time"), f"{p}_heuristic_time": time_h,
                        f"{p}_time_without_partition": time_h - r["partition_time"] if time_h is not None else None})
        both = rec["nj_ok"] and rec["average_ok"]
        rec["cost_diff"] = 100 * (rec["average_UB"] - rec["nj_UB"]) / rec["nj_UB"] if both and rec["nj_UB"] else None
        table.append(rec)
    return pd.DataFrame(table)


def print_report(table: pd.DataFrame):
    """Regola fissata prima dei run: fallimenti, differenza mediana di costo e tempo senza il clustering."""
    for problem, t in table.groupby("problem", sort=False):
        diff = t["cost_diff"].dropna().astype(float)
        both = t[t["nj_ok"] & t["average_ok"]]
        time_nj, time_avg = both["nj_time_without_partition"].sum(), both["average_time_without_partition"].sum()
        checks = {"fallimenti": (~t["average_ok"]).sum() <= (~t["nj_ok"]).sum(),
                  "costo": len(diff) > 0 and diff.median() <= MAX_COST_DIFF,
                  "tempo": time_avg <= time_nj}
        print(f"\n=== {problem}: {len(t)} istanze con entrambe le partizioni")
        print(f"falliti: NJ {(~t['nj_ok']).sum()}, average {(~t['average_ok']).sum()}")
        if len(diff):
            print(f"costo average rispetto a NJ: mediana {diff.median():+.2f}%, media {diff.mean():+.2f}%, da {diff.min():+.2f}% a "
                  f"{diff.max():+.2f}%  (migliore {(diff < 0).sum()}, uguale {(diff == 0).sum()}, peggiore {(diff > 0).sum()})")
            print(f"tempo senza clustering, somma: NJ {time_nj:.0f} s, average {time_avg:.0f} s;  solo cluster: NJ "
                  f"{both['nj_clusters_time'].sum():.0f} s, average {both['average_clusters_time'].sum():.0f} s;  solo clustering: NJ "
                  f"{both['nj_partition_time'].sum():.0f} s, average {both['average_partition_time'].sum():.0f} s")
        print("regola: " + ", ".join(f"{name} {'ok' if passed else 'NO'}" for name, passed in checks.items()))
        columns = ["cost_diff", "nj_gap", "average_gap", "nj_n_clusters", "average_n_clusters", "nj_time_without_partition",
                   "average_time_without_partition"]
        medians = t[["q", "offset"]].join(t[columns].astype(float)).groupby(["q", "offset"]).median()
        print(medians.round(2).to_string())


def report(out_root: str):
    tables = [pair_table(p, os.path.join(out_root, p), CAMPAIGN[p]) for p in OFFSETS]
    tables = [t for t in tables if len(t)]
    if not tables:
        print("Nessuna istanza risolta con entrambe le partizioni.")
        return
    table = pd.concat([t.astype(object) for t in tables], ignore_index=True)
    table[["nj_ok", "average_ok"]] = table[["nj_ok", "average_ok"]].astype(bool)
    table.to_csv(os.path.join(out_root, "pairs.csv"), index=False)
    print_report(table)


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))    # i percorsi dei risultati sono relativi a code/
    parser = argparse.ArgumentParser(description="Confronto tra NJ e average linkage (solo euristica)")
    parser.add_argument("problem", nargs="*", default=list(OFFSETS), help="cpa, ss, sd (default: tutti, in quest'ordine)")
    parser.add_argument("--threads", type=int, default=THREADS, help=f"thread di Gurobi (default: {THREADS})")
    parser.add_argument("--report", action="store_true", help="stampa solo il riepilogo dei run già fatti")
    args = parser.parse_args()
    invalid = [p for p in args.problem if p not in OFFSETS]
    if invalid:
        parser.error(f"problemi non validi: {invalid} (scegliere tra {', '.join(OFFSETS)})")

    if not args.report:
        check_license()
        implementation.configure(fast_similarity=True)      # stessi valori della versione completa, solo più veloce
        for problem in args.problem:
            run_problem(problem, test_settings(problem), os.path.join(OUT, problem), args.threads, CAMPAIGN[problem])
    report(OUT)
