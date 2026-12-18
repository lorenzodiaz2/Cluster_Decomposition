"""
Analisi del test del tetto di capacità sui pesi delle opzioni (Task 5 di workflow/specs/option-capacity-weights.md).

Per ogni istanza confronta il run con la similarità nuova (sim_capacity_cap = True) con quello con la similarità attuale
(False), stesso metodo e stesse opzioni. Peggioramento = 100 · (costo nuovo − costo attuale) / costo attuale, sulle istanze
in cui entrambi i run hanno una soluzione ammissibile entro 1800 s.

Criterio (fissato con il leader prima dei dati, 18/12/2026), calcolato separatamente per CPA e SS-CFL, sulle sole istanze
con almeno un'entità con i pesi cambiati (colonna n_capped_entities del run nuovo):
  1. peggioramento mediano <= 0;
  2. nessuna istanza oltre +0,5 punti percentuali; un'istanza oltre, in cui uno dei due run si è fermato per il budget di
     1800 s (repair o passo), non fa fallire il criterio da sola: si segnala e se ne discute;
  3. run falliti con la similarità nuova <= quelli con la similarità attuale.
La similarità nuova è adottata solo se lo rispettano entrambi i problemi. Sulle istanze senza entità cambiate i due run
devono dare righe identiche (tempi esclusi): se no si segnala. Γ e Δ dal modello completo della campagna A, solo riportati
(stesse definizioni del paper: Γ = max(0, 1 − Z^F / Z^H), 1 per un fallimento; Δ = (Z^H − Z^F) / Σ b_e). Riportati anche
il rapporto (nuova / attuale) del tempo di istanza, similarità e partizione e, se c'è la cartella di window_test.py della
stessa macchina, il confronto dei run con la similarità attuale con quelli già fatti lì con lo stesso id (ripetibilità).

Uso (da code/):
    python analysis/capacity_cap_test.py                      # cartella del test di questa macchina
    python analysis/capacity_cap_test.py results/capacity_cap_test_i7-10700 --csv <file.csv>
"""
import argparse
import json
import os
import statistics as st
import sys

TIME_LIMIT = 1800           # oltre, il run conta come fallito (regola del paper)
MAX_WORSE = 0.5             # punti percentuali per istanza
PROBLEMS = ("cpa", "ss")
SOURCE = {"cpa": "results/mcpa/campaign_A", "ss": "results/cfl/ss/campaign_A"}
# colonne che possono cambiare tra due run identici: tempi, id, data, il campo stesso
VOLATILE = ("id", "started_at", "code_version", "sim_capacity_cap", "n_capped_entities", "n_capacity_unfit_entities")


def read_rows(folder: str) -> list[dict]:
    path = os.path.join(folder, "results.jsonl")
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def best_known(campaign_dir: str) -> dict:
    """Valore del modello completo della campagna A (run di riferimento con il globale)."""
    return {r["instance_id"]: r["global_UB"] for r in read_rows(campaign_dir)
            if r.get("global_reference") == r["id"] and r.get("global_UB")}


def gamma(ub, ref) -> float | None:
    """Primal gap di Berthold come nel paper (eq:res:gap): 1 per un fallimento, 0 se Z^H = 0."""
    if ref is None:
        return None
    if ub is None:
        return 1.0
    return 0.0 if ub == 0 else max(0.0, 1.0 - ref / ub)


def setup_time(r: dict) -> float | None:
    """Tempo in cui entra il tetto: istanza (pesi dei cammini nel CPA), matrice di similarità e partizione."""
    parts = [r.get("instance_time"), r.get("similarity_matrix_time"), r.get("partition_time")]
    return None if any(x is None for x in parts) else sum(parts)


def ok(r: dict) -> bool:
    return not r.get("error") and bool(r.get("heuristic_feasible")) and (r.get("heuristic_time") or 0) <= TIME_LIMIT


def budget_stop(r: dict) -> bool:
    return bool(r.get("repair_budget_exhausted")) or r.get("improve_stop_reason") == "budget"


def differing_columns(a: dict, b: dict) -> list[str]:
    keys = set(a) | set(b)
    return sorted(k for k in keys if k not in VOLATILE and "time" not in k and a.get(k) != b.get(k))


def pair_table(problem: str, folder: str, reference: dict) -> list[dict]:
    runs = {}
    for r in read_rows(folder):
        runs[(r["instance_id"], bool(r.get("sim_capacity_cap")))] = r
    table = []
    for instance_id in dict.fromkeys(i for i, _ in runs):
        cur, new = runs.get((instance_id, False)), runs.get((instance_id, True))
        if cur is None or new is None:
            continue
        ref = reference.get(instance_id)
        rec = {"problem": problem, "instance_id": instance_id, "q": cur.get("n_quadrants"), "offset": cur.get("offset"),
               "capacity_ratio": cur.get("capacity_ratio"), "n_capped": new.get("n_capped_entities") or 0,
               "n_unfit": new.get("n_capacity_unfit_entities") or 0,
               "n_entities": cur.get("n_pairs") if problem == "cpa" else cur.get("n_clients"),
               "demand": cur.get("n_agents") if problem == "cpa" else cur.get("total_demand"),
               "setup_ratio": (setup_time(new) / setup_time(cur) if setup_time(cur) and setup_time(new) is not None
                               else None),
               "ok_cur": ok(cur), "ok_new": ok(new), "budget": budget_stop(cur) or budget_stop(new),
               "clusters_cur": cur.get("n_clusters"), "clusters_new": new.get("n_clusters"),
               "time_cur": cur.get("heuristic_time"), "time_new": new.get("heuristic_time"),
               "UB_cur": cur.get("heuristic_UB") if ok(cur) else None, "UB_new": new.get("heuristic_UB") if ok(new) else None,
               "error_cur": cur.get("error"), "error_new": new.get("error")}
        rec["worse"] = (100 * (rec["UB_new"] - rec["UB_cur"]) / rec["UB_cur"]
                        if rec["UB_cur"] and rec["UB_new"] is not None else None)
        for v in ("cur", "new"):
            ub = rec[f"UB_{v}"]
            rec[f"Gamma_{v}"] = gamma(ub, ref)
            rec[f"Delta_{v}"] = (ub - ref) / rec["demand"] if ub is not None and ref is not None and rec["demand"] else None
        rec["identical"] = None if rec["n_capped"] else not differing_columns(cur, new)
        rec["differences"] = None if rec["n_capped"] else differing_columns(cur, new)
        table.append(rec)
    return table


def verdict(table: list[dict]) -> dict:
    touched = [t for t in table if t["n_capped"] > 0]
    worse = [t["worse"] for t in touched if t["worse"] is not None]
    over = [t for t in touched if t["worse"] is not None and t["worse"] > MAX_WORSE]
    fails_cur = sum(not t["ok_cur"] for t in touched)
    fails_new = sum(not t["ok_new"] for t in touched)
    median = st.median(worse) if worse else None
    c1 = median is not None and median <= 0      # nessuna istanza confrontabile: non rispettato (si segnala)
    c2 = all(t["budget"] for t in over)          # oltre soglia senza budget: criterio violato
    c3 = fails_new <= fails_cur
    return {"touched": len(touched), "untouched": len(table) - len(touched), "compared": len(worse), "median": median,
            "min": min(worse, default=None), "max": max(worse, default=None),
            "better": sum(w < 0 for w in worse), "equal": sum(w == 0 for w in worse), "worse_n": sum(w > 0 for w in worse),
            "over": over, "fails_cur": fails_cur, "fails_new": fails_new, "c1": c1, "c2": c2, "c3": c3,
            "passed": c1 and c2 and c3}


def repeatability(problem: str, out_root: str):
    """Run con la similarità attuale che hanno lo stesso id di run già fatti da window_test.py sulla stessa macchina."""
    machine = os.path.basename(os.path.normpath(out_root)).replace("capacity_cap_test_", "")
    folder = os.path.join(os.path.dirname(os.path.normpath(out_root)), f"window_test_{machine}", "base", problem)
    old = {r["id"]: r for r in read_rows(folder)}
    same = [(r, old[r["id"]]) for r in read_rows(os.path.join(out_root, problem)) if r["id"] in old]
    if not same:
        return
    diff = [(r["instance_id"], differing_columns(r, o)) for r, o in same]
    n_eq = sum(not d for _, d in diff)
    print(f"  ripetibilità: {n_eq}/{len(same)} run uguali a quelli di window_test (tempi esclusi)")
    for iid, d in diff:
        if d:
            print(f"    {iid}: colonne diverse {d}")


def fmt(x, spec="+.3f"):
    return "-" if x is None else format(x, spec)


def report(out_root: str, csv_path: str | None = None):
    all_rows, verdicts = [], {}
    for problem in PROBLEMS:
        table = pair_table(problem, os.path.join(out_root, problem), best_known(SOURCE[problem]))
        if not table:
            continue
        all_rows += table
        v = verdicts[problem] = verdict(table)
        print(f"\n=== {problem}: {len(table)} istanze ({v['touched']} con entità cambiate, {v['untouched']} senza)")
        print("  q  offset  r     cambiate   cluster att->nuovo   costo att        costo nuovo      peggior. %   Γ att   Γ nuovo"
              "   Δ att    Δ nuovo  budget")
        for t in table:
            print(f"  {t['q']}  {t['offset']:>5}  {fmt(t['capacity_ratio'], '.0f') if t['capacity_ratio'] else '-':>3}  "
                  f"{t['n_capped']:4d}/{t['n_entities'] or 0:<5d}  {t['clusters_cur']!s:>5} -> {t['clusters_new']!s:<5}  "
                  f"{fmt(t['UB_cur'], '.1f'):>15}  {fmt(t['UB_new'], '.1f'):>15}  {fmt(t['worse']):>9}  "
                  f"{fmt(t['Gamma_cur'], '.4f'):>7} {fmt(t['Gamma_new'], '.4f'):>7}  {fmt(t['Delta_cur'], '.4f'):>7}  "
                  f"{fmt(t['Delta_new'], '.4f'):>7}  {'sì' if t['budget'] else ''}")
        print(f"  peggioramento (istanze toccate): mediana {fmt(v['median'])}%, da {fmt(v['min'])}% a {fmt(v['max'])}% "
              f"(migliore {v['better']}, uguale {v['equal']}, peggiore {v['worse_n']}, confrontate {v['compared']})")
        if v["touched"] and not v["compared"]:
            print("  ATTENZIONE: nessuna istanza toccata con entrambi i run ammissibili: niente da confrontare")
        print(f"  falliti: attuale {v['fails_cur']}, nuova {v['fails_new']}; protezione P6 (entità che non ci stanno): "
              f"{sum(t['n_unfit'] for t in table)}")
        ratios = [t["setup_ratio"] for t in table if t["setup_ratio"] is not None]
        if ratios:
            print(f"  tempo di istanza + similarità + partizione, nuova / attuale: mediana {st.median(ratios):.3f}, "
                  f"massimo {max(ratios):.3f}")
        repeatability(problem, out_root)
        for t in v["over"]:
            print(f"  oltre +{MAX_WORSE} punti: {t['instance_id']} ({fmt(t['worse'])}%)"
                  + (", un run fermato dal budget: da discutere" if t["budget"] else ""))
        not_identical = [t for t in table if t["identical"] is False]
        for t in not_identical:
            print(f"  ATTENZIONE: istanza senza entità cambiate ma righe diverse: {t['instance_id']} {t['differences']}")
        for t in table:
            for e in (t["error_cur"], t["error_new"]):
                if e:
                    print(f"  errore: {t['instance_id']}: {e}")
        print(f"  criterio: mediana <= 0 {'sì' if v['c1'] else 'NO'}; nessuna oltre +{MAX_WORSE} "
              f"{'sì' if v['c2'] else 'NO'}; falliti non in aumento {'sì' if v['c3'] else 'NO'} "
              f"-> {'RISPETTATO' if v['passed'] else 'NON RISPETTATO'}")
    if verdicts:
        adopted = len(verdicts) == len(PROBLEMS) and all(v["passed"] for v in verdicts.values())
        print(f"\nEsito: {'nuova similarità adottabile (criterio rispettato da CPA e SS-CFL)' if adopted else 'criterio non rispettato da tutti e due i problemi (o problema mancante): se ne discute con il leader'}")
    else:
        print("Nessuna coppia di run da confrontare.")
    if csv_path and all_rows:
        import csv
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0]))
            w.writeheader()
            w.writerows(all_rows)


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))    # percorsi relativi a code/
    parser = argparse.ArgumentParser(description="Analisi del test del tetto di capacità sui pesi delle opzioni")
    parser.add_argument("folder", nargs="?", default=None, help="cartella del test (default: quella di questa macchina)")
    parser.add_argument("--csv", default=None, help="scrive anche la tabella per istanza in un CSV")
    args = parser.parse_args()
    if args.folder is None:
        sys.path.insert(0, os.getcwd())
        from stress_test import MACHINE
        args.folder = f"results/capacity_cap_test_{MACHINE}"
    report(args.folder, args.csv)
