"""
Analisi della prova di scala a parità di tempo (Task 11.3 di workflow/specs/scale-test.md), sulle cartelle di
scale_regime.py (sonda o campagna, tre problemi).

Regola D9: il modello completo ha in tutto max(t_H, 1800) s, costruzione compresa; i tempi degli incumbent contano
dall'inizio della costruzione del modello (fase 2), la fase 0 resta fuori. Per ogni run:
  - Γ_H: primal gap di Berthold della soluzione dell'euristica (1 se il run è fallito);
  - Γ_F(t_H): primal gap dell'ultimo incumbent del modello completo entro t_H (1 se non ce n'è nessuno);
  - vittoria dell'euristica: soluzione ammissibile, Γ_H <= 1/11 e Γ_H < Γ_F(t_H), anche con t_H > 1800 s;
  - t_F(UB_H): primo istante in cui il modello completo raggiunge UB_H, se lo raggiunge entro il suo tempo;
  - per la sonda: primo incumbent e Γ_F(1800), il modello completo "soffre" se a 1800 s non ha soluzioni o Γ_F > 1/11.
I Γ sono calcolati rispetto alla migliore soluzione nota del run (euristica o migliore incumbent del modello completo).
Un run ucciso (probabile memoria esaurita) o con un errore conta come fallito e non entra nelle mediane.

Configurazione = (problema, taglia, insieme di offset); regime utile se l'euristica vince in almeno 2 run su 3 (in
generale in almeno 2/3 dei run; nella sonda c'è un solo run per configurazione e la colonna dice solo vinto o no).

Uso (da code/):
    python analysis/scale_regime.py --probe
    python analysis/scale_regime.py
    python analysis/scale_regime.py --root <cartella> --csv <file.csv>    # cartella con mcpa/ e cfl/ (prove locali)
    python analysis/scale_regime.py --probe --variant lowcap             # varianti del Task 12
"""
import argparse
import csv
import os
import statistics as st
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analysis.scale_test import GOOD, heuristic_ok, load_incumbents, load_runs, primal_gap   # noqa: E402

PROBLEMS = ("cpa", "ss", "sd")
MACHINE = "i7-10700"
BASE_TIME = 1800


def folder(problem: str, probe: bool, root: str, machine: str, variant: str | None = None) -> str:
    # come scale_regime.out_dir (non importato: quello carica tutto il codice dei problemi)
    base = os.path.join(root, "mcpa") if problem == "cpa" else os.path.join(root, "cfl", problem)
    return os.path.join(base, f"scale_regime{'_probe' if probe else ''}{'_' + variant if variant else ''}_{machine}")


def analyse_run(r: dict, seq: list[tuple[float, float]]) -> dict:
    # solo i figli uccisi da un segnale (di solito memoria esaurita), non quelli usciti con un errore o fermati dal tetto
    killed = (r.get("error") or "").startswith("processo del run ucciso")
    ok = heuristic_ok(r)
    ub_h = r["heuristic_UB"] if ok else None
    t_h = r.get("heuristic_time")
    base = r.get("regime_base_time") or BASE_TIME
    out = {"problem": "cpa" if "variant" not in r else r["variant"], "q": r.get("n_quadrants"),
           "set": (r.get("family_params") or {}).get("offset_set"), "id": r["id"], "ok": ok, "killed": killed,
           "error": r.get("error"), "t_h": t_h if ok else None, "g_h": None, "g_f_th": None, "win": False,
           "t_f_first": seq[0][0] if seq else None, "g_f_base": None, "suffers": None, "t_f_reach_h": None,
           "global_status": r.get("global_status"), "phase0_undecided": r.get("regime_phase0_undecided"),
           "reruns": r.get("regime_heuristic_reruns"), "peak_rss_gb": r.get("peak_rss_gb"),
           "gurobi_mem_gb": r.get("gurobi_max_mem_gb", r.get("global_max_mem_gb")),
           "global_error": r.get("global_error")}
    candidates = [obj for _, obj in seq] + ([ub_h] if ub_h is not None else [])
    if not candidates:
        # nessuna soluzione da nessuno dei due: niente confronto, ma il modello completo a 1800 s non ne ha, quindi
        # "soffre" (regola del Task 11.5), se è arrivato a risolvere (non in un run ucciso o fallito prima)
        out["suffers"] = True if r.get("global_status") is not None else None
        return out
    best = min(candidates)
    out["g_h"] = primal_gap(ub_h, best)
    if ok:
        before = [obj for t, obj in seq if t <= t_h]
        out["g_f_th"] = primal_gap(before[-1] if before else None, best)
        out["win"] = out["g_h"] <= GOOD and out["g_h"] < out["g_f_th"]
        out["t_f_reach_h"] = next((t for t, obj in seq if obj <= ub_h + 1e-9), None)
    at_base = [obj for t, obj in seq if t <= base]
    out["g_f_base"] = primal_gap(at_base[-1] if at_base else None, best)
    out["suffers"] = out["g_f_base"] > GOOD
    return out


def median(values):
    values = [v for v in values if v is not None]
    return st.median(values) if values else None


def summarise(runs: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for r in runs:
        groups[(r["problem"], r["q"], r["set"])].append(r)
    rows = []
    for (problem, q, offset_set), rs in sorted(groups.items(), key=lambda kv: (PROBLEMS.index(kv[0][0]), kv[0][1], str(kv[0][2]))):
        n, wins = len(rs), sum(r["win"] for r in rs)
        rows.append({"problem": problem, "q": q, "set": offset_set, "n": n, "ok": sum(r["ok"] for r in rs),
                     "killed": sum(r["killed"] for r in rs), "wins": wins,
                     "useful": wins >= 2 * n / 3 if n > 1 else None,
                     "g_h": median([r["g_h"] for r in rs if r["ok"]]), "g_f_th": median([r["g_f_th"] for r in rs]),
                     "t_h": median([r["t_h"] for r in rs]), "t_f_first": median([r["t_f_first"] for r in rs]),
                     "g_f_base": median([r["g_f_base"] for r in rs]),
                     "suffers": sum(bool(r["suffers"]) for r in rs), "t_f_reach_h": median([r["t_f_reach_h"] for r in rs]),
                     "undecided": sum(bool(r["phase0_undecided"]) for r in rs),
                     "reruns": sum(r["reruns"] or 0 for r in rs),
                     "rss_gb": max((r["peak_rss_gb"] for r in rs if r["peak_rss_gb"] is not None), default=None),
                     "gurobi_mem_gb": max((r["gurobi_mem_gb"] for r in rs if r["gurobi_mem_gb"] is not None), default=None)})
    return rows


def fmt(v, spec):
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "sì" if v else "no"
    return format(v, spec)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--probe", action="store_true", help="cartelle della sonda")
    parser.add_argument("--root", default="results", help="cartella dei risultati (default: results)")
    parser.add_argument("--machine", default=MACHINE)
    parser.add_argument("--csv", default=None, help="scrive qui anche una riga per run")
    parser.add_argument("--variant", default=None, help="variante del Task 12 (lowcap, lowcap_lowm, lowm)")
    args = parser.parse_args()

    runs = []
    for p in PROBLEMS:
        d = folder(p, args.probe, args.root, args.machine, args.variant)
        if not os.path.isfile(os.path.join(d, "results.jsonl")):
            print(f"{p}: nessun risultato in {d}")
            continue
        incumbents = load_incumbents(d)
        rows = load_runs(d)
        runs += [analyse_run(r, incumbents.get(r["id"], [])) for r in rows]
        print(f"{p}: {len(rows)} run in {d}")

    header = (f"{'probl':5} {'q':>4} {'insieme':16} {'n':>2} {'ok':>2} {'ucc':>3} {'vinte':>5} {'utile':>5} {'G_H':>7} "
              f"{'G_F(tH)':>7} {'t_H':>7} {'t_F1':>7} {'G_F1800':>7} {'soffre':>6} {'t_F(UB_H)':>9} {'fase0?':>6} "
              f"{'rilanci':>7} {'RSS GB':>6} {'Grb GB':>6}")
    print("\n" + header)
    for s in summarise(runs):
        print(f"{s['problem']:5} {s['q']:>4} {str(s['set']):16} {s['n']:>2} {s['ok']:>2} {s['killed']:>3} {s['wins']:>5} "
              f"{fmt(s['useful'], ''):>5} {fmt(s['g_h'], '.4f'):>7} {fmt(s['g_f_th'], '.4f'):>7} {fmt(s['t_h'], '.0f'):>7} "
              f"{fmt(s['t_f_first'], '.0f'):>7} {fmt(s['g_f_base'], '.4f'):>7} {s['suffers']:>6} "
              f"{fmt(s['t_f_reach_h'], '.0f'):>9} {s['undecided']:>6} {s['reruns']:>7} {fmt(s['rss_gb'], '.1f'):>6} "
              f"{fmt(s['gurobi_mem_gb'], '.1f'):>6}")
    print("\nn = run, ok = euristica ammissibile, ucc = run uccisi (memoria), vinte = vittorie dell'euristica (D9), utile = "
          "almeno 2/3 di vittorie (G = primal gap);\nmediane: G_H, G_F(tH), t_H, t_F1 (primo incumbent del modello completo), G_F1800; "
          "soffre = run con G_F(1800) > 1/11 o senza soluzioni;\nt_F(UB_H) = quando il modello completo raggiunge "
          "l'euristica; fase0? = fase 0 non decisa; rilanci = euristiche rifatte;\nmemoria: massimo dei run (RSS del "
          "processo del run, Grb = MaxMemUsed di Gurobi nel processo).")
    errors = [r for r in runs if r["error"] or r["global_error"]]
    if errors:
        print(f"\n{len(errors)} run con errore:")
        for r in errors:
            parts = ([f"run: {r['error']}"] if r["error"] else []) + \
                    ([f"modello completo: {r['global_error']}"] if r["global_error"] else [])
            print(f"  {r['problem']} q={r['q']} {r['set']} {r['id']}: {'; '.join(parts)}")
    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(runs[0].keys()) if runs else ["id"])
            writer.writeheader()
            writer.writerows(runs)


if __name__ == "__main__":
    main()
