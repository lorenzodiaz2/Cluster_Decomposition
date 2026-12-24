"""
Regola dei 10 s per M* (Task 12.3 di workflow/specs/scale-test.md, decisione del leader del 24/12/2026), sugli stress
test della macchina nuova: M* = la taglia più grande prima della prima in cui almeno un blocco dello stress test supera
la soglia (tempo del modello completo, costruzione compresa, come in stress_runs.csv). Stampa per ogni stress test la
taglia scelta, la sua posizione rispetto al primo time limit e mediana, p90 e massimo a M*; con --csv scrive anche la
curva (una riga per taglia).

Uso (da code/):
    python analysis/stress_mstar.py
    python analysis/stress_mstar.py --threshold 10 --csv ../paper/figures/results/stress_mstar.csv
"""
import argparse
import csv
import os
import statistics as st

MACHINE = "i7-10700"
# come stress_test.OUT_DIRS, dentro la cartella dei risultati (non importato: quello carica tutto il codice dei
# problemi); chiave -> (cartella, colonna)
STRESS = {
    "cpa": (f"mcpa/stress_test_c5_{MACHINE}", "n_pairs"),
    "cpa_het": (f"mcpa/stress_test_het_{MACHINE}", "n_pairs"),
    "ss": (f"cfl/ss/stress_test_r3_{MACHINE}", "n_clients"),
    "sd": (f"cfl/sd/stress_test_r3_{MACHINE}", "n_clients"),
}


def quantile(values: list[float], q: float) -> float:
    """Quantile con interpolazione lineare (come numpy.quantile e pandas.quantile di default)."""
    v = sorted(values)
    pos = (len(v) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def curve(path: str, key: str, time_limit_default: float = 1800.0) -> list[dict]:
    """Una riga per taglia: run, mediana, p90, massimo (tempi troncati al time limit), run al time limit."""
    by_size: dict[int, list[dict]] = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            by_size.setdefault(int(float(row[key])), []).append(row)
    out = []
    for n in sorted(by_size):
        rows = by_size[n]
        tl = float(rows[0].get("time_limit") or time_limit_default)
        times = [min(float(r["time"]), tl) for r in rows]
        n_tl = sum(str(r["time_limit_reached"]).strip().lower() in ("true", "1", "1.0") for r in rows)
        out.append({"size": n, "runs": len(rows), "median": st.median(times), "p90": quantile(times, 0.9),
                    "max": max(times), "time_limit_runs": n_tl})
    return out


def m_star(rows: list[dict], threshold: float) -> tuple[int | None, int | None]:
    """(M*, prima taglia con un blocco oltre la soglia); M* None se già la prima taglia la supera."""
    first_over = next((r["size"] for r in rows if r["max"] > threshold), None)
    if first_over is None:
        return (rows[-1]["size"] if rows else None), None
    before = [r["size"] for r in rows if r["size"] < first_over]
    return (before[-1] if before else None), first_over


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))    # percorsi relativi a code/
    parser = argparse.ArgumentParser(description="Regola dei 10 s per M* sugli stress test")
    parser.add_argument("--threshold", type=float, default=10.0, help="soglia sul tempo massimo di un blocco (s)")
    parser.add_argument("--root", default="results", help="cartella dei risultati (default: results)")
    parser.add_argument("--csv", default=None, help="scrive qui le curve con la taglia scelta")
    args = parser.parse_args()

    out_rows = []
    for name, (folder, key) in STRESS.items():
        path = os.path.join(args.root, folder, "stress_runs.csv")
        if not os.path.isfile(path):
            print(f"{name}: nessun risultato in {path}")
            continue
        rows = curve(path, key)
        m, first_over = m_star(rows, args.threshold)
        first_tl = next((r["size"] for r in rows if r["time_limit_runs"] > 0), None)
        at_m = next((r for r in rows if r["size"] == m), None)
        pos = f"{m / first_tl:.2f} del primo time limit ({first_tl})" if m and first_tl else "nessun time limit"
        if first_over is None:
            print(f"{name}: nessuna taglia con un blocco oltre {args.threshold:g} s (ultima provata: {m}): M* non "
                  f"determinato, lo stress test va esteso")
            m = None
        else:
            print(f"{name}: M* = {m} (prima taglia con un blocco oltre {args.threshold:g} s: {first_over}); {pos}")
        if at_m:
            print(f"   a M*: mediana {at_m['median']:.2f} s, p90 {at_m['p90']:.2f} s, massimo {at_m['max']:.2f} s, "
                  f"{at_m['runs']} run")
        out_rows += [{"problem": name, **r, "m_star": m, "threshold": args.threshold} for r in rows]

    if args.csv and out_rows:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
            w.writeheader()
            w.writerows(out_rows)
        print(f"curve in {args.csv}")
