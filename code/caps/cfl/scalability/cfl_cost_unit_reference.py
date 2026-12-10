"""
Misura di K_REF (L10 di workflow/specs/literature-instances.md): mediana, sulle istanze generate della campagna A1
(SS-CFL e MS-CFL insieme), del costo in più medio per cliente kappa_bar = media sui clienti di kappa_e, con kappa_e =
media di (c - c_min) sulle k candidate iniziali. Il valore va scritto a mano in COST_UNIT_REFERENCE
(caps/cfl/elements/cfl_environment.py) e nella spec, prima di qualunque risultato sulle istanze di letteratura.

Solo generazione delle istanze (nessun modello). Uso (da code/):
    python -m caps.cfl.scalability.cfl_cost_unit_reference [--out file.csv] [--processes N]
"""
import argparse
import multiprocessing as mp
import statistics
import time

from caps.cfl.elements.cfl_environment import CFL_Environment
from caps.cfl.elements.cfl_parallel import init_cfl, find_facilities_for_clients


def _sequential_candidates(self):
    # stessa ricerca di CFL_Environment._start_parallel, ma nel processo corrente: qui il parallelismo è tra le istanze
    # (avviare un pool per ogni istanza costava circa un minuto a istanza)
    init_cfl(self.G, self.k, self.facilities)
    self.elements = sorted(find_facilities_for_clients(self.elements), key=lambda c: c.id)


CFL_Environment._start_parallel = _sequential_candidates   # a livello di modulo: vale anche nei processi figli


def _measure(settings) -> dict:
    env = settings.make_environment()
    kappas = [c.mean_extra_cost() for c in env.elements]
    return {"variant": settings.variant, "instance_id": settings.instance_id, "n_quadrants": settings.n_quadrants,
            "offset": settings.offset, "n_clients": len(env.elements), "kappa_bar": sum(kappas) / len(kappas)}


def main() -> None:
    from main_cfl import campaign_A_base   # main_cfl sta in code/: si importa solo qui (da code/)

    parser = argparse.ArgumentParser(description="Misura K_REF sulle istanze generate della campagna A1")
    parser.add_argument("--out", default=None, help="CSV con kappa_bar di ogni istanza (facoltativo)")
    parser.add_argument("--processes", type=int, default=mp.cpu_count())
    args = parser.parse_args()

    settings = campaign_A_base("ss") + campaign_A_base("sd")
    start = time.perf_counter()
    with mp.Pool(args.processes) as pool:
        rows = pool.map(_measure, settings, chunksize=1)

    for variant in ("ss", "sd"):
        values = [r["kappa_bar"] for r in rows if r["variant"] == variant]
        print(f"{variant}: {len(values)} istanze, kappa_bar mediana {statistics.median(values):.4f} "
              f"(min {min(values):.4f}, max {max(values):.4f})")
    print(f"K_REF (mediana su {len(rows)} istanze A1, SS e MS) = {statistics.median(r['kappa_bar'] for r in rows):.4f}  "
          f"[{time.perf_counter() - start:.0f} s]")

    if args.out:
        import pandas as pd
        pd.DataFrame(rows).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
