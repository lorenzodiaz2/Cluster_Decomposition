import argparse
import hashlib
import json
import os
import math
import random
import re
from dataclasses import replace

from caps.cfl.scalability.cfl_runner import CFL_Runner, CFL_Instance_Settings, literature_settings
from caps.cfl.scalability.cfl_stress_test import run_cfl_stress_test


THREADS = 12                               # core fisici della macchina (Gurobi rende meglio sui core fisici che su quelli logici)

# ----- parametri fissati -----
OPENING_COST_SCALE = 1.0                  # formula originale di Cornuéjols et al. (1991)
BASE_CAPACITY_RATIO = 3.0                 # r base: stress test e blocco base (come c = 5 per MCPA)
DENSITY = 0.5                             # clienti per nodo: un passo di griglia = 0.1 del quadrato unitario di Cornuéjols et al.
                                          # (costo unitario 10 x distanza), quindi la loro classe da 50 clienti sta su una griglia 10 x 10
CLIENTS_PER_FACILITY = 3                  # come le classi 25x8 e 50x16 di Cornuéjols et al. (1991)
K = 10
SEEDS = range(5)                          # indici di replica: il seed vero di ogni istanza è derivato da parametri + replica

# offset in righe/colonne della griglia, uguali per SS e MS (deciso il 16-11-2026). Si parte da -6 e non da -1 come in
# MCPA: le 10 facility candidate di un cliente arrivano a 7-9 righe di distanza, quindi con -1 un terzo dei clienti ha
# candidate in un altro blocco (blocchi del tutto separati solo da -9 in giu'). La griglia NON viene allargata, come in
# MCPA: con offset negativo i blocchi perdono righe e colonne (con -6 e n0 = 18 diventano 15 x 15).
OFFSETS = [-6, -4, -2, 0, 2, 5]
Q_ALL = [2, 4, 6, 9]
Q_REDUCED = [4, 9]                        # per gli sweep su M e k delle ablazioni

OUT_A = {"ss": "results/cfl/ss/campaign_A", "sd": "results/cfl/sd/campaign_A"}
OUT_B = {"ss": "results/cfl/ss/campaign_B", "sd": "results/cfl/sd/campaign_B"}

# ----- stress test per M* (curva completa fino al time limit; M* si sceglie poi dai grafici) -----
# a r base come per MCPA (c = 5): r = 2 e r = 5 (valori adiacenti a 3 in Cornuéjols et al.) sono nella campagna A2.
# SS e SD usano lo stesso identico protocollo (stesse dimensioni, stesso passo)
# Criterio di arresto uguale a quello di MCPA (run_mcpa_stress_test): una dimensione è in time limit quando 4 run su 10
# raggiungono il limite (i restanti si saltano), e ci si ferma dopo 3 dimensioni consecutive in time limit
STRESS_STOP = dict(tl_bad_share=0.4, p90_bad_frac=float("inf"), window=3, window_bad=3)
STRESS = {
    "ss": dict(out_dir="results/cfl/ss/stress_test_r3", n_start=50, step=25, n_max=10000),
    "sd": dict(out_dir="results/cfl/sd/stress_test_r3", n_start=50, step=25, n_max=10000),
}
STRESS_DONE = True

# ----- M* (numero di clienti per cluster), da scegliere dai grafici dello stress test -----
M_STAR = {"ss": 150, "sd": 400}    # scelti dallo stress test: SS il 16-11-2026 (mediana circa 2 s a 150 clienti),
                                    # SD il 17-11-2026 (mediana circa 4 s e massimo 9 s a 400 clienti)

# ----- similarità -----
# scelta di progetto, uguale per tutti i problemi (stessa di MCPA): pesi esponenziali sulle opzioni con beta = 1 e pesi
# lineari sulle risorse. Nessuna taratura per i CFL: la similarità è un componente sostituibile del metodo
# Dal 25-11-2026 "exponential_unscaled": costo extra in passi di griglia senza la scala per cliente (kappa_e = 1, come in
# MCPA). I run fatti prima con "exponential" (scala = distanza in più media del cliente) restano in results.jsonl; rilanciando,
# le istanze che hanno già il globale vengono rifatte solo per l'euristica (CFL_Runner.run riusa il riferimento)
SIMILARITY = {"ss": dict(sim_weighting="exponential_unscaled", sim_beta=1.0, resource_weights="linear"),
              "sd": dict(sim_weighting="exponential_unscaled", sim_beta=1.0, resource_weights="linear")}


def quadrant_side(variant: str) -> int:
    # lato del quadrante con la stessa densità dello stress test: un quadrante contiene M* clienti (densità rho = 1)
    return math.ceil(math.sqrt(M_STAR[variant] / DENSITY))


def _n_facilities(n_clients: int) -> int:
    return max(1, round(n_clients / CLIENTS_PER_FACILITY))


def _independent_seeds(settings_list: list[CFL_Instance_Settings]) -> list[CFL_Instance_Settings]:
    """
    Nelle liste il campo seed contiene l'indice di replica; qui viene sostituito con un seed derivato da tutti i parametri
    dell'istanza + replica (deterministico: rilanciando si ottengono gli stessi seed, quindi la ripresa funziona).
    """
    out = []
    for st in settings_list:
        key = {k: v for k, v in st.instance_dict().items() if k != "seed"}
        key["replica"] = st.seed
        seed = int(hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest(), 16) % (2 ** 31)
        out.append(replace(st, seed=seed))
    return out


def _quadrant_settings(variant: str, q: int, offset: int, replica: int, **kw) -> CFL_Instance_Settings:
    n0 = quadrant_side(variant)
    params = dict(variant=variant, grid_side=2 * n0 if q <= 4 else 3 * n0, n_quadrants=q,
                  n_clients_per_quadrant=M_STAR[variant], n_facilities_per_quadrant=_n_facilities(M_STAR[variant]),
                  offset=offset, seed=replica, max_cluster_size=M_STAR[variant], k=K,
                  capacity_ratio=BASE_CAPACITY_RATIO, opening_cost_scale=OPENING_COST_SCALE, **SIMILARITY[variant])
    params.update(kw)
    return CFL_Instance_Settings(**params)


def campaign_A_base(variant: str) -> list[CFL_Instance_Settings]:
    # A1: r = 3, scala dei costi di apertura 1, rho = 1  ->  6 offset x 4 q x 5 seed = 120
    return _independent_seeds([_quadrant_settings(variant, q, f, s) for q in Q_ALL for f in OFFSETS for s in SEEDS])


def campaign_A(variant: str) -> list[CFL_Instance_Settings]:
    settings = []
    for q in Q_ALL:
        for f in OFFSETS:
            for s in SEEDS:
                settings += [_quadrant_settings(variant, q, f, s, capacity_ratio=r) for r in (2.0, 5.0)]             # A2 tensione: 240
                settings += [_quadrant_settings(variant, q, f, s, opening_cost_scale=c) for c in (0.25, 0.1)]        # A3 costi di apertura: 240
                # (a scala 1 le facility aperte sono già sature e alzare i costi non cambia la soluzione: si varia solo verso il basso)
                for rho in (0.95, 1.05):                                                                            # A4 massa del blocco (come MCPA): 240
                    n_clients = round(rho * M_STAR[variant])
                    settings.append(_quadrant_settings(variant, q, f, s, n_clients_per_quadrant=n_clients,
                                                       n_facilities_per_quadrant=_n_facilities(n_clients)))
    return campaign_A_base(variant) + _independent_seeds(settings)   # 840 istanze


def campaign_B(variant: str) -> list[CFL_Instance_Settings]:
    # stesse masse totali di A con q = 4 e q = 6 a rho = 1 (come MCPA), stessa densità per area, senza quadranti
    n0 = quadrant_side(variant)
    sizes = [(2 * n0, 4 * M_STAR[variant]), (round(math.sqrt(6) * n0), 6 * M_STAR[variant])]
    settings = []
    for grid_side, n_clients in sizes:
        for s in SEEDS:
            base = dict(variant=variant, grid_side=grid_side, n_quadrants=1, n_clients_per_quadrant=n_clients,
                        n_facilities_per_quadrant=_n_facilities(n_clients), offset=0, seed=s, max_cluster_size=M_STAR[variant],
                        k=K, capacity_ratio=BASE_CAPACITY_RATIO, opening_cost_scale=OPENING_COST_SCALE, **SIMILARITY[variant])

            # B1 uniforme, r x scala dei costi di apertura: 3 x 2 x 2 dimensioni x 5 seed = 60
            for r in (2.0, 3.0, 5.0):
                for c in (1.0, 0.25):
                    settings.append(CFL_Instance_Settings(**{**base, "capacity_ratio": r, "opening_cost_scale": c}, family="uniform"))

            # B2 clienti a hotspot (facility uniformi): 2 x 2 x 2 x 2 dimensioni x 5 seed = 80
            # sigma come frazione del lato della griglia, come in MCPA (sigma = 2 e 4 su lato 40: 0.05 e 0.1 del lato);
            # più clienti possono stare sullo stesso nodo
            for h in (4, 8):
                for frac in (0.05, 0.1):
                    for noise in (0.0, 0.3):
                        sigma = round(frac * grid_side, 2)
                        settings.append(CFL_Instance_Settings(**base, family="hotspots",
                                                              family_params={"n_hotspots": h, "sigma": sigma, "noise": noise}))

            # B3 ostacoli: 6 varianti x 2 dimensioni x 5 seed = 60
            for p in (0.1, 0.2, 0.3):
                settings.append(CFL_Instance_Settings(**base, family="uniform", remove_rnd_nodes_flag=True, remove_percentage=p))
            for gates in (1, 3):
                settings.append(CFL_Instance_Settings(**base, family="uniform", family_params={"obstacles": "walls", "n_gates": gates}))
            settings.append(CFL_Instance_Settings(**base, family="uniform", family_params={"obstacles": "blocks"}))
    return _independent_seeds(settings)   # 200 istanze


def run_ablations_A(variant: str, runner: CFL_Runner):
    # da lanciare dopo la campagna A, nella stessa cartella (servono i run di riferimento con il globale)
    base = campaign_A_base(variant)
    reduced = [st for st in base if st.n_quadrants in Q_REDUCED]
    m_star = M_STAR[variant]

    runner.run_all([replace(st, partitioner="random") for st in base], run_global=False)                              # 120
    runner.run_all([replace(st, max_cluster_size=round(f * m_star)) for st in reduced for f in (0.5, 0.75, 1.25, 1.5)],
                   run_global=False)                                                                                   # 240
    # TODO (analisi e ISA): k qui è il valore NOMINALE. Se il modello completo è infeasible le opzioni vengono estese, quindi
    # nelle analisi va usato il numero effettivo di opzioni per cliente, n_options_heuristic / numero di clienti
    # (vedi isa/IsaInterface/test_isa.py)
    runner.run_all([replace(st, k=k) for st in reduced for k in (5, 15)])                                              # 120, k cambia il modello: serve il globale


def block_label_A(st: CFL_Instance_Settings) -> str:
    # nome del blocco della campagna A, solo per la stampa a video
    if st.capacity_ratio != BASE_CAPACITY_RATIO:
        return f"A2 r={st.capacity_ratio:g}"
    if st.opening_cost_scale != OPENING_COST_SCALE:
        return f"A3 opening cost x{st.opening_cost_scale:g}"
    if st.n_clients_per_quadrant != M_STAR[st.variant]:
        return f"A4 rho={st.n_clients_per_quadrant / M_STAR[st.variant]:.2f}"   # .2f: con l'arrotondamento dei clienti rho non è esatto
    return "A1"


# ----- prova di scala (workflow/specs/scale-test.md: Task 8 MS-CFL, Task 9 offset casuali MS-CFL, Task 10 SS-CFL) -----
# blocco base della campagna A (r = 3, rho = 1, M*, k) con molti più blocchi; offset come nella campagna A del CFL
# (-6: blocchi debolmente accoppiati, 0: a contatto, 5: sovrapposti). Con offset negativo la griglia si allarga (D8), così
# ogni blocco resta quadrant_side x quadrant_side. Similarità veloce e NodefileStart solo per questi lotti.
# Taglie per variante: MS-CFL 25, 36, 49; SS-CFL 49, 81, 121 (7350-18150 clienti, fino al limite pratico dell'euristica
# secondo la sonda; decisione del leader del 30/11/2026)
SCALE_Q = {"sd": [25, 36, 49], "ss": [49, 81, 121]}
SCALE_OFFSETS = [-6, 0, 5]
SCALE_SEEDS = range(3)
OUT_SCALE = {"sd": "results/cfl/sd/scale_test", "ss": "results/cfl/ss/scale_test"}
SCALE_NODEFILE_GB = 10      # soglia di Gurobi (NodefileStart) per spostare su disco i nodi dell'albero

# offset casuali per linea (Task 9 e 10b): come nel CPA (main.py, Task 6c), con gli offset del CFL
RANDOM_OFFSET_SETS = [(-6, 0), (-6, 0, 5)]
OUT_SCALE_RANDOM = {"sd": "results/cfl/sd/scale_random", "ss": "results/cfl/ss/scale_random"}


def scale_grid_side(variant: str, q: int, offset: int) -> int:
    """D8: lato m * n0, più |offset| righe tra blocchi adiacenti se l'offset è negativo (blocchi sempre n0 x n0)."""
    from utils.grid_utils import blocks_per_side
    m = blocks_per_side(q)
    if m ** 2 != q:
        raise ValueError(f"q = {q} non è un quadrato perfetto: la griglia avrebbe blocchi vuoti")
    n0 = quadrant_side(variant)
    return m * n0 + (m - 1) * abs(offset) if offset < 0 else m * n0


def campaign_scale(variant: str) -> list[CFL_Instance_Settings]:
    # 3 q x 3 offset x 3 seed = 27 istanze; taglia all'esterno (decisione del leader del 30/11/2026): i run della taglia più
    # grande, i più pesanti in memoria, sono gli ultimi 9, così se il processo venisse ucciso per memoria le altre taglie
    # sarebbero già complete. Stessa costruzione della sonda (scale_probe.make_settings): l'istanza MS-CFL q = 25, offset 0,
    # replica 0 è la stessa
    settings = [replace(_quadrant_settings(variant, q, o, s), grid_side=scale_grid_side(variant, q, o))
                for q in SCALE_Q[variant] for o in SCALE_OFFSETS for s in SCALE_SEEDS]
    return _independent_seeds(settings)


def block_label_scale(st: CFL_Instance_Settings) -> str:
    return f"scale {st.variant} q={st.n_quadrants} offset={st.offset}"


def random_boundary_offsets(q: int, offset_set: tuple[int, ...], replica: int) -> tuple[list[int], list[int]]:
    """
    Offset delle m - 1 linee di confine orizzontali e delle m - 1 verticali, ciascuno estratto con la stessa probabilità
    da offset_set. Stessa regola (e stesso generatore) di main.random_boundary_offsets del CPA: seed derivato da
    (q, insieme, replica), indipendente dal seed dell'istanza (che a sua volta dipende da queste liste).
    """
    from utils.grid_utils import blocks_per_side
    m = blocks_per_side(q)
    if m ** 2 != q:
        raise ValueError(f"q = {q} non è un quadrato perfetto")
    key = json.dumps({"q": q, "offset_set": list(offset_set), "replica": replica}, sort_keys=True)
    rng = random.Random(int(hashlib.sha1(key.encode()).hexdigest(), 16) % (2 ** 31))
    rows = [rng.choice(offset_set) for _ in range(m - 1)]
    cols = [rng.choice(offset_set) for _ in range(m - 1)]
    return rows, cols


def campaign_scale_random(variant: str) -> list[CFL_Instance_Settings]:
    # 3 q x 2 insiemi di offset x 3 seed = 18 istanze, taglia all'esterno come in campaign_scale. Il campo offset vale 0
    # ma non conta: i confini veri sono in family_params (row_offsets, col_offsets); offset_set è l'etichetta del lotto,
    # per l'analisi (--by n_quadrants param_offset_set). Lato della griglia: m * n0 più il numero massimo di righe libere
    # tra le due direzioni (D8; la direzione con meno righe libere ha un margine), come nel CPA
    from utils.grid_utils import blocks_per_side
    settings = []
    for q in SCALE_Q[variant]:
        for offset_set in RANDOM_OFFSET_SETS:
            for s in SCALE_SEEDS:
                rows, cols = random_boundary_offsets(q, offset_set, s)
                gaps = max(sum(-x for x in rows if x < 0), sum(-x for x in cols if x < 0))
                grid_side = blocks_per_side(q) * quadrant_side(variant) + gaps
                label = "{" + ", ".join(str(o) for o in offset_set) + "}"
                settings.append(replace(_quadrant_settings(variant, q, 0, s), grid_side=grid_side,
                                        family_params={"row_offsets": rows, "col_offsets": cols, "offset_set": label}))
    return _independent_seeds(settings)


def block_label_random(st: CFL_Instance_Settings) -> str:
    return f"scale {st.variant} offset casuali {st.family_params['offset_set']} q={st.n_quadrants}"


# ----- pilota sui costi di attivazione nella similarità (workflow/specs/similarity-activation.md, Task 3) -----
# solo euristica, riusando il modello completo già risolto: MS-CFL sulle 9 istanze di scala a q = 25 (cartella della
# prova di scala, similarità veloce come lì), SS-CFL su 15 istanze della A1 (q = 9, offset -6, 0, 5, 5 seed; cartella della
# campagna A, similarità come lì). Griglia di lambda fissata nel Task 2; lambda all'esterno, così ogni valore completo
# è confrontabile anche se il lotto si interrompe
PILOT_LAMBDAS = [2.5, 10.0, 40.0, 160.0]


def campaign_pilot_fr(variant: str) -> list[CFL_Instance_Settings]:
    if variant == "sd":
        base = [st for st in campaign_scale("sd") if st.n_quadrants == 25]
    else:
        base = [st for st in campaign_A_base("ss") if st.n_quadrants == 9 and st.offset in (-6, 0, 5)]
    return [replace(st, sim_activation_lambda=lam) for lam in PILOT_LAMBDAS for st in base]


def block_label_pilot(st: CFL_Instance_Settings) -> str:
    return f"pilota f_r {st.variant} lambda={st.sim_activation_lambda:g} q={st.n_quadrants} offset={st.offset}"


def check_references(out_dir: str, settings_list: list[CFL_Instance_Settings], runner: CFL_Runner | None = None) -> None:
    """Si ferma (SystemExit) se per qualche istanza manca un run di riferimento utilizzabile nella cartella."""
    runner = runner or CFL_Runner(out_dir, threads=THREADS)

    def usable(instance_id):
        ref = runner.global_references.get(instance_id)
        return (ref is not None and not ref.get("error") and not ref.get("global_error")
                and os.path.isfile(os.path.join(runner.instances_dir, f"{instance_id}.json.gz")))
    missing = [st.instance_id for st in settings_list if not usable(st.instance_id)]
    if missing:
        raise SystemExit(f"{out_dir}: manca un run di riferimento utilizzabile (con il modello completo, senza errori e "
                         f"con il file d'istanza) per {len(missing)} istanze (per esempio {missing[0]}): finire prima "
                         f"la campagna di riferimento")


def run_scale_batch(out_dir: str, settings_list: list[CFL_Instance_Settings], label_fn, run_global: bool = True,
                    fast_similarity: bool = True, nodefile: bool = True, nb_max_size: float | None = None,
                    nb_target_time: float | None = None) -> None:
    """
    Lotti della prova di scala e del pilota: similarità veloce e NodefileStart solo qui; le altre campagne restano come
    sono. run_global = False: run "solo euristica" che riusano il modello completo già risolto nella stessa cartella; se
    per un'istanza manca il run di riferimento ci si ferma prima di iniziare (altrimenti il runner scriverebbe una riga
    di errore, che alla ripresa verrebbe saltata).
    """
    import gurobipy as gp
    from utils import implementation
    # nb_max_size, nb_target_time: solo per il passo a vicinati (workflow/specs/improvement-neighbourhoods.md)
    runner = CFL_Runner(out_dir, threads=THREADS, nb_max_size=nb_max_size, nb_target_time=nb_target_time)
    if not run_global:
        check_references(out_dir, settings_list, runner)
    implementation.configure(fast_similarity=fast_similarity)
    if nodefile:
        gp.setParam("NodefileStart", SCALE_NODEFILE_GB)
    try:
        runner.run_all(settings_list, run_global=run_global, label_fn=label_fn)
    finally:
        gp.setParam("NodefileStart", gp.GRB.INFINITY)
        implementation.configure(fast_similarity=False)


def run_scale(variant: str) -> None:
    run_scale_batch(OUT_SCALE[variant], campaign_scale(variant), block_label_scale)


def run_scale_random(variant: str) -> None:
    run_scale_batch(OUT_SCALE_RANDOM[variant], campaign_scale_random(variant), block_label_random)


def run_pilot_fr(variant: str) -> None:
    if variant == "sd":
        run_scale_batch(OUT_SCALE["sd"], campaign_pilot_fr("sd"), block_label_pilot, run_global=False)
    else:
        run_scale_batch(OUT_A["ss"], campaign_pilot_fr("ss"), block_label_pilot, run_global=False,
                        fast_similarity=False, nodefile=False)


# ----- repair elastico + passo di miglioramento (workflow/specs/repair-improvement.md, Task 3b) -----
# solo euristica, riusando il modello completo già risolto: SS-CFL sulle 120 istanze della A1 (cartella della campagna A,
# similarità e parametri di Gurobi come lì), MS-CFL sulle 18 istanze di scale_random (cartella e impostazioni del lotto
# di scala: similarità veloce e NodefileStart). Il lotto si ferma prima di iniziare se manca un riferimento
# metodo finale (workflow/specs/repair-improvement.md, Task 7): come sopra, con il repair model senza obiettivo (I11);
# stesse istanze, id diversi da quelli del lotto repair_improve
FINAL_METHOD = dict(repair_mode="elastic", improve=True, repair_objective=False)


def campaign_repair_improve(variant: str, final: bool = False) -> list[CFL_Instance_Settings]:
    base = campaign_A_base("ss") if variant == "ss" else campaign_scale_random("sd")
    method = FINAL_METHOD if final else dict(repair_mode="elastic", improve=True)
    return [replace(st, **method) for st in base]


def block_label_repair_improve(st: CFL_Instance_Settings) -> str:
    name = "repair elastico + passo" if st.repair_objective else "metodo finale"
    if st.variant == "ss":
        return f"{name} {block_label_A(st)} q={st.n_quadrants} offset={st.offset}"
    return f"{name} {block_label_random(st)}"


def repair_improve_folder(variant: str) -> str:
    return OUT_A["ss"] if variant == "ss" else OUT_SCALE_RANDOM["sd"]


def run_repair_improve(variant: str, final: bool = False) -> None:
    if variant == "ss":
        run_scale_batch(OUT_A["ss"], campaign_repair_improve("ss", final), block_label_repair_improve, run_global=False,
                        fast_similarity=False, nodefile=False)
    else:
        run_scale_batch(OUT_SCALE_RANDOM["sd"], campaign_repair_improve("sd", final), block_label_repair_improve,
                        run_global=False)


# ----- metodo finale su tutte le campagne (decisione del leader del 06/12/2026) -----
# campagna A (A1-A4), campagna B e ablazioni con il metodo finale. A differenza del CPA il modello completo manca ancora
# per molte istanze: il runner lo risolve dove manca e riusa il riferimento dove c'è già (CFL_Runner.run). La A1 del
# SS-CFL coincide con quella del lotto repair_final (stessi id): la ripresa salta i run già fatti. final_scale: prova di
# scala a offset fissi (scale) e casuali (scale_random) con le impostazioni dei lotti di scala (run_scale_batch); il
# MS-CFL scale_random coincide con quello del lotto repair_final
FINAL_CAMPAIGNS = ("final_A", "final_B", "final_ablations", "final_scale")


def campaign_final_A(variant: str) -> list[CFL_Instance_Settings]:
    return [replace(st, **FINAL_METHOD) for st in campaign_A(variant)]                                       # 840


def campaign_final_B(variant: str) -> list[CFL_Instance_Settings]:
    return [replace(st, **FINAL_METHOD) for st in campaign_B(variant)]                                       # 200


def campaign_final_ablations(variant: str) -> list[CFL_Instance_Settings]:
    # stesse liste di run_ablations_A
    base = campaign_A_base(variant)
    reduced = [st for st in base if st.n_quadrants in Q_REDUCED]
    m_star = M_STAR[variant]
    settings = ([replace(st, partitioner="random") for st in base]                                           # 120
                + [replace(st, max_cluster_size=round(f * m_star)) for st in reduced for f in (0.5, 0.75, 1.25, 1.5)]  # 240
                + [replace(st, k=k) for st in reduced for k in (5, 15)])                                      # 120
    return [replace(st, **FINAL_METHOD) for st in settings]


def block_label_ablation(st: CFL_Instance_Settings) -> str:
    if st.partitioner != "nj":
        return f"partizione {st.partitioner}"
    if st.max_cluster_size != M_STAR[st.variant]:
        return f"M={st.max_cluster_size}"
    return f"k={st.k}"


def campaign_final_scale(variant: str) -> list[CFL_Instance_Settings]:
    return [replace(st, **FINAL_METHOD) for st in campaign_scale(variant)]                                   # 27


def campaign_final_scale_random(variant: str) -> list[CFL_Instance_Settings]:
    return [replace(st, **FINAL_METHOD) for st in campaign_scale_random(variant)]                            # 18


def window_runs(settings_list: list[CFL_Instance_Settings]) -> list[CFL_Instance_Settings]:
    # dal 14/12/2026 il metodo finale ha il passo a finestre (workflow/specs/improvement-neighbourhoods.md, Task 12): le
    # liste campaign_final_* (passo a zona) restano la definizione delle istanze e qui si applica WINDOW_METHOD; gli id
    # coincidono con quelli del lotto window, quindi la ripresa salta i run già fatti
    return [replace(st, **WINDOW_METHOD) for st in settings_list]


def run_final(campaign: str, variant: str) -> None:
    # t* della variante nel runner come nel lotto window (run_neighbourhood): serve al passo a finestre (W3)
    nb = dict(nb_max_size=M_STAR[variant], nb_target_time=T_STAR[variant])
    if campaign == "final_scale":
        run_scale_batch(OUT_SCALE[variant], window_runs(campaign_final_scale(variant)),
                        lambda st: f"metodo finale {block_label_scale(st)}", **nb)
        run_scale_batch(OUT_SCALE_RANDOM[variant], window_runs(campaign_final_scale_random(variant)),
                        lambda st: f"metodo finale {block_label_random(st)}", **nb)
    elif campaign == "final_A":
        CFL_Runner(OUT_A[variant], threads=THREADS, **nb).run_all(
            window_runs(campaign_final_A(variant)), label_fn=lambda st: f"metodo finale {block_label_A(st)}")
    elif campaign == "final_B":
        CFL_Runner(OUT_B[variant], threads=THREADS, **nb).run_all(
            window_runs(campaign_final_B(variant)), label_fn=lambda st: f"metodo finale {block_label_B(st)}")
    else:
        CFL_Runner(OUT_A[variant], threads=THREADS, **nb).run_all(
            window_runs(campaign_final_ablations(variant)),
            label_fn=lambda st: f"metodo finale ablazione {block_label_ablation(st)}")


# ----- istanze di letteratura (workflow/specs/literature-instances.md, Task 4) -----
# metodo finale con k = 10 e M* delle campagne, modello completo con 1800 s (se infeasible si estendono le opzioni di
# tutti i clienti, come sempre); solo le istanze con più clienti di M* (con meno sarebbero un solo cluster). Ruolo:
# controllo su istanze pubbliche e istanze in più per l'ISA (L1). Esecuzione come nei lotti di scala (similarità veloce,
# risultati identici, e NodefileStart): il Test Bed C arriva a 4400 clienti.
# SS-CFL (148): OR-Library capa/capb/capc 12, Holmberg p56-p71 16, Yang 20, TBED1 100
# MS-CFL (242): OR-Library capa/capb/capc 12, TBED1 i500/i700/i1000/i3001500 80, Test Bed C 150 (solo MS, L6)
OUT_LITERATURE = {"ss": "results/cfl/ss/literature", "sd": "results/cfl/sd/literature"}
LITERATURE_DIR = "caps/cfl/instances"
TESTBED_C_DIR = f"{LITERATURE_DIR}/MS/TestBedC"     # fuori da git: caps/cfl/instances/download_testbed_c.py
TESTBED_C_CLASSES = ("800_4400", "1000_1000", "1000_4000", "1200_3000", "2000_2000")
TBED1_CLASSES = {"ss": ("300", "300_1500", "500", "700", "1000"), "sd": ("300_1500", "500", "700", "1000")}
LITERATURE_COUNTS = {"ss": {"orlib": 12, "holmberg": 16, "yang": 20, "tbed1": 100},
                     "sd": {"orlib": 12, "tbed1": 80, "testbedC": 150}}


def _natural_key(name: str):
    # i300_2 prima di i300_10
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", name)]


def _instance_files(folder: str, keep) -> list[str]:
    names = sorted((f for f in os.listdir(folder) if keep(f)), key=_natural_key)
    return [f"{folder}/{f}" for f in names]


def literature_files(variant: str, testbed_c_dir: str = TESTBED_C_DIR) -> list[tuple[str, str, str]]:
    """(insieme, file relativo a code/, formato) delle istanze di letteratura della variante, nell'ordine di lancio."""
    files = [("orlib", f, "orlib") for f in _instance_files(f"{LITERATURE_DIR}/SS/OR-Library_Instances",
                                                            lambda f: re.fullmatch(r"cap[abc]\d", f))]
    if variant == "ss":
        files += [("holmberg", f, "orlib") for f in _instance_files(
            f"{LITERATURE_DIR}/SS/Holmberg_Instances", lambda f: re.fullmatch(r"p\d+", f) and 56 <= int(f[1:]) <= 71)]
        files += [("yang", f, "orlib") for f in _instance_files(f"{LITERATURE_DIR}/SS/Yang_Instances",
                                                                lambda f: f.endswith(".dat"))]
    for cls in TBED1_CLASSES[variant]:
        files += [("tbed1", f, "tbed") for f in _instance_files(f"{LITERATURE_DIR}/SS-MS/data_set_{cls}",
                                                                lambda f: f.endswith(".plc"))]
    if variant == "sd":
        for cls in TESTBED_C_CLASSES:
            folder = f"{testbed_c_dir}/{cls}"
            if os.path.isdir(folder):
                files += [("testbedC", f, "tbed") for f in _instance_files(folder, lambda f: f.endswith(".plc"))]
    # numero di istanze per insieme come nella spec: un file mancante (es. Test Bed C non scaricato) ferma il lotto
    counts = {s: sum(1 for x in files if x[0] == s) for s in LITERATURE_COUNTS[variant]}
    if counts != LITERATURE_COUNTS[variant]:
        raise SystemExit(f"istanze di letteratura {variant}: trovate {counts}, attese {LITERATURE_COUNTS[variant]} "
                         f"(Test Bed C: python caps/cfl/instances/download_testbed_c.py)")
    return files


def campaign_literature(variant: str, testbed_c_dir: str = TESTBED_C_DIR) -> list[CFL_Instance_Settings]:
    return [literature_settings(variant, s, f, fmt, M_STAR[variant], k=K, **SIMILARITY[variant], **FINAL_METHOD)
            for s, f, fmt in literature_files(variant, testbed_c_dir)]


# ----- passo a vicinati e limite di tempo del repair (workflow/specs/improvement-neighbourhoods.md, Task 4) -----
# metodo finale con il passo a vicinati (improve_mode = "neighbourhood") e il budget di 1800 s sul ciclo del repair (N1),
# solo euristica, sulle istanze che hanno una riga del metodo finale (senza errori) nel momento del primo lancio della
# variante: la lista si salva in NB_LIST[variante] e i lanci successivi (ripresa) la riusano. Ogni lotto con le
# impostazioni del suo lotto originale. t* (N5): tempo mediano dello stress test a M* (paper/figures/results/stress_ss.csv
# a 150 clienti, stress_ms.csv a 400); tetto M* = M_STAR
T_STAR = {"ss": 2.2, "sd": 3.9}
NB_METHOD = dict(FINAL_METHOD, improve_mode="neighbourhood", repair_budget=1800)
NB_LIST = {"ss": "results/cfl/ss/neighbourhood_list.json", "sd": "results/cfl/sd/neighbourhood_list.json"}
# passo a finestre (revisione del 12/12/2026, Task 9): stesso budget del repair, t* come sopra (W3, nessun tetto M*);
# stesse istanze del lotto a vicinati (stessa lista NB_LIST: se c'è già si riusa, altrimenti si costruisce con la stessa
# regola al primo lancio)
WINDOW_METHOD = dict(FINAL_METHOD, improve_mode="window", repair_budget=1800)
STEP_METHODS = {"neighbourhood": (NB_METHOD, "vicinati"), "window": (WINDOW_METHOD, "finestre")}


def _done_ids(out_dir: str) -> set:
    path = os.path.join(out_dir, "results.jsonl")
    if not os.path.isfile(path):
        return set()
    with open(path, encoding="utf-8") as f:
        return {r["id"] for r in (json.loads(l) for l in f if l.strip()) if not r.get("error")}


def neighbourhood_batches(variant: str, prefix: str = "vicinati"):
    # (nome, cartella, run del metodo finale, etichetta, tipo di lotto: "campaign", "scale" o "literature")
    batches = [
        ("final_A", OUT_A[variant], campaign_final_A(variant), lambda st: f"{prefix} {block_label_A(st)}", "campaign"),
        ("final_B", OUT_B[variant], campaign_final_B(variant), lambda st: f"{prefix} {block_label_B(st)}", "campaign"),
        ("final_scale_random", OUT_SCALE_RANDOM[variant], campaign_final_scale_random(variant),
         lambda st: f"{prefix} {block_label_random(st)}", "scale"),
        ("final_scale", OUT_SCALE[variant], campaign_final_scale(variant),
         lambda st: f"{prefix} {block_label_scale(st)}", "scale"),
        # ablazioni fuori ambito (spec, "Fuori ambito"; revisione del code-reviewer dell'11/12/2026)
    ]
    # letteratura solo se il suo lotto ha già righe (l'elenco dei file richiede le istanze sulla macchina)
    if _done_ids(OUT_LITERATURE[variant]):
        batches.append(("literature", OUT_LITERATURE[variant], campaign_literature(variant),
                        lambda st: f"{prefix} {block_label_literature(st)}", "literature"))
    return batches


def neighbourhood_lists(variant: str, mode: str = "neighbourhood"):
    """
    Lotti del passo a vicinati (mode = "neighbourhood") o a finestre ("window") della variante: per ogni lotto del
    metodo finale, i run con una riga senza errori nella cartella al primo lancio (lista salvata in NB_LIST, riusata ai
    lanci successivi e dall'altro passo), con il metodo del passo (STEP_METHODS).
    """
    method, prefix = STEP_METHODS[mode]
    saved = None
    if os.path.isfile(NB_LIST[variant]):
        with open(NB_LIST[variant], encoding="utf-8") as f:
            saved = json.load(f)["lists"]
    out, new = [], {}
    for name, out_dir, settings_list, label_fn, kind in neighbourhood_batches(variant, prefix):
        if saved is None:
            done = _done_ids(out_dir)
            new[name] = [st.run_id for st in settings_list if st.run_id in done]
        keep = set(new[name] if saved is None else saved.get(name, []))
        out.append((name, out_dir, [replace(st, **method) for st in settings_list if st.run_id in keep], label_fn,
                    kind))
    return out, (new if saved is None else None)


def save_neighbourhood_list(path: str, lists: dict | None) -> None:
    # lista salvata solo al primo lancio e dopo il controllo dei riferimenti (se manca un riferimento non si scrive nulla)
    if lists is None:
        return
    from datetime import datetime
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"created": datetime.now().isoformat(timespec="seconds"), "lists": lists}, f, indent=1)


def run_neighbourhood(variants: list[str], mode: str = "neighbourhood") -> None:
    lists = {v: neighbourhood_lists(v, mode) for v in variants}
    prefix = STEP_METHODS[mode][1]
    batches = {v: lists[v][0] for v in variants}
    for v in variants:                              # riferimenti di tutte le varianti controllati prima di iniziare
        for name, out_dir, settings_list, _, _ in batches[v]:
            if settings_list:
                check_references(out_dir, settings_list)
    for v in variants:
        save_neighbourhood_list(NB_LIST[v], lists[v][1])
    for v in variants:
        nb = dict(nb_max_size=M_STAR[v], nb_target_time=T_STAR[v])
        for name, out_dir, settings_list, label_fn, kind in batches[v]:
            print(f"passo a {prefix}, {v}, lotto {name}: {len(settings_list)} run")
            if not settings_list:
                continue
            if kind == "campaign":
                CFL_Runner(out_dir, threads=THREADS, **nb).run_all(settings_list, run_global=False, label_fn=label_fn)
            else:   # scala e letteratura: similarità veloce e NodefileStart come nei loro lotti
                run_scale_batch(out_dir, settings_list, label_fn, run_global=False, **nb)


def block_label_literature(st: CFL_Instance_Settings) -> str:
    return f"letteratura {st.instance_set} {os.path.basename(st.instance_file)}"


def run_literature(variant: str, out_dir: str | None = None, settings_list: list | None = None) -> None:
    # out_dir e settings_list solo per le prove locali (cartella temporanea, poche istanze); metodo finale con il passo a
    # finestre e t* della variante (Task 12 di improvement-neighbourhoods.md)
    run_scale_batch(out_dir or OUT_LITERATURE[variant], window_runs(settings_list or campaign_literature(variant)),
                    block_label_literature, nb_max_size=M_STAR[variant], nb_target_time=T_STAR[variant])


def block_label_B(st: CFL_Instance_Settings) -> str:
    # nome della sottofamiglia della campagna B, solo per la stampa a video
    size = "mass q=4" if st.grid_side == 2 * quadrant_side(st.variant) else "mass q=6"
    if st.family == "hotspots":
        return f"B2 hotspots, {size}"
    if st.remove_rnd_nodes_flag or st.family_params.get("obstacles"):
        return f"B3 obstacles, {size}"
    return f"B1 uniform, {size}"


if __name__ == '__main__':
    # i percorsi dei risultati (results/...) sono relativi a code/: si lavora sempre da qui, da qualunque cartella si lanci
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser(description="Campagne CFL")
    # senza argomenti (es. pulsante Run di PyCharm) lancia A e B per SS e SD; rilanciando riprende dai run non ancora completati
    campaigns = ("A", "B", "ablations_A", "scale", "scale_random", "pilot_fr", "repair_improve",
                 "repair_final", "literature", "neighbourhood", "window") + FINAL_CAMPAIGNS
    parser.add_argument("campaign", nargs="*", default=["A", "B"],
                        help="campagne da lanciare: A, B, ablations_A, scale, scale_random, pilot_fr, repair_improve, "
                             "repair_final, final_A, final_B, final_ablations, final_scale, literature, neighbourhood, "
                             "window "
                             "(default: A B; A, B e "
                             "ablations_A usano il repair di prima, final_* e literature il metodo finale, dal "
                             "14/12/2026 con il passo a finestre)")
    parser.add_argument("--variant", nargs="+", default=["ss", "sd"], choices=["ss", "sd"], help="varianti (default: ss sd)")
    args = parser.parse_args()
    invalid = [c for c in args.campaign if c not in campaigns]
    if invalid:
        parser.error(f"campagne non valide: {invalid} (scegliere tra {', '.join(campaigns)})")

    # 1) stress test: con STRESS_DONE = False si eseguono gli stress test (prima SS, poi SD), riprendendo dai run non ancora
    #    completati. Se M_STAR e' gia' impostato per entrambe le varianti si prosegue subito con le campagne, altrimenti ci si
    #    ferma qui sotto per scegliere M* dai grafici. Con STRESS_DONE = True gli stress test vengono saltati.
    if not STRESS_DONE:
        for variant, cfg in STRESS.items():
            run_cfl_stress_test(variant, cfg["out_dir"], opening_cost_scale=OPENING_COST_SCALE, capacity_ratio=BASE_CAPACITY_RATIO,
                                density=DENSITY, clients_per_facility=CLIENTS_PER_FACILITY, k=K,
                                n_start=cfg["n_start"], step=cfg["step"], n_max=cfg["n_max"], threads=THREADS, **STRESS_STOP)
        print("\nStress test conclusi.")

    missing = [v for v, m in M_STAR.items() if not m]
    if missing:
        raise SystemExit(f"Impostare M_STAR per {missing} (dai grafici dello stress test) prima di proseguire.")

    # 2) campagne
    for final, name in ((False, "repair_improve"), (True, "repair_final")):
        if name in args.campaign:
            # riferimenti di tutte le varianti controllati prima di iniziare (come nel CPA): un riferimento MS-CFL
            # mancante non si scopre dopo tutto il lotto SS-CFL
            for variant in args.variant:
                check_references(repair_improve_folder(variant), campaign_repair_improve(variant, final))
    if "literature" in args.campaign:
        for variant in args.variant:
            literature_files(variant)   # prima di iniziare: si ferma se manca un'istanza (es. Test Bed C non scaricato)
    for step in ("neighbourhood", "window"):
        if step in args.campaign:
            # passo a vicinati (workflow/specs/improvement-neighbourhoods.md, Task 4) o a finestre (stessa spec, Task 9):
            # tutte le varianti, poi ci si ferma
            if len(args.campaign) > 1:
                parser.error(f"{step} si lancia da solo")
            run_neighbourhood(args.variant, step)
            raise SystemExit(0)
    for variant in args.variant:
        for campaign in args.campaign:
            if campaign in FINAL_CAMPAIGNS:
                run_final(campaign, variant)
            elif campaign == "A":
                CFL_Runner(OUT_A[variant], threads=THREADS).run_all(campaign_A(variant), label_fn=block_label_A)
            elif campaign == "B":
                CFL_Runner(OUT_B[variant], threads=THREADS).run_all(campaign_B(variant), label_fn=block_label_B)
            elif campaign == "ablations_A":
                run_ablations_A(variant, CFL_Runner(OUT_A[variant], threads=THREADS))
            elif campaign == "scale":
                run_scale(variant)
            elif campaign == "scale_random":
                run_scale_random(variant)
            elif campaign == "pilot_fr":
                run_pilot_fr(variant)
            elif campaign == "repair_improve":   # SS-CFL: A1; MS-CFL: scale_random
                run_repair_improve(variant)
            elif campaign == "repair_final":     # metodo finale, stesse istanze (repair-improvement.md, Task 7)
                run_repair_improve(variant, final=True)
            elif campaign == "literature":       # istanze di letteratura (literature-instances.md, Task 4)
                run_literature(variant)
