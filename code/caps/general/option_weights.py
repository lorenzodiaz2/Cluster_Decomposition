"""
Pesi delle opzioni con il tetto di capacità (workflow/specs/option-capacity-weights.md, P1).

Il peso π(o) di un'opzione è la quota attesa della domanda b_e dell'entità che va sull'opzione o. I pesi di partenza w(o)
dipendono solo dal costo in più; qui si correggono perché l'entità, da sola e con le capacità piene delle risorse, possa
davvero realizzarli. Si sceglie la distribuzione ammissibile più vicina a w (minima divergenza di Kullback-Leibler):
- domanda indivisibile (SS-CFL): un'opzione che non contiene tutta la domanda prende peso 0, il resto si rinormalizza;
- domanda divisibile: per ogni risorsa r, b_e · Σ_{o∋r} π(o) <= cap(r); la soluzione è π(o) ∝ w(o) · exp(-Σ_{r∈o} μ_r)
  con μ_r >= 0, e con una sola risorsa per opzione diventa π(o) = min(cap(o) / b_e, λ · w(o)).
Dove nessun tetto si raggiunge i pesi restano esattamente quelli di partenza. Le interazioni tra entità diverse non entrano:
restano nella similarità e nei pesi delle risorse.

Ogni funzione riceve i pesi di partenza già normalizzati e restituisce (pesi, stato):
- UNCHANGED: nessun tetto superato, pesi di partenza (lo stesso oggetto);
- CAPPED: pesi corretti;
- UNFIT: l'entità non ci sta nemmeno da sola nelle sue opzioni (o l'iterazione non converge): pesi di partenza, da contare
  (protezione P6: non dovrebbe succedere).
"""
import math

UNCHANGED = "unchanged"
CAPPED = "capped"
UNFIT = "unfit"

# tolleranza sul tetto, in unità di domanda: b_e · Σ π <= cap(r) + CAP_TOL
CAP_TOL = 1e-9
# giri massimi sulle risorse del caso con risorse condivise; oltre si considera UNFIT
MAX_SWEEPS = 10000
# moltiplicatore oltre il quale le opzioni sono di fatto escluse (exp(-200) ~ 1e-87): se serve di più, nessun π ammissibile
MAX_MU = 200.0


def cap_weights_indivisible(weights: list[float], demand: float, option_caps: list[float]) -> tuple[list[float], str]:
    """Domanda indivisibile: peso 0 alle opzioni con capacità < domanda, poi si rinormalizza."""
    if all(c >= demand for c in option_caps):
        return weights, UNCHANGED
    kept = [w if c >= demand else 0.0 for w, c in zip(weights, option_caps)]
    total = sum(kept)
    if total <= 0.0:
        return weights, UNFIT
    return [w / total for w in kept], CAPPED


def cap_weights_single_resource(weights: list[float], demand: float, option_caps: list[float]) -> tuple[list[float], str]:
    """
    Domanda divisibile, una risorsa per opzione (opzioni diverse, risorse diverse): π(o) = min(u_o, λ · w(o)) con
    u_o = cap(o) / b_e e λ tale che Σ π = 1. Esatta: le opzioni con u_o / w(o) più piccolo sono le prime a toccare il tetto.
    """
    if all(demand * w <= c + CAP_TOL for w, c in zip(weights, option_caps)):
        return weights, UNCHANGED
    u = [c / demand for c in option_caps]
    if sum(u) < 1.0 - CAP_TOL / demand:
        return weights, UNFIT
    order = sorted(range(len(weights)), key=lambda o: u[o] / weights[o] if weights[o] > 0 else math.inf)
    mass, weight = 1.0, sum(weights)
    capped = set()
    for o in order:
        if weight <= 0.0 or u[o] * weight >= mass * weights[o]:
            break                       # u_o >= λ · w(o) con λ = mass / weight: da qui in poi nessun tetto
        capped.add(o)
        mass -= u[o]
        weight -= weights[o]
    lam = mass / weight if weight > 0.0 else 0.0
    pi = [u[o] if o in capped else lam * weights[o] for o in range(len(weights))]
    total = sum(pi)
    return [p / total for p in pi], CAPPED


def cap_weights_shared_resources(weights: list[float], demand: float, option_resources: list[list[int]],
                                 capacity: dict[int, float]) -> tuple[list[float], str]:
    """
    Domanda divisibile, risorse condivise tra opzioni della stessa entità (CPA: cammini che passano dallo stesso nodo nello
    stesso istante). option_resources[o]: le risorse dell'opzione o con capacità < domanda (le sole che possono limitare;
    il chiamante passa solo quelle), capacity[r]: capacità piena di r.

    Salita per coordinate sul duale: si aggiorna a turno il moltiplicatore μ_r di ogni risorsa, scegliendolo in modo che la
    quota attesa sulla risorsa sia esattamente u_r = cap(r) / b_e (oppure μ_r = 0 se la risorsa non limita).
    """
    by_r: dict[int, list[int]] = {}
    for o, rs in enumerate(option_resources):
        for r in rs:
            by_r.setdefault(r, []).append(o)
    if not by_r:
        return weights, UNCHANGED

    def violated(m, z):
        return any(demand * sum(m[o] for o in opts) / z > capacity[r] + CAP_TOL for r, opts in by_r.items())

    if not violated(weights, 1.0):
        return weights, UNCHANGED

    m = list(weights)
    # risorse a capacità 0: le opzioni che le usano non sono usabili (μ_r infinito)
    for r, opts in by_r.items():
        if capacity[r] <= 0.0:
            for o in opts:
                m[o] = 0.0
    z = sum(m)
    if z <= 0.0:
        return weights, UNFIT
    # solo 0 < cap(r) < b_e: una risorsa che contiene tutta la domanda non limita mai
    resources = [(r, opts, capacity[r] / demand) for r, opts in by_r.items() if 0.0 < capacity[r] < demand]
    mu = [0.0] * len(resources)

    for _ in range(MAX_SWEEPS):
        max_step = 0.0
        for i, (r, opts, ur) in enumerate(resources):
            a_mass = sum(m[o] for o in opts)
            a = a_mass / z
            if a <= 0.0:
                continue
            if a >= 1.0:
                return weights, UNFIT           # tutte le opzioni rimaste passano da r, che non contiene la domanda
            if a <= ur and mu[i] == 0.0:
                continue                        # non limita
            # fattore f sulle opzioni che usano r perché la quota diventi u_r: f·a / (f·a + 1 - a) = u_r
            new_mu = max(0.0, mu[i] - math.log(ur * (1.0 - a) / (a * (1.0 - ur))))
            step = new_mu - mu[i]
            if step != 0.0:
                scale = math.exp(-step)
                for o in opts:
                    m[o] *= scale
                z += a_mass * (scale - 1.0)
                if z <= 1e-300:
                    return weights, UNFIT
                mu[i] = new_mu
                max_step = max(max_step, abs(step))
        z = sum(m)                              # niente errori accumulati dagli aggiornamenti
        if z <= 1e-300 or max(mu, default=0.0) > MAX_MU:
            return weights, UNFIT               # moltiplicatori senza limite: nessuna distribuzione ammissibile
        if max_step < 1e-12:
            break
    if violated(m, z):
        return weights, UNFIT
    return [x / z for x in m], CAPPED
