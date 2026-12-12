"""
Passo di miglioramento dopo il repair (workflow/specs/repair-improvement.md; teoria: Capitolo 3 di
workflow/specs/repair-elastic-esempio.tex). Parte comune a tutti i problemi, scritta con i concetti comuni: entità,
opzioni con un costo, risorse delle opzioni, domanda fissa e domanda rilasciata, costi di attivazione delle risorse.

Qui si calcolano la domanda bloccata (Capitolo 2), le opzioni utilizzabili e la zona del repair (Capitolo 3). Il modello
finale e la riassegnazione della soluzione alle unità sono di ogni problema (hook di General_Solver).
"""
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Hashable

EPS_DEMAND = 1e-6   # domanda sotto questa soglia: zero numerico (domanda divisibile, MS-CFL)

# colonne dei risultati del passo (I6 di workflow/specs/repair-improvement.md); con il passo spento valgono None
IMPROVE_COLUMNS = ("improve_ran", "improve_n_shared_resources", "improve_blocked_units", "improve_zone_entities",
                   "improve_zone_resources", "improve_status", "improve_model_time", "improve_resolution_time",
                   "improve_time_to_best", "improve_obj_start", "improve_obj", "improve_bound", "improve_units_moved",
                   "improve_units_down", "improve_activations_closed", "improve_activations_opened")


@dataclass
class Improvement_Entity:
    """
    Un'entità come la vede il passo di miglioramento.
    - key: id dell'entità (ordine deterministico, I9);
    - options: {opzione: costo} per tutte le opzioni candidate O_e (l'opzione è una chiave qualunque del problema);
    - fixed: {opzione: domanda fissa x̄_{e,o}} della soluzione attuale (solo valori positivi);
    - released: domanda rilasciata μ_e;
    - cluster: indice del cluster dell'entità (serve solo per le risorse condivise con costo di attivazione).
    """
    key: int
    options: dict
    fixed: dict
    released: float
    cluster: int | None = None


@dataclass
class Improvement_Zone:
    """
    Risultato del calcolo della zona.
    - blocked: {key: (o*_e, x̄^B_e)} per le entità con domanda bloccata;
    - usable: {key: [opzioni utilizzabili O'_e]} per le entità di E' (domanda non bloccata), nell'ordine di options;
    - thresholds: {key: [(c, Σ_{c_{e,o} ≤ c} (x̄ − x̄^B))]} soglie della regola "non pagare di più" per le entità di E',
      solo i costi a cui sta domanda fissa non bloccata, in ordine crescente;
    - entities: chiavi di E^Z, in ordine crescente;
    - resources: la zona Z;
    - shared: le risorse condivise R^sh;
    - window: True se è la zona ristretta a una finestra del passo a finestre (caps/general/window.py): allora le entità
      della zona fuori da entities, anche con domanda rilasciata, restano ferme.
    """
    blocked: dict = field(default_factory=dict)
    usable: dict = field(default_factory=dict)
    thresholds: dict = field(default_factory=dict)
    entities: list = field(default_factory=list)
    resources: set = field(default_factory=set)
    shared: set = field(default_factory=set)
    window: bool = False

    @property
    def blocked_demand(self) -> float:
        return sum(q for _, q in self.blocked.values())


def unique_cheapest(options: dict):
    """o*_e: l'opzione con costo strettamente minore di tutte le altre; None se il costo minimo è condiviso."""
    if not options:
        return None
    ranked = sorted(options.items(), key=lambda kv: kv[1])
    if len(ranked) > 1 and ranked[1][1] <= ranked[0][1]:
        return None
    return ranked[0][0]


def fixed_moves(fixed: dict, new: dict, costs: dict, tol: float = EPS_DEMAND,
                check_tol: float = 1e-4) -> tuple[float, float]:
    """
    Cambi della domanda fissa non bloccata di un'entità tra la soluzione attuale (fixed: {opzione: quantità}) e quella
    del modello finale (new: {opzione: quantità}, domanda rilasciata compresa), come I8 nel CPA ma in quantità: la
    domanda fissa resta sulla sua opzione fin dove new lo permette; il resto, dal costo più basso, prende i posti più
    economici rimasti. Ritorna (quantità spostata, quantità scesa su un'opzione meno cara) e controlla la regola "la
    domanda fissa non paga di più" (garantita dai vincoli sulle soglie: se non vale, è un errore). Con quantità continue
    (MS-CFL) la soluzione di Gurobi rispetta i vincoli a meno della sua tolleranza: scarti fino a check_tol sono residui
    numerici, non errori.
    """
    kept = {o: min(q, new.get(o, 0)) for o, q in fixed.items()}
    pending = sorted((costs[o], q - kept[o]) for o, q in fixed.items() if q - kept[o] > tol)
    slots = [[costs[o], q - kept.get(o, 0)] for o, q in new.items() if q - kept.get(o, 0) > tol]
    slots.sort(key=lambda s: s[0])
    moved = sum(q for _, q in pending)
    down = 0.0
    i = 0
    for cost, q in pending:
        while q > tol:
            if i >= len(slots):
                if q > check_tol:
                    raise ValueError("passo di miglioramento: domanda fissa senza posto nella nuova soluzione")
                break
            slot_cost, slot_q = slots[i]
            take = min(q, slot_q)
            if slot_cost > cost + 1e-9 and take > check_tol:
                raise ValueError("passo di miglioramento: domanda fissa su un'opzione più cara")
            if slot_cost < cost:
                down += take
            q -= take
            slots[i][1] -= take
            if slots[i][1] <= tol:
                i += 1
    return moved, down


def compute_zone(entities: list[Improvement_Entity],
                 option_resources: Callable[[Improvement_Entity, Hashable], set],
                 activation_cost: Callable[[Hashable], float] | None = None) -> Improvement_Zone:
    """
    Domanda bloccata (eq. blk:def), opzioni utilizzabili (zone:cbar, zone:usable), risorse condivise e zona (zone:start,
    zone:grow, zone:entities). option_resources(e, o) = R(o); activation_cost(r) = f_r, None se il problema non ha costi
    di attivazione (allora R^sh è vuoto e i cluster non servono).
    """
    zone = Improvement_Zone()
    entities = sorted(entities, key=lambda e: e.key)
    usable_resources = {}          # key -> R'_e

    for e in entities:
        o_star = unique_cheapest(e.options)
        blocked_q = e.fixed.get(o_star, 0) if o_star is not None else 0
        if blocked_q > EPS_DEMAND:
            zone.blocked[e.key] = (o_star, blocked_q)
        free_fixed = {o: q for o, q in e.fixed.items() if q > EPS_DEMAND and not (o == o_star and blocked_q > EPS_DEMAND)}
        has_released = e.released > EPS_DEMAND
        if not has_released and not free_fixed:
            continue                                           # tutta la domanda è bloccata: fuori da E'
        if has_released:
            usable = list(e.options)
        else:
            c_bar = max(e.options[o] for o in free_fixed)
            usable = [o for o, c in e.options.items() if c <= c_bar]
        zone.usable[e.key] = usable
        costs = sorted({e.options[o] for o in free_fixed})
        zone.thresholds[e.key] = [(c, sum(q for o, q in free_fixed.items() if e.options[o] <= c)) for c in costs]
        res = set()
        for o in usable:
            res |= option_resources(e, o)
        usable_resources[e.key] = res

    # risorse condivise: costo di attivazione e opzioni (tutte, R(C)) di entità di almeno due cluster diversi
    if activation_cost is not None:
        clusters_of = defaultdict(set)
        for e in entities:
            for o in e.options:
                for r in option_resources(e, o):
                    if activation_cost(r) > 0:
                        clusters_of[r].add(e.cluster)
        if any(None in cs for cs in clusters_of.values()):
            raise ValueError("risorse con costo di attivazione: serve il cluster di ogni entità")
        zone.shared = {r for r, cs in clusters_of.items() if len(cs) > 1}

    # zona: si parte dalle risorse delle entità con domanda rilasciata e dalle risorse condivise, e si allarga a catena
    users = defaultdict(list)       # risorsa -> entità di E' che la possono usare
    for key, res in usable_resources.items():
        for r in res:
            users[r].append(key)
    by_key = {e.key: e for e in entities}
    in_zone = set()
    frontier = []
    for key in usable_resources:
        if by_key[key].released > EPS_DEMAND:
            in_zone.add(key)
            frontier.extend(usable_resources[key])
    frontier.extend(zone.shared)
    resources = set(frontier)
    while frontier:
        r = frontier.pop()
        for key in users.get(r, ()):
            if key in in_zone:
                continue
            in_zone.add(key)
            for q in usable_resources[key]:
                if q not in resources:
                    resources.add(q)
                    frontier.append(q)
    zone.resources = resources
    zone.entities = sorted(in_zone)
    return zone
