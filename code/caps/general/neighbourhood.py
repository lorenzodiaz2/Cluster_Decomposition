"""
Passo di miglioramento a vicinati (workflow/specs/improvement-neighbourhoods.md, scelte N1-N9). Parte comune a tutti i
problemi, scritta con i concetti comuni: entità con unità assegnate a opzioni con un costo per unità, risorse delle
opzioni con una capacità e, se il problema le ha, un costo di attivazione.

Il ciclo: guadagno netto stimato con la capacità residua (N2), vicinato = semi più le entità che occupano le risorse
piene delle loro opzioni migliori (N3), semi di chiusura e di apertura delle risorse con costo di attivazione (N7),
modello sul vicinato con il resto fermo (N4), accettazione solo se il costo scende, dimensione adattiva con tempo
obiettivo t* e tetto M* (N5), lista tabù a eventi e arresto (N6), budget del passo (N1).

Unità: un'entità con `divisible = False` si sposta a blocchi di `step` unità (CPA: un agente, step 1; SS-CFL: tutta la
domanda del cliente, step = domanda); con `divisible = True` la quantità è continua (MS-CFL). Ogni unità consuma 1 su ogni
risorsa della sua opzione. Una risorsa con costo di attivazione non attiva non offre spazio libero nelle stime (N7); nel
modello si può attivare pagandone il costo.
"""
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Callable, Hashable

import gurobipy as gp
from gurobipy import GRB

EPS_GAIN = 1e-9          # guadagno netto sotto questa soglia: nessun guadagno
EPS_Q = 1e-6             # quantità sotto questa soglia: zero numerico (domanda divisibile)
STATUS = {GRB.OPTIMAL: "OPTIMAL", GRB.TIME_LIMIT: "TIME_LIMIT", GRB.INFEASIBLE: "INFEASIBLE",
          GRB.INTERRUPTED: "INTERRUPTED", GRB.SUBOPTIMAL: "SUBOPTIMAL"}
ENTITY, RESOURCE = 0, 1  # tipi di seme: entità (N2) o risorsa con costo di attivazione (N7)

# colonne nuove del passo a vicinati (N8); con il passo a zona valgono None
NEIGHBOURHOOD_COLUMNS = ("improve_n_subproblems", "improve_n_improving", "improve_n_sub_time_limit",
                         "improve_size_min", "improve_size_median", "improve_size_max", "improve_sub_time_median",
                         "improve_sub_time_max",
                         "improve_n_seeds_entity", "improve_n_seeds_activation", "improve_stop_reason")


@dataclass
class NB_Entity:
    """
    Un'entità come la vede il passo a vicinati.
    - key: id dell'entità (ordine deterministico, N9.4);
    - options: {opzione: costo per unità} (tutte le opzioni candidate, nell'ordine del problema);
    - current: {opzione: unità} della soluzione attuale (solo valori positivi);
    - weight: peso per la dimensione del vicinato (lo stesso del limite M dei cluster, N3.5);
    - step: unità che si spostano insieme (CPA 1; SS-CFL la domanda); con divisible solo per le stime;
    - divisible: quantità continua (MS-CFL);
    - total: unità dell'entità (domanda); None = somma di current. Con quantità continue si passa la domanda, così gli
      zeri numerici scartati dopo ogni sottoproblema non si accumulano (revisione del code-reviewer dell'11/12/2026).
    """
    key: int
    options: dict
    current: Counter
    weight: float
    step: float = 1
    divisible: bool = False
    total: float | None = None

    @property
    def units(self) -> float:
        return self.total if self.total is not None else sum(self.current.values())


@dataclass
class NB_Result:
    """
    Esito di un sottoproblema: stato di Gurobi, nuova assegnazione {key: Counter(opzione: unità)} e attivazioni
    {risorsa: attiva} delle risorse decidibili (None se nessuna soluzione), costo locale prima e dopo, tempo.
    """
    status: str
    assignment: dict | None
    activations: dict | None
    old_cost: float
    new_cost: float | None
    time: float


class Neighbourhood_Search:
    """
    Stato e ciclo del passo a vicinati. Il problema fornisce le entità, R(o), le capacità e, se ci sono, i costi di
    attivazione e lo stato attuale delle risorse; riceve le assegnazioni accettate con `apply`.
    """

    def __init__(self, entities: list[NB_Entity], option_resources: Callable[[NB_Entity, Hashable], set],
                 capacity: Callable[[Hashable], float], max_size: float, target_time: float, budget: float,
                 activation_cost: Callable[[Hashable], float] | None = None,
                 is_active: Callable[[Hashable], bool] | None = None, output_flag: int = 0):
        self.entities = {e.key: e for e in sorted(entities, key=lambda e: e.key)}
        self._res_fn = option_resources
        self._cap_fn = capacity
        self.max_size = max_size
        self.target_time = target_time
        self.budget = budget
        self.output_flag = output_flag

        self._res = {}                                 # (key, opzione) -> frozenset di risorse
        self._cap = {}                                 # risorsa -> capacità
        self.load = Counter()                          # risorsa -> carico attuale
        self.occupants = defaultdict(dict)             # risorsa -> {key: {opzione: unità}}
        self.users = defaultdict(set)                  # risorsa -> chiavi delle entità con la risorsa tra le opzioni
        for e in self.entities.values():
            for o in e.options:
                for r in self.res(e.key, o):
                    self.users[r].add(e.key)
            self._add_load(e, e.current, +1)

        # risorse con costo di attivazione (N7) e loro stato: tutte quelle del problema, anche con costo nullo (una
        # risorsa chiusa a costo zero va aperta per usarla; revisione del code-reviewer dell'11/12/2026)
        self.f = {}
        self.active = {}
        if activation_cost is not None:
            for r in self.users:
                self.f[r] = activation_cost(r)
                self.active[r] = bool(is_active(r))

        self.tabu = set()                              # (tipo, chiave)
        self.gains = {}                                # (tipo, chiave) -> guadagno netto (N2, N7)
        self._evict_memo = {}
        # registrazioni (N8)
        self.sizes, self.sub_times = [], []
        self.n_improving = self.n_sub_tl = 0
        self.n_seeds_entity = self.n_seeds_activation = 0
        self.stop_reason = None
        self.solve_time = 0.0
        self.time_to_best = 0.0

    # ------------------------------------------------------------------ stato

    def res(self, key, option) -> frozenset:
        k = (key, option)
        if k not in self._res:
            self._res[k] = frozenset(self._res_fn(self.entities[key], option))
        return self._res[k]

    def cap(self, r) -> float:
        if r not in self._cap:
            self._cap[r] = self._cap_fn(r)
        return self._cap[r]

    def slack(self, r) -> float:
        """Spazio libero per le stime: zero su una risorsa non attiva (N7)."""
        if r in self.f and not self.active[r]:
            return 0.0
        return self.cap(r) - self.load[r]

    def _add_load(self, e: NB_Entity, assignment: Counter, sign: int):
        for o, u in assignment.items():
            if u <= 0:
                continue
            for r in self.res(e.key, o):
                self.load[r] += sign * u
                occ = self.occupants[r].setdefault(e.key, {})
                occ[o] = occ.get(o, 0) + sign * u
                if occ[o] <= EPS_Q:
                    del occ[o]
                if not occ:
                    del self.occupants[r][e.key]

    def entity_cost(self, keys) -> float:
        return sum(self.entities[k].options[o] * u for k in keys for o, u in self.entities[k].current.items())

    def cost(self) -> float:
        return self.entity_cost(self.entities) + sum(fr for r, fr in self.f.items() if self.active[r])

    # ------------------------------------------------------------------ guadagno netto (N2, N9.1)

    def evict_cost(self, key, option, r):
        """
        Minimo aumento di costo per unità con cui l'entità `key` lascia la risorsa r spostando un blocco dall'opzione
        `option` a un'opzione senza r con spazio libero su tutte le risorse che non ha già (None se non può).
        """
        k = (key, option, r)
        if k in self._evict_memo:
            return self._evict_memo[k]
        e = self.entities[key]
        src = self.res(key, option)
        need = min(e.step, e.current.get(option, e.step))
        best = None
        for o3, c3 in e.options.items():
            if o3 == option:
                continue
            res3 = self.res(key, o3)
            if r in res3:
                continue
            if all(self.slack(rr) >= need - EPS_Q for rr in res3 - src):
                d = c3 - e.options[option]
                if best is None or d < best:
                    best = d
        self._evict_memo[k] = best
        return best

    def eviction(self, r, deficit, exclude):
        """
        Fare posto per `deficit` unità sulla risorsa r: le unità che la occupano, in ordine di costo per andarsene
        (a parità, id più piccolo, N9.4). Ritorna (costo, chiavi usate) o None se non basta chi può andarsene.
        """
        cands = []
        for k2, opts in self.occupants[r].items():
            if k2 == exclude:
                continue
            for o2, u2 in opts.items():
                d = self.evict_cost(k2, o2, r)
                if d is not None:
                    cands.append((d, k2, u2))
        cands.sort(key=lambda c: (c[0], c[1]))
        cost, keys, covered = 0.0, [], 0.0
        for d, k2, u2 in cands:
            if covered >= deficit - EPS_Q:
                break
            e2 = self.entities[k2]
            if e2.divisible:
                take = min(u2, deficit - covered)
            else:                                      # a blocchi interi (CPA: agenti; SS-CFL: tutta la domanda)
                blocks = -(-(deficit - covered - EPS_Q) // e2.step)
                take = min(u2, max(1, blocks) * e2.step)
            cost += d * take
            covered += take
            keys.append(k2)
        if covered < deficit - EPS_Q:
            return None
        return cost, keys

    def evaluations(self, key) -> list:
        """
        Le mosse stimate dell'entità con guadagno netto positivo: (guadagno netto, opzione di partenza, opzione di arrivo,
        unità, chiavi da far spostare), in ordine di guadagno decrescente. Si spostano solo unità che oggi stanno su
        un'opzione più cara di quella di arrivo (N9.1); per ogni coppia si provano tutte le unità della partenza e un
        blocco. Le opzioni su risorse non attive non contano (N7).
        """
        e = self.entities[key]
        out = []
        for o_src, u_src in sorted(e.current.items(), key=lambda kv: -e.options[kv[0]]):
            c_src = e.options[o_src]
            r_src = self.res(key, o_src)
            for o, c in e.options.items():
                if c >= c_src:
                    continue
                res_o = self.res(key, o)
                if any(r in self.f and not self.active[r] for r in res_o):
                    continue
                extra = res_o - r_src
                for units in sorted({u_src, min(e.step, u_src)}, reverse=True):
                    ev_cost, ev_keys, ok = 0.0, [], True
                    for r in sorted(extra, key=repr):
                        deficit = units - self.slack(r)
                        if deficit > EPS_Q:
                            ev = self.eviction(r, deficit, key)
                            if ev is None:
                                ok = False
                                break
                            ev_cost += ev[0]
                            ev_keys += ev[1]
                    if ok:
                        gain = units * (c_src - c) - ev_cost
                        if gain > EPS_GAIN:
                            out.append((gain, o_src, o, units, ev_keys))
        out.sort(key=lambda t: -t[0])
        return out

    def activation_move(self, r):
        """
        Seme di attivazione (N7): (guadagno netto, chiavi delle entità coinvolte) o None.
        - Chiusura di una risorsa attiva: f_r meno il costo per spostare tutte le sue unità su opzioni senza r con spazio
          libero su risorse attive (None se qualche unità non ha dove andare).
        - Apertura di una risorsa non attiva: risparmio delle unità che passerebbero su r (dalle più convenienti, finché
          c'è capacità) meno f_r.
        """
        fr = self.f[r]
        if self.active[r]:
            cost, keys = 0.0, []
            for k2, opts in sorted(self.occupants[r].items()):
                for o2, u2 in opts.items():
                    d = self.evict_cost(k2, o2, r)
                    if d is None:
                        return None
                    cost += d * u2
                keys.append(k2)
            return (fr - cost, keys) if keys else None
        cands = []                                     # (risparmio per unità, chiave, unità)
        for k in sorted(self.users[r]):
            e = self.entities[k]
            here = [o for o in e.options if r in self.res(k, o)]
            if not here:
                continue
            o_r = min(here, key=lambda o: e.options[o])
            if any(rr in self.f and not self.active[rr] and rr != r for rr in self.res(k, o_r)):
                continue
            c_r = e.options[o_r]
            for o, u in e.current.items():
                if e.options[o] > c_r:
                    cands.append((e.options[o] - c_r, k, u))
        cands.sort(key=lambda c: (-c[0], c[1]))
        left, saving, keys = self.cap(r), 0.0, []
        for s, k, u in cands:
            if left <= EPS_Q:
                break
            take = u if not self.entities[k].divisible else min(u, left)
            if take > left + EPS_Q:
                continue
            saving += s * take
            left -= take
            if k not in keys:
                keys.append(k)
        return (saving - fr, keys) if keys else None

    def update_gain(self, seed):
        kind, key = seed
        if kind == ENTITY:
            ev = self.evaluations(key)
            self.gains[seed] = ev[0][0] if ev else 0.0
        else:
            mv = self.activation_move(key)
            self.gains[seed] = mv[0] if mv else 0.0

    def members(self, seed) -> set:
        """Entità del vicinato portate da un seme: il seme con chi fa posto (N3), o le entità della risorsa (N7)."""
        kind, key = seed
        if kind == ENTITY:
            new = {key}
            for _, _, _, _, ev_keys in self.evaluations(key):
                new.update(ev_keys)
            return new
        mv = self.activation_move(key)
        return set(mv[1]) if mv else set()

    # ------------------------------------------------------------------ vicinato (N3)

    def build(self, size_limit):
        """Vicinato: semi per guadagno netto (fuori dalla lista tabù), ciascuno con le sue entità."""
        seeds = sorted((s for s, g in self.gains.items() if g > EPS_GAIN and s not in self.tabu),
                       key=lambda s: (-self.gains[s], s[0], s[1]))
        members, size, used = set(), 0.0, []
        for s in seeds:
            new = self.members(s)
            add = sum(self.entities[k].weight for k in new - members)
            if members and size + add > size_limit:
                break
            members |= new
            size += add
            used.append(s)
        return members, used, size

    # ------------------------------------------------------------------ sottoproblema (N4)

    def solve(self, keys, time_limit) -> NB_Result:
        """
        Modello sul vicinato (N4): per ogni entità del vicinato e ogni sua opzione, x = blocchi (intera) o quantità
        (continua, divisible); Σ_o unità = unità dell'entità; su ogni risorsa carico ≤ capacità che resta togliendo il
        resto fermo, moltiplicata per z_r se la risorsa ha un costo di attivazione e nessun carico fermo (decidibile;
        con carico fermo resta attiva); min costo delle unità + Σ f_r z_r sulle decidibili. Si escludono le opzioni non
        usate oggi che passano da una risorsa senza posto. Partenza = soluzione attuale.
        """
        start = time.perf_counter()
        own = Counter()
        for k in keys:
            for o, u in self.entities[k].current.items():
                for r in self.res(k, o):
                    own[r] += u
        frozen = lambda r: self.load[r] - own[r]
        free = lambda r: self.cap(r) - frozen(r)
        decidable = sorted({r for k in keys for o in self.entities[k].options for r in self.res(k, o)
                            if r in self.f and frozen(r) <= EPS_Q})
        old_cost = self.entity_cost(keys) + sum(self.f[r] for r in decidable if self.active[r])

        m = gp.Model("neighbourhood")
        m.Params.OutputFlag = self.output_flag
        m.Params.TimeLimit = max(0.0, time_limit)
        z = {}
        for r in decidable:
            z[r] = m.addVar(vtype=GRB.BINARY)
            z[r].Start = 1 if self.active[r] else 0
        xs = {}
        load = defaultdict(list)
        for k in sorted(keys):
            e = self.entities[k]
            block = 1.0 if e.divisible else e.step
            vars_k = []
            for o, c in e.options.items():
                res = self.res(k, o)
                cur = e.current.get(o, 0)
                if cur <= EPS_Q and any(free(r) < (EPS_Q if e.divisible else e.step - EPS_Q) for r in res):
                    continue
                if e.divisible:
                    x = m.addVar(lb=0, ub=e.units, vtype=GRB.CONTINUOUS)
                    x.Start = cur
                else:
                    x = m.addVar(lb=0, vtype=GRB.INTEGER)
                    x.Start = round(cur / block)
                vars_k.append((o, c, x, block))
                for r in res:
                    load[r].append(block * x)
                    if r in z:
                        if e.divisible:
                            m.addConstr(x <= min(e.units, max(free(r), 0.0)) * z[r])
                        elif round(e.units / block) == 1:
                            m.addConstr(x <= z[r])
            if not vars_k:
                raise RuntimeError(f"passo a vicinati: l'entità {k} non ha opzioni nel modello")
            xs[k] = vars_k
            m.addConstr(gp.quicksum(block * x for _, _, x, block in vars_k) == e.units)
        for r in sorted(load, key=repr):
            rhs = free(r)
            m.addConstr(gp.quicksum(load[r]) <= (rhs * z[r] if r in z else rhs))
        m.setObjective(gp.quicksum(c * block * x for vars_k in xs.values() for _, c, x, block in vars_k)
                       + gp.quicksum(self.f[r] * z[r] for r in decidable), GRB.MINIMIZE)
        m.optimize()
        status = STATUS.get(m.Status, str(m.Status))
        assignment = activations = new_cost = None
        if m.SolCount > 0:
            assignment = {}
            for k, vars_k in xs.items():
                a = Counter()
                for o, _, x, block in vars_k:
                    q = x.X if self.entities[k].divisible else round(x.X) * block
                    if q > EPS_Q:
                        a[o] = q
                assignment[k] = a
            used = Counter()
            for k, a in assignment.items():
                for o, q in a.items():
                    for r in self.res(k, o):
                        used[r] += q
            # una risorsa con carico resta attiva anche se z è appena sotto 1/2 per la tolleranza di Gurobi
            activations = {r: (z[r].X > 0.5 or used[r] > EPS_Q) for r in decidable}
            new_cost = (sum(self.entities[k].options[o] * q for k, a in assignment.items() for o, q in a.items())
                        + sum(self.f[r] for r, on in activations.items() if on))
        m.dispose()
        return NB_Result(status, assignment, activations, old_cost, new_cost, time.perf_counter() - start)

    # ------------------------------------------------------------------ ciclo (N1, N5, N6)

    def _touched(self, changed: set):
        """Semi da ricalcolare e da togliere dalla lista tabù dopo un cambio sulle risorse `changed` (N6, N7)."""
        keys = set()
        for r in changed:
            keys |= self.users[r]
        seeds = {(ENTITY, k) for k in keys}
        if self.f:
            res = set(changed)
            for k in keys:
                for o in self.entities[k].options:
                    res |= self.res(k, o)
            seeds |= {(RESOURCE, r) for r in res if r in self.f}
        return seeds

    def run(self, apply: Callable[[dict, dict], None]):
        """
        Ciclo del passo; `apply(assignment, activations)` riceve ogni sottoproblema accettato ({key: Counter} e
        {risorsa: attiva} delle risorse cambiate) e lo porta sulle unità del problema. Ritorna il costo finale.
        """
        start = time.perf_counter()
        for k in self.entities:
            self.update_gain((ENTITY, k))
        for r in sorted(self.f, key=repr):
            self.update_gain((RESOURCE, r))
        size = self.max_size
        while True:
            left = self.budget - (time.perf_counter() - start)
            if left <= 0:
                self.stop_reason = "budget"
                break
            keys, seeds, nb_size = self.build(size)
            if not seeds:
                self.stop_reason = "local_optimum"
                break
            self.tabu.update(seeds)
            self.n_seeds_entity += sum(1 for s in seeds if s[0] == ENTITY)
            self.n_seeds_activation += sum(1 for s in seeds if s[0] == RESOURCE)
            res = self.solve(keys, min(10 * self.target_time, left))
            self.sizes.append(nb_size)
            self.sub_times.append(res.time)
            self.solve_time += res.time
            if res.status == "TIME_LIMIT":
                self.n_sub_tl += 1
            # dimensione adattiva (N5)
            if res.status == "TIME_LIMIT" or res.time > 2 * self.target_time:
                size = size / 2
            elif res.time < self.target_time / 2:
                size = min(2 * size, self.max_size)
            if res.assignment is None:
                continue                                   # nessuna soluzione: giro non migliorativo (N9.3)
            if res.new_cost >= res.old_cost - 1e-6 * max(1.0, abs(res.old_cost)):
                continue                                   # nessun miglioramento (N9.3)
            self.n_improving += 1
            changed = set()
            for k, a in res.assignment.items():
                e = self.entities[k]
                if all(abs(e.current.get(o, 0) - a.get(o, 0)) <= EPS_Q for o in set(e.current) | set(a)):
                    continue
                for o in set(e.current) | set(a):
                    if abs(e.current.get(o, 0) - a.get(o, 0)) > EPS_Q:
                        changed |= self.res(k, o)
                self._add_load(e, e.current, -1)
                e.current = Counter(a)
                self._add_load(e, e.current, +1)
            act_changes = {r: on for r, on in res.activations.items() if on != self.active[r]}
            for r, on in act_changes.items():
                self.active[r] = on
                changed.add(r)
            apply({k: Counter(a) for k, a in res.assignment.items()}, act_changes)
            self.time_to_best = time.perf_counter() - start
            # lista tabù a eventi e guadagni aggiornati solo dove la soluzione è cambiata (N6, N7, N9)
            self._evict_memo.clear()
            touched = self._touched(changed)
            self.tabu -= touched
            for s in sorted(touched):
                self.update_gain(s)
        return self.cost()

    def columns(self) -> dict:
        sizes, times = sorted(self.sizes), sorted(self.sub_times)
        return {"improve_n_subproblems": len(self.sizes), "improve_n_improving": self.n_improving,
                "improve_n_sub_time_limit": self.n_sub_tl,
                "improve_size_min": sizes[0] if sizes else None,
                "improve_size_median": sizes[len(sizes) // 2] if sizes else None,
                "improve_size_max": sizes[-1] if sizes else None,
                # mediana e massimo invece della lista: con migliaia di sottoproblemi la riga diventerebbe grande
                # (revisione del code-reviewer dell'11/12/2026, ok del leader)
                "improve_sub_time_median": times[len(times) // 2] if times else None,
                "improve_sub_time_max": times[-1] if times else None,
                "improve_n_seeds_entity": self.n_seeds_entity, "improve_n_seeds_activation": self.n_seeds_activation,
                "improve_stop_reason": self.stop_reason}
