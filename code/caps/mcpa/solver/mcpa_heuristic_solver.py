from collections import Counter, defaultdict
from typing import NamedTuple

import gurobipy as gp
from gurobipy import GRB
import networkx as nx
import numpy as np

from caps.mcpa.elements.agent import Agent
from caps.mcpa.elements.pair import OD_Pair
from caps.general.general_solver import FIXED_WINDOW_MODES, General_Solver
from caps.general.improvement import Improvement_Entity
from caps.general.neighbourhood import NB_Entity
from caps.general.block_model import Solved_Variable, add_rows, add_terms, rows_by_first_use
from caps.mcpa.solver.mcpa_critical_resources import MCPA_Critical_Resources
from caps.mcpa.solver.resource_index import Resource_Index


class Window_Options(NamedTuple):
    """Opzioni di una coppia OD nel modello di una finestra fissa: dati che non cambiano durante il passo."""
    usable: list                # cammini utilizzabili
    position: dict              # cammino -> posizione in usable
    delays: np.ndarray          # ritardo di ogni cammino
    resources: np.ndarray       # risorse di un cammino dopo l'altro (_path_resources)
    lengths: np.ndarray         # numero di risorse di ogni cammino
    row_cols: np.ndarray        # vincoli della coppia (agenti da assegnare, poi soglie): posizioni in usable, per righe
    row_lengths: np.ndarray
    senses: list
    rhs: list


class MCPA_Heuristic_Solver(General_Solver):
    INTEGRAL_LOADS = True   # agenti interi: carichi interi (repair elastico)
    # passo a finestre (W6 di workflow/specs/improvement-neighbourhoods.md): ritardo del repair per agente e agenti
    # bloccati, fissati da _improvement_snapshot; None con il passo a zona (allora valgono la soluzione attuale e la regola
    # di sempre)
    _imp_ref_delay = None
    _imp_blocked_ids = None
    _imp_outside = None     # (carico, costo, coppie della zona) della parte fuori dalla zona, fissata all'inizio del passo

    def __init__(
        self,
        G: nx.Graph,
        od_pairs: list[OD_Pair],
        critical_resources: MCPA_Critical_Resources | None = None,
        time_limit: int | None = 1800,
        verbose : bool | None = False,
        scope: set | None = None,
        initial_release: bool = True,
        repair_mode: str = "global",
        improve: bool = False,
        repair_objective: bool = True,
        repair_budget: float | None = None,
        improve_mode: str = "zone",
        nb_max_size: float | None = None,
        nb_target_time: float | None = None,
        index: Resource_Index | None = None
    ):
        # index: numerazione delle risorse, da passare se più solver lavorano sulla stessa istanza (cluster)
        # improve: passo di miglioramento dopo il repair (workflow/specs/repair-improvement.md); serve il repair.
        # repair_objective: metodo finale (I11 della stessa spec), vedi General_Solver.
        # repair_budget, improve_mode, nb_max_size, nb_target_time: workflow/specs/improvement-neighbourhoods.md, vedi
        # General_Solver
        if improve and critical_resources is None:
            raise ValueError("il passo di miglioramento richiede le risorse critiche del repair")
        super().__init__(time_limit, verbose, repair_mode, improve, repair_objective, repair_budget, improve_mode,
                         nb_max_size, nb_target_time)
        # repair per componenti (caps/general/component_repair.py): scope = coppie OD della componente, il modello contiene
        # solo quelle; initial_release = False perché il rilascio lo gestisce il repair per componenti. Con i valori di
        # default è il repair di sempre
        self.scope = scope

        self.x = None               # agenti su ogni cammino del modello (MVar)
        self._model_paths = None    # per ogni variabile di x: (posizione della coppia OD, cammino)
        self._model_pairs = None    # coppie OD del modello
        self.critical_resources = critical_resources
        self.od_pairs = od_pairs
        if improve and improve_mode in FIXED_WINDOW_MODES:
            self._cluster_costs = self._entity_costs()      # prima di ogni rilascio: soluzione dei cluster (F4)
        if critical_resources and repair_mode == "elastic":
            # score del repair elastico in tutto il repair, rilascio iniziale compreso (E10 di workflow/specs/repair-elastic.md)
            critical_resources.score_mode = "elastic"
        if critical_resources and initial_release:
            if not critical_resources.is_initially_feasible:
                self.critical_resources.release_units()
        self.G = G
        self.index = index if index is not None else Resource_Index(G)
        self.A: list[Agent] = [a for od_pair in self.od_pairs for a in od_pair.agents]
        self.SP = {(od.src, od.dst): len(od.k_shortest_paths[0]) for od in self.od_pairs} ############# lunghezza totale, NON in passi



    def release_model(self) -> None:
        super().release_model()
        self.x = self._model_paths = self._model_pairs = None


    def _handle_infeasibility(self):
        if self.critical_resources and self.repair_mode == "elastic":   # workflow/specs/repair-elastic.md
            return self._handle_infeasibility_elastic()
        if self.critical_resources:
            before = len(self.critical_resources.released_units)
            if not self.critical_resources.increment_tol():   # niente più da rilasciare: la repair si ferma
                return False
            self.critical_resources.release_units()
            after = len(self.critical_resources.released_units)
        else:
            before = sum(len(od.all_paths) for od in self.od_pairs)
            for od_pair in self.od_pairs:
                od_pair.delay_shortest_paths(od_pair.T + 1)
                od_pair.T += 1
            after = sum(len(od.all_paths) for od in self.od_pairs)
        return after > before


    def _repair_od_pairs(self):
        """
        Coppie OD del modello di riparazione: tutte quelle con agenti rilasciati, o solo quelle della componente.
        Ordinate per id: critical_od_pairs è un insieme di oggetti senza hash proprio, con un ordine che cambia tra un
        processo e l'altro, e l'ordine del modello decide quale ottimo sceglie Gurobi (I9 di
        workflow/specs/repair-improvement.md, correzione approvata dal leader il 05/12/2026).
        """
        ods = sorted(self.critical_resources.critical_od_pairs, key=lambda od: od.id)
        return ods if self.scope is None else [od for od in ods if od in self.scope]


    # ------------------------------------------------------------------ modelli
    # Variabili: agenti interi su ogni cammino di ogni coppia OD. Vincoli: agenti da assegnare per coppia OD, poi capacità di
    # ogni risorsa usata, in ordine di prima apparizione nei cammini. I tre modelli si distinguono per le coppie OD, per la
    # capacità di ogni risorsa e per i cammini ammessi.

    def _build_model(self) -> None:
        """Modello completo e dei cluster (senza risorse critiche, capacità piene) o modello di riparazione."""
        repair = bool(self.critical_resources)
        od_pairs = self._repair_od_pairs() if repair else self.od_pairs
        pair_of, kept, resources, columns, capacity = self._model_options(od_pairs, residual=repair)
        n = len(kept)
        delays = [len(path) - self.SP[od_pairs[i].src, od_pairs[i].dst] for i, path in kept]
        distinct, rows = rows_by_first_use(resources)

        self.x = self.m.addMVar(n, lb=0, obj=np.array(delays, dtype=float), vtype=GRB.INTEGER)
        self._model_pairs, self._model_paths = od_pairs, kept
        add_terms(self.m, self.x, np.concatenate([pair_of, len(od_pairs) + rows]), np.concatenate([np.arange(n), columns]),
                  np.repeat(["=", "<"], [len(od_pairs), len(distinct)]),
                  np.concatenate([self._model_demand(od_pairs), capacity[distinct]]))

    def _build_elastic_model(self, m):
        """
        Modello elastico del CPA (workflow/specs/repair-elastic.md): come il repair model, ma un cammino resta utilizzabile
        anche se passa da risorse sature (la capacità effettiva può salire fino alla capacità piena con τ), quindi si
        escludono solo i nodi a capacità zero. τ_(v,t) ≤ λ^fix = capacità − capacità residua; nessuna τ dove non c'è
        carico fisso (E2).
        """
        # coppie OD ordinate per id: l'ordine del modello decide quale ottimo sceglie Gurobi e quindi i rilasci
        od_pairs = self._repair_od_pairs()
        pair_of, kept, resources, columns, residual = self._model_options(od_pairs, residual=True, elastic=True)
        n = len(kept)
        distinct, rows = rows_by_first_use(resources)
        rho = residual[distinct]
        fixed_load = self.index.capacity[distinct % self.index.n_nodes] - rho
        with_tau = np.flatnonzero(fixed_load > 0)

        variables = m.addMVar(n + len(with_tau), lb=0, ub=np.concatenate([np.full(n, GRB.INFINITY), fixed_load[with_tau]]),
                              obj=np.repeat([0.0, 1.0], [n, len(with_tau)]),
                              vtype=np.repeat([GRB.INTEGER, GRB.CONTINUOUS], [n, len(with_tau)]))
        add_terms(m, variables, np.concatenate([pair_of, len(od_pairs) + rows, len(od_pairs) + with_tau]),
                  np.concatenate([np.arange(n), columns, n + np.arange(len(with_tau))]),
                  np.repeat(["=", "<"], [len(od_pairs), len(distinct)]),
                  np.concatenate([self._model_demand(od_pairs), rho]),
                  np.repeat([1.0, -1.0], [n + len(columns), len(with_tau)]))

        def excess():
            load = np.bincount(rows, weights=variables.X[columns], minlength=len(distinct))
            over = np.flatnonzero(load > rho)
            return zip(map(self.index.resource, distinct[over].tolist()), (load[over] - rho[over]).tolist())
        return excess

    def _model_options(self, od_pairs: list, residual: bool, elastic: bool = False) -> tuple:
        """
        Cammini del modello e loro risorse: (coppia OD di ogni cammino, [(coppia OD, cammino)], risorse dei cammini uno dopo
        l'altro, cammino a cui appartiene ogni risorsa, capacità di ogni risorsa). residual: capacità residua del repair e
        soli cammini con capacità residua positiva su tutte le risorse (elastic: capacità piena positiva).
        """
        index = self.index
        blocks = [index.pair(od) for od in od_pairs]
        numbers = np.concatenate([b.numbers for b in blocks])
        lengths = np.concatenate([b.lengths for b in blocks])
        pair_of = np.repeat(np.arange(len(blocks)), [len(b.lengths) for b in blocks])
        columns = np.repeat(np.arange(len(lengths)), lengths)
        kept = [(i, path) for i, od in enumerate(od_pairs) for path in od.all_paths]

        capacity = full = np.tile(index.capacity, int(lengths.max()))
        if residual:
            capacity = full.copy()
            left = self.critical_resources.left_caps
            fixed = np.fromiter(map(index.number, left), dtype=np.int64, count=len(left))
            values = np.fromiter(left.values(), dtype=capacity.dtype, count=len(left))
            inside = fixed < len(capacity)          # risorse oltre l'ultimo istante dei cammini del modello: non servono
            capacity[fixed[inside]] = values[inside]

            usable = np.ones(len(lengths), dtype=bool)
            usable[columns[(full if elastic else capacity)[numbers] <= 0]] = False
            if not usable.all():
                keep = usable[columns]
                numbers, columns = numbers[keep], (np.cumsum(usable) - 1)[columns[keep]]
                pair_of = pair_of[usable]
                kept = [option for option, ok in zip(kept, usable.tolist()) if ok]
        return pair_of, kept, numbers, columns, capacity

    def _model_demand(self, od_pairs: list) -> list[int]:
        """Agenti da assegnare per ogni coppia OD: tutti, o solo quelli rilasciati nel repair."""
        if not self.critical_resources:
            return [len(od.agents) for od in od_pairs]
        released = self.critical_resources.released_units
        return [sum(a in released for a in od.agents) for od in od_pairs]


    def _assign_solutions(self):
        if self.status == "OPTIMAL" and self.m.SolCount > 0:
            released = self.critical_resources.released_units if self.critical_resources else None
            to_assign = [iter([a for a in od.agents if released is None or a in released]) for od in self._model_pairs]
            n_agents = np.rint(self.x.X).astype(int)
            for option in np.flatnonzero(n_agents > 0).tolist():
                i, path = self._model_paths[option]
                od = self._model_pairs[i]
                delay = len(path) - self.SP[od.src, od.dst]
                for _ in range(n_agents[option]):
                    a = next(to_assign[i])
                    a.path = path
                    a.delay = delay


    # ------------------------------------------------------------------ passo di miglioramento
    # workflow/specs/repair-improvement.md. Entità = coppia OD, opzione = cammino candidato (tupla delle visite), unità =
    # agente, costo = ritardo, risorse = coppie (nodo, tempo) del cammino; nessun costo di attivazione (R^sh vuoto).

    def _improvement_entities(self) -> list:
        released = self.critical_resources.released_units
        entities = []
        for od in sorted(self.od_pairs, key=lambda od: od.id):
            sp = self.SP[od.src, od.dst]
            options = {}
            for p in od.all_paths:
                if p not in options:
                    options[p] = len(p) - sp
            fixed = Counter(a.path for a in od.agents if a not in released)
            for visits in fixed:
                # un cammino attuale fuori dai candidati (non dovrebbe succedere) resta un'opzione: la soluzione attuale
                # deve essere ammissibile per il modello
                options.setdefault(visits, len(visits) - sp)
            entities.append(Improvement_Entity(key=od.id, options=options, fixed=dict(fixed),
                                               released=sum(1 for a in od.agents if a in released)))
        return entities

    def _option_resources(self, entity, option) -> set:
        return {(v, t) for t, v in enumerate(option)}

    def _current_cost(self) -> float:
        return sum(a.delay for a in self.A)

    def _set_improvement_model(self, m, entities, zone) -> float:
        """
        Modello finale del CPA (eq. zone:obj-zone:dom): variabili intere x_{e,o} = agenti della coppia OD e sul cammino o,
        per le coppie della zona e i loro cammini utilizzabili; parte ferma = agenti delle coppie fuori dalla zona e
        agenti bloccati, come carico fisso. Soluzione di partenza: quella attuale (I1).
        """
        released = self.critical_resources.released_units
        capacity = lambda v: self.G.nodes[v]["capacity"]
        in_zone = set(zone.entities)
        by_key = {e.key: e for e in entities}

        frozen_load = Counter()
        frozen_cost = 0
        outside_load = {}
        ods = sorted(self.od_pairs, key=lambda od: od.id)
        if zone.window and self._imp_outside is not None:
            # passo a finestre: il carico delle coppie fuori dalla zona è fisso per tutto il passo e si calcola una volta
            # (_improvement_snapshot); qui si scorrono solo le coppie della zona (revisione del code-reviewer del
            # 12/12/2026)
            outside_load, outside_cost, ods = self._imp_outside
            frozen_cost = outside_cost
        self._imp_agents = {}                       # id coppia OD -> agenti nel modello, ordinati per id (I9)
        for od in ods:
            blocked = zone.blocked.get(od.id)
            model_agents = []
            for a in sorted(od.agents, key=lambda a: a.id):
                visits = a.path
                if self._imp_blocked_ids is not None:
                    # passo a finestre: bloccati = gli agenti bloccati nella soluzione del repair (W6)
                    is_blocked = a.id in self._imp_blocked_ids
                else:
                    is_blocked = a not in released and blocked is not None and visits == blocked[0]
                frozen = od.id not in in_zone or is_blocked
                if frozen:
                    if a in released and not zone.window:
                        raise RuntimeError(f"agente rilasciato {a.id} fuori dalla zona del passo di miglioramento")
                    frozen_cost += a.delay
                    for t, v in enumerate(visits):
                        frozen_load[v, t] += 1
                else:
                    model_agents.append(a)
            if od.id in in_zone:
                self._imp_agents[od.id] = model_agents

        rho = lambda r: capacity(r[0]) - frozen_load.get(r, 0) - outside_load.get(r, 0)
        self._imp_vars = {}                         # id coppia OD -> [(cammino, ritardo, variabile)]
        users = defaultdict(list)                   # (nodo, tempo) -> variabili che lo usano
        for key in zone.entities:
            e = by_key[key]
            current = Counter(a.path for a in self._imp_agents[key])
            opts = []
            for visits in zone.usable[key]:
                res = self._option_resources(e, visits)
                if current[visits] == 0 and any(rho(r) <= 0 for r in res):
                    continue                        # passa da una risorsa senza capacità libera: inutilizzabile
                x = m.addVar(vtype=GRB.INTEGER, lb=0)
                x.Start = current[visits]
                opts.append((visits, e.options[visits], x))
                for r in res:
                    users[r].append(x)
            self._imp_vars[key] = opts
            missing = set(current) - {o for o, _, _ in opts}
            if missing:
                raise RuntimeError(f"coppia OD {key}: cammini attuali fuori dalle opzioni utilizzabili")

            m.addConstr(gp.quicksum(x for _, _, x in opts) == len(self._imp_agents[key]))
            for c, need in zone.thresholds[key]:
                m.addConstr(gp.quicksum(x for _, cost, x in opts if cost <= c) >= need)
        for r in sorted(users):
            m.addConstr(gp.quicksum(users[r]) <= rho(r))
        m.setObjective(gp.quicksum(cost * x for opts in self._imp_vars.values() for _, cost, x in opts), GRB.MINIMIZE)
        return frozen_cost

    def _assign_improvement(self, m, entities, zone) -> dict:
        """
        Riassegnazione (I8): per ogni coppia OD il modello dice quanti agenti vanno su ogni cammino. Gli agenti fissi
        restano sul loro cammino se ha ancora posti; gli altri fissi, ordinati per ritardo attuale, prendono in ordine i
        posti più economici rimasti (il vincolo "non pagare di più" garantisce che nessuno paga di più); i rilasciati
        restano dove sono se c'è posto, altrimenti prendono i posti che restano.
        Passo a finestre (W6): la regola vale rispetto al ritardo del repair; se tenere gli agenti fissi sul loro cammino
        non basta a rispettarla, gli agenti fissi si riassegnano tutti, dal ritardo del repair più basso ai posti più
        economici (le soglie garantiscono che basta).
        """
        if self._win_solution is not None:
            self._read_window_solution(zone)
        released = self.critical_resources.released_units
        ref = self._imp_ref_delay
        limit = (lambda a: a.delay) if ref is None else (lambda a: ref[a.id])
        moved = down = 0
        for key, opts in self._imp_vars.items():
            order = {o: i for i, (o, _, _) in enumerate(opts)}
            cost = {o: c for o, c, _ in opts}
            slots = Counter({o: round(x.X) for o, _, x in opts if round(x.X) > 0})
            agents = self._imp_agents[key]
            if sum(slots.values()) != len(agents):
                raise RuntimeError(f"coppia OD {key}: {sum(slots.values())} posti per {len(agents)} agenti")
            fixed = [a for a in agents if a not in released]
            rel = [a for a in agents if a in released]

            def take(a, visits):
                a.path = visits
                a.delay = cost[visits]

            def plan_fixed(keep_current):
                # posti degli agenti fissi: {agente: cammino} e posti che restano; None se la regola non vale
                left = Counter(slots)
                plan, pending = {}, []
                for a in fixed:
                    visits = a.path
                    if keep_current and left[visits] > 0:
                        left[visits] -= 1
                        plan[a] = visits
                    else:
                        pending.append(a)
                free = sorted((o for o, n in left.items() for _ in range(n)), key=lambda o: (cost[o], order[o]))
                for a in sorted(pending, key=lambda a: (limit(a), a.id)):
                    visits = free.pop(0)
                    if cost[visits] > limit(a):
                        return None, None
                    plan[a] = visits
                return plan, free

            plan, free = plan_fixed(True)
            if plan is None and ref is not None:
                plan, free = plan_fixed(False)
            if plan is None:
                raise RuntimeError(f"coppia OD {key}: un agente fisso pagherebbe più di prima (regola violata)")
            for a in fixed:
                visits = plan[a]
                if visits != a.path:
                    down += cost[visits] < a.delay
                    moved += 1
                    take(a, visits)
            slots = Counter(free)
            pending = []
            for a in rel:
                visits = a.path
                if slots[visits] > 0:
                    slots[visits] -= 1
                else:
                    pending.append(a)
            free = sorted((o for o, n in slots.items() for _ in range(n)), key=lambda o: (cost[o], order[o]))
            for a, visits in zip(pending, free):
                take(a, visits)
        return {"improve_units_moved": moved, "improve_units_down": down,
                "improve_activations_closed": 0, "improve_activations_opened": 0}

    # ------------------------------------------------------------------ passo a finestre
    # workflow/specs/improvement-neighbourhoods.md, revisione del 12/12/2026. Peso = agenti (come il limite M dei
    # cluster); il modello su una finestra è _set_improvement_model con la zona ristretta.

    def _entity_weight(self, entity) -> float:
        return sum(entity.fixed.values()) + entity.released

    # Finestre fisse: ogni risorsa (nodo v, tempo t) ha un numero intero, posizione di v * _win_horizon + t, crescente con
    # (v, t) come l'ordine dei vincoli di _set_improvement_model; un cammino è il vettore dei numeri delle sue risorse.
    _imp_load = None        # carico di ogni risorsa nella soluzione attuale (_start_window_load)
    _win_agents = None      # id coppia OD -> agenti ordinati per id
    _win_options = None     # id coppia OD -> Window_Options
    _win_now = None         # id coppia OD -> agenti liberi (non bloccati) su ogni cammino utilizzabile, soluzione attuale
    _win_solution = None    # ultimo modello costruito da _set_window_model, per _read_window_solution

    def _prepare_windows(self, entities, zone) -> None:
        nodes = sorted(self.G.nodes)
        self._win_node = {v: i for i, v in enumerate(nodes)}
        self._win_capacity = np.array([self.G.nodes[v]["capacity"] for v in nodes])
        self._win_agents = {od.id: sorted(od.agents, key=lambda a: a.id) for od in self.od_pairs}
        self._win_horizon = max(max(len(a.path) for a in self.A),
                                max(len(o) for k in zone.entities for o in zone.usable[k]))
        self._win_paths = {}
        by_key = {e.key: e for e in entities}
        self._win_options = {}
        self._imp_agents = {}
        for key in zone.entities:
            usable = zone.usable[key]
            paths = [self._path_resources(o) for o in usable]
            delays = np.array([by_key[key].options[o] for o in usable])
            self._imp_agents[key] = [a for a in self._win_agents[key] if a.id not in self._imp_blocked_ids]
            thresholds = zone.thresholds[key]
            rows = [np.arange(len(usable))] + [np.flatnonzero(delays <= c) for c, _ in thresholds]
            self._win_options[key] = Window_Options(
                usable, {o: i for i, o in enumerate(usable)}, delays, np.concatenate(paths),
                np.array([len(p) for p in paths]), np.concatenate(rows), np.array([len(r) for r in rows]),
                ["="] + [">"] * len(thresholds), [len(self._imp_agents[key])] + [need for _, need in thresholds])

    def _path_resources(self, visits: tuple) -> np.ndarray:
        resources = self._win_paths.get(visits)
        if resources is None:
            resources = self._win_paths[visits] = np.array(
                [self._win_node[v] * self._win_horizon + t for t, v in enumerate(visits)], dtype=np.int64)
        return resources

    def _start_window_load(self) -> None:
        self._imp_load = np.zeros(len(self._win_node) * self._win_horizon, dtype=np.int32)
        for a in self.A:
            self._imp_load[self._path_resources(a.path)] += 1
        self._win_now = {key: self._agents_per_option(key) for key in self._win_options}

    def _agents_per_option(self, key) -> np.ndarray:
        position = self._win_options[key].position
        now = np.zeros(len(position), dtype=np.int64)
        for a in self._imp_agents[key]:
            i = position.get(a.path)
            if i is None:
                raise RuntimeError(f"coppia OD {key}: cammini attuali fuori dalle opzioni utilizzabili")
            now[i] += 1
        return now

    def _update_window_load(self, state) -> None:
        for a, path, _ in state:
            if a.path is not path:
                self._imp_load[self._path_resources(path)] -= 1
                self._imp_load[self._path_resources(a.path)] += 1
        for key in self._imp_vars:                  # solo le coppie cambiate (_read_window_solution)
            self._win_now[key] = self._agents_per_option(key)

    def _window_cost_change(self, state) -> float:
        return sum(a.delay - delay for a, _, delay in state)

    def _set_window_model(self, m, zone, current_cost) -> float:
        options = [self._win_options[key] for key in zone.entities]
        current = np.concatenate([self._win_now[key] for key in zone.entities])
        delays = np.concatenate([o.delays for o in options])
        lengths = np.concatenate([o.lengths for o in options])
        first_option = np.concatenate([[0], np.cumsum([len(o.usable) for o in options])])

        # risorse dei cammini della finestra, ordinate: un gruppo per risorsa, da starts[i] a ends[i]
        resources = np.concatenate([o.resources for o in options])
        order = np.argsort(resources, kind="stable")
        resources = resources[order]
        option_of = np.repeat(np.arange(len(lengths)), lengths)[order]
        starts = np.flatnonzero(np.concatenate([[True], resources[1:] != resources[:-1]]))
        ends = np.append(starts[1:], len(resources))
        # capacità libera di ogni risorsa: carico fermo = carico della soluzione meno gli agenti liberi della finestra
        distinct = resources[starts]
        rho = (self._win_capacity[distinct // self._win_horizon] - self._imp_load[distinct]
               + np.add.reduceat(current[option_of], starts))
        # un'opzione senza agenti che passa da una risorsa senza capacità libera è inutilizzabile
        kept = np.ones(len(lengths), dtype=bool)
        kept[option_of[np.repeat(rho <= 0, ends - starts)]] = False
        kept |= current > 0
        before = np.concatenate([[0], np.cumsum(kept)])     # variabili prima di ogni opzione

        # vincoli delle coppie OD, poi uno per risorsa usata, in ordine crescente
        row_lengths = np.concatenate([o.row_lengths for o in options])
        row_cols = np.concatenate([o.row_cols for o in options])
        row_cols = row_cols + np.repeat(first_option[:-1], [len(o.row_cols) for o in options])
        in_rows = np.concatenate([[0], np.cumsum(kept[row_cols])])
        row_ends = np.cumsum(row_lengths)
        in_resources = np.concatenate([[0], np.cumsum(kept[option_of])])
        n_users = in_resources[ends] - in_resources[starts]
        used = n_users > 0

        x = m.addMVar(int(before[-1]), lb=0, obj=delays[kept], vtype=GRB.INTEGER)
        x.Start = current[kept]
        add_rows(m, x, np.concatenate([before[row_cols[kept[row_cols]]], before[option_of[kept[option_of]]]]),
                 np.concatenate([in_rows[row_ends] - in_rows[row_ends - row_lengths], n_users[used]]),
                 [s for o in options for s in o.senses] + ["<"] * int(used.sum()),
                 np.concatenate([[b for o in options for b in o.rhs], rho[used]]))
        self._win_solution = (x, np.flatnonzero(kept), first_option, before[first_option], current[kept])
        return current_cost - (current @ delays).item()

    def _read_window_solution(self, zone) -> None:
        """Soluzione del modello della finestra in _imp_vars, solo per le coppie OD che cambiano cammini."""
        x, kept, first_option, bounds, current = self._win_solution
        values = x.X
        changed = np.flatnonzero(np.rint(values) != current)
        self._imp_vars = {}
        for i in np.unique(np.searchsorted(bounds, changed, side="right") - 1).tolist():
            key = zone.entities[i]
            options = self._win_options[key]
            local = kept[bounds[i]:bounds[i + 1]] - first_option[i]
            self._imp_vars[key] = [(options.usable[o], delay, Solved_Variable(v)) for o, delay, v in
                                   zip(local.tolist(), options.delays[local].tolist(), values[bounds[i]:bounds[i + 1]].tolist())]

    def _entity_costs(self) -> dict:
        return {od.id: sum(a.delay for a in od.agents) for od in self.od_pairs}

    def _improvement_snapshot(self, entities, zone):
        released = self.critical_resources.released_units
        self._imp_ref_delay = {a.id: a.delay for a in self.A}
        blocked_ids = set()
        for od in self.od_pairs:
            blocked = zone.blocked.get(od.id)
            if blocked is None:
                continue
            ids = {a.id for a in od.agents if a not in released and a.path == blocked[0]}
            if len(ids) != blocked[1]:
                raise RuntimeError(f"coppia OD {od.id}: {len(ids)} agenti bloccati invece di {blocked[1]}")
            blocked_ids |= ids
        self._imp_blocked_ids = blocked_ids
        # carico e costo delle coppie fuori dalla zona (ferme per tutto il passo) e coppie della zona, in ordine di id
        in_zone = set(zone.entities)
        load, cost, zone_ods = Counter(), 0, []
        for od in sorted(self.od_pairs, key=lambda od: od.id):
            if od.id in in_zone:
                zone_ods.append(od)
                continue
            for a in od.agents:
                if a in released:
                    raise RuntimeError(f"agente rilasciato {a.id} fuori dalla zona del passo di miglioramento")
                cost += a.delay
                for t, v in enumerate(a.path):
                    load[v, t] += 1
        self._imp_outside = (load, cost, zone_ods)
        return {a.id: a.path for a in self.A}

    def _window_state(self, entities, zone):
        # cammini e ritardi degli agenti delle coppie della finestra, per tornare indietro (N9.3)
        agents = self._win_agents or {od.id: od.agents for od in self.od_pairs}
        return [(a, a.path, a.delay) for key in zone.entities for a in agents[key]]

    def _window_restore(self, state) -> None:
        for a, path, delay in state:
            a.path = path
            a.delay = delay

    def _improvement_moves(self, entities, zone, snapshot) -> dict:
        # agenti fissi (non rilasciati) che hanno cambiato cammino e quelli scesi a un ritardo minore, rispetto al repair
        released = self.critical_resources.released_units
        moved = down = 0
        for a in self.A:
            if a in released:
                continue
            if a.path != snapshot[a.id]:
                moved += 1
                if a.delay > self._imp_ref_delay[a.id]:
                    raise RuntimeError(f"agente fisso {a.id}: ritardo {self._imp_ref_delay[a.id]} -> {a.delay} "
                                       f"(regola violata)")
                down += a.delay < self._imp_ref_delay[a.id]
        return {"improve_units_moved": moved, "improve_units_down": down,
                "improve_activations_closed": 0, "improve_activations_opened": 0}

    # ------------------------------------------------------------------ passo a vicinati
    # workflow/specs/improvement-neighbourhoods.md. Entità = coppia OD, opzione = cammino candidato (tupla delle visite),
    # unità = agente (step 1), costo = ritardo, risorse = coppie (nodo, tempo), peso = numero di agenti (come il limite M
    # dei cluster, N3.5); nessun costo di attivazione. Il modello sul vicinato è quello di default della parte comune.

    def _nb_entities(self) -> list:
        entities = []
        self._nb_od = {}
        for od in sorted(self.od_pairs, key=lambda od: od.id):
            sp = self.SP[od.src, od.dst]
            options = {}
            for p in od.all_paths:
                if p not in options:
                    options[p] = len(p) - sp
            current = Counter(a.path for a in od.agents)
            for visits in current:
                # un cammino attuale fuori dai candidati resta un'opzione: la soluzione attuale deve essere ammissibile
                options.setdefault(visits, len(visits) - sp)
            entities.append(NB_Entity(key=od.id, options=options, current=current, weight=len(od.agents), step=1))
            self._nb_od[od.id] = od
        return entities

    def _nb_capacity(self, resource) -> float:
        return self.G.nodes[resource[0]]["capacity"]

    def _nb_apply(self, assignment: dict, activations: dict) -> Counter:
        """
        Assegnazione accettata: per ogni coppia OD quanti agenti su ogni cammino. Gli agenti restano sul loro cammino se
        ha ancora posti (ordine per id, N9.4); gli altri prendono i posti rimasti, dal cammino meno caro.
        """
        changes = Counter()
        for key, counts in assignment.items():
            od = self._nb_od[key]
            sp = self.SP[od.src, od.dst]
            slots = Counter(counts)
            if sum(slots.values()) != len(od.agents):
                raise RuntimeError(f"coppia OD {key}: {sum(slots.values())} posti per {len(od.agents)} agenti")
            pending = []
            for a in sorted(od.agents, key=lambda a: a.id):
                visits = a.path
                if slots[visits] > 0:
                    slots[visits] -= 1
                else:
                    pending.append(a)
            order = {o: i for i, o in enumerate(counts)}
            free = sorted((o for o, n in slots.items() for _ in range(n)), key=lambda o: (len(o) - sp, order[o]))
            for a, visits in zip(pending, free):
                delay = len(visits) - sp
                changes["moved"] += 1
                changes["down"] += delay < a.delay
                a.path = visits
                a.delay = delay
        return changes
