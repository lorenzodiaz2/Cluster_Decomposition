from collections import defaultdict
import gurobipy as gp
from gurobipy import GRB
import networkx as nx

from caps.mcpa.elements.agent import Agent
from caps.mcpa.elements.pair import OD_Pair
from caps.mcpa.elements.path import Path
from caps.general.general_solver import General_Solver
from caps.mcpa.solver.mcpa_critical_resources import MCPA_Critical_Resources


class MCPA_Heuristic_Solver(General_Solver):
    INTEGRAL_LOADS = True   # agenti interi: carichi interi (repair elastico)

    def __init__(
        self,
        G: nx.Graph,
        od_pairs: list[OD_Pair],
        critical_resources: MCPA_Critical_Resources | None = None,
        time_limit: int | None = 1800,
        verbose : bool | None = False,
        scope: set | None = None,
        initial_release: bool = True,
        repair_mode: str = "global"
    ):
        super().__init__(time_limit, verbose, repair_mode)
        # repair per componenti (caps/general/component_repair.py): scope = coppie OD della componente, il modello contiene
        # solo quelle; initial_release = False perché il rilascio lo gestisce il repair per componenti. Con i valori di
        # default è il repair di sempre
        self.scope = scope

        self.P = None
        self.K = None
        self.E = None
        self.x = None
        self.critical_resources = critical_resources
        if critical_resources and repair_mode == "elastic":
            # score del repair elastico in tutto il repair, rilascio iniziale compreso (E10 di workflow/specs/repair-elastic.md)
            critical_resources.score_mode = "elastic"
        if critical_resources and initial_release:
            if not critical_resources.is_initially_feasible:
                self.critical_resources.release_units()
        self.G = G
        self.od_pairs = od_pairs
        self.A: list[Agent] = [a for od_pair in self.od_pairs for a in od_pair.agents]
        self.SP = {(od.src, od.dst): len(od.k_shortest_paths[0].visits) for od in self.od_pairs} ############# lunghezza totale, NON in passi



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


    def _set_elastic_model(self, m):
        """
        Modello elastico del CPA (workflow/specs/repair-elastic.md): come il repair model, ma un cammino resta utilizzabile
        anche se passa da risorse sature (la capacità effettiva può salire fino alla capacità piena con τ), quindi si
        escludono solo i nodi a capacità zero. τ_(v,t) ≤ λ^fix = capacità − capacità residua; nessuna τ dove non c'è
        carico fisso (E2).
        """
        cr = self.critical_resources
        capacity = lambda v: self.G.nodes[v]["capacity"]
        # coppie OD ordinate per id: critical_od_pairs è un insieme di oggetti senza hash proprio, il cui ordine cambia tra
        # un processo e l'altro; qui l'ordine del modello decide quale ottimo sceglie Gurobi e quindi i rilasci
        # (revisione del code-reviewer). Il repair model resta com'è
        od_pairs = sorted(self._repair_od_pairs(), key=lambda od: od.id)
        P = {(od_pair, j): p for od_pair in od_pairs for j, p in enumerate(od_pair.all_paths)
             if all(capacity(v) > 0 for v in p.visits)}
        K = defaultdict(list)
        E = defaultdict(list)
        for od_pair, j in P.keys():
            K[od_pair].append(j)
            for t, v in enumerate(P[od_pair, j].visits):
                E[v, t].append((od_pair, j))

        x = m.addVars([(od.id, j) for (od, j) in P.keys()], vtype=GRB.INTEGER)
        m.addConstrs(gp.quicksum(x[od_pair.id, j] for j in K[od_pair]) == sum(1 for a in od_pair.agents if a in cr.released_units)
                     for od_pair in od_pairs)

        loads, taus = {}, []
        for (v, t), options in E.items():
            rho = cr.left_caps.get((v, t), capacity(v))
            fixed_load = capacity(v) - rho
            load = gp.quicksum(x[od_pair.id, j] for (od_pair, j) in options)
            if fixed_load > 0:
                tau = m.addVar(lb=0, ub=fixed_load)
                m.addConstr(load <= rho + tau)
                taus.append(tau)
            else:
                m.addConstr(load <= rho)
            loads[v, t] = (load, rho)
        return loads, taus


    def _repair_od_pairs(self):
        """Coppie OD del modello di riparazione: tutte quelle con agenti rilasciati, o solo quelle della componente."""
        ods = self.critical_resources.critical_od_pairs
        return ods if self.scope is None else [od for od in ods if od in self.scope]


    def _set_objective(self):
        self.m.setObjective(gp.quicksum(self.x[od_pair.id, j] * (len(p.visits) - self.SP[od_pair.src, od_pair.dst]) for (od_pair, j), p in self.P.items()), GRB.MINIMIZE)


    def _set_variables(self):
        if self.critical_resources:
            self.P = {(od_pair, j): p for od_pair in self._repair_od_pairs() for j, p in enumerate(od_pair.all_paths) if all(self.critical_resources.left_caps.get((v, t), self.G.nodes[v]["capacity"]) > 0 for t, v in enumerate(p.visits))}
        else:
            self.P = {(od_pair, j): p for od_pair in self.od_pairs for j, p in enumerate(od_pair.all_paths)}

        self.K = defaultdict(list) # K[od] = {1, 2, ...}
        self.E = defaultdict(list) # E[v, t] = [(od, j), ...]

        for od_pair, j in self.P.keys():
            self.K[od_pair].append(j)
            for t, v in enumerate(self.P[od_pair, j].visits):
                self.E[v, t].append((od_pair, j))

        self.x = self.m.addVars([(od.id, j) for (od, j) in self.P.keys()], vtype=GRB.INTEGER)


    def _set_constraints(self):
        if self.critical_resources:
            self.m.addConstrs(gp.quicksum(self.x[od_pair.id, j] for j in self.K[od_pair]) == sum(1 for a in od_pair.agents if a in self.critical_resources.released_units) for od_pair in self._repair_od_pairs())
            self.m.addConstrs(gp.quicksum(self.x[od_pair.id, j] for (od_pair, j) in self.E[v, t]) <= self.critical_resources.left_caps.get((v, t), self.G.nodes[v]["capacity"]) for (v, t) in self.E.keys())
        else:
            self.m.addConstrs(gp.quicksum(self.x[od_pair.id, j] for j in self.K[od_pair]) == len(od_pair.agents) for od_pair in self.od_pairs)
            self.m.addConstrs(gp.quicksum(self.x[od_pair.id, j] for (od_pair, j) in self.E[v, t]) <= self.G.nodes[v]["capacity"] for (v, t) in self.E.keys())



    def _assign_solutions(self):
        if self.status == "OPTIMAL" and self.m.SolCount > 0:
            not_assigned_agents = {od_pair.id: [a for a in od_pair.agents] for od_pair in self.od_pairs} if not self.critical_resources else {od_pair.id: [a for a in od_pair.agents if a in self.critical_resources.released_units] for od_pair in self._repair_od_pairs()}
            for (od_pair, j), p in self.P.items():
                n_agents = round(self.x[od_pair.id, j].X)
                if n_agents > 0:
                    delay = len(p.visits) - self.SP[od_pair.src, od_pair.dst]
                    for i in range(n_agents):
                        a = not_assigned_agents[od_pair.id][i]
                        a.path = Path(list(p.visits))
                        a.delay = delay
                    del not_assigned_agents[od_pair.id][:n_agents]
