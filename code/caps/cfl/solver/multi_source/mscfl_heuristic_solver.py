from collections import defaultdict

import networkx as nx
import gurobipy as gp
from gurobipy import GRB

from caps.cfl.elements.client import Client
from caps.cfl.elements.facility import Facility
from caps.cfl.solver.cfl_heuristic_solver import CFL_Heuristic_Solver
from caps.cfl.solver.multi_source.mscfl_critical_resources import MSCFL_Critical_Resources


class MSCFL_Heuristic_solver(CFL_Heuristic_Solver):
    def __init__(
        self,
        G: nx.Graph,
        clients: list[Client],
        facilities: list[Facility],
        critical_resources: MSCFL_Critical_Resources | None = None,
        time_limit: int | None = 1800,
        verbose: bool | None = False,
        scope: set | None = None,
        initial_release: bool = True,
        repair_mode: str = "global",
        improve: bool = False,
        cluster_of: dict | None = None,
        repair_objective: bool = True,
        repair_budget: float | None = None,
        improve_mode: str = "zone",
        nb_max_size: float | None = None,
        nb_target_time: float | None = None
    ):
        super().__init__(G, clients, facilities, critical_resources, time_limit, verbose, scope, initial_release, repair_mode,
                         improve, cluster_of, repair_objective, repair_budget, improve_mode, nb_max_size, nb_target_time)


    def _set_variables(self):
        super()._set_variables()

        pairs = [(fid, cid) for fid, cids in self.E.items() for cid in cids]
        self.y = self.m.addVars(pairs, vtype=GRB.CONTINUOUS, lb=0)


    def _set_constraints(self):
        if self.critical_resources:
            self.m.addConstrs(self.x[fid] == 1 for fid in self.x.keys() if self.fac_by_id[fid].is_open)
            self.m.addConstrs(gp.quicksum(self.y[f.id, c.id] for f in c.k_facilities if (f.id, c.id) in self.y) == self.repair_demand[c.id] for c in self.repair_clients)
            self.m.addConstrs(gp.quicksum(self.y[fid, cid] for cid in self.E[fid]) <= self.critical_resources.left_caps[fid] * self.x[fid] for fid in self.E.keys())
            # vincoli forti (validi, rafforzano il rilassamento LP): y_fc <= min(r_c, capacità residua di f) * x_f, r_c = domanda rilasciata
            self.m.addConstrs(self.y[fid, cid] <= min(self.repair_demand[cid], self.critical_resources.left_caps[fid]) * self.x[fid]
                              for (fid, cid) in self.y.keys())
        else:
            self.m.addConstrs(gp.quicksum(self.y[f.id, c.id] for f in c.k_facilities) == c.demand for c in self.clients)
            self.m.addConstrs(gp.quicksum(self.y[fid, cid] for cid in self.E[fid]) <= self.fac_by_id[fid].capacity * self.x[fid] for fid in self.E)
            # vincoli forti (validi, rafforzano il rilassamento LP): y_fc <= min(d_c, s_f) * x_f
            demand = {c.id: c.demand for c in self.clients}
            self.m.addConstrs(self.y[fid, cid] <= min(demand[cid], self.fac_by_id[fid].capacity) * self.x[fid]
                              for (fid, cid) in self.y.keys())


    def _set_elastic_model(self, m):
        """
        Modello elastico dell'MS-CFL (workflow/specs/repair-elastic.md, E8): come il repair model, ma una facility resta
        candidata se ha capacità piena positiva, e i vincoli forti usano la capacità piena, fino alla quale può salire la
        capacità effettiva con τ.
        """
        clients, demand = self._elastic_clients()
        E = defaultdict(list)
        for c in clients:
            for f in c.k_facilities:
                if f.capacity > 0:
                    E[f.id].append(c.id)

        x = m.addVars(sorted(E.keys()), vtype=GRB.BINARY)
        y = m.addVars([(fid, cid) for fid, cids in E.items() for cid in cids], vtype=GRB.CONTINUOUS, lb=0)
        m.addConstrs(x[fid] == 1 for fid in x.keys() if self.fac_by_id[fid].is_open)
        m.addConstrs(gp.quicksum(y[f.id, c.id] for f in c.k_facilities if (f.id, c.id) in y) == demand[c.id] for c in clients)
        m.addConstrs(y[fid, cid] <= min(demand[cid], self.fac_by_id[fid].capacity) * x[fid] for (fid, cid) in y.keys())

        loads, taus = {}, []
        for fid, cids in E.items():
            load = gp.quicksum(y[fid, cid] for cid in cids)
            self._elastic_capacity(m, x, fid, load, loads, taus)
        return loads, taus


    def _assign_solutions(self):
        if self.m.SolCount <= 0:
            return

        additive = bool(self.critical_resources)

        for fid in self.x.keys():
            if self.x[fid].X > 0.5:
                self.fac_by_id[fid].is_open = True
            elif not additive:
                self.fac_by_id[fid].is_open = False

        client_by_id = {c.id: c for c in self.clients}

        for (fid, cid), var in self.y.items():
            q = var.X
            if q <= 1e-6:   # zeri numerici del solver: non sono spedizioni
                continue

            f = self.fac_by_id[fid]
            c = client_by_id[cid]


            if additive:
                f.shipment_by_client[cid] = f.shipment_by_client.get(cid, 0) + q
                c.shipment_by_facility[fid] = c.shipment_by_facility.get(fid, 0) + q
            else:
                f.shipment_by_client[cid] = q
                c.shipment_by_facility[fid] = q


    def _compute_shipping_cost(self):
        return gp.quicksum(self.cost[(fid, cid)] * self.y[fid, cid] for (fid, cid) in self.y.keys())

