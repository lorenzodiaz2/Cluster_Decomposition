from collections import defaultdict
from itertools import chain

import numpy as np
from gurobipy import GRB

from caps.cfl.elements.client import Client
from caps.general.block_model import add_terms


class Assignment_Model:
    """
    Modello di assegnamento dei clienti alle facility, SS-CFL e MS-CFL: completo, di un cluster, di riparazione, elastico.

    Variabili: apertura x_f (id crescente), poi y_fc per ogni coppia (facility, cliente), una facility dopo l'altra in ordine
    di prima apparizione tra le candidate dei clienti. y_fc è 0/1 nel single source, la quantità servita nel multi-source.
    Ogni gruppo di vincoli si aggiunge in blocco con il suo metodo; l'ordine dei gruppi lo decide chi costruisce il modello.
    """

    def __init__(self, clients: list[Client], demand: list, capacity: dict, single_source: bool, only_usable: bool):
        """
        demand: domanda da servire di ogni cliente; capacity = {facility: capacità} delle facility ammesse. only_usable: si
        scartano le facility senza capacità sufficiente (per tutta la domanda nel single source, positiva nel multi-source).
        """
        members = defaultdict(list)     # {facility: posizioni dei suoi clienti}
        for i, (c, d) in enumerate(zip(clients, demand)):
            for f in c.k_facilities:
                cap = capacity.get(f.id)
                if cap is None or (only_usable and (cap < d if single_source else cap <= 0)):
                    continue
                members[f.id].append(i)

        self.single_source = single_source
        self.fids = sorted(members)                 # facility delle x
        self.rows = list(members)                   # facility dei vincoli di capacità, nell'ordine delle y
        self.pairs = [(fid, clients[i]) for fid, positions in members.items() for i in positions]      # coppie delle y
        self.n_clients, self.n_x, self.n_y = len(clients), len(self.fids), len(self.pairs)
        self.demand = np.array(demand, dtype=float)

        column = {fid: i for i, fid in enumerate(self.fids)}
        sizes = [len(positions) for positions in members.values()]
        self._x_of_row = np.array([column[fid] for fid in self.rows], dtype=np.int64)
        self._row_of_y = np.repeat(np.arange(len(self.rows)), sizes)
        self._x_of_y = np.repeat(self._x_of_row, sizes)
        self._client_of_y = np.fromiter(chain.from_iterable(members.values()), dtype=np.int64, count=self.n_y)
        self._y = self.n_x + np.arange(self.n_y)    # colonne delle y
        self.demand_of_y = self.demand[self._client_of_y]
        capacity_of_y = np.repeat(np.array([capacity[fid] for fid in self.rows], dtype=float), sizes)
        # carico sulla facility per unità di y, e massimo di y se la facility è aperta (vincoli forti: validi, rafforzano il
        # rilassamento LP)
        self.load_of_y = self.demand_of_y if single_source else np.ones(self.n_y)
        self._max_of_y = np.ones(self.n_y) if single_source else np.minimum(self.demand_of_y, capacity_of_y)
        self.variables = None

    def add_variables(self, m, obj, tau_ub=()) -> None:
        """x, y e, nel modello elastico, una τ per ogni elemento di tau_ub (il suo massimo)."""
        n_tau = len(tau_ub)
        counts = [self.n_x, self.n_y, n_tau]
        y_type, y_ub = (GRB.BINARY, 1.0) if self.single_source else (GRB.CONTINUOUS, GRB.INFINITY)
        self.variables = m.addMVar(self.n_x + self.n_y + n_tau, lb=0, obj=np.asarray(obj, dtype=float),
                                   ub=np.concatenate([np.repeat([1.0, y_ub], counts[:2]), tau_ub]),
                                   vtype=np.repeat([GRB.BINARY, y_type, GRB.CONTINUOUS], counts))

    def add_open(self, m, is_open) -> None:
        """x_f = 1 per le facility già aperte (is_open(facility))."""
        columns = [i for i, fid in enumerate(self.fids) if is_open(fid)]
        self._add(m, np.arange(len(columns)), np.array(columns, dtype=np.int64), None, "=", np.ones(len(columns)))

    def add_assignment(self, m) -> None:
        """Ogni cliente servito per intero."""
        self._add(m, self._client_of_y, self._y, None, "=", np.ones(self.n_clients) if self.single_source else self.demand)

    def add_links(self, m) -> None:
        """y_fc ≤ (massimo di y_fc) x_f."""
        rows = np.arange(self.n_y)
        self._add(m, np.concatenate([rows, rows]), np.concatenate([self._x_of_y, self._y]),
                  np.concatenate([-self._max_of_y, np.ones(self.n_y)]), "<", np.zeros(self.n_y))

    def add_capacity(self, m, rho: np.ndarray, with_tau=()) -> None:
        """
        Carico ≤ ρ_f x_f, per le facility di self.rows; + τ_f per quelle nelle posizioni with_tau (modello elastico), nello
        stesso ordine delle τ di add_variables.
        """
        n_rows, n_tau = len(self.rows), len(with_tau)
        tau = self.n_x + self.n_y + np.arange(n_tau)
        self._add(m, np.concatenate([self._row_of_y, np.arange(n_rows), np.asarray(with_tau, dtype=np.int64)]),
                  np.concatenate([self._y, self._x_of_row, tau]),
                  np.concatenate([self.load_of_y, -rho, -np.ones(n_tau)]), "<", np.zeros(n_rows))

    def _add(self, m, rows, cols, coefs, sense: str, rhs) -> None:
        if len(rhs):
            add_terms(m, self.variables, rows, cols, np.full(len(rhs), sense), rhs, coefs)

    # ----- soluzione

    def open_facilities(self) -> list:
        return [fid for fid, x in zip(self.fids, self.variables.X[:self.n_x].tolist()) if x > 0.5]

    def y_values(self) -> np.ndarray:
        return self.variables.X[self.n_x:self.n_x + self.n_y]

    def loads(self) -> np.ndarray:
        """Carico assegnato a ogni facility di self.rows."""
        return np.bincount(self._row_of_y, weights=self.load_of_y * self.y_values(), minlength=len(self.rows))
