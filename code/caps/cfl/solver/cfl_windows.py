import numpy as np
from gurobipy import GRB

from caps.general.block_model import Solved_Variable, add_terms
from caps.general.improvement import EPS_DEMAND


class Window_Client:
    """Un cliente della zona nei modelli delle finestre: dati che non cambiano durante il passo e soluzione attuale."""
    __slots__ = ("client", "options", "usable", "places", "costs", "blocked", "amount", "cheap", "cheap_row", "needs",
                 "now", "now_cost", "shipped_places", "shipped", "settled")

    def __init__(self, client, options: dict, usable: list, blocked: tuple | None, thresholds: list, place: dict):
        """options = {facility: costo per unità}, blocked = (facility, domanda bloccata), place = {facility: posizione}."""
        self.client = client
        self.options = options
        self.usable = usable
        self.places = np.array([place[fid] for fid in usable], dtype=np.int64)
        self.costs = np.array([options[fid] for fid in usable], dtype=float)
        self.blocked = blocked
        self.amount = client.demand - (blocked[1] if blocked is not None else 0)        # domanda da assegnare
        # soglie: opzioni (posizione in usable) che contano in ognuna, e domanda minima
        cheap = [np.flatnonzero(self.costs <= c) for c, _ in thresholds]
        self.cheap = np.concatenate(cheap or [np.zeros(0, dtype=np.int64)])
        self.cheap_row = np.repeat(np.arange(len(cheap)), [len(options) for options in cheap])
        self.needs = [need for _, need in thresholds]

    def read_shipments(self, place: dict) -> None:
        """Soluzione attuale del cliente; da richiamare quando le sue spedizioni cambiano."""
        shipments = self.client.shipment_by_facility
        self.shipped_places = np.array([place[fid] for fid in shipments], dtype=np.int64)
        self.shipped = np.array(list(shipments.values()), dtype=float)
        now = dict(shipments)
        if self.blocked is not None:
            now[self.blocked[0]] -= self.blocked[1]
        now = {fid: q for fid, q in now.items() if q > EPS_DEMAND}
        if abs(sum(now.values()) - self.amount) > 1e-4 * max(1.0, self.amount):     # tolleranza di _set_improvement_model
            raise ValueError(f"passo di miglioramento: il cliente {self.client.id} non ha tutta la domanda assegnata")
        if not now.keys() <= set(self.usable):
            raise ValueError(f"passo di miglioramento: la soluzione attuale del cliente {self.client.id} non è tra le "
                             f"opzioni del modello")
        self.now = np.array([now.get(fid, 0.0) for fid in self.usable], dtype=float)
        self.now_cost = sum(self.options[fid] * q for fid, q in now.items())
        # True se riassegnare la stessa soluzione lascia le spedizioni identiche, ordine e arrotondamenti compresi: allora un
        # cliente che il modello non cambia si può saltare
        same = {fid: now[fid] for fid in self.usable if fid in now}
        if self.blocked is not None:
            same[self.blocked[0]] = same.get(self.blocked[0], 0) + self.blocked[1]
        self.settled = list(same.items()) == list(shipments.items())


class CFL_Windows:
    """
    Finestre fisse del CFL (F1–F5 di workflow/specs/improvement-neighbourhoods.md): carico delle facility nella soluzione
    attuale e modello di una finestra, costruito in blocco (caps/general/block_model.py). È lo stesso modello di
    CFL_Heuristic_Solver._set_improvement_model ristretto ai clienti della finestra.
    """

    def __init__(self, clients: list, facilities: list, entities: list, zone, single_source: bool):
        self.single_source = single_source
        self.all_clients = clients
        self.facilities = sorted(facilities, key=lambda f: f.id)        # la posizione è l'indice nei vettori
        self.place = {f.id: i for i, f in enumerate(self.facilities)}
        self.capacity = np.array([f.capacity for f in self.facilities], dtype=float)
        self.load = None
        by_key = {e.key: e for e in entities}
        in_zone = set(zone.entities)
        self.clients = {c.id: Window_Client(c, by_key[c.id].options, zone.usable[c.id], zone.blocked.get(c.id),
                                            zone.thresholds.get(c.id, []), self.place)
                        for c in clients if c.id in in_zone}
        for data in self.clients.values():
            data.read_shipments(self.place)
        self._solution = None       # ultimo modello costruito

    def start_load(self) -> None:
        """Carico di ogni facility nella soluzione attuale."""
        load = [0.0] * len(self.facilities)
        for c in self.all_clients:
            for fid, q in c.shipment_by_facility.items():
                load[self.place[fid]] += q
        self.load = np.array(load)

    def update(self, old_shipments: dict) -> None:
        """Carico e dati dei clienti dopo un cambio: old_shipments = {cliente: spedizioni di prima}."""
        for cid, old in old_shipments.items():
            data = self.clients[cid]
            new = data.client.shipment_by_facility
            if new != old:
                for fid, q in old.items():
                    self.load[self.place[fid]] -= q
                for fid, q in new.items():
                    self.load[self.place[fid]] += q
            data.read_shipments(self.place)

    def build_model(self, m, keys: list) -> float:
        """
        Modello della finestra con i clienti keys. Variabili: le opzioni di ogni cliente, poi l'apertura z delle facility.
        Vincoli: per ogni cliente domanda, soglie e legami con z; poi le capacità. Ritorna il costo della soluzione attuale
        nell'obiettivo del modello.
        """
        single = self.single_source
        clients = [self.clients[k] for k in keys]
        numbers = np.arange(len(clients))
        # carico fermo = carico di tutta la soluzione meno le spedizioni della finestra, più la loro domanda bloccata
        # (subtract.at e add.at sommano un elemento alla volta, nell'ordine dato)
        frozen = self.load.copy()
        np.subtract.at(frozen, np.concatenate([d.shipped_places for d in clients]), np.concatenate([d.shipped for d in clients]))
        blocked = [d.blocked for d in clients if d.blocked is not None]
        if blocked:
            np.add.at(frozen, [self.place[fid] for fid, _ in blocked], [q for _, q in blocked])
        free = self.capacity - frozen

        # opzioni dei clienti; senza domanda attuale e senza posto l'opzione non si può usare
        n_options = [len(d.usable) for d in clients]
        option_client = np.repeat(numbers, n_options)
        places = np.concatenate([d.places for d in clients])
        now = np.concatenate([d.now for d in clients])
        amounts = np.array([d.amount for d in clients], dtype=float)
        kept = (now > 0) | (free[places] >= amounts[option_client] - EPS_DEMAND if single else free[places] > EPS_DEMAND)
        before = np.concatenate([[0], np.cumsum(kept)])             # variabili prima di ogni opzione

        # variabili
        n = int(before[-1])
        x_client, x_place, now = option_client[kept], places[kept], now[kept]
        x_amount, x_free = amounts[x_client], free[x_place]
        unit = x_amount if single else np.ones(n)                   # quantità per unità della variabile
        used = np.unique(x_place)
        z_of_x = np.searchsorted(used, x_place)
        facilities = [self.facilities[i] for i in used.tolist()]
        paid = frozen[used] <= EPS_DEMAND                           # senza carico fermo l'apertura è nell'obiettivo
        is_open = np.array([f.is_open for f in facilities])
        opening = np.array([f.activation_cost for f in facilities], dtype=float)
        costs = np.concatenate([d.costs for d in clients])[kept]
        x = m.addMVar(n + len(used), lb=np.concatenate([np.zeros(n), np.where(paid, 0.0, 1.0)]),
                      ub=np.concatenate([np.ones(n) if single else x_amount, np.ones(len(used))]),
                      obj=np.concatenate([costs * unit, np.where(paid, opening, 0.0)]),
                      vtype=np.repeat([GRB.BINARY if single else GRB.CONTINUOUS, GRB.BINARY], [n, len(used)]))
        x.Start = np.concatenate([(now > 0).astype(float) if single else now, is_open.astype(float)])

        # vincoli: primo di ogni cliente (domanda), poi soglie, poi un legame y ≤ z per variabile
        n_thresholds = np.array([len(d.needs) for d in clients])
        n_x = np.bincount(x_client, minlength=len(clients))
        ends = np.cumsum(1 + n_thresholds + n_x)
        first = ends - (1 + n_thresholds + n_x)
        first_x = np.cumsum(n_x) - n_x
        columns = np.arange(n)
        links = first[x_client] + 1 + n_thresholds[x_client] + columns - first_x[x_client]
        n_cheap = [len(d.cheap) for d in clients]
        cheap = np.concatenate([d.cheap for d in clients]) + np.repeat(np.cumsum(n_options) - n_options, n_cheap)
        cheap_row = (np.repeat(first, n_cheap) + 1 + np.concatenate([d.cheap_row for d in clients]))[kept[cheap]]
        cheap = before[cheap[kept[cheap]]]
        thresholds = np.repeat(first + 1 - (np.cumsum(n_thresholds) - n_thresholds), n_thresholds) + np.arange(n_thresholds.sum())
        capacity = int(ends[-1]) + np.arange(len(used))

        senses = np.full(int(ends[-1]) + len(used), "<")
        rhs = np.zeros(len(senses))
        senses[first], rhs[first] = "=", (1.0 if single else amounts)
        senses[thresholds], rhs[thresholds] = ">", [need for d in clients for need in d.needs]
        link = np.ones(n) if single else np.minimum(x_amount, np.maximum(x_free, 0.0))
        add_terms(m, x, np.concatenate([first[x_client], cheap_row, links, links, capacity[z_of_x], capacity]),
                  np.concatenate([columns, cheap, columns, n + z_of_x, columns, n + np.arange(len(used))]), senses, rhs,
                  np.concatenate([np.ones(n), unit[cheap], np.ones(n), -link, unit, -free[used]]))
        self._solution = (x, clients, n, now, x_client, x_place, np.append(first_x, n), facilities)

        cost = 0
        for d in clients:
            cost += d.now_cost
        for f, pays in zip(facilities, paid.tolist()):
            if pays and f.is_open:
                cost += f.activation_cost
        return cost

    def facilities_in_model(self) -> list:
        return self._solution[-1]

    def solution(self) -> tuple[dict, dict]:
        """
        Soluzione dell'ultimo modello, come la lascia _set_improvement_model ma solo per i clienti che cambiano:
        ({cliente: [(facility, variabile, quantità per unità)]}, {facility: variabile di apertura}).
        """
        x, clients, n, now, x_client, x_place, bounds, facilities = self._solution
        values = x.X
        differs = (values[:n] > 0.5) != (now > 0) if self.single_source else values[:n] != now
        changed = np.array([not d.settled for d in clients])
        changed[x_client[differs]] = True
        variables = {}
        for i in np.flatnonzero(changed).tolist():
            d, own = clients[i], slice(bounds[i], bounds[i + 1])
            k = d.amount if self.single_source else 1.0
            variables[d.client.id] = [(self.facilities[p].id, Solved_Variable(v), k)
                                      for p, v in zip(x_place[own].tolist(), values[own].tolist())]
        return variables, {f.id: Solved_Variable(v) for f, v in zip(facilities, values[n:].tolist())}
