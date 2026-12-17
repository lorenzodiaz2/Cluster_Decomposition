import math

import networkx as nx

from caps.cfl.elements.client import MAX_STORED_FACILITIES, Client
from caps.cfl.elements.facility import Facility


class Facility_Finder:
    """
    Facility più vicine a un nodo della griglia, in ordine di distanza (in passi), poi di capacità decrescente, poi come
    nell'elenco delle facility. La visita parte dal nodo e va avanti un passo alla volta, fermandosi quando ne ha trovate
    abbastanza: sulle griglie grandi basta una piccola parte dei nodi.
    """

    def __init__(self, G: nx.Graph, facilities: list[Facility]):
        self._number = {v: i for i, v in enumerate(G)}
        self._neighbors = [[self._number[u] for u in G.neighbors(v)] for v in G]
        self._at_node: dict[int, list[int]] = {}        # {nodo: posizioni nell'elenco delle facility che ci stanno}
        for i, f in enumerate(facilities):
            if f.position in self._number:
                self._at_node.setdefault(self._number[f.position], []).append(i)
        self._facilities = facilities
        self._found: dict[tuple, tuple] = {}            # risultati per nodo: più clienti stanno sullo stesso nodo

    def assign(self, client: Client, k: int) -> None:
        """
        Facility candidate del cliente (le k più vicine, di più se non coprono la domanda) e quelle tenute in memoria per le
        estensioni di k (MAX_STORED_FACILITIES, almeno le candidate), con le loro distanze: tenerle tutte costava clienti x
        facility in memoria (circa 9 GB a q = 49 nella prova di scala MS-CFL, processo ucciso per memoria il 30/11/2026).
        """
        n_min = max(MAX_STORED_FACILITIES, k)
        found = self._found.get(client.position)
        if found is None or (found[2] < client.demand and len(found[0]) < len(self._facilities)):
            found = self._found[client.position] = self._nearest(client.position, n_min, client.demand)
        ordered, distances, _ = found

        n_chosen = cap_sum = 0
        for f in ordered:
            n_chosen += 1
            cap_sum += f.capacity
            if n_chosen >= k and cap_sum >= client.demand:
                break
        n_stored = max(MAX_STORED_FACILITIES, n_chosen)
        client.k_facilities = ordered[:n_chosen]
        client.all_facilities = ordered[:n_stored]
        client.distances_to_facilities = {f.id: d for f, d in zip(client.all_facilities, distances)}

    def _nearest(self, position, n_min: int, demand: float) -> tuple[list[Facility], list, float]:
        """(facility in ordine, distanze, capacità totale): almeno n_min e abbastanza da coprire demand, o tutte."""
        facilities, neighbors, at_node = self._facilities, self._neighbors, self._at_node
        order = lambda i: (-facilities[i].capacity, i)
        ordered, distances, capacity = [], [], 0
        # nodi a distanza `distance` e a distanza `distance - 1`: i vicini dei primi sono in questi due livelli o nel successivo
        level, previous, distance = {self._number[position]}, set(), 0
        while level and (len(ordered) < n_min or capacity < demand):
            here = [i for v in level & at_node.keys() for i in at_node[v]]
            if here:
                here.sort(key=order)
                ordered += here
                distances += [distance] * len(here)
                capacity += sum(facilities[i].capacity for i in here)
            following = set().union(*[neighbors[v] for v in level])
            following -= level
            following -= previous
            level, previous = following, level
            distance += 1
        if len(ordered) < n_min or capacity < demand:           # visita finita: in coda le facility non raggiungibili
            reached = set(ordered)
            missing = sorted((i for i in range(len(facilities)) if i not in reached), key=order)
            ordered += missing
            distances += [math.inf] * len(missing)
            capacity += sum(facilities[i].capacity for i in missing)
        return [facilities[i] for i in ordered], distances, capacity
