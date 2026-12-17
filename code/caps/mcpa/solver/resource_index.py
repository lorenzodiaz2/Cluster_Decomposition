from itertools import chain
from typing import NamedTuple

import networkx as nx
import numpy as np

from caps.mcpa.elements.pair import OD_Pair


class Path_Resources(NamedTuple):
    """Risorse di una lista di cammini: i numeri di un cammino dopo l'altro e quante risorse usa ognuno."""
    numbers: np.ndarray
    lengths: np.ndarray


class Resource_Index:
    """
    Numera le risorse del CPA per costruire i modelli con numpy: (nodo v, tempo t) -> t * n_nodes + posizione di v tra i nodi
    ordinati. Le risorse dei cammini di ogni coppia OD si calcolano una volta e servono a tutti i modelli (cluster, repair,
    finestre).
    """

    def __init__(self, G: nx.Graph):
        self.nodes = sorted(G.nodes)
        self.n_nodes = len(self.nodes)
        self.position = {v: i for i, v in enumerate(self.nodes)}
        self.capacity = np.array([G.nodes[v]["capacity"] for v in self.nodes])      # di ogni nodo
        self._by_pair: dict[int, Path_Resources] = {}

    def paths(self, paths) -> Path_Resources:
        lengths = np.fromiter(map(len, paths), dtype=np.int64, count=len(paths))
        total = int(lengths.sum())
        nodes = np.fromiter(map(self.position.__getitem__, chain.from_iterable(paths)), dtype=np.int64, count=total)
        times = np.arange(total) - np.repeat(np.cumsum(lengths) - lengths, lengths)
        return Path_Resources(times * self.n_nodes + nodes, lengths)

    def pair(self, od: OD_Pair) -> Path_Resources:
        """Risorse di tutti i cammini della coppia (ricalcolate se l'orizzonte si è allungato)."""
        found = self._by_pair.get(od.id)
        if found is None or len(found.lengths) != len(od.all_paths):
            found = self._by_pair[od.id] = self.paths(od.all_paths)
        return found

    def resource(self, number: int) -> tuple:
        """Il contrario della numerazione: (v, t)."""
        t, i = divmod(number, self.n_nodes)
        return self.nodes[i], t

    def number(self, resource: tuple) -> int:
        v, t = resource
        return t * self.n_nodes + self.position[v]
