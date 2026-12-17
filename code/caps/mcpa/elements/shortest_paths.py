"""
k cammini semplici più corti tra due nodi, in ordine di lunghezza (algoritmo di Yen, archi di peso 1).

Dà gli stessi cammini di networkx.shortest_simple_paths, nello stesso ordine anche a parità di lunghezza, in molto meno
tempo: i nodi sono numeri interi, i nodi e gli archi vietati si controllano direttamente durante la visita e da ogni cammino
si devia solo dal punto in cui si stacca da quelli precedenti (prima di quel punto le deviazioni sono già state calcolate).
"""
from heapq import heappop, heappush

import networkx as nx


class Path_Finder:
    """Grafo preparato una volta per tutte le ricerche: i vicini di ogni nodo sono nell'ordine di G.neighbors."""

    def __init__(self, G: nx.Graph):
        self.nodes = list(G.nodes)
        self.index = {v: i for i, v in enumerate(self.nodes)}
        self.neighbors = [[self.index[w] for w in G.neighbors(v)] for v in self.nodes]

    def k_shortest_paths(self, source, target, k: int) -> list[list]:
        """Al massimo k cammini (liste di nodi) da source a target; meno di k se non ce ne sono altri."""
        target = self.index[target]
        first = self._shortest_path(self.index[source], target, set(), set())
        found = []
        # candidati: (lunghezza, ordine di arrivo, cammino, posizione da cui si stacca dal cammino che lo ha generato)
        candidates = [(len(first), 0, first, 1)] if first else []
        waiting = {tuple(first)} if first else set()
        n_candidates = len(candidates)
        while candidates:
            _, _, path, start = heappop(candidates)
            waiting.remove(tuple(path))
            found.append(path)
            if len(found) == k:
                break
            for i in range(start, len(path)):
                root = path[:i]
                used = {p[i] for p in found if p[:i] == root}       # nodi già scelti dopo questa radice
                spur = self._shortest_path(root[-1], target, set(root[:-1]), used)
                if spur is None:
                    continue
                new = root[:-1] + spur
                key = tuple(new)
                if key not in waiting:
                    waiting.add(key)
                    heappush(candidates, (len(new), n_candidates, new, i))
                    n_candidates += 1
        return [[self.nodes[i] for i in path] for path in found]

    def _shortest_path(self, source: int, target: int, ignored: set, used: set) -> list[int] | None:
        """
        Visita in ampiezza dai due estremi, come quella di networkx; None se non c'è un cammino. ignored = nodi vietati, used =
        nodi che non si possono raggiungere direttamente da source.
        """
        neighbors = self.neighbors
        pred, succ = {source: None}, {target: None}
        forward, backward = [source], [target]
        while forward and backward:
            if len(forward) <= len(backward):
                level, forward = forward, []
                for v in level:
                    for w in neighbors[v]:
                        if w in ignored or (v == source and w in used):
                            continue
                        if w not in pred:
                            forward.append(w)
                            pred[w] = v
                        if w in succ:
                            return self._join(pred, succ, w)
            else:
                level, backward = backward, []
                for v in level:
                    for w in neighbors[v]:
                        if w in ignored or (w == source and v in used):
                            continue
                        if w not in succ:
                            succ[w] = v
                            backward.append(w)
                        if w in pred:
                            return self._join(pred, succ, w)
        return None

    @staticmethod
    def _join(pred: dict, succ: dict, meeting: int) -> list[int]:
        path = []
        v = pred[meeting]
        while v is not None:
            path.append(v)
            v = pred[v]
        path.reverse()
        v = meeting
        while v is not None:
            path.append(v)
            v = succ[v]
        return path
