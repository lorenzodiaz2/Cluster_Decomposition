import heapq
from types import SimpleNamespace

from scipy.sparse import triu


class CappedAverageLinkage:
    """
    Average linkage con il limite di dimensione dentro le unioni (C2 e C3 di workflow/specs/average-linkage.md): niente
    albero, taglio e unione finale. Lavora sulla similarità sparsa: una coppia assente vale 0.

    1. Ogni entità parte da sola; si uniscono sempre i due gruppi con la similarità media più alta tra quelli che insieme
       pesano al massimo M, finché nessuna coppia di gruppi che competono sta in M. Pareggi: i gruppi creati prima
       (all'inizio, le entità con indice più basso).
    2. I gruppi rimasti, dal più pesante, entrano nel primo cluster in cui c'è posto. Dopo il passo 1 due gruppi che
       stanno insieme in M hanno similarità 0, quindi qui si uniscono solo gruppi che non competono.

    similarity_matrix: matrice sparsa simmetrica con diagonale nulla e soli valori positivi.
    """

    def __init__(self, similarity_matrix, weights, max_cluster_size):
        self.S = similarity_matrix
        self.weights = weights
        self.max_cluster_size = max_cluster_size
        self.clusters = []

    def compute_clusters(self):
        groups = self._fill(self._merge_competing())
        self.clusters = [SimpleNamespace(cluster=sorted(members), mass=mass) for members, mass in groups]
        self.clusters.sort(key=lambda c: (-c.mass, c.cluster[0]))

    def _merge_competing(self) -> list:
        M = self.max_cluster_size
        n = self.S.shape[0]
        members = [[i] for i in range(n)]
        mass = [self.weights[i] for i in range(n)]
        # near[g][h] = somma delle similarità tra i gruppi g e h; None se il gruppo è stato unito. Le coppie che insieme
        # superano M si tolgono subito: le masse crescono soltanto, quindi non si potranno unire mai
        near = [{} for _ in range(n)]
        heap = []
        upper = triu(self.S, 1).tocoo()
        for i, j, x in zip(upper.row.tolist(), upper.col.tolist(), upper.data.tolist()):
            if mass[i] + mass[j] <= M:
                near[i][j] = near[j][i] = x
                heap.append((-x, i, j))
        heapq.heapify(heap)

        while heap:
            _, a, b = heapq.heappop(heap)
            if near[a] is None or near[b] is None:
                continue                                    # uno dei due gruppi è già stato unito
            sums, other = near[a], near[b]
            near[a] = near[b] = None
            for h, x in other.items():
                sums[h] = sums.get(h, 0.0) + x
            new = len(members)
            members.append(members[a] + members[b])
            mass.append(mass[a] + mass[b])
            members[a] = members[b] = None
            links = {}
            for h, x in sums.items():
                if h == a or h == b:
                    continue
                near_h = near[h]
                near_h.pop(a, None)
                near_h.pop(b, None)
                if mass[new] + mass[h] <= M:
                    links[h] = near_h[new] = x
                    heapq.heappush(heap, (-x / (len(members[new]) * len(members[h])), h, new))
            near.append(links)

        return [(g, w) for g, w in zip(members, mass) if g is not None]

    def _fill(self, groups: list) -> list:
        clusters = []
        for members, mass in sorted(groups, key=lambda g: (-g[1], min(g[0]))):
            for cluster in clusters:
                if cluster[1] + mass <= self.max_cluster_size:
                    cluster[0] += members
                    cluster[1] += mass
                    break
            else:
                clusters.append([list(members), mass])
        return clusters
