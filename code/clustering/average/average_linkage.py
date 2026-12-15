import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform

from clustering.nj.tree_partition import TreePartition


class AverageLinkagePartition(TreePartition):
    """
    Alternativa a NJ: l'albero si costruisce con l'average linkage di SciPy, in tempo quadratico nel
    numero di entità e senza GPU. Distanze, taglio dell'albero e limite di dimensione sono quelli di NJ, quindi cambia
    solo la forma dell'albero.
    """

    def nj_torch(self):
        # sostituisce la costruzione dell'albero di NjTree (chiamata dal suo __init__)
        n = self.n_taxa
        d = squareform(self.d, checks=False)         # triangolo superiore, la diagonale non conta
        np.subtract(d.max() + 1, d, out=d)           # stessa distanza di NJ: max(S) + 1 - S
        merges = linkage(d, method="average")[:, :2].astype(int)

        # La riga i unisce due nodi nel nodo n + i. L'albero di SciPy ha una radice di grado 2, quello di NJ no: l'ultima
        # unione diventa un arco diretto tra i due nodi, così restano n - 2 nodi interni di grado 3, come in NJ
        for i, (a, b) in enumerate(merges):
            if i == n - 2:
                self._connect(self.nodes[a], self.nodes[b])
            else:
                self._connect(self.nodes[n + i], self.nodes[a])
                self._connect(self.nodes[n + i], self.nodes[b])

        for node in self.nodes[n:]:
            if sum(adj_node.is_leaf for adj_node in node.adj_nodes) == 2:
                node.is_cherry = True
                self.cherries.append(node)

    @staticmethod
    def _connect(node1, node2):
        node1.adj_nodes.append(node2)
        node2.adj_nodes.append(node1)
