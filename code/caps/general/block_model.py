"""
Costruzione in blocco dei modelli di Gurobi (cluster e finestre fisse), per tutti i problemi: variabili e vincoli si
preparano come numeri e si passano a Gurobi tutti insieme, invece di crearne uno alla volta. Variabili, vincoli e ordine
sono quelli delle funzioni che costruiscono il modello un pezzo alla volta, quindi il modello è lo stesso.
"""
import numpy as np
import scipy.sparse as sp


def add_rows(m, x, cols, lengths, senses, rhs, coefs=None) -> None:
    """
    Aggiunge al modello m un vincolo per riga. cols = colonne (posizioni in x) di una riga dopo l'altra, lengths = numero di
    colonne di ogni riga, senses = verso ("=", "<", ">"), rhs = termine noto, coefs = coefficienti (None: tutti 1).
    """
    cols = np.asarray(cols, dtype=np.int32)
    coefs = np.ones(len(cols)) if coefs is None else np.asarray(coefs, dtype=float)
    indptr = np.concatenate([[0], np.cumsum(lengths)])
    matrix = sp.csr_matrix((coefs, cols, indptr), shape=(len(lengths), x.shape[0]))
    m.addMConstr(matrix, x, np.asarray(senses), np.asarray(rhs, dtype=float))


class Constraint_Block:
    """Vincoli raccolti uno alla volta e aggiunti al modello tutti insieme."""

    def __init__(self):
        self.cols, self.coefs, self.lengths, self.senses, self.rhs = [], [], [], [], []

    def add(self, cols, coefs, sense: str, rhs: float) -> None:
        self.cols.extend(cols)
        self.coefs.extend(coefs)
        self.lengths.append(len(cols))
        self.senses.append(sense)
        self.rhs.append(rhs)

    def add_to(self, m, x) -> None:
        add_rows(m, x, self.cols, self.lengths, self.senses, self.rhs, self.coefs)


class Solved_Variable:
    """Valore di una variabile di un modello costruito in blocco, letto con .X come le variabili di Gurobi."""
    __slots__ = ("X",)

    def __init__(self, value: float):
        self.X = value
