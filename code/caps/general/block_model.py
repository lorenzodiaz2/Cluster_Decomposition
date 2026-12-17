"""
Costruzione in blocco dei modelli di Gurobi, per tutti i problemi: variabili e vincoli si preparano come numeri e si passano a
Gurobi tutti insieme, invece di crearne uno alla volta (molto più lento). L'ordine di variabili e vincoli conta: a parità di
costo decide quale soluzione trova Gurobi.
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


def add_terms(m, x, rows, cols, senses, rhs, coefs=None) -> None:
    """
    Come add_rows, con i termini in ordine qualsiasi: rows, cols e coefs danno vincolo, colonna e coefficiente di ognuno.
    """
    if coefs is None:
        coefs = np.ones(len(cols))
    matrix = sp.csr_matrix((coefs, (rows, cols)), shape=(len(senses), x.shape[0]))
    m.addMConstr(matrix, x, np.asarray(senses), np.asarray(rhs, dtype=float))


def rows_by_first_use(numbers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Un vincolo per ogni numero distinto (per esempio le risorse dei cammini), in ordine di prima apparizione: (numeri
    distinti, vincolo di ogni elemento di numbers).
    """
    if len(numbers) == 0:
        return numbers, numbers
    places = np.arange(len(numbers))
    first = np.empty(int(numbers.max()) + 1, dtype=np.int64)
    first[numbers[::-1]] = places[::-1]         # con indici ripetuti resta l'ultimo valore scritto: il primo posto
    distinct = numbers[first[numbers] == places]
    first[distinct] = np.arange(len(distinct))
    return distinct, first[numbers]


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
