from caps.cfl.solver.cfl_heuristic_solver import CFL_Heuristic_Solver


class SSCFL_Heuristic_Solver(CFL_Heuristic_Solver):
    """Single source: ogni cliente servito per intero da una sola facility (il resto è in comune con l'MS-CFL)."""
    INTEGRAL_LOADS = True   # domande intere servite per intero: carichi interi (repair elastico)
    SINGLE_SOURCE = True
