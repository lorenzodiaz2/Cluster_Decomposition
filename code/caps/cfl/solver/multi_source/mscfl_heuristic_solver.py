from caps.cfl.solver.cfl_heuristic_solver import CFL_Heuristic_Solver


class MSCFL_Heuristic_solver(CFL_Heuristic_Solver):
    """Multi-source: la domanda di un cliente si può dividere tra più facility (il resto è in comune con l'SS-CFL)."""
    INTEGRAL_LOADS = False
    SINGLE_SOURCE = False
