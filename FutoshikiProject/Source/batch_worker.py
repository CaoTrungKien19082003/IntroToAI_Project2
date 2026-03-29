"""
batch_worker.py - Top-level worker function for multiprocessing batch runs.

Must be a separate module (not nested inside a class) so it can be
pickled by multiprocessing on all platforms.
"""

import time
import multiprocessing
from futoshiki import FutoshikiPuzzle
from forward_chaining  import ForwardChainingSolver
from backward_chaining import BackwardChainingSolver
from astar_solver      import AStarSolver
from backtracking      import BacktrackingSolver
from brute_force       import BruteForceSolver

SOLVER_CLASSES = {
    "fc":    ForwardChainingSolver,
    "bc":    BackwardChainingSolver,
    "astar": AStarSolver,
    "bt":    BacktrackingSolver,
    "bf":    BruteForceSolver,
}


def run_solver_task(queue: multiprocessing.Queue,
                    fpath: str,
                    algo_key: str) -> None:
    """
    Entry point for each worker process.

    Loads the puzzle, runs the solver, and puts the result dict
    into `queue`.  If the process is terminated mid-run the queue
    simply stays empty — the parent detects this as a timeout.
    """
    try:
        puzzle = FutoshikiPuzzle.from_file(fpath)
        SolverClass = SOLVER_CLASSES[algo_key]
        solver = SolverClass(puzzle)

        t0  = time.perf_counter()
        sol = solver.solve()
        elapsed = time.perf_counter() - t0

        valid = (sol is not None and puzzle.is_valid(sol))
        queue.put({
            "status":  "solved" if valid else ("failed" if sol is not None else "no_sol"),
            "elapsed": elapsed,
            "stats":   solver.get_stats(),
            "error":   "",
        })
    except Exception as exc:
        queue.put({
            "status":  "error",
            "elapsed": 0.0,
            "stats":   {},
            "error":   str(exc),
        })
