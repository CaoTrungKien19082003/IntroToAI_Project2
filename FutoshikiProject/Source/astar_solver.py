"""
astar_solver.py - A* Search Solver for Futoshiki.

Formulation:
  State   : a partial assignment of values to cells, represented as a
            flat tuple of domain frozen-sets (one per cell).
  Initial : given clues fixed as singletons; empty cells have domain {1..N}.
  Goal    : every cell has a singleton domain and the grid is valid.
  Actions : pick one unassigned cell, assign one value from its domain.
  g(n)    : number of cells already assigned (depth in search tree).
  h(n)    : admissible heuristic — see below.
  f(n)    : g(n) + h(n).

Heuristic h(n):
  h(n) = number of cells whose domain size is still > 1.

  Admissibility: every cell with |domain| > 1 needs at least one more
  assignment step, so h(n) never overestimates the true remaining cost.

  Crucially, h(n) is evaluated directly on the current domain state
  WITHOUT running any additional propagation.  The domain simplification
  (forward-checking) is performed only during successor generation and
  is kept strictly separate from the heuristic.

Successor generation (forward-checking):
  After assigning value v to cell (i,j) we apply lightweight forward-
  checking: remove v from peers in the same row/column (A3/A6) and
  tighten inequality-constraint bounds on neighbours (A4/A7).
  This is part of state generation, NOT part of computing h(n).

Variable-ordering (MRV + degree):
  We pick the unassigned cell with the fewest remaining values (MRV),
  breaking ties by the count of active inequality constraints (degree).
"""

import heapq
from typing import Dict, List, Optional, Set, Tuple
from futoshiki import FutoshikiPuzzle


class AStarSolver:
    """
    A* search solver for Futoshiki.

    Heuristic  : h(n) = number of cells with |domain| > 1  (no propagation).
    Successors : forward-checking after each assignment (propagation here only).
    """

    def __init__(self, puzzle: FutoshikiPuzzle):
        self.puzzle     = puzzle
        self.n          = puzzle.n
        self.expansions = 0
        self.generated  = 0

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def solve(self) -> Optional[List[List[int]]]:
        """Run A* search. Returns the solved grid or None."""
        n               = self.n
        initial_domains = self._init_domains()

        # Pre-processing: one forward-check pass from the given clues.
        # This is initialisation, not heuristic evaluation.
        if not self._forward_check(initial_domains):
            return None

        initial_state = self._to_state(initial_domains)
        g0            = self._g(initial_domains)
        h0            = self._heuristic(initial_domains)  # pure count

        counter  = 0
        open_set: list = [(g0 + h0, counter, initial_state)]
        g_map:   Dict[tuple, int] = {initial_state: g0}
        visited: set = set()

        while open_set:
            f, _, state = heapq.heappop(open_set)
            if state in visited:
                continue
            visited.add(state)
            self.expansions += 1

            domains = self._from_state(state)

            if all(len(d) == 1 for d in domains.values()):
                grid = self._extract_grid(domains)
                if self.puzzle.is_valid(grid):
                    return grid
                continue

            cell = self._mrv(domains)
            if cell is None:
                continue

            g_cur = g_map.get(state, g0)
            i, j  = cell

            for v in sorted(domains[cell]):
                child = {k: set(d) for k, d in domains.items()}
                child[(i, j)] = {v}

                # Forward-checking: part of successor generation only.
                # h(n) is NOT called again with propagation here.
                if not self._forward_check(child):
                    continue

                new_state = self._to_state(child)
                if new_state in visited:
                    continue

                g_new = g_cur + 1
                if new_state in g_map and g_map[new_state] <= g_new:
                    continue

                # Evaluate heuristic on the already-simplified child state.
                # No additional propagation is triggered here.
                h_new = self._heuristic(child)
                if h_new == float("inf"):
                    continue

                g_map[new_state] = g_new
                counter += 1
                heapq.heappush(open_set, (g_new + h_new, counter, new_state))
                self.generated += 1

        return None

    def get_stats(self) -> dict:
        return {"expansions": self.expansions, "generated": self.generated}

    # ------------------------------------------------------------------
    # Heuristic — NO propagation inside
    # ------------------------------------------------------------------

    def _heuristic(self, domains: Dict[Tuple[int, int], Set[int]]) -> float:
        """
        h(n) = number of cells with |domain| > 1.

        Pure count on the given domain state.
        No propagation is performed here.
        Returns float('inf') if any domain is empty (contradiction).
        """
        h = 0
        for d in domains.values():
            if len(d) == 0:
                return float("inf")
            if len(d) > 1:
                h += 1
        return h

    # ------------------------------------------------------------------
    # Successor generation: forward-checking only
    # ------------------------------------------------------------------

    def _forward_check(self, domains: Dict[Tuple[int, int], Set[int]]) -> bool:
        """
        Simplify domains after an assignment (successor generation step).

        Applies:
          - Singleton propagation: row uniqueness (A3) + column uniqueness (A6)
          - Inequality bound pruning: A4/A4' (horizontal) and A7/A7' (vertical)

        This method is called ONLY during successor generation.
        It is NOT called from _heuristic().

        Returns False on contradiction (empty domain); modifies in-place.
        """
        n       = self.n
        changed = True
        while changed:
            changed = False

            # Singleton propagation (A3 + A6)
            for (i, j), d in list(domains.items()):
                if len(d) != 1:
                    continue
                v = next(iter(d))
                for jj in range(n):
                    if jj != j and v in domains[(i, jj)]:
                        domains[(i, jj)].discard(v); changed = True
                for ii in range(n):
                    if ii != i and v in domains[(ii, j)]:
                        domains[(ii, j)].discard(v); changed = True

            # Horizontal inequalities (A4 / A4')
            for i in range(n):
                for j in range(n - 1):
                    c = self.puzzle.h_constraints[i][j]
                    if c == 0:
                        continue
                    dl, dr = domains[(i, j)], domains[(i, j + 1)]
                    if not dl or not dr:
                        continue
                    if c == 1:
                        nl = {v for v in dl if v < max(dr)}
                        nr = {v for v in dr if v > min(dl)}
                    else:
                        nl = {v for v in dl if v > min(dr)}
                        nr = {v for v in dr if v < max(dl)}
                    if nl != dl:
                        domains[(i, j)]     = nl; changed = True
                    if nr != dr:
                        domains[(i, j + 1)] = nr; changed = True

            # Vertical inequalities (A7 / A7')
            for i in range(n - 1):
                for j in range(n):
                    c = self.puzzle.v_constraints[i][j]
                    if c == 0:
                        continue
                    dt, db = domains[(i, j)], domains[(i + 1, j)]
                    if not dt or not db:
                        continue
                    if c == 1:
                        nt = {v for v in dt if v < max(db)}
                        nb = {v for v in db if v > min(dt)}
                    else:
                        nt = {v for v in dt if v > min(db)}
                        nb = {v for v in db if v < max(dt)}
                    if nt != dt:
                        domains[(i, j)]     = nt; changed = True
                    if nb != db:
                        domains[(i + 1, j)] = nb; changed = True

            for d in domains.values():
                if len(d) == 0:
                    return False

        return True

    # ------------------------------------------------------------------
    # Variable selection: MRV + degree tie-break
    # ------------------------------------------------------------------

    def _mrv(self, domains: Dict[Tuple[int, int], Set[int]]) -> Optional[Tuple[int, int]]:
        best, best_sz, best_deg = None, self.n + 1, -1
        for (i, j), d in domains.items():
            if len(d) > 1:
                deg = self._degree(i, j)
                if len(d) < best_sz or (len(d) == best_sz and deg > best_deg):
                    best, best_sz, best_deg = (i, j), len(d), deg
        return best

    def _degree(self, i: int, j: int) -> int:
        n, c = self.n, 0
        if j > 0     and self.puzzle.h_constraints[i][j - 1] != 0: c += 1
        if j < n - 1 and self.puzzle.h_constraints[i][j]     != 0: c += 1
        if i > 0     and self.puzzle.v_constraints[i - 1][j] != 0: c += 1
        if i < n - 1 and self.puzzle.v_constraints[i][j]     != 0: c += 1
        return c

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _g(self, domains: Dict[Tuple[int, int], Set[int]]) -> int:
        return sum(1 for d in domains.values() if len(d) == 1)

    def _init_domains(self) -> Dict[Tuple[int, int], Set[int]]:
        n = self.n
        return {
            (i, j): ({self.puzzle.grid[i][j]} if self.puzzle.grid[i][j] != 0
                     else set(range(1, n + 1)))
            for i in range(n) for j in range(n)
        }

    def _to_state(self, domains: Dict[Tuple[int, int], Set[int]]) -> tuple:
        n = self.n
        return tuple(frozenset(domains[(i, j)]) for i in range(n) for j in range(n))

    def _from_state(self, state: tuple) -> Dict[Tuple[int, int], Set[int]]:
        n, domains, idx = self.n, {}, 0
        for i in range(n):
            for j in range(n):
                domains[(i, j)] = set(state[idx]); idx += 1
        return domains

    def _extract_grid(self, domains: Dict[Tuple[int, int], Set[int]]) -> List[List[int]]:
        n = self.n
        return [
            [next(iter(domains[(i, j)])) if domains[(i, j)] else 0 for j in range(n)]
            for i in range(n)
        ]
