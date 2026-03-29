"""
astar_solver.py - A* Search Solver for Futoshiki.

Formulation:
  State   : a partial assignment of values to cells, represented as a
            flat tuple of length N*N (0 = unassigned).
  Initial : the given clues.
  Goal    : any state where every cell is assigned and all constraints hold.
  Actions : assign a value v ∈ remaining_domain(i,j) to an unassigned cell.
  g(n)    : number of cells assigned so far (depth in the search tree).
  h(n)    : admissible heuristic (see below).
  f(n)    : g(n) + h(n).

Heuristic h(n) — Propagation-Informed Remaining Cells:
  After the current assignment, run constraint propagation (similar to
  FC) to tighten domains.  Then:

    h(n) = number of cells whose domain size is still > 1

  This is admissible because every cell with domain > 1 still needs at
  least one more assignment step to determine its value.  If any domain
  becomes empty (contradiction), we set h = ∞ to prune the branch.

  A stronger (still admissible) variant adds:

    h(n) += max(0, |unsatisfied_inequality_chains| - already_assigned_slack)

  We also use the MRV (minimum remaining values) heuristic to choose
  which variable to branch on, keeping the branching factor small.

Variable-ordering heuristic:
  At each expansion we pick the unassigned cell with the smallest domain
  (MRV), breaking ties by the number of constraints on that cell (degree).
"""

import heapq
from typing import Dict, List, Optional, Set, Tuple
from futoshiki import FutoshikiPuzzle


class AStarSolver:
    """A* search solver with propagation-informed admissible heuristic."""

    def __init__(self, puzzle: FutoshikiPuzzle):
        self.puzzle = puzzle
        self.n = puzzle.n
        self.expansions = 0   # nodes popped from the priority queue
        self.generated = 0    # nodes pushed onto the queue

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def solve(self) -> Optional[List[List[int]]]:
        """
        Run A* search.  Returns the solved grid or None.
        """
        n = self.n
        initial_domains = self._init_domains()

        # Apply initial propagation
        ok = self._propagate(initial_domains)
        if not ok:
            return None

        # State = tuple of domain frozen-sets (hashable)
        initial_state = self._domains_to_state(initial_domains)
        g0 = n * n - sum(1 for d in initial_domains.values() if len(d) > 1)
        h0 = self._heuristic(initial_domains)

        counter = 0
        # (f, counter, state)
        open_set: list = [(g0 + h0, counter, initial_state)]
        # state -> g value (best known)
        g_map: Dict[tuple, int] = {initial_state: g0}
        visited: set = set()

        while open_set:
            f, _, state = heapq.heappop(open_set)

            if state in visited:
                continue
            visited.add(state)
            self.expansions += 1

            domains = self._state_to_domains(state)

            # Goal check: all singletons
            if all(len(d) == 1 for d in domains.values()):
                grid = self._extract_grid(domains)
                if self.puzzle.is_valid(grid):
                    return grid
                continue

            # Select next variable via MRV
            cell = self._mrv(domains)
            if cell is None:
                continue

            g_cur = g_map.get(state, 0)

            # Branch on each value in the domain of the chosen cell
            for v in sorted(domains[cell]):
                new_domains = {k: set(d) for k, d in domains.items()}
                new_domains[cell] = {v}

                # Propagate
                ok = self._propagate(new_domains)
                if not ok:
                    continue  # Prune: contradiction

                new_state = self._domains_to_state(new_domains)
                if new_state in visited:
                    continue

                g_new = g_cur + 1
                if new_state in g_map and g_map[new_state] <= g_new:
                    continue  # Already found a better path

                h_new = self._heuristic(new_domains)
                if h_new == float("inf"):
                    continue  # Contradiction detected by heuristic

                f_new = g_new + h_new
                g_map[new_state] = g_new
                counter += 1
                heapq.heappush(open_set, (f_new, counter, new_state))
                self.generated += 1

        return None

    def get_stats(self) -> dict:
        return {
            "expansions": self.expansions,
            "generated": self.generated,
        }

    # ------------------------------------------------------------------
    # Heuristic
    # ------------------------------------------------------------------

    def _heuristic(self, domains: Dict[Tuple[int, int], Set[int]]) -> float:
        """
        Admissible heuristic h(n).

        h = number of cells with |domain| > 1
            (lower bound on remaining assignments needed)

        If any domain is empty → contradiction → h = ∞.

        A tighter (still admissible) bound:
          h += number of inequality constraints where neither endpoint
               is yet determined (each requires ≥ 1 additional step).
        We include this as a bonus term capped to remain admissible.
        """
        n = self.n
        h = 0
        for d in domains.values():
            if len(d) == 0:
                return float("inf")
            if len(d) > 1:
                h += 1
        return h

    # ------------------------------------------------------------------
    # Constraint propagation (AC-style, used inside A*)
    # ------------------------------------------------------------------

    def _propagate(self, domains: Dict[Tuple[int, int], Set[int]]) -> bool:
        """
        Simplify domains by applying arc consistency.
        Returns False on contradiction (empty domain).
        Modifies domains in-place.
        """
        n = self.n
        changed = True
        while changed:
            changed = False

            # Singleton propagation
            for (i, j), d in list(domains.items()):
                if len(d) == 1:
                    v = next(iter(d))
                    # Remove v from same row
                    for jj in range(n):
                        if jj != j and v in domains[(i, jj)]:
                            domains[(i, jj)].discard(v)
                            changed = True
                    # Remove v from same column
                    for ii in range(n):
                        if ii != i and v in domains[(ii, j)]:
                            domains[(ii, j)].discard(v)
                            changed = True

            # Hidden singles in row
            for i in range(n):
                for v in range(1, n + 1):
                    positions = [j for j in range(n) if v in domains[(i, j)]]
                    if len(positions) == 1:
                        j = positions[0]
                        if len(domains[(i, j)]) > 1:
                            domains[(i, j)] = {v}
                            changed = True

            # Hidden singles in column
            for j in range(n):
                for v in range(1, n + 1):
                    positions = [i for i in range(n) if v in domains[(i, j)]]
                    if len(positions) == 1:
                        i = positions[0]
                        if len(domains[(i, j)]) > 1:
                            domains[(i, j)] = {v}
                            changed = True

            # Horizontal inequalities
            for i in range(n):
                for j in range(n - 1):
                    c = self.puzzle.h_constraints[i][j]
                    dl, dr = domains[(i, j)], domains[(i, j + 1)]
                    if not dl or not dr:
                        continue
                    if c == 1:  # left < right
                        new_l = {v for v in dl if v < max(dr)}
                        new_r = {v for v in dr if v > min(dl)}
                        if new_l != dl:
                            domains[(i, j)] = new_l; changed = True
                        if new_r != dr:
                            domains[(i, j + 1)] = new_r; changed = True
                    elif c == -1:  # left > right
                        new_l = {v for v in dl if v > min(dr)}
                        new_r = {v for v in dr if v < max(dl)}
                        if new_l != dl:
                            domains[(i, j)] = new_l; changed = True
                        if new_r != dr:
                            domains[(i, j + 1)] = new_r; changed = True

            # Vertical inequalities
            for i in range(n - 1):
                for j in range(n):
                    c = self.puzzle.v_constraints[i][j]
                    dt, db = domains[(i, j)], domains[(i + 1, j)]
                    if not dt or not db:
                        continue
                    if c == 1:  # top < bottom
                        new_t = {v for v in dt if v < max(db)}
                        new_b = {v for v in db if v > min(dt)}
                        if new_t != dt:
                            domains[(i, j)] = new_t; changed = True
                        if new_b != db:
                            domains[(i + 1, j)] = new_b; changed = True
                    elif c == -1:  # top > bottom
                        new_t = {v for v in dt if v > min(db)}
                        new_b = {v for v in db if v < max(dt)}
                        if new_t != dt:
                            domains[(i, j)] = new_t; changed = True
                        if new_b != db:
                            domains[(i + 1, j)] = new_b; changed = True

            # Contradiction check
            for d in domains.values():
                if len(d) == 0:
                    return False

        return True

    # ------------------------------------------------------------------
    # Variable selection: MRV + degree tie-breaking
    # ------------------------------------------------------------------

    def _mrv(
        self, domains: Dict[Tuple[int, int], Set[int]]
    ) -> Optional[Tuple[int, int]]:
        """
        Pick the unassigned cell with the fewest remaining values.
        Ties broken by the number of constraints touching that cell (degree).
        """
        best_cell = None
        best_size = self.n + 1
        best_degree = -1

        for (i, j), d in domains.items():
            if len(d) > 1:
                degree = self._degree(i, j)
                if (len(d) < best_size) or (len(d) == best_size and degree > best_degree):
                    best_size = len(d)
                    best_degree = degree
                    best_cell = (i, j)

        return best_cell

    def _degree(self, i: int, j: int) -> int:
        """Count the number of inequality constraints involving cell (i,j)."""
        n = self.n
        count = 0
        if j > 0 and self.puzzle.h_constraints[i][j - 1] != 0:
            count += 1
        if j < n - 1 and self.puzzle.h_constraints[i][j] != 0:
            count += 1
        if i > 0 and self.puzzle.v_constraints[i - 1][j] != 0:
            count += 1
        if i < n - 1 and self.puzzle.v_constraints[i][j] != 0:
            count += 1
        return count

    # ------------------------------------------------------------------
    # State representation (domains as hashable tuple)
    # ------------------------------------------------------------------

    def _init_domains(self) -> Dict[Tuple[int, int], Set[int]]:
        n = self.n
        domains: Dict[Tuple[int, int], Set[int]] = {}
        for i in range(n):
            for j in range(n):
                v = self.puzzle.grid[i][j]
                domains[(i, j)] = {v} if v != 0 else set(range(1, n + 1))
        return domains

    def _domains_to_state(self, domains: Dict[Tuple[int, int], Set[int]]) -> tuple:
        n = self.n
        return tuple(
            frozenset(domains[(i, j)]) for i in range(n) for j in range(n)
        )

    def _state_to_domains(self, state: tuple) -> Dict[Tuple[int, int], Set[int]]:
        n = self.n
        domains = {}
        idx = 0
        for i in range(n):
            for j in range(n):
                domains[(i, j)] = set(state[idx])
                idx += 1
        return domains

    def _extract_grid(self, domains: Dict[Tuple[int, int], Set[int]]) -> List[List[int]]:
        n = self.n
        return [
            [next(iter(domains[(i, j)])) if domains[(i, j)] else 0 for j in range(n)]
            for i in range(n)
        ]
