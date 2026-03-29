"""
backtracking.py - Backtracking Solver for Futoshiki.

Classic depth-first backtracking with two optimisations:
  1. MRV (Minimum Remaining Values): always branch on the cell with the
     fewest legal values remaining in its domain.
  2. Forward checking: after each assignment, check that every
     unassigned cell still has at least one legal value.

This is the standard CSP backtracking algorithm as described in
Russell & Norvig, Chapter 6, with arc-consistency checking added.
"""

from typing import List, Optional, Set, Tuple
from futoshiki import FutoshikiPuzzle


class BacktrackingSolver:
    """Backtracking solver with MRV and forward checking."""

    def __init__(self, puzzle: FutoshikiPuzzle):
        self.puzzle = puzzle
        self.n = puzzle.n
        self.backtracks = 0
        self.nodes = 0          # nodes (partial assignments) explored

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def solve(self) -> Optional[List[List[int]]]:
        """Run backtracking search. Returns solved grid or None."""
        n = self.n
        grid = self.puzzle.copy_grid()
        domains: List[List[Set[int]]] = [
            [
                {self.puzzle.grid[i][j]} if self.puzzle.grid[i][j] != 0
                else set(range(1, n + 1))
                for j in range(n)
            ]
            for i in range(n)
        ]
        if self._backtrack(grid, domains):
            return grid
        return None

    def get_stats(self) -> dict:
        return {
            "nodes_explored": self.nodes,
            "backtracks": self.backtracks,
        }

    # ------------------------------------------------------------------
    # Core backtracking
    # ------------------------------------------------------------------

    def _backtrack(
        self, grid: List[List[int]], domains: List[List[Set[int]]]
    ) -> bool:
        """
        Recursive backtracking.
        Returns True when a valid complete assignment is found.
        """
        self.nodes += 1

        # Select next variable (MRV)
        cell = self._select_variable(grid, domains)
        if cell is None:
            return True  # All cells assigned → solution found

        i, j = cell

        for v in sorted(domains[i][j]):
            if not self.puzzle.is_consistent(grid, i, j, v):
                continue

            # Assign
            grid[i][j] = v
            old_domain = domains[i][j]
            domains[i][j] = {v}

            # Forward checking: propagate and save removed values
            removed = self._forward_check(grid, domains, i, j, v)

            if removed is not None:  # No empty domain detected
                if self._backtrack(grid, domains):
                    return True

            # Undo assignment (backtrack)
            self.backtracks += 1
            grid[i][j] = 0
            domains[i][j] = old_domain
            if removed is not None:
                self._restore_domains(domains, removed)

        return False

    # ------------------------------------------------------------------
    # Forward checking
    # ------------------------------------------------------------------

    def _forward_check(
        self,
        grid: List[List[int]],
        domains: List[List[Set[int]]],
        row: int,
        col: int,
        val: int,
    ) -> Optional[List[Tuple]]:
        """
        After assigning val to (row, col), remove val from all peers'
        domains and apply inequality arc pruning.

        Returns a list of (i, j, removed_values) to allow undo,
        or None if a contradiction (empty domain) is detected.
        """
        n = self.n
        removed = []

        # Remove val from same row
        for j in range(n):
            if j != col and val in domains[row][j] and grid[row][j] == 0:
                domains[row][j].discard(val)
                removed.append((row, j, val))
                if len(domains[row][j]) == 0:
                    self._restore_domains(domains, removed)
                    return None

        # Remove val from same column
        for i in range(n):
            if i != row and val in domains[i][col] and grid[i][col] == 0:
                domains[i][col].discard(val)
                removed.append((i, col, val))
                if len(domains[i][col]) == 0:
                    self._restore_domains(domains, removed)
                    return None

        # Apply horizontal inequalities
        for j2, c in [(col + 1, self.puzzle.h_constraints[row][col] if col < n - 1 else 0),
                      (col - 1, self.puzzle.h_constraints[row][col - 1] if col > 0 else 0)]:
            if j2 < 0 or j2 >= n or c == 0 or grid[row][j2] != 0:
                continue
            if col < j2:  # val is on the LEFT of j2
                if c == 1:  # val < right  →  right must be > val
                    to_remove = {v for v in domains[row][j2] if v <= val}
                elif c == -1:  # val > right  →  right must be < val
                    to_remove = {v for v in domains[row][j2] if v >= val}
                else:
                    to_remove = set()
            else:           # val is on the RIGHT of j2
                if c == 1:  # left(j2) < val  →  left must be < val
                    to_remove = {v for v in domains[row][j2] if v >= val}
                elif c == -1:  # left(j2) > val  →  left must be > val
                    to_remove = {v for v in domains[row][j2] if v <= val}
                else:
                    to_remove = set()
            for rv in to_remove:
                if rv in domains[row][j2]:
                    domains[row][j2].discard(rv)
                    removed.append((row, j2, rv))
            if len(domains[row][j2]) == 0:
                self._restore_domains(domains, removed)
                return None

        # Apply vertical inequalities
        for i2, c in [(row + 1, self.puzzle.v_constraints[row][col] if row < n - 1 else 0),
                      (row - 1, self.puzzle.v_constraints[row - 1][col] if row > 0 else 0)]:
            if i2 < 0 or i2 >= n or c == 0 or grid[i2][col] != 0:
                continue
            if row < i2:   # val is on TOP of i2
                if c == 1:
                    to_remove = {v for v in domains[i2][col] if v <= val}
                elif c == -1:
                    to_remove = {v for v in domains[i2][col] if v >= val}
                else:
                    to_remove = set()
            else:            # val is on BOTTOM of i2
                if c == 1:
                    to_remove = {v for v in domains[i2][col] if v >= val}
                elif c == -1:
                    to_remove = {v for v in domains[i2][col] if v <= val}
                else:
                    to_remove = set()
            for rv in to_remove:
                if rv in domains[i2][col]:
                    domains[i2][col].discard(rv)
                    removed.append((i2, col, rv))
            if len(domains[i2][col]) == 0:
                self._restore_domains(domains, removed)
                return None

        return removed

    def _restore_domains(self, domains, removed):
        for i, j, v in reversed(removed):
            domains[i][j].add(v)

    # ------------------------------------------------------------------
    # Variable selection: MRV
    # ------------------------------------------------------------------

    def _select_variable(
        self, grid: List[List[int]], domains: List[List[Set[int]]]
    ) -> Optional[Tuple[int, int]]:
        """Return the unassigned cell with the smallest domain (MRV)."""
        best = None
        best_size = self.n + 1
        for i in range(self.n):
            for j in range(self.n):
                if grid[i][j] == 0:
                    size = len(domains[i][j])
                    if size < best_size:
                        best_size = size
                        best = (i, j)
        return best
