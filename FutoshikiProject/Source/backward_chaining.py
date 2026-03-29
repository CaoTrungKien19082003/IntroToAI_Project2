"""
backward_chaining.py - Prolog-style SLD Backward Chaining for Futoshiki.

Implements SLD (Selective Linear Definite) resolution, the inference
mechanism underlying Prolog.

Horn-clause encoding of Futoshiki:
  % Fact rule (Axiom A5)
  val(I, J, V) :- given(I, J, V).

  % Consistency rules (used as integrity constraints / negative checks)
  fail_row_unique(I, J, V)    :- val(I, J2, V), J2 \\= J.
  fail_col_unique(I, J, V)    :- val(I2, J, V), I2 \\= I.
  fail_h_less(I, J, V)        :- lessH(I, J),  val(I, J+1, V2), V >= V2.
  fail_h_greater(I, J, V)     :- greaterH(I, J), val(I, J+1, V2), V =< V2.
  fail_v_less(I, J, V)        :- lessV(I, J),  val(I+1, J, V2), V >= V2.
  fail_v_greater(I, J, V)     :- greaterV(I, J), val(I+1, J, V2), V =< V2.
  (and symmetric left/top versions)

  % Query
  ?- solve(Grid).          % asserts val/3 for every cell

Procedure:
  For each empty cell (i,j) in left-to-right, top-to-bottom order:
    1. Query val(i, j, V) for each candidate V in {1..N}.
    2. Prove it satisfies all integrity constraints (backward chain each
       fail_* predicate and confirm NONE succeed).
    3. If consistent, bind V and recurse; otherwise backtrack.
"""

from typing import List, Optional, Tuple
from futoshiki import FutoshikiPuzzle


class BackwardChainingSolver:
    """Prolog-style SLD backward chaining solver."""

    def __init__(self, puzzle: FutoshikiPuzzle):
        self.puzzle = puzzle
        self.n = puzzle.n
        self.inferences = 0   # number of val/3 queries attempted
        self.backtracks = 0   # number of backtrack steps

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def solve(self) -> Optional[List[List[int]]]:
        """
        Run backward chaining to find a solution.
        Returns the completed grid or None.
        """
        grid = self.puzzle.copy_grid()
        if self._bc_solve(grid, 0):
            return grid
        return None

    def get_stats(self) -> dict:
        return {
            "inferences": self.inferences,
            "backtracks": self.backtracks,
        }

    # ------------------------------------------------------------------
    # SLD resolution engine
    # ------------------------------------------------------------------

    def _bc_solve(self, grid: List[List[int]], pos: int) -> bool:
        """
        Recursively assign values to cells using SLD resolution.

        Each call represents a resolvent: the current goal is to fill
        cell at linear position `pos` and all subsequent cells.

        This mirrors the Prolog execution model:
          ?- fill(pos, Grid)
          fill(pos, Grid) :- val(i, j, V), consistent(V, i, j, Grid),
                             Grid[i][j] = V, fill(pos+1, Grid).
        """
        n = self.n
        total = n * n

        # Base case: all cells assigned
        if pos == total:
            return True

        i, j = divmod(pos, n)

        # Pre-filled cell — skip (apply A5 directly)
        if grid[i][j] != 0:
            return self._bc_solve(grid, pos + 1)

        # Query val(i, j, V) for each candidate value
        for v in range(1, n + 1):
            self.inferences += 1

            # Prove val(i, j, v) by checking all integrity constraints
            if self._prove_val(grid, i, j, v):
                grid[i][j] = v
                if self._bc_solve(grid, pos + 1):
                    return True
                # Backtrack
                grid[i][j] = 0
                self.backtracks += 1

        return False

    def _prove_val(self, grid: List[List[int]], row: int, col: int, val: int) -> bool:
        """
        Prove Val(row, col, val) using backward chaining.

        This is done by attempting to derive each fail_* predicate and
        asserting that NONE of them can be proven (negation as failure).

        Corresponds to resolving the goal:
          ?- not(fail_row_unique(row,col,val)),
             not(fail_col_unique(row,col,val)),
             not(fail_h_less(row,col,val)), ...
        """
        # --- Prove fail_row_unique(row, col, val) ---
        # fail_row_unique :- val(row, j2, val), j2 \\= col.
        if self._prove_fail_row(grid, row, col, val):
            return False

        # --- Prove fail_col_unique(row, col, val) ---
        # fail_col_unique :- val(i2, col, val), i2 \\= row.
        if self._prove_fail_col(grid, row, col, val):
            return False

        # --- Prove fail_h_less / fail_h_greater ---
        if not self._prove_h_constraints(grid, row, col, val):
            return False

        # --- Prove fail_v_less / fail_v_greater ---
        if not self._prove_v_constraints(grid, row, col, val):
            return False

        return True

    # ------------------------------------------------------------------
    # Sub-goal provers (each corresponds to a Horn-clause integrity rule)
    # ------------------------------------------------------------------

    def _prove_fail_row(
        self, grid: List[List[int]], row: int, col: int, val: int
    ) -> bool:
        """
        Prove fail_row_unique(row, col, val):
          :- val(row, J2, val), J2 \\= col.
        Returns True if the constraint is VIOLATED (val already in row).
        """
        for j2 in range(self.n):
            if j2 != col and grid[row][j2] == val:
                return True
        return False

    def _prove_fail_col(
        self, grid: List[List[int]], row: int, col: int, val: int
    ) -> bool:
        """
        Prove fail_col_unique(row, col, val):
          :- val(I2, col, val), I2 \\= row.
        """
        for i2 in range(self.n):
            if i2 != row and grid[i2][col] == val:
                return True
        return False

    def _prove_h_constraints(
        self, grid: List[List[int]], row: int, col: int, val: int
    ) -> bool:
        """
        Check horizontal inequality constraints for placing val at (row,col).
        Returns True if ALL horizontal constraints are satisfied.

        Rules applied:
          Left neighbour (col-1):
            LessH(row,col-1)    ∧ val(row,col-1,V1) ⇒ V1 < val
            GreaterH(row,col-1) ∧ val(row,col-1,V1) ⇒ V1 > val
          Right neighbour (col+1):
            LessH(row,col)    ∧ val(row,col+1,V2) ⇒ val < V2
            GreaterH(row,col) ∧ val(row,col+1,V2) ⇒ val > V2
        """
        n = self.n

        # Left neighbour
        if col > 0 and grid[row][col - 1] != 0:
            left = grid[row][col - 1]
            c = self.puzzle.h_constraints[row][col - 1]
            if c == 1 and not (left < val):    # LessH violated
                return False
            if c == -1 and not (left > val):   # GreaterH violated
                return False

        # Right neighbour
        if col < n - 1 and grid[row][col + 1] != 0:
            right = grid[row][col + 1]
            c = self.puzzle.h_constraints[row][col]
            if c == 1 and not (val < right):
                return False
            if c == -1 and not (val > right):
                return False

        return True

    def _prove_v_constraints(
        self, grid: List[List[int]], row: int, col: int, val: int
    ) -> bool:
        """
        Check vertical inequality constraints for placing val at (row,col).
        Returns True if ALL vertical constraints are satisfied.
        """
        n = self.n

        # Top neighbour
        if row > 0 and grid[row - 1][col] != 0:
            top = grid[row - 1][col]
            c = self.puzzle.v_constraints[row - 1][col]
            if c == 1 and not (top < val):
                return False
            if c == -1 and not (top > val):
                return False

        # Bottom neighbour
        if row < n - 1 and grid[row + 1][col] != 0:
            bot = grid[row + 1][col]
            c = self.puzzle.v_constraints[row][col]
            if c == 1 and not (val < bot):
                return False
            if c == -1 and not (val > bot):
                return False

        return True

    # ------------------------------------------------------------------
    # Interactive query interface (for demonstration)
    # ------------------------------------------------------------------

    def query_cell(self, i: int, j: int) -> List[int]:
        """
        Query: what values can Val(i, j, ?) take given current clues?
        Runs on the initial grid (no backtracking state).
        i, j are 0-based.
        Returns list of provably consistent values.
        """
        grid = self.puzzle.copy_grid()
        return [
            v for v in range(1, self.n + 1)
            if self._prove_val(grid, i, j, v)
        ]
