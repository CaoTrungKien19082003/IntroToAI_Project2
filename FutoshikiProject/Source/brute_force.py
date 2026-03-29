"""
brute_force.py - Brute-Force Solver for Futoshiki.

Strategy: digit-by-digit row enumeration with early pruning.

Instead of generating all N! permutations and filtering afterwards,
we build each row one digit at a time and prune immediately on:
  - Given-clue mismatch
  - Row duplicate (digit already used in this row)
  - Column uniqueness (digit already placed in an earlier row)
  - Horizontal inequality violation (vs left neighbour in same row)
  - Vertical inequality violation (vs row above, checked at row end)

This reduces the search space from N! to a small fraction per row,
making the algorithm tractable for N ≤ 9 on well-constrained puzzles.
"""

from typing import List, Optional, Generator, Tuple
from futoshiki import FutoshikiPuzzle


class BruteForceSolver:
    """Brute-force solver via digit-by-digit row enumeration."""

    def __init__(self, puzzle: FutoshikiPuzzle):
        self.puzzle   = puzzle
        self.n        = puzzle.n
        self.attempts = 0   # complete row placements evaluated

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def solve(self) -> Optional[List[List[int]]]:
        """Solve by brute force. Returns the grid or None."""
        grid: List[List[int]] = [row[:] for row in self.puzzle.grid]
        if self._solve_row(grid, 0):
            return grid
        return None

    def get_stats(self) -> dict:
        return {"rows_evaluated": self.attempts}

    # ------------------------------------------------------------------
    # Row-by-row search
    # ------------------------------------------------------------------

    def _solve_row(self, grid: List[List[int]], row: int) -> bool:
        if row == self.n:
            return True

        for perm in self._row_candidates(grid, row):
            self.attempts += 1
            grid[row] = list(perm)
            if self._solve_row(grid, row + 1):
                return True
            grid[row] = self.puzzle.grid[row][:]   # undo

        return False

    # ------------------------------------------------------------------
    # Digit-by-digit candidate generator for one row
    # ------------------------------------------------------------------

    def _row_candidates(
        self, grid: List[List[int]], row: int
    ) -> Generator[Tuple[int, ...], None, None]:
        """
        Yield every valid complete permutation for `row` by building
        it digit-by-digit and pruning at each position.
        """
        n   = self.n
        buf = [0] * n   # local work buffer — never touches grid

        def build(col: int, used: set):
            if col == n:
                # Full row built — check vertical constraints with row above
                if row > 0:
                    for j in range(n):
                        c = self.puzzle.v_constraints[row - 1][j]
                        if c == 1 and not (grid[row - 1][j] < buf[j]):
                            return
                        if c == -1 and not (grid[row - 1][j] > buf[j]):
                            return
                yield tuple(buf)
                return

            given_v = self.puzzle.grid[row][col]
            choices = [given_v] if given_v != 0 else range(1, n + 1)

            for v in choices:
                # Already used in this row?
                if v in used:
                    continue
                # Column uniqueness: already in an earlier committed row?
                if any(grid[r][col] == v for r in range(row)):
                    continue
                # Horizontal constraint with left neighbour (in buf)
                if col > 0:
                    c = self.puzzle.h_constraints[row][col - 1]
                    if c == 1 and not (buf[col - 1] < v):
                        continue
                    if c == -1 and not (buf[col - 1] > v):
                        continue
                buf[col] = v
                yield from build(col + 1, used | {v})
                buf[col] = 0

        yield from build(0, set())
