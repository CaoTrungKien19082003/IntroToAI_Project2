"""
futoshiki.py - Core Futoshiki puzzle representation.

Handles parsing, validation, constraint checking, and display.
FOL Vocabulary:
  Val(i, j, v)     -> cell (i,j) is assigned value v
  Given(i, j, v)   -> cell (i,j) has pre-filled clue v
  LessH(i, j)      -> "<" between (i,j) and (i,j+1)
  GreaterH(i, j)   -> ">" between (i,j) and (i,j+1)
  LessV(i, j)      -> "<" between (i,j) and (i+1,j)
  GreaterV(i, j)   -> ">" between (i,j) and (i+1,j)
"""

from typing import List, Optional, Tuple
import copy


class FutoshikiPuzzle:
    """
    Represents a Futoshiki puzzle instance.

    Grid uses 0-based indexing internally; FOL predicates use 1-based.

    Attributes:
        n              : Grid size (N x N)
        grid           : N x N list; 0=empty, 1..N=given value
        h_constraints  : N x (N-1) list;  1 = '<' (left < right),
                         -1 = '>' (left > right), 0 = none
        v_constraints  : (N-1) x N list;  1 = '<' (top < bottom),
                         -1 = '>' (top > bottom), 0 = none
    """

    def __init__(
        self,
        n: int,
        grid: List[List[int]],
        h_constraints: List[List[int]],
        v_constraints: List[List[int]],
    ):
        self.n = n
        self.grid = [row[:] for row in grid]
        self.h_constraints = [row[:] for row in h_constraints]
        self.v_constraints = [row[:] for row in v_constraints]

    # ------------------------------------------------------------------
    # Parsing
    # ------------------------------------------------------------------

    @classmethod
    def from_file(cls, filepath: str) -> "FutoshikiPuzzle":
        """Parse a puzzle from an input text file."""
        with open(filepath, "r") as f:
            lines = [
                l.strip()
                for l in f
                if l.strip() and not l.strip().startswith("#")
            ]

        idx = 0
        n = int(lines[idx]); idx += 1

        grid = []
        for _ in range(n):
            grid.append(list(map(int, lines[idx].split(",")))); idx += 1

        h_constraints = []
        for _ in range(n):
            h_constraints.append(list(map(int, lines[idx].split(",")))); idx += 1

        v_constraints = []
        for _ in range(n - 1):
            v_constraints.append(list(map(int, lines[idx].split(",")))); idx += 1

        return cls(n, grid, h_constraints, v_constraints)

    # ------------------------------------------------------------------
    # FOL fact accessors (1-based, matching FOL predicates)
    # ------------------------------------------------------------------

    def given_facts(self) -> List[Tuple[int, int, int]]:
        """Return list of (i, j, v) tuples for Given(i, j, v) facts (1-based)."""
        facts = []
        for i in range(self.n):
            for j in range(self.n):
                if self.grid[i][j] != 0:
                    facts.append((i + 1, j + 1, self.grid[i][j]))
        return facts

    def less_h_facts(self) -> List[Tuple[int, int]]:
        """Return (i, j) pairs for LessH(i, j) (1-based)."""
        facts = []
        for i in range(self.n):
            for j in range(self.n - 1):
                if self.h_constraints[i][j] == 1:
                    facts.append((i + 1, j + 1))
        return facts

    def greater_h_facts(self) -> List[Tuple[int, int]]:
        """Return (i, j) pairs for GreaterH(i, j) (1-based)."""
        facts = []
        for i in range(self.n):
            for j in range(self.n - 1):
                if self.h_constraints[i][j] == -1:
                    facts.append((i + 1, j + 1))
        return facts

    def less_v_facts(self) -> List[Tuple[int, int]]:
        """Return (i, j) pairs for LessV(i, j) (1-based)."""
        facts = []
        for i in range(self.n - 1):
            for j in range(self.n):
                if self.v_constraints[i][j] == 1:
                    facts.append((i + 1, j + 1))
        return facts

    def greater_v_facts(self) -> List[Tuple[int, int]]:
        """Return (i, j) pairs for GreaterV(i, j) (1-based)."""
        facts = []
        for i in range(self.n - 1):
            for j in range(self.n):
                if self.v_constraints[i][j] == -1:
                    facts.append((i + 1, j + 1))
        return facts

    # ------------------------------------------------------------------
    # Constraint checking (0-based)
    # ------------------------------------------------------------------

    def is_valid(self, grid: List[List[int]]) -> bool:
        """
        Check whether a *complete* grid satisfies all Futoshiki rules.

        Checks:
          A1/A2 + A3: each row is a permutation of 1..N
          A6       : each column is a permutation of 1..N
          A4/A7    : all inequality constraints hold
          A5       : given clues are respected
        """
        n = self.n
        vals = set(range(1, n + 1))

        for i in range(n):
            if set(grid[i]) != vals:
                return False

        for j in range(n):
            if {grid[i][j] for i in range(n)} != vals:
                return False

        for i in range(n):
            for j in range(n):
                if self.grid[i][j] != 0 and grid[i][j] != self.grid[i][j]:
                    return False

        for i in range(n):
            for j in range(n - 1):
                c = self.h_constraints[i][j]
                if c == 1 and not (grid[i][j] < grid[i][j + 1]):
                    return False
                if c == -1 and not (grid[i][j] > grid[i][j + 1]):
                    return False

        for i in range(n - 1):
            for j in range(n):
                c = self.v_constraints[i][j]
                if c == 1 and not (grid[i][j] < grid[i + 1][j]):
                    return False
                if c == -1 and not (grid[i][j] > grid[i + 1][j]):
                    return False

        return True

    def is_consistent(
        self, grid: List[List[int]], row: int, col: int, val: int
    ) -> bool:
        """
        Check whether placing val at (row, col) is consistent with the
        current partial assignment (0-based).

        Applies:
          A2/A3 : row uniqueness
          A6    : column uniqueness
          A4/A7 : horizontal and vertical inequality constraints
        """
        n = self.n

        # Row uniqueness (A3)
        for j in range(n):
            if j != col and grid[row][j] == val:
                return False

        # Column uniqueness (A6)
        for i in range(n):
            if i != row and grid[i][col] == val:
                return False

        # Horizontal: left neighbour
        if col > 0 and grid[row][col - 1] != 0:
            c = self.h_constraints[row][col - 1]
            if c == 1 and not (grid[row][col - 1] < val):
                return False
            if c == -1 and not (grid[row][col - 1] > val):
                return False

        # Horizontal: right neighbour
        if col < n - 1 and grid[row][col + 1] != 0:
            c = self.h_constraints[row][col]
            if c == 1 and not (val < grid[row][col + 1]):
                return False
            if c == -1 and not (val > grid[row][col + 1]):
                return False

        # Vertical: top neighbour
        if row > 0 and grid[row - 1][col] != 0:
            c = self.v_constraints[row - 1][col]
            if c == 1 and not (grid[row - 1][col] < val):
                return False
            if c == -1 and not (grid[row - 1][col] > val):
                return False

        # Vertical: bottom neighbour
        if row < n - 1 and grid[row + 1][col] != 0:
            c = self.v_constraints[row][col]
            if c == 1 and not (val < grid[row + 1][col]):
                return False
            if c == -1 and not (val > grid[row + 1][col]):
                return False

        return True

    def h_constraint_between(self, i: int, j: int) -> int:
        """Return horizontal constraint between col j and j+1 in row i (0-based)."""
        return self.h_constraints[i][j] if j < self.n - 1 else 0

    def v_constraint_between(self, i: int, j: int) -> int:
        """Return vertical constraint between row i and i+1 in col j (0-based)."""
        return self.v_constraints[i][j] if i < self.n - 1 else 0

    # ------------------------------------------------------------------
    # Display & I/O
    # ------------------------------------------------------------------

    def format_solution(self, grid: Optional[List[List[int]]] = None) -> str:
        """
        Build a human-readable string of the puzzle/solution.

        Horizontal inequality symbols appear between column values.
        Vertical inequality symbols appear on their own line:
          '^' means top < bottom (LessV)
          'v' means top > bottom (GreaterV)
        """
        if grid is None:
            grid = self.grid
        n = self.n
        lines = []

        for i in range(n):
            row_parts = []
            for j in range(n):
                row_parts.append(str(grid[i][j]) if grid[i][j] != 0 else ".")
                if j < n - 1:
                    c = self.h_constraints[i][j]
                    row_parts.append("<" if c == 1 else (">" if c == -1 else " "))
            lines.append(" ".join(row_parts))

            if i < n - 1:
                vc_parts = []
                for j in range(n):
                    c = self.v_constraints[i][j]
                    vc_parts.append("^" if c == 1 else ("v" if c == -1 else " "))
                    if j < n - 1:
                        vc_parts.append(" ")
                lines.append(" ".join(vc_parts))

        return "\n".join(lines)

    def display(self, grid: Optional[List[List[int]]] = None) -> str:
        """Print and return the formatted puzzle/solution string."""
        result = self.format_solution(grid)
        print(result)
        return result

    def save_solution(self, grid: List[List[int]], filepath: str):
        """Write the formatted solution to a file."""
        with open(filepath, "w") as f:
            f.write(self.format_solution(grid) + "\n")

    def copy_grid(self) -> List[List[int]]:
        """Return a deep copy of the initial grid."""
        return [row[:] for row in self.grid]

    def __repr__(self) -> str:
        return f"FutoshikiPuzzle(n={self.n})"
