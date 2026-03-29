"""
forward_chaining.py - FOL Forward Chaining Solver for Futoshiki.

Implements forward chaining (FC) by applying Modus Ponens to the grounded
FOL axioms.  The solver maintains a domain D[i][j] ⊆ {1..N} for each cell,
representing the set of values still consistent with known facts.

FOL rules applied each iteration:
  R1 (from A2+A5): Val(i,j,v) known  ⇒  ¬Val(i,j,v') for all v'≠v
  R2 (from A3)   : Val(i,j,v) known  ⇒  ¬Val(i,j',v) for all j'≠j
  R3 (from A6)   : Val(i,j,v) known  ⇒  ¬Val(i',j,v) for all i'≠i
  R4 (from A1)   : |D[i][j]|=1       ⇒  Val(i,j, that value)
  R5 (from A4)   : LessH(i,j)∧Val(i,j,v1) ⇒ ¬Val(i,j+1,v2) for v2≤v1
  R6 (from A4')  : GreaterH(i,j)∧Val(i,j,v1) ⇒ ¬Val(i,j+1,v2) for v2≥v1
  R7/R8          : symmetric vertical versions of R5/R6
  R9 (hidden single in row): if v appears in only one domain in row i ⇒ Val(i,j,v)
  R10            : same for column

When pure propagation reaches a fixpoint without a complete solution,
the solver falls back to a propagation-guided backtracking search
(FC + backtracking), which is still driven by forward chaining at each node.
"""

from typing import List, Optional, Set, Tuple
import copy
from futoshiki import FutoshikiPuzzle


class ForwardChainingSolver:
    """Forward-chaining Futoshiki solver."""

    def __init__(self, puzzle: FutoshikiPuzzle):
        self.puzzle = puzzle
        self.n = puzzle.n
        self.inferences = 0    # number of new Val facts derived
        self.iterations = 0    # number of FC fixpoint iterations

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def solve(self) -> Optional[List[List[int]]]:
        """
        Attempt to solve the puzzle using forward chaining.
        Returns the completed grid, or None if unsolvable.
        """
        domains = self._init_domains()

        # Phase 1: pure forward chaining propagation
        ok = self._fc_propagate(domains)
        if not ok:
            return None

        # Phase 2: if not fully determined, combine FC with backtracking
        if self._is_complete(domains):
            return self._extract_grid(domains)
        return self._fc_backtrack(domains)

    def get_stats(self) -> dict:
        return {
            "inferences": self.inferences,
            "iterations": self.iterations,
        }

    # ------------------------------------------------------------------
    # Domain initialisation
    # ------------------------------------------------------------------

    def _init_domains(self) -> List[List[Set[int]]]:
        """
        Create initial domain for each cell.
        Given cells have singleton domains (Axiom A5).
        Empty cells start with {1..N}.
        """
        n = self.n
        domains: List[List[Set[int]]] = [
            [set(range(1, n + 1)) for _ in range(n)] for _ in range(n)
        ]
        for i in range(n):
            for j in range(n):
                v = self.puzzle.grid[i][j]
                if v != 0:
                    domains[i][j] = {v}
        return domains

    # ------------------------------------------------------------------
    # Core forward chaining
    # ------------------------------------------------------------------

    def _fc_propagate(self, domains: List[List[Set[int]]]) -> bool:
        """
        Apply all forward-chaining rules until fixpoint.
        Returns False if a contradiction (empty domain) is detected.
        """
        n = self.n
        changed = True
        while changed:
            changed = False
            self.iterations += 1

            # R1/R2/R3: singleton propagation
            for i in range(n):
                for j in range(n):
                    if len(domains[i][j]) == 1:
                        v = next(iter(domains[i][j]))
                        # Remove v from row (R2)
                        for jj in range(n):
                            if jj != j and v in domains[i][jj]:
                                domains[i][jj].discard(v)
                                changed = True
                                self.inferences += 1
                        # Remove v from column (R3)
                        for ii in range(n):
                            if ii != i and v in domains[ii][j]:
                                domains[ii][j].discard(v)
                                changed = True
                                self.inferences += 1

            # R9: hidden single in row
            for i in range(n):
                for v in range(1, n + 1):
                    positions = [j for j in range(n) if v in domains[i][j]]
                    if len(positions) == 1:
                        j = positions[0]
                        if len(domains[i][j]) > 1:
                            domains[i][j] = {v}
                            changed = True
                            self.inferences += 1

            # R10: hidden single in column
            for j in range(n):
                for v in range(1, n + 1):
                    positions = [i for i in range(n) if v in domains[i][j]]
                    if len(positions) == 1:
                        i = positions[0]
                        if len(domains[i][j]) > 1:
                            domains[i][j] = {v}
                            changed = True
                            self.inferences += 1

            # R5/R6: horizontal inequality propagation
            for i in range(n):
                for j in range(n - 1):
                    c = self.puzzle.h_constraints[i][j]
                    if not domains[i][j] or not domains[i][j + 1]:
                        continue
                    if c == 1:  # left < right
                        max_right = max(domains[i][j + 1])
                        min_left  = min(domains[i][j])
                        new_left  = {v for v in domains[i][j]     if v < max_right}
                        new_right = {v for v in domains[i][j + 1] if v > min_left}
                        if new_left != domains[i][j]:
                            domains[i][j] = new_left
                            changed = True
                            self.inferences += 1
                        if new_right != domains[i][j + 1]:
                            domains[i][j + 1] = new_right
                            changed = True
                            self.inferences += 1
                    elif c == -1:  # left > right
                        min_right = min(domains[i][j + 1])
                        max_left  = max(domains[i][j])
                        new_left  = {v for v in domains[i][j]     if v > min_right}
                        new_right = {v for v in domains[i][j + 1] if v < max_left}
                        if new_left != domains[i][j]:
                            domains[i][j] = new_left
                            changed = True
                            self.inferences += 1
                        if new_right != domains[i][j + 1]:
                            domains[i][j + 1] = new_right
                            changed = True
                            self.inferences += 1

            # R7/R8: vertical inequality propagation
            for i in range(n - 1):
                for j in range(n):
                    c = self.puzzle.v_constraints[i][j]
                    if not domains[i][j] or not domains[i + 1][j]:
                        continue
                    if c == 1:  # top < bottom
                        max_bot = max(domains[i + 1][j])
                        min_top = min(domains[i][j])
                        new_top = {v for v in domains[i][j]     if v < max_bot}
                        new_bot = {v for v in domains[i + 1][j] if v > min_top}
                        if new_top != domains[i][j]:
                            domains[i][j] = new_top
                            changed = True
                            self.inferences += 1
                        if new_bot != domains[i + 1][j]:
                            domains[i + 1][j] = new_bot
                            changed = True
                            self.inferences += 1
                    elif c == -1:  # top > bottom
                        min_bot = min(domains[i + 1][j])
                        max_top = max(domains[i][j])
                        new_top = {v for v in domains[i][j]     if v > min_bot}
                        new_bot = {v for v in domains[i + 1][j] if v < max_top}
                        if new_top != domains[i][j]:
                            domains[i][j] = new_top
                            changed = True
                            self.inferences += 1
                        if new_bot != domains[i + 1][j]:
                            domains[i + 1][j] = new_bot
                            changed = True
                            self.inferences += 1

            # Contradiction check
            for i in range(n):
                for j in range(n):
                    if len(domains[i][j]) == 0:
                        return False

        return True

    # ------------------------------------------------------------------
    # FC-guided backtracking (for puzzles not solved by propagation alone)
    # ------------------------------------------------------------------

    def _fc_backtrack(
        self, domains: List[List[Set[int]]]
    ) -> Optional[List[List[int]]]:
        """
        Backtracking search where each candidate assignment is followed by
        a full round of FC propagation before recursing.
        Uses MRV (minimum remaining values) to choose the next cell.
        """
        cell = self._select_mrv(domains)
        if cell is None:
            grid = self._extract_grid(domains)
            return grid if self.puzzle.is_valid(grid) else None

        i, j = cell
        for v in sorted(domains[i][j]):
            new_domains = self._copy_domains(domains)
            new_domains[i][j] = {v}
            self.inferences += 1

            ok = self._fc_propagate(new_domains)
            if not ok:
                continue

            result = (
                self._extract_grid(new_domains)
                if self._is_complete(new_domains)
                else self._fc_backtrack(new_domains)
            )
            if result is not None:
                return result

        return None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _select_mrv(
        self, domains: List[List[Set[int]]]
    ) -> Optional[Tuple[int, int]]:
        """Select the unassigned cell with the fewest remaining values (MRV)."""
        best = None
        best_size = self.n + 1
        for i in range(self.n):
            for j in range(self.n):
                size = len(domains[i][j])
                if size > 1 and size < best_size:
                    best_size = size
                    best = (i, j)
        return best

    def _is_complete(self, domains: List[List[Set[int]]]) -> bool:
        return all(len(domains[i][j]) == 1 for i in range(self.n) for j in range(self.n))

    def _extract_grid(self, domains: List[List[Set[int]]]) -> List[List[int]]:
        return [[next(iter(domains[i][j])) if domains[i][j] else 0
                 for j in range(self.n)] for i in range(self.n)]

    def _copy_domains(self, domains: List[List[Set[int]]]) -> List[List[Set[int]]]:
        return [
            [set(domains[i][j]) for j in range(self.n)]
            for i in range(self.n)
        ]
