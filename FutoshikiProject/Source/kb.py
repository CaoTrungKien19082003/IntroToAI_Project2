"""
kb.py - First-Order Logic Knowledge Base for Futoshiki.

Automatically grounds FOL axioms over the domain {1, ..., N} and
converts them to Conjunctive Normal Form (CNF) clauses.

FOL Axioms implemented:
  A1  : ∀i ∀j ∃v  Val(i,j,v)                        (at-least-one value)
  A2  : ∀i ∀j ∀v1 ∀v2  Val(i,j,v1)∧Val(i,j,v2) ⇒ v1=v2  (at-most-one value)
  A3  : ∀i ∀j1≠j2 ∀v  Val(i,j1,v)∧Val(i,j2,v) ⇒ ⊥   (row uniqueness)
  A6  : ∀j ∀i1≠i2 ∀v  Val(i1,j,v)∧Val(i2,j,v) ⇒ ⊥   (column uniqueness)
  A5  : ∀i ∀j ∀v  Given(i,j,v) ⇒ Val(i,j,v)          (given clues)
  A4  : LessH(i,j)∧Val(i,j,v1)∧Val(i,j+1,v2) ⇒ Less(v1,v2)
  A4' : GreaterH(i,j)∧Val(i,j,v1)∧Val(i,j+1,v2) ⇒ Less(v2,v1)
  A7  : LessV(i,j)∧Val(i,j,v1)∧Val(i+1,j,v2) ⇒ Less(v1,v2)
  A7' : GreaterV(i,j)∧Val(i,j,v1)∧Val(i+1,j,v2) ⇒ Less(v2,v1)
  A8  : ∀i ∀j ∀v  Val(i,j,v) ⇒ 1≤v≤N                 (domain bounds)

CNF encoding:
  Each propositional atom P(i,j,v) is assigned a unique integer.
  Positive literal = variable index; negative literal = its negation.
  A clause is a list of literals (at least one must be true).
"""

from typing import Dict, List, Tuple
from futoshiki import FutoshikiPuzzle


class KnowledgeBase:
    """
    Grounds the Futoshiki FOL axioms and stores them as CNF clauses.

    Usage:
        kb = KnowledgeBase(puzzle)
        clauses = kb.generate()
        kb.print_stats()
    """

    def __init__(self, puzzle: FutoshikiPuzzle):
        self.puzzle = puzzle
        self.n = puzzle.n
        self._var_map: Dict[Tuple[int, int, int], int] = {}
        self._next_var: int = 1
        self.clauses: List[List[int]] = []
        self.axiom_counts: Dict[str, int] = {}

    # ------------------------------------------------------------------
    # Variable management
    # ------------------------------------------------------------------

    def var(self, i: int, j: int, v: int) -> int:
        """
        Return the propositional variable index for Val(i, j, v).
        Indices are 1-based (for SAT-solver compatibility).
        i, j, v are 1-based.
        """
        key = (i, j, v)
        if key not in self._var_map:
            self._var_map[key] = self._next_var
            self._next_var += 1
        return self._var_map[key]

    def decode_var(self, idx: int) -> Tuple[int, int, int]:
        """Return (i, j, v) for a propositional variable index."""
        for (i, j, v), vid in self._var_map.items():
            if vid == idx:
                return i, j, v
        raise KeyError(f"Variable {idx} not found")

    # ------------------------------------------------------------------
    # CNF clause generators (one method per axiom)
    # ------------------------------------------------------------------

    def _add_a1(self):
        """
        A1 — Every cell has at least one value:
          ∀i ∀j  ∃v  Val(i,j,v)
        CNF: [Val(i,j,1) ∨ Val(i,j,2) ∨ … ∨ Val(i,j,N)]  for each (i,j)
        """
        n = self.n
        count = 0
        for i in range(1, n + 1):
            for j in range(1, n + 1):
                clause = [self.var(i, j, v) for v in range(1, n + 1)]
                self.clauses.append(clause)
                count += 1
        self.axiom_counts["A1"] = count

    def _add_a2(self):
        """
        A2 — Every cell has at most one value:
          ∀i ∀j ∀v1 ∀v2  Val(i,j,v1) ∧ Val(i,j,v2) ⇒ v1=v2
        CNF (pairwise): [¬Val(i,j,v1) ∨ ¬Val(i,j,v2)]  for all v1 < v2
        """
        n = self.n
        count = 0
        for i in range(1, n + 1):
            for j in range(1, n + 1):
                for v1 in range(1, n + 1):
                    for v2 in range(v1 + 1, n + 1):
                        self.clauses.append([-self.var(i, j, v1), -self.var(i, j, v2)])
                        count += 1
        self.axiom_counts["A2"] = count

    def _add_a3(self):
        """
        A3 — Row uniqueness:
          ∀i ∀j1≠j2 ∀v  Val(i,j1,v) ∧ Val(i,j2,v) ⇒ ⊥
        CNF: [¬Val(i,j1,v) ∨ ¬Val(i,j2,v)]  for j1 < j2
        """
        n = self.n
        count = 0
        for i in range(1, n + 1):
            for v in range(1, n + 1):
                for j1 in range(1, n + 1):
                    for j2 in range(j1 + 1, n + 1):
                        self.clauses.append([-self.var(i, j1, v), -self.var(i, j2, v)])
                        count += 1
        self.axiom_counts["A3"] = count

    def _add_a6(self):
        """
        A6 — Column uniqueness:
          ∀j ∀i1≠i2 ∀v  Val(i1,j,v) ∧ Val(i2,j,v) ⇒ ⊥
        CNF: [¬Val(i1,j,v) ∨ ¬Val(i2,j,v)]  for i1 < i2
        """
        n = self.n
        count = 0
        for j in range(1, n + 1):
            for v in range(1, n + 1):
                for i1 in range(1, n + 1):
                    for i2 in range(i1 + 1, n + 1):
                        self.clauses.append([-self.var(i1, j, v), -self.var(i2, j, v)])
                        count += 1
        self.axiom_counts["A6"] = count

    def _add_a5(self):
        """
        A5 — Given clues are enforced:
          ∀i ∀j ∀v  Given(i,j,v) ⇒ Val(i,j,v)
        CNF: [Val(i,j,v)]  for each Given(i,j,v) fact
        """
        count = 0
        for i, j, v in self.puzzle.given_facts():
            self.clauses.append([self.var(i, j, v)])
            count += 1
        self.axiom_counts["A5"] = count

    def _add_a4(self):
        """
        A4 — Horizontal less-than constraint:
          LessH(i,j) ∧ Val(i,j,v1) ∧ Val(i,j+1,v2) ⇒ Less(v1,v2)
        Since Less(v1,v2) ≡ v1<v2, violation when v1 >= v2.
        CNF: [¬Val(i,j,v1) ∨ ¬Val(i,j+1,v2)]  for each LessH(i,j), v1>=v2

        A4' — Horizontal greater-than constraint:
          GreaterH(i,j) ∧ Val(i,j,v1) ∧ Val(i,j+1,v2) ⇒ Less(v2,v1)
        CNF: [¬Val(i,j,v1) ∨ ¬Val(i,j+1,v2)]  for each GreaterH(i,j), v1<=v2
        """
        n = self.n
        count = 0
        for i, j in self.puzzle.less_h_facts():       # LessH: left < right
            for v1 in range(1, n + 1):
                for v2 in range(1, n + 1):
                    if v1 >= v2:                       # violation condition
                        self.clauses.append([-self.var(i, j, v1), -self.var(i, j + 1, v2)])
                        count += 1
        for i, j in self.puzzle.greater_h_facts():    # GreaterH: left > right
            for v1 in range(1, n + 1):
                for v2 in range(1, n + 1):
                    if v1 <= v2:
                        self.clauses.append([-self.var(i, j, v1), -self.var(i, j + 1, v2)])
                        count += 1
        self.axiom_counts["A4"] = count

    def _add_a7(self):
        """
        A7 — Vertical less-than constraint:
          LessV(i,j) ∧ Val(i,j,v1) ∧ Val(i+1,j,v2) ⇒ Less(v1,v2)
        CNF: [¬Val(i,j,v1) ∨ ¬Val(i+1,j,v2)]  for v1>=v2

        A7' — Vertical greater-than constraint: analogous.
        """
        n = self.n
        count = 0
        for i, j in self.puzzle.less_v_facts():
            for v1 in range(1, n + 1):
                for v2 in range(1, n + 1):
                    if v1 >= v2:
                        self.clauses.append([-self.var(i, j, v1), -self.var(i + 1, j, v2)])
                        count += 1
        for i, j in self.puzzle.greater_v_facts():
            for v1 in range(1, n + 1):
                for v2 in range(1, n + 1):
                    if v1 <= v2:
                        self.clauses.append([-self.var(i, j, v1), -self.var(i + 1, j, v2)])
                        count += 1
        self.axiom_counts["A7"] = count

    def _add_a8(self):
        """
        A8 — Domain bounds (values must be in 1..N):
        Already enforced implicitly because we only create variables for v in 1..N.
        We add explicit negations for out-of-range values = 0 extra clauses needed.
        This axiom is captured by A1 (which only allows 1..N).
        """
        self.axiom_counts["A8"] = 0  # Implicit

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(self) -> List[List[int]]:
        """
        Generate the full ground CNF knowledge base.
        Returns the list of clauses (each clause is a list of literals).
        """
        self.clauses = []
        self._var_map = {}
        self._next_var = 1
        self.axiom_counts = {}

        self._add_a1()   # At least one value
        self._add_a2()   # At most one value
        self._add_a3()   # Row uniqueness
        self._add_a6()   # Column uniqueness
        self._add_a5()   # Given clues
        self._add_a4()   # Horizontal inequalities
        self._add_a7()   # Vertical inequalities
        self._add_a8()   # Domain bounds (implicit)

        return self.clauses

    def print_stats(self):
        """Print a summary of the generated knowledge base."""
        print(f"\n{'='*50}")
        print(f"  Knowledge Base Statistics (N={self.n})")
        print(f"{'='*50}")
        print(f"  Propositional variables : {self._next_var - 1}")
        print(f"  Total CNF clauses       : {len(self.clauses)}")
        print(f"  Clause breakdown by axiom:")
        for ax, cnt in self.axiom_counts.items():
            print(f"    {ax}: {cnt} clauses")
        print(f"{'='*50}\n")

    def print_clauses(self, max_clauses: int = 20):
        """Print the first max_clauses clauses in human-readable form."""
        print(f"\nFirst {min(max_clauses, len(self.clauses))} clauses:")
        for clause in self.clauses[:max_clauses]:
            literals = []
            for lit in clause:
                sign = "" if lit > 0 else "¬"
                i, j, v = self.decode_var(abs(lit))
                literals.append(f"{sign}Val({i},{j},{v})")
            print("  [" + " ∨ ".join(literals) + "]")

    def extract_solution(self, assignment: Dict[int, bool]) -> List[List[int]]:
        """
        Convert a SAT assignment (var_id -> True/False) back to a grid.
        Returns None if the assignment is incomplete.
        """
        n = self.n
        grid = [[0] * n for _ in range(n)]
        for (i, j, v), vid in self._var_map.items():
            if assignment.get(vid, False):
                grid[i - 1][j - 1] = v
        return grid
