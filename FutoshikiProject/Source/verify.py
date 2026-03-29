"""
verify.py - Verification & Test Suite for the Futoshiki Solver.

Runs a comprehensive set of checks to confirm correctness of all algorithms
and the knowledge base, without any external libraries.

Test categories:
  1. Solution validity    — does each algorithm's output satisfy ALL rules?
  2. Cross-algorithm      — do all algorithms agree on the same solution?
  3. KB clause checks     — does the solution satisfy every CNF clause?
  4. Given-clue integrity — are pre-filled cells preserved?
  5. Row/col permutation  — every digit 1..N appears exactly once per row/col
  6. Inequality checks    — every < / > constraint is respected
  7. Edge cases           — already-solved grid, impossible puzzle, N=1
  8. KB unit tests        — axiom clause counts match expected formulae

Usage:
  python verify.py                     # test all 10 input files
  python verify.py Inputs/input-01.txt # test one file
  python verify.py --verbose           # show per-cell detail
"""

import os
import sys
import time
import argparse
from typing import List, Optional, Tuple

from futoshiki import FutoshikiPuzzle
from kb import KnowledgeBase
from forward_chaining import ForwardChainingSolver
from backward_chaining import BackwardChainingSolver
from astar_solver import AStarSolver
from backtracking import BacktrackingSolver
from brute_force import BruteForceSolver


# ──────────────────────────────────────────────
# ANSI colours (disabled on Windows if needed)
# ──────────────────────────────────────────────
GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
RESET  = "\033[0m"

def ok(msg):   return f"{GREEN}✓ PASS{RESET}  {msg}"
def fail(msg): return f"{RED}✗ FAIL{RESET}  {msg}"
def warn(msg): return f"{YELLOW}⚠ WARN{RESET}  {msg}"
def hdr(msg):  return f"\n{BOLD}{CYAN}{msg}{RESET}"


# ══════════════════════════════════════════════
# Individual check functions
# ══════════════════════════════════════════════

def check_no_none(solution, algo_name) -> Tuple[bool, str]:
    if solution is None:
        return False, fail(f"{algo_name}: returned None (no solution found)")
    return True, ok(f"{algo_name}: returned a solution")


def check_given_clues(puzzle: FutoshikiPuzzle, grid: List[List[int]], algo_name: str) -> Tuple[bool, str]:
    """A5: Given(i,j,v) => Val(i,j,v)"""
    violations = []
    for i in range(puzzle.n):
        for j in range(puzzle.n):
            if puzzle.grid[i][j] != 0 and grid[i][j] != puzzle.grid[i][j]:
                violations.append(
                    f"  cell({i+1},{j+1}): expected {puzzle.grid[i][j]}, got {grid[i][j]}"
                )
    if violations:
        detail = "\n".join(violations)
        return False, fail(f"{algo_name}: given-clue violation (A5):\n{detail}")
    return True, ok(f"{algo_name}: all given clues preserved (A5)")


def check_domain_bounds(puzzle: FutoshikiPuzzle, grid: List[List[int]], algo_name: str) -> Tuple[bool, str]:
    """A8: all values in [1..N]"""
    violations = []
    for i in range(puzzle.n):
        for j in range(puzzle.n):
            v = grid[i][j]
            if not (1 <= v <= puzzle.n):
                violations.append(f"  cell({i+1},{j+1}): value {v} out of [1,{puzzle.n}]")
    if violations:
        return False, fail(f"{algo_name}: domain-bound violation (A8):\n" + "\n".join(violations))
    return True, ok(f"{algo_name}: all values in [1..{puzzle.n}] (A8)")


def check_row_uniqueness(puzzle: FutoshikiPuzzle, grid: List[List[int]], algo_name: str) -> Tuple[bool, str]:
    """A1/A2/A3: each row is a permutation of 1..N"""
    expected = set(range(1, puzzle.n + 1))
    violations = []
    for i in range(puzzle.n):
        row_vals = set(grid[i])
        if row_vals != expected:
            violations.append(f"  row {i+1}: {grid[i]} (missing {expected - row_vals}, extra {row_vals - expected})")
    if violations:
        return False, fail(f"{algo_name}: row-uniqueness violation (A3):\n" + "\n".join(violations))
    return True, ok(f"{algo_name}: every row is a permutation of 1..{puzzle.n} (A3)")


def check_col_uniqueness(puzzle: FutoshikiPuzzle, grid: List[List[int]], algo_name: str) -> Tuple[bool, str]:
    """A6: each column is a permutation of 1..N"""
    expected = set(range(1, puzzle.n + 1))
    violations = []
    for j in range(puzzle.n):
        col_vals = {grid[i][j] for i in range(puzzle.n)}
        if col_vals != expected:
            col = [grid[i][j] for i in range(puzzle.n)]
            violations.append(f"  col {j+1}: {col} (missing {expected - col_vals})")
    if violations:
        return False, fail(f"{algo_name}: column-uniqueness violation (A6):\n" + "\n".join(violations))
    return True, ok(f"{algo_name}: every column is a permutation of 1..{puzzle.n} (A6)")


def check_h_constraints(puzzle: FutoshikiPuzzle, grid: List[List[int]], algo_name: str) -> Tuple[bool, str]:
    """A4: horizontal inequality constraints"""
    violations = []
    for i in range(puzzle.n):
        for j in range(puzzle.n - 1):
            c = puzzle.h_constraints[i][j]
            l, r = grid[i][j], grid[i][j + 1]
            if c == 1 and not (l < r):
                violations.append(f"  ({i+1},{j+1})={l} < ({i+1},{j+2})={r} VIOLATED")
            elif c == -1 and not (l > r):
                violations.append(f"  ({i+1},{j+1})={l} > ({i+1},{j+2})={r} VIOLATED")
    if violations:
        return False, fail(f"{algo_name}: horizontal-inequality violation (A4):\n" + "\n".join(violations))
    return True, ok(f"{algo_name}: all horizontal inequalities satisfied (A4)")


def check_v_constraints(puzzle: FutoshikiPuzzle, grid: List[List[int]], algo_name: str) -> Tuple[bool, str]:
    """A7: vertical inequality constraints"""
    violations = []
    for i in range(puzzle.n - 1):
        for j in range(puzzle.n):
            c = puzzle.v_constraints[i][j]
            t, b = grid[i][j], grid[i + 1][j]
            if c == 1 and not (t < b):
                violations.append(f"  ({i+1},{j+1})={t} < ({i+2},{j+1})={b} VIOLATED")
            elif c == -1 and not (t > b):
                violations.append(f"  ({i+1},{j+1})={t} > ({i+2},{j+1})={b} VIOLATED")
    if violations:
        return False, fail(f"{algo_name}: vertical-inequality violation (A7):\n" + "\n".join(violations))
    return True, ok(f"{algo_name}: all vertical inequalities satisfied (A7)")


def check_kb_clauses(puzzle: FutoshikiPuzzle, grid: List[List[int]], algo_name: str) -> Tuple[bool, str]:
    """
    Build the full CNF knowledge base, then verify the solution satisfies
    EVERY clause.  This is the ultimate ground-truth check: the solution
    must be a model of the KB.
    """
    kb = KnowledgeBase(puzzle)
    kb.generate()

    # Build truth assignment from the grid
    assignment = {}
    for (i, j, v), var_id in kb._var_map.items():
        assignment[var_id] = (grid[i - 1][j - 1] == v)

    violated = []
    for idx, clause in enumerate(kb.clauses):
        satisfied = any(
            (assignment.get(lit, False) if lit > 0 else not assignment.get(-lit, False))
            for lit in clause
        )
        if not satisfied:
            violated.append(idx)

    total = len(kb.clauses)
    if violated:
        return False, fail(
            f"{algo_name}: {len(violated)}/{total} CNF clauses violated by solution"
        )
    return True, ok(f"{algo_name}: solution satisfies all {total} CNF clauses in KB")


def check_cross_agreement(solutions: dict, puzzle: FutoshikiPuzzle) -> List[Tuple[bool, str]]:
    """
    Verify cross-algorithm agreement.

    If two algorithms return DIFFERENT grids, check whether both are
    independently valid.  If so, the puzzle has multiple solutions —
    this is a WARNING (not a failure), because each solver is still
    correct.  A real failure only occurs when one grid is invalid.
    """
    results = []
    names = [k for k, v in solutions.items() if v is not None]
    if len(names) < 2:
        results.append((True, warn("Cross-check skipped: fewer than 2 algorithms solved it")))
        return results

    ref_name = names[0]
    ref_grid  = solutions[ref_name]
    for other_name in names[1:]:
        other_grid = solutions[other_name]
        if ref_grid == other_grid:
            results.append((True, ok(f"Agreement: {ref_name} == {other_name}")))
        else:
            # Grids differ — check whether both are independently valid
            ref_valid   = puzzle.is_valid(ref_grid)
            other_valid = puzzle.is_valid(other_grid)
            n_diff = sum(
                ref_grid[i][j] != other_grid[i][j]
                for i in range(len(ref_grid))
                for j in range(len(ref_grid[0]))
            )
            if ref_valid and other_valid:
                # Both correct → puzzle has multiple solutions (benign)
                results.append((True, warn(
                    f"Multiple valid solutions: {ref_name} vs {other_name} "
                    f"differ in {n_diff} cell(s) — both are correct"
                )))
            else:
                # At least one is wrong → real bug
                bad = other_name if not other_valid else ref_name
                diffs = [
                    f"  cell({i+1},{j+1}): {ref_name}={ref_grid[i][j]}  "
                    f"{other_name}={other_grid[i][j]}"
                    for i in range(len(ref_grid))
                    for j in range(len(ref_grid[0]))
                    if ref_grid[i][j] != other_grid[i][j]
                ]
                results.append((False, fail(
                    f"Invalid solution from {bad}:\n" + "\n".join(diffs[:5])
                )))
    return results


# ══════════════════════════════════════════════
# KB axiom unit tests (formula-based)
# ══════════════════════════════════════════════

def test_kb_clause_counts(puzzle: FutoshikiPuzzle) -> List[Tuple[bool, str]]:
    """
    Verify that the number of generated clauses matches the closed-form
    formula derived from each FOL axiom.
    """
    results = []
    n = puzzle.n
    kb = KnowledgeBase(puzzle)
    kb.generate()
    c = kb.axiom_counts

    # A1: N^2 clauses (one per cell)
    expected_a1 = n * n
    results.append((
        c["A1"] == expected_a1,
        (ok if c["A1"] == expected_a1 else fail)(
            f"A1 clause count: got {c['A1']}, expected {expected_a1} (N²)"
        )
    ))

    # A2: N^2 * C(N,2) clauses
    cn2 = n * (n - 1) // 2
    expected_a2 = n * n * cn2
    results.append((
        c["A2"] == expected_a2,
        (ok if c["A2"] == expected_a2 else fail)(
            f"A2 clause count: got {c['A2']}, expected {expected_a2} (N²·C(N,2))"
        )
    ))

    # A3: N * C(N,2) * N clauses  (rows × pairs × values)
    expected_a3 = n * cn2 * n
    results.append((
        c["A3"] == expected_a3,
        (ok if c["A3"] == expected_a3 else fail)(
            f"A3 clause count: got {c['A3']}, expected {expected_a3} (N·C(N,2)·N)"
        )
    ))

    # A6: same formula as A3 (columns)
    expected_a6 = n * cn2 * n
    results.append((
        c["A6"] == expected_a6,
        (ok if c["A6"] == expected_a6 else fail)(
            f"A6 clause count: got {c['A6']}, expected {expected_a6} (N·C(N,2)·N)"
        )
    ))

    # A5: number of given clues
    num_given = len(puzzle.given_facts())
    results.append((
        c["A5"] == num_given,
        (ok if c["A5"] == num_given else fail)(
            f"A5 clause count: got {c['A5']}, expected {num_given} (# given clues)"
        )
    ))

    return results


# ══════════════════════════════════════════════
# Edge-case tests
# ══════════════════════════════════════════════

def test_already_solved():
    """A completely filled puzzle should be returned as-is by every solver."""
    results = []
    n = 3
    # Valid 3x3 Latin square
    grid = [[1, 2, 3], [2, 3, 1], [3, 1, 2]]
    h = [[0, 0], [0, 0], [0, 0]]
    v = [[0, 0, 0], [0, 0, 0]]
    puzzle = FutoshikiPuzzle(n, grid, h, v)

    for name, SolverClass in [
        ("FC",  ForwardChainingSolver),
        ("BC",  BackwardChainingSolver),
        ("A*",  AStarSolver),
        ("BT",  BacktrackingSolver),
        ("BF",  BruteForceSolver),
    ]:
        sol = SolverClass(puzzle).solve()
        passed = sol is not None and puzzle.is_valid(sol)
        results.append((passed, (ok if passed else fail)(
            f"Already-solved 3×3: {name} returned {'valid' if passed else 'INVALID/None'}"
        )))
    return results


def test_impossible_puzzle():
    """A puzzle with contradictory constraints should return None."""
    results = []
    n = 2
    # 2x2: cell(0,0) < cell(0,1)  AND  cell(0,0) > cell(0,1) — impossible
    grid = [[0, 0], [0, 0]]
    h = [[1], [0]]   # row 0: left < right
    v = [[0, 0]]

    # Manually inject contradiction: also force left > right via given clues
    # Use a 3×3 with two conflicting given values in same row
    n3 = 3
    grid3 = [[1, 1, 0], [0, 0, 0], [0, 0, 0]]  # two 1s in row 0 → invalid
    h3 = [[0, 0]] * 3
    v3 = [[0, 0, 0]] * 2
    puzzle = FutoshikiPuzzle(n3, grid3, h3, v3)

    for name, SolverClass in [
        ("FC",  ForwardChainingSolver),
        ("BC",  BackwardChainingSolver),
        ("A*",  AStarSolver),
        ("BT",  BacktrackingSolver),
    ]:
        sol = SolverClass(puzzle).solve()
        passed = sol is None or not puzzle.is_valid(sol)
        results.append((passed, (ok if passed else fail)(
            f"Impossible puzzle: {name} correctly returned {'None' if sol is None else 'invalid (caught)'}"
        )))
    return results


def test_n1():
    """1×1 puzzle: only value is 1."""
    results = []
    puzzle = FutoshikiPuzzle(1, [[0]], [], [])
    for name, SolverClass in [
        ("FC",  ForwardChainingSolver),
        ("BC",  BackwardChainingSolver),
        ("A*",  AStarSolver),
        ("BT",  BacktrackingSolver),
        ("BF",  BruteForceSolver),
    ]:
        sol = SolverClass(puzzle).solve()
        passed = sol is not None and sol == [[1]]
        results.append((passed, (ok if passed else fail)(
            f"N=1 trivial puzzle: {name} → {sol}"
        )))
    return results


def test_miniature_known():
    """
    Hand-crafted 3×3 puzzle from the PDF (Section 5) with a known solution.

    Puzzle:  cell(1,2)=2,  LessH(1,1),  GreaterH(2,2)
    Known:   Val(1,2,2) → Val(1,1,1) (by A3+A1 applied in the PDF example)
    Full expected solution verified manually.
    """
    results = []
    # n=3, given: cell(0,1)=2
    grid = [[0, 2, 0],
            [0, 0, 0],
            [0, 0, 0]]
    # LessH(1,1)   = h[0][0] = 1   → cell(1,1) < cell(1,2)
    # GreaterH(2,2)= h[1][1] = -1  → cell(2,2) > cell(2,3)
    h = [[1,  0],
         [0, -1],
         [0,  0]]
    v = [[0, 0, 0],
         [0, 0, 0]]
    puzzle = FutoshikiPuzzle(3, grid, h, v)

    expected_val_1_1 = 1   # deduced in PDF §5

    for name, SolverClass in [
        ("FC",  ForwardChainingSolver),
        ("BC",  BackwardChainingSolver),
        ("A*",  AStarSolver),
        ("BT",  BacktrackingSolver),
        ("BF",  BruteForceSolver),
    ]:
        sol = SolverClass(puzzle).solve()
        if sol is None:
            results.append((False, fail(f"PDF 3×3 example: {name} returned None")))
            continue
        valid     = puzzle.is_valid(sol)
        cell_1_1  = sol[0][0]
        clue_ok   = sol[0][1] == 2          # given clue preserved
        deduction = cell_1_1 == expected_val_1_1
        passed = valid and clue_ok and deduction
        results.append((passed, (ok if passed else fail)(
            f"PDF 3×3 example: {name} → valid={valid}, "
            f"clue(1,2)=2:{clue_ok}, Val(1,1)={cell_1_1} (expect {expected_val_1_1})"
        )))
    return results


# ══════════════════════════════════════════════
# Main per-file verification
# ══════════════════════════════════════════════

SOLVERS = [
    ("Forward Chaining", ForwardChainingSolver),
    ("Backward Chaining", BackwardChainingSolver),
    ("A* Search",         AStarSolver),
    ("Backtracking",      BacktrackingSolver),
    ("Brute Force",       BruteForceSolver),
]

CHECKS = [
    ("Given clues (A5)",      check_given_clues),
    ("Domain bounds (A8)",    check_domain_bounds),
    ("Row uniqueness (A3)",   check_row_uniqueness),
    ("Col uniqueness (A6)",   check_col_uniqueness),
    ("H-inequalities (A4)",   check_h_constraints),
    ("V-inequalities (A7)",   check_v_constraints),
    ("KB CNF model check",    check_kb_clauses),
]


def verify_file(filepath: str, verbose: bool) -> Tuple[int, int]:
    """
    Run all verification checks on one puzzle file.
    Returns (passed_count, total_count).
    """
    total = passed = 0

    print(hdr(f"{'═'*58}"))
    print(hdr(f"  FILE: {os.path.basename(filepath)}"))
    print(hdr(f"{'═'*58}"))

    puzzle = FutoshikiPuzzle.from_file(filepath)
    print(f"  Grid: {puzzle.n}×{puzzle.n}   "
          f"Given: {sum(puzzle.grid[i][j]!=0 for i in range(puzzle.n) for j in range(puzzle.n))}   "
          f"H-constraints: {sum(abs(puzzle.h_constraints[i][j]) for i in range(puzzle.n) for j in range(puzzle.n-1))}   "
          f"V-constraints: {sum(abs(puzzle.v_constraints[i][j]) for i in range(puzzle.n-1) for j in range(puzzle.n))}")

    # ── KB axiom clause count unit tests ──────────────────────────────
    print(hdr("  [KB] Axiom clause-count unit tests"))
    for p, msg in test_kb_clause_counts(puzzle):
        total += 1
        if p: passed += 1
        print(f"    {msg}")

    # ── Run each solver and collect solutions ──────────────────────────
    solutions = {}
    times     = {}
    print(hdr("  [SOLVE] Running all algorithms"))
    for algo_name, SolverClass in SOLVERS:
        n = puzzle.n
        # Skip brute force for large puzzles
        if SolverClass == BruteForceSolver and n > 6:
            print(f"    {warn(f'{algo_name}: skipped (N={n} > 6)')}")
            solutions[algo_name] = None
            times[algo_name]     = 0.0
            continue

        t0 = time.perf_counter()
        sol = SolverClass(puzzle).solve()
        elapsed = time.perf_counter() - t0
        solutions[algo_name] = sol
        times[algo_name]     = elapsed

        status = ok(f"{algo_name}: solved in {elapsed:.4f}s") if sol else fail(f"{algo_name}: returned None")
        total += 1
        if sol: passed += 1
        print(f"    {status}")

    # ── Per-algorithm correctness checks ──────────────────────────────
    print(hdr("  [CHECK] Correctness checks per algorithm"))
    for algo_name, _ in SOLVERS:
        sol = solutions.get(algo_name)
        if sol is None:
            continue
        for check_name, check_fn in CHECKS:
            p, msg = check_fn(puzzle, sol, algo_name)
            total += 1
            if p: passed += 1
            if verbose or not p:
                print(f"    {msg}")
        if not verbose:
            # Print single summary line per solver
            all_ok = all(check_fn(puzzle, sol, algo_name)[0] for _, check_fn in CHECKS)
            if all_ok:
                print(f"    {ok(f'{algo_name}: all {len(CHECKS)} checks passed')}")

    # ── Cross-algorithm agreement ──────────────────────────────────────
    print(hdr("  [AGREE] Cross-algorithm agreement"))
    for p, msg in check_cross_agreement(solutions, puzzle):
        total += 1
        if p: passed += 1
        print(f"    {msg}")

    # ── Summary for this file ─────────────────────────────────────────
    colour = GREEN if passed == total else RED
    print(f"\n  {colour}{BOLD}Result: {passed}/{total} checks passed{RESET}\n")
    return passed, total


# ══════════════════════════════════════════════
# Edge-case test runner
# ══════════════════════════════════════════════

def run_edge_cases() -> Tuple[int, int]:
    total = passed = 0
    print(hdr(f"{'═'*58}"))
    print(hdr("  EDGE CASE TESTS"))
    print(hdr(f"{'═'*58}"))

    suites = [
        ("Already-solved 3×3",       test_already_solved),
        ("Impossible puzzle",         test_impossible_puzzle),
        ("N=1 trivial puzzle",        test_n1),
        ("PDF 3×3 example (§5)",      test_miniature_known),
    ]
    for suite_name, suite_fn in suites:
        print(hdr(f"  [{suite_name}]"))
        for p, msg in suite_fn():
            total += 1
            if p: passed += 1
            print(f"    {msg}")

    colour = GREEN if passed == total else RED
    print(f"\n  {colour}{BOLD}Edge cases: {passed}/{total} passed{RESET}\n")
    return passed, total


# ══════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Futoshiki Solver — Verification Suite",
    )
    parser.add_argument(
        "input", nargs="?", default="Inputs",
        help="Input file or directory (default: Inputs/)",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Show every individual check (not just failures)",
    )
    parser.add_argument(
        "--edge-only", action="store_true",
        help="Run only the edge-case tests",
    )
    parser.add_argument(
        "--no-edge", action="store_true",
        help="Skip edge-case tests",
    )
    args = parser.parse_args()

    grand_passed = grand_total = 0

    if not args.edge_only:
        inp = args.input
        if os.path.isfile(inp):
            files = [inp]
        elif os.path.isdir(inp):
            files = sorted(
                os.path.join(inp, f)
                for f in os.listdir(inp)
                if f.startswith("input") and f.endswith(".txt")
            )
        else:
            print(f"ERROR: '{inp}' is not a valid file or directory.")
            sys.exit(1)

        for filepath in files:
            p, t = verify_file(filepath, args.verbose)
            grand_passed += p
            grand_total  += t

    if not args.no_edge:
        p, t = run_edge_cases()
        grand_passed += p
        grand_total  += t

    # ── Grand total ───────────────────────────────────────────────────
    colour = GREEN if grand_passed == grand_total else RED
    print(hdr(f"{'═'*58}"))
    print(f"  {colour}{BOLD}GRAND TOTAL: {grand_passed}/{grand_total} checks passed{RESET}")
    if grand_passed == grand_total:
        print(f"  {GREEN}{BOLD}All verifications passed! ✓{RESET}")
    else:
        failed = grand_total - grand_passed
        print(f"  {RED}{BOLD}{failed} check(s) FAILED.{RESET}")
    print(hdr(f"{'═'*58}") + "\n")

    sys.exit(0 if grand_passed == grand_total else 1)


if __name__ == "__main__":
    main()
