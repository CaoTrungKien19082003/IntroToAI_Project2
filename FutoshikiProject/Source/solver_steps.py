"""
solver_steps.py - Step-emitting wrappers around each solver.

Each generator yields Step objects describing exactly which FOL axiom
or inference rule fired, what changed, and the current domain/grid state.
The GUI consumes these to animate the solving process cell-by-cell.
"""

from typing import Generator, List, Set, Dict, Tuple, Optional
from dataclasses import dataclass, field
import copy

from futoshiki import FutoshikiPuzzle


# ──────────────────────────────────────────────
# Step data structure
# ──────────────────────────────────────────────

@dataclass
class Step:
    rule:        str            # e.g. "A5", "A3", "A4", "backtrack"
    description: str            # human-readable explanation
    grid:        List[List[int]]                     # current full grid (0 = unknown)
    domains:     Dict[Tuple[int,int], Set[int]]      # current domains
    highlight:   List[Tuple[int,int]] = field(default_factory=list)  # cells to highlight
    highlight2:  List[Tuple[int,int]] = field(default_factory=list)  # secondary highlight
    kind:        str = "info"   # "info" | "assign" | "prune" | "backtrack" | "done" | "conflict"


def _domains_to_grid(domains: Dict[Tuple[int,int], Set[int]], n: int) -> List[List[int]]:
    return [
        [next(iter(domains[(i, j)])) if len(domains[(i, j)]) == 1 else 0
         for j in range(n)]
        for i in range(n)
    ]


def _copy_domains(domains):
    return {k: set(v) for k, v in domains.items()}


# ══════════════════════════════════════════════
# Forward Chaining steps
# ══════════════════════════════════════════════

def forward_chaining_steps(puzzle: FutoshikiPuzzle) -> Generator[Step, None, None]:
    n = puzzle.n

    # Initialise domains
    domains: Dict[Tuple[int,int], Set[int]] = {}
    for i in range(n):
        for j in range(n):
            v = puzzle.grid[i][j]
            domains[(i, j)] = {v} if v != 0 else set(range(1, n + 1))

    grid = _domains_to_grid(domains, n)

    yield Step("init", f"Initialised {n}×{n} grid. Given cells loaded as singletons.",
               grid, _copy_domains(domains), kind="info")

    # A5: given clues
    given_cells = []
    for i in range(n):
        for j in range(n):
            if puzzle.grid[i][j] != 0:
                given_cells.append((i, j))
    if given_cells:
        yield Step("A5", f"Axiom A5 (Given clues): {len(given_cells)} pre-filled cells fixed.",
                   _domains_to_grid(domains, n), _copy_domains(domains),
                   highlight=given_cells, kind="assign")

    # Iterative propagation
    iteration = 0
    changed = True
    while changed:
        changed = False
        iteration += 1

        # --- Singleton propagation (A2+A3+A6) ---
        for i in range(n):
            for j in range(n):
                if len(domains[(i, j)]) == 1:
                    v = next(iter(domains[(i, j)]))

                    # Row (A3)
                    pruned_row = []
                    for jj in range(n):
                        if jj != j and v in domains[(i, jj)]:
                            domains[(i, jj)].discard(v)
                            pruned_row.append((i, jj))
                            changed = True
                    if pruned_row:
                        yield Step("A3",
                            f"A3 (Row uniqueness): Val({i+1},{j+1})={v} → "
                            f"removed {v} from {len(pruned_row)} cell(s) in row {i+1}.",
                            _domains_to_grid(domains, n), _copy_domains(domains),
                            highlight=[(i, j)], highlight2=pruned_row, kind="prune")

                    # Col (A6)
                    pruned_col = []
                    for ii in range(n):
                        if ii != i and v in domains[(ii, j)]:
                            domains[(ii, j)].discard(v)
                            pruned_col.append((ii, j))
                            changed = True
                    if pruned_col:
                        yield Step("A6",
                            f"A6 (Col uniqueness): Val({i+1},{j+1})={v} → "
                            f"removed {v} from {len(pruned_col)} cell(s) in col {j+1}.",
                            _domains_to_grid(domains, n), _copy_domains(domains),
                            highlight=[(i, j)], highlight2=pruned_col, kind="prune")

        # --- Hidden singles in row (R9) ---
        for i in range(n):
            for v in range(1, n + 1):
                positions = [j for j in range(n) if v in domains[(i, j)]]
                if len(positions) == 1:
                    j = positions[0]
                    if len(domains[(i, j)]) > 1:
                        domains[(i, j)] = {v}
                        changed = True
                        yield Step("R9",
                            f"R9 (Hidden single row): value {v} can only go in "
                            f"col {j+1} of row {i+1} → Val({i+1},{j+1})={v}.",
                            _domains_to_grid(domains, n), _copy_domains(domains),
                            highlight=[(i, j)], kind="assign")

        # --- Hidden singles in col (R10) ---
        for j in range(n):
            for v in range(1, n + 1):
                positions = [i for i in range(n) if v in domains[(i, j)]]
                if len(positions) == 1:
                    i = positions[0]
                    if len(domains[(i, j)]) > 1:
                        domains[(i, j)] = {v}
                        changed = True
                        yield Step("R10",
                            f"R10 (Hidden single col): value {v} can only go in "
                            f"row {i+1} of col {j+1} → Val({i+1},{j+1})={v}.",
                            _domains_to_grid(domains, n), _copy_domains(domains),
                            highlight=[(i, j)], kind="assign")

        # --- Horizontal inequalities (A4) ---
        for i in range(n):
            for j in range(n - 1):
                c = puzzle.h_constraints[i][j]
                if c == 0:
                    continue
                dl, dr = domains[(i, j)], domains[(i, j + 1)]
                if not dl or not dr:
                    continue
                if c == 1:   # left < right
                    new_l = {v for v in dl if v < max(dr)}
                    new_r = {v for v in dr if v > min(dl)}
                    rule, label = "A4", f"A4 (H-less): cell({i+1},{j+1}) < cell({i+1},{j+2})"
                else:        # left > right
                    new_l = {v for v in dl if v > min(dr)}
                    new_r = {v for v in dr if v < max(dl)}
                    rule, label = "A4'", f"A4' (H-greater): cell({i+1},{j+1}) > cell({i+1},{j+2})"
                pruned = []
                if new_l != dl:
                    removed = dl - new_l
                    domains[(i, j)] = new_l
                    pruned.append((i, j))
                    changed = True
                    yield Step(rule,
                        f"{label} → pruned {removed} from left cell domain.",
                        _domains_to_grid(domains, n), _copy_domains(domains),
                        highlight=[(i, j + 1)], highlight2=[(i, j)], kind="prune")
                if new_r != dr:
                    removed = dr - new_r
                    domains[(i, j + 1)] = new_r
                    pruned.append((i, j + 1))
                    changed = True
                    yield Step(rule,
                        f"{label} → pruned {removed} from right cell domain.",
                        _domains_to_grid(domains, n), _copy_domains(domains),
                        highlight=[(i, j)], highlight2=[(i, j + 1)], kind="prune")

        # --- Vertical inequalities (A7) ---
        for i in range(n - 1):
            for j in range(n):
                c = puzzle.v_constraints[i][j]
                if c == 0:
                    continue
                dt, db = domains[(i, j)], domains[(i + 1, j)]
                if not dt or not db:
                    continue
                if c == 1:   # top < bottom
                    new_t = {v for v in dt if v < max(db)}
                    new_b = {v for v in db if v > min(dt)}
                    rule, label = "A7", f"A7 (V-less): cell({i+1},{j+1}) < cell({i+2},{j+1})"
                else:        # top > bottom
                    new_t = {v for v in dt if v > min(db)}
                    new_b = {v for v in db if v < max(dt)}
                    rule, label = "A7'", f"A7' (V-greater): cell({i+1},{j+1}) > cell({i+2},{j+1})"
                if new_t != dt:
                    removed = dt - new_t
                    domains[(i, j)] = new_t
                    changed = True
                    yield Step(rule,
                        f"{label} → pruned {removed} from top cell domain.",
                        _domains_to_grid(domains, n), _copy_domains(domains),
                        highlight=[(i + 1, j)], highlight2=[(i, j)], kind="prune")
                if new_b != db:
                    removed = db - new_b
                    domains[(i + 1, j)] = new_b
                    changed = True
                    yield Step(rule,
                        f"{label} → pruned {removed} from bottom cell domain.",
                        _domains_to_grid(domains, n), _copy_domains(domains),
                        highlight=[(i, j)], highlight2=[(i + 1, j)], kind="prune")

        # Contradiction check
        for (i, j), d in domains.items():
            if len(d) == 0:
                yield Step("conflict",
                    f"Contradiction: domain of cell({i+1},{j+1}) is empty!",
                    _domains_to_grid(domains, n), _copy_domains(domains),
                    highlight=[(i, j)], kind="conflict")
                return

    # If not complete, do FC-backtracking
    if not all(len(d) == 1 for d in domains.values()):
        yield Step("search",
            "Propagation reached fixpoint without full solution. "
            "Starting FC-guided backtracking (MRV cell selection)...",
            _domains_to_grid(domains, n), _copy_domains(domains), kind="info")
        yield from _fc_backtrack_steps(puzzle, domains, n)
        return

    final_grid = _domains_to_grid(domains, n)
    yield Step("done", f"✓ Solved by Forward Chaining in {iteration} iteration(s)!",
               final_grid, _copy_domains(domains),
               highlight=list(domains.keys()), kind="done")


def _fc_backtrack_steps(puzzle, domains, n):
    """FC backtracking generator (recursive via explicit stack)."""

    def mrv(doms):
        best, best_sz = None, n + 1
        for (i, j), d in doms.items():
            if 1 < len(d) < best_sz:
                best_sz, best = len(d), (i, j)
        return best

    def propagate(doms):
        """Returns False on contradiction, True otherwise. Modifies doms in-place."""
        changed = True
        while changed:
            changed = False
            for i in range(n):
                for j in range(n):
                    if len(doms[(i, j)]) == 1:
                        v = next(iter(doms[(i, j)]))
                        for jj in range(n):
                            if jj != j and v in doms[(i, jj)]:
                                doms[(i, jj)].discard(v); changed = True
                        for ii in range(n):
                            if ii != i and v in doms[(ii, j)]:
                                doms[(ii, j)].discard(v); changed = True
            for i in range(n):
                for j in range(n - 1):
                    c = puzzle.h_constraints[i][j]
                    dl, dr = doms[(i, j)], doms[(i, j + 1)]
                    if not dl or not dr: continue
                    if c == 1:
                        nl = {v for v in dl if v < max(dr)}
                        nr = {v for v in dr if v > min(dl)}
                    elif c == -1:
                        nl = {v for v in dl if v > min(dr)}
                        nr = {v for v in dr if v < max(dl)}
                    else:
                        continue
                    if nl != dl: doms[(i, j)] = nl; changed = True
                    if nr != dr: doms[(i, j + 1)] = nr; changed = True
            for i in range(n - 1):
                for j in range(n):
                    c = puzzle.v_constraints[i][j]
                    dt, db = doms[(i, j)], doms[(i + 1, j)]
                    if not dt or not db: continue
                    if c == 1:
                        nt = {v for v in dt if v < max(db)}
                        nb = {v for v in db if v > min(dt)}
                    elif c == -1:
                        nt = {v for v in dt if v > min(db)}
                        nb = {v for v in db if v < max(dt)}
                    else:
                        continue
                    if nt != dt: doms[(i, j)] = nt; changed = True
                    if nb != db: doms[(i + 1, j)] = nb; changed = True
            if any(len(d) == 0 for d in doms.values()):
                return False
        return True

    # Iterative DFS with explicit stack
    stack = [_copy_domains(domains)]
    steps_emitted = [0]

    while stack:
        cur = stack.pop()
        cell = mrv(cur)
        if cell is None:
            final = _domains_to_grid(cur, n)
            if puzzle.is_valid(final):
                yield Step("done", "✓ Solved by FC-backtracking search!",
                           final, _copy_domains(cur), kind="done")
                return
            continue
        i, j = cell
        for v in sorted(cur[(i, j)]):
            child = _copy_domains(cur)
            child[(i, j)] = {v}
            steps_emitted[0] += 1
            yield Step("search",
                f"Backtrack search: trying Val({i+1},{j+1})={v} "
                f"(domain was {sorted(cur[(i,j)])}).",
                _domains_to_grid(child, n), _copy_domains(child),
                highlight=[(i, j)], kind="assign")
            ok = propagate(child)
            if not ok:
                yield Step("backtrack",
                    f"Contradiction after Val({i+1},{j+1})={v} → backtracking.",
                    _domains_to_grid(child, n), _copy_domains(child),
                    highlight=[(i, j)], kind="backtrack")
                continue
            stack.append(child)

    yield Step("conflict", "No solution found.", _domains_to_grid(domains, n),
               _copy_domains(domains), kind="conflict")


# ══════════════════════════════════════════════
# Backward Chaining steps
# ══════════════════════════════════════════════

def backward_chaining_steps(puzzle: FutoshikiPuzzle) -> Generator[Step, None, None]:
    n = puzzle.n
    grid = puzzle.copy_grid()
    domains = {(i, j): {puzzle.grid[i][j]} if puzzle.grid[i][j] != 0 else set(range(1, n + 1))
               for i in range(n) for j in range(n)}

    yield Step("init", f"Backward Chaining (SLD resolution): goal is to prove Val(i,j,?) for each cell.",
               [row[:] for row in grid], _copy_domains(domains), kind="info")

    yield Step("A5", f"A5: Loading {len(puzzle.given_facts())} given clues as base facts.",
               [row[:] for row in grid], _copy_domains(domains),
               highlight=[(i-1, j-1) for i, j, _ in puzzle.given_facts()], kind="assign")

    steps = [None]

    def bc_solve(g, pos):
        total = n * n
        if pos == total:
            return True
        i, j = divmod(pos, n)
        if g[i][j] != 0:
            return bc_solve(g, pos + 1)
        for v in range(1, n + 1):
            # Emit query step
            steps[0] = Step("query",
                f"SLD query: prove Val({i+1},{j+1},{v})?\n"
                f"  Checking: row-unique, col-unique, h-constraints, v-constraints.",
                [row[:] for row in g], _copy_domains(domains),
                highlight=[(i, j)], kind="info")
            # Check consistency
            if _bc_consistent(puzzle, g, i, j, v, n):
                g[i][j] = v
                domains[(i, j)] = {v}
                steps[0] = Step("A5",
                    f"SLD proved: Val({i+1},{j+1})={v} ✓  "
                    f"(row-unique ✓, col-unique ✓, constraints ✓)",
                    [row[:] for row in g], _copy_domains(domains),
                    highlight=[(i, j)], kind="assign")
                yield steps[0]
                result = yield from bc_solve_gen(g, pos + 1)
                if result:
                    return True
                g[i][j] = 0
                domains[(i, j)] = set(range(1, n + 1))
                yield Step("backtrack",
                    f"SLD backtrack: Val({i+1},{j+1})={v} led to contradiction. Trying next value.",
                    [row[:] for row in g], _copy_domains(domains),
                    highlight=[(i, j)], kind="backtrack")
        return False

    def bc_solve_gen(g, pos):
        total = n * n
        if pos == total:
            yield Step("done", f"✓ All {n*n} cells proved by SLD resolution!",
                       [row[:] for row in g], _copy_domains(domains),
                       highlight=[(r, c) for r in range(n) for c in range(n)], kind="done")
            return True
        i, j = divmod(pos, n)
        if g[i][j] != 0:
            return (yield from bc_solve_gen(g, pos + 1))
        for v in range(1, n + 1):
            yield Step("query",
                f"SLD query: ?- val({i+1},{j+1},{v}). Checking integrity clauses...",
                [row[:] for row in g], _copy_domains(domains),
                highlight=[(i, j)], kind="info")
            if _bc_consistent(puzzle, g, i, j, v, n):
                g[i][j] = v
                domains[(i, j)] = {v}
                yield Step("assign",
                    f"Proved Val({i+1},{j+1})={v}. All Horn-clause checks passed.",
                    [row[:] for row in g], _copy_domains(domains),
                    highlight=[(i, j)], kind="assign")
                result = yield from bc_solve_gen(g, pos + 1)
                if result:
                    return True
                g[i][j] = 0
                domains[(i, j)] = set(range(1, n + 1))
                yield Step("backtrack",
                    f"Backtrack: retracting Val({i+1},{j+1})={v}.",
                    [row[:] for row in g], _copy_domains(domains),
                    highlight=[(i, j)], kind="backtrack")
        return False

    yield from bc_solve_gen(grid, 0)


def _bc_consistent(puzzle, grid, row, col, val, n):
    for j2 in range(n):
        if j2 != col and grid[row][j2] == val:
            return False
    for i2 in range(n):
        if i2 != row and grid[i2][col] == val:
            return False
    if col > 0 and grid[row][col - 1] != 0:
        c = puzzle.h_constraints[row][col - 1]
        if c == 1 and not (grid[row][col - 1] < val): return False
        if c == -1 and not (grid[row][col - 1] > val): return False
    if col < n - 1 and grid[row][col + 1] != 0:
        c = puzzle.h_constraints[row][col]
        if c == 1 and not (val < grid[row][col + 1]): return False
        if c == -1 and not (val > grid[row][col + 1]): return False
    if row > 0 and grid[row - 1][col] != 0:
        c = puzzle.v_constraints[row - 1][col]
        if c == 1 and not (grid[row - 1][col] < val): return False
        if c == -1 and not (grid[row - 1][col] > val): return False
    if row < n - 1 and grid[row + 1][col] != 0:
        c = puzzle.v_constraints[row][col]
        if c == 1 and not (val < grid[row + 1][col]): return False
        if c == -1 and not (val > grid[row + 1][col]): return False
    return True


# ══════════════════════════════════════════════
# Backtracking steps
# ══════════════════════════════════════════════

def backtracking_steps(puzzle: FutoshikiPuzzle) -> Generator[Step, None, None]:
    n = puzzle.n
    grid = puzzle.copy_grid()
    domains = {(i, j): {puzzle.grid[i][j]} if puzzle.grid[i][j] != 0 else set(range(1, n + 1))
               for i in range(n) for j in range(n)}

    yield Step("init", "Backtracking with MRV + Forward Checking. Selecting cells by minimum remaining values.",
               [row[:] for row in grid], _copy_domains(domains), kind="info")

    def mrv():
        best, best_sz = None, n + 1
        for i in range(n):
            for j in range(n):
                if grid[i][j] == 0:
                    sz = len(domains[(i, j)])
                    if sz < best_sz:
                        best_sz, best = sz, (i, j)
        return best

    def forward_check(row, col, val):
        removed = []
        for jj in range(n):
            if jj != col and val in domains[(row, jj)] and grid[row][jj] == 0:
                domains[(row, jj)].discard(val)
                removed.append((row, jj, val))
                if not domains[(row, jj)]:
                    return None, removed
        for ii in range(n):
            if ii != row and val in domains[(ii, col)] and grid[ii][col] == 0:
                domains[(ii, col)].discard(val)
                removed.append((ii, col, val))
                if not domains[(ii, col)]:
                    return None, removed
        return True, removed

    def restore(removed):
        for i, j, v in reversed(removed):
            domains[(i, j)].add(v)

    def bt_gen():
        cell = mrv()
        if cell is None:
            final = [row[:] for row in grid]
            if puzzle.is_valid(final):
                yield Step("done", "✓ Solution found by backtracking!",
                           final, _copy_domains(domains),
                           highlight=[(r, c) for r in range(n) for c in range(n)], kind="done")
                return True
            return False
        i, j = cell
        old_dom = set(domains[(i, j)])
        for v in sorted(old_dom):
            if not puzzle.is_consistent(grid, i, j, v):
                continue
            grid[i][j] = v
            domains[(i, j)] = {v}
            yield Step("assign",
                f"MRV chose cell({i+1},{j+1}) (domain={sorted(old_dom)}). "
                f"Trying Val({i+1},{j+1})={v}.",
                [row[:] for row in grid], _copy_domains(domains),
                highlight=[(i, j)], kind="assign")
            ok, removed = forward_check(i, j, v)
            if ok is None:
                yield Step("backtrack",
                    f"Forward check failed after Val({i+1},{j+1})={v}: "
                    f"a peer domain became empty.",
                    [row[:] for row in grid], _copy_domains(domains),
                    highlight=[(i, j)], kind="backtrack")
                grid[i][j] = 0
                domains[(i, j)] = old_dom
                restore(removed)
                continue
            if removed:
                yield Step("FC",
                    f"Forward check: pruned {len(removed)} value(s) from peers of ({i+1},{j+1}).",
                    [row[:] for row in grid], _copy_domains(domains),
                    highlight=[(i, j)],
                    highlight2=[(r, c) for r, c, _ in removed], kind="prune")
            result = yield from bt_gen()
            if result:
                return True
            grid[i][j] = 0
            domains[(i, j)] = old_dom
            restore(removed)
            yield Step("backtrack",
                f"Backtracking from Val({i+1},{j+1})={v}.",
                [row[:] for row in grid], _copy_domains(domains),
                highlight=[(i, j)], kind="backtrack")
        return False

    yield from bt_gen()



def _astar_propagate_steps(puzzle, domains, n):
    """
    Yield step-by-step propagation events for A* initial phase.
    Mirrors forward_chaining but emits A* flavoured Steps.
    Modifies domains in-place.
    """
    changed = True
    iteration = 0
    while changed:
        changed = False
        iteration += 1

        # Singleton propagation (A3 + A6)
        for i in range(n):
            for j in range(n):
                if len(domains[(i, j)]) == 1:
                    v = next(iter(domains[(i, j)]))
                    pruned_row = []
                    for jj in range(n):
                        if jj != j and v in domains[(i, jj)]:
                            domains[(i, jj)].discard(v)
                            pruned_row.append((i, jj))
                            changed = True
                    if pruned_row:
                        yield Step("A3",
                            f"[Propagation] A3: Val({i+1},{j+1})={v} → "
                            f"removed {v} from {len(pruned_row)} cell(s) in row {i+1}.",
                            _domains_to_grid(domains, n), _copy_domains(domains),
                            highlight=[(i, j)], highlight2=pruned_row, kind="prune")
                    pruned_col = []
                    for ii in range(n):
                        if ii != i and v in domains[(ii, j)]:
                            domains[(ii, j)].discard(v)
                            pruned_col.append((ii, j))
                            changed = True
                    if pruned_col:
                        yield Step("A6",
                            f"[Propagation] A6: Val({i+1},{j+1})={v} → "
                            f"removed {v} from {len(pruned_col)} cell(s) in col {j+1}.",
                            _domains_to_grid(domains, n), _copy_domains(domains),
                            highlight=[(i, j)], highlight2=pruned_col, kind="prune")

        # Hidden singles in row (R9)
        for i in range(n):
            for v in range(1, n + 1):
                positions = [j for j in range(n) if v in domains[(i, j)]]
                if len(positions) == 1:
                    j = positions[0]
                    if len(domains[(i, j)]) > 1:
                        domains[(i, j)] = {v}
                        changed = True
                        yield Step("R9",
                            f"[Propagation] R9: value {v} only fits col {j+1} of row {i+1} "
                            f"→ Val({i+1},{j+1})={v}.",
                            _domains_to_grid(domains, n), _copy_domains(domains),
                            highlight=[(i, j)], kind="assign")

        # Hidden singles in col (R10)
        for j in range(n):
            for v in range(1, n + 1):
                positions = [i for i in range(n) if v in domains[(i, j)]]
                if len(positions) == 1:
                    i = positions[0]
                    if len(domains[(i, j)]) > 1:
                        domains[(i, j)] = {v}
                        changed = True
                        yield Step("R10",
                            f"[Propagation] R10: value {v} only fits row {i+1} of col {j+1} "
                            f"→ Val({i+1},{j+1})={v}.",
                            _domains_to_grid(domains, n), _copy_domains(domains),
                            highlight=[(i, j)], kind="assign")

        # Horizontal inequalities (A4/A4')
        for i in range(n):
            for j in range(n - 1):
                c = puzzle.h_constraints[i][j]
                dl, dr = domains[(i, j)], domains[(i, j + 1)]
                if not dl or not dr or c == 0:
                    continue
                if c == 1:
                    nl = {v for v in dl if v < max(dr)}
                    nr = {v for v in dr if v > min(dl)}
                    rule = "A4"
                else:
                    nl = {v for v in dl if v > min(dr)}
                    nr = {v for v in dr if v < max(dl)}
                    rule = "A4'"
                if nl != dl:
                    removed = dl - nl
                    domains[(i, j)] = nl
                    changed = True
                    yield Step(rule,
                        f"[Propagation] {rule}: constraint on ({i+1},{j+1})↔({i+1},{j+2}) "
                        f"pruned {removed} from left cell.",
                        _domains_to_grid(domains, n), _copy_domains(domains),
                        highlight=[(i, j+1)], highlight2=[(i, j)], kind="prune")
                if nr != dr:
                    removed = dr - nr
                    domains[(i, j+1)] = nr
                    changed = True
                    yield Step(rule,
                        f"[Propagation] {rule}: constraint on ({i+1},{j+1})↔({i+1},{j+2}) "
                        f"pruned {removed} from right cell.",
                        _domains_to_grid(domains, n), _copy_domains(domains),
                        highlight=[(i, j)], highlight2=[(i, j+1)], kind="prune")

        # Vertical inequalities (A7/A7')
        for i in range(n - 1):
            for j in range(n):
                c = puzzle.v_constraints[i][j]
                dt, db = domains[(i, j)], domains[(i+1, j)]
                if not dt or not db or c == 0:
                    continue
                if c == 1:
                    nt = {v for v in dt if v < max(db)}
                    nb = {v for v in db if v > min(dt)}
                    rule = "A7"
                else:
                    nt = {v for v in dt if v > min(db)}
                    nb = {v for v in db if v < max(dt)}
                    rule = "A7'"
                if nt != dt:
                    removed = dt - nt
                    domains[(i, j)] = nt
                    changed = True
                    yield Step(rule,
                        f"[Propagation] {rule}: constraint on ({i+1},{j+1})↔({i+2},{j+1}) "
                        f"pruned {removed} from top cell.",
                        _domains_to_grid(domains, n), _copy_domains(domains),
                        highlight=[(i+1, j)], highlight2=[(i, j)], kind="prune")
                if nb != db:
                    removed = db - nb
                    domains[(i+1, j)] = nb
                    changed = True
                    yield Step(rule,
                        f"[Propagation] {rule}: constraint on ({i+1},{j+1})↔({i+2},{j+1}) "
                        f"pruned {removed} from bottom cell.",
                        _domains_to_grid(domains, n), _copy_domains(domains),
                        highlight=[(i, j)], highlight2=[(i+1, j)], kind="prune")

        # Contradiction check
        for (i, j), d in domains.items():
            if len(d) == 0:
                yield Step("conflict",
                    f"[Propagation] Contradiction: domain of ({i+1},{j+1}) is empty.",
                    _domains_to_grid(domains, n), _copy_domains(domains),
                    highlight=[(i, j)], kind="conflict")
                return


# ══════════════════════════════════════════════
# A* steps
# ══════════════════════════════════════════════

def astar_steps(puzzle: FutoshikiPuzzle) -> Generator[Step, None, None]:
    """
    Emit key A* expansion steps for the GUI visualiser.

    Heuristic h(n) = number of cells with |domain| > 1.
    Forward-checking is used for successor generation only (separate from h).
    """
    import heapq
    n = puzzle.n

    def init_domains():
        d = {}
        for i in range(n):
            for j in range(n):
                v = puzzle.grid[i][j]
                d[(i, j)] = {v} if v != 0 else set(range(1, n + 1))
        return d

    def propagate(doms):
        changed = True
        while changed:
            changed = False
            for i in range(n):
                for j in range(n):
                    if len(doms[(i, j)]) == 1:
                        v = next(iter(doms[(i, j)]))
                        for jj in range(n):
                            if jj != j and v in doms[(i, jj)]:
                                doms[(i, jj)].discard(v); changed = True
                        for ii in range(n):
                            if ii != i and v in doms[(ii, j)]:
                                doms[(ii, j)].discard(v); changed = True
            for i in range(n):
                for j in range(n - 1):
                    c = puzzle.h_constraints[i][j]
                    dl, dr = doms[(i, j)], doms[(i, j + 1)]
                    if not dl or not dr: continue
                    if c == 1:
                        nl = {v for v in dl if v < max(dr)}
                        nr = {v for v in dr if v > min(dl)}
                    elif c == -1:
                        nl = {v for v in dl if v > min(dr)}
                        nr = {v for v in dr if v < max(dl)}
                    else: continue
                    if nl != dl: doms[(i, j)] = nl; changed = True
                    if nr != dr: doms[(i, j + 1)] = nr; changed = True
            for i in range(n - 1):
                for j in range(n):
                    c = puzzle.v_constraints[i][j]
                    dt, db = doms[(i, j)], doms[(i + 1, j)]
                    if not dt or not db: continue
                    if c == 1:
                        nt = {v for v in dt if v < max(db)}
                        nb = {v for v in db if v > min(dt)}
                    elif c == -1:
                        nt = {v for v in dt if v > min(db)}
                        nb = {v for v in db if v < max(dt)}
                    else: continue
                    if nt != dt: doms[(i, j)] = nt; changed = True
                    if nb != db: doms[(i + 1, j)] = nb; changed = True
            if any(len(d) == 0 for d in doms.values()):
                return False
        return True

    def heuristic(doms):
        return sum(1 for d in doms.values() if len(d) > 1)

    def mrv(doms):
        best, best_sz = None, n + 1
        for (i, j), d in doms.items():
            if 1 < len(d) < best_sz:
                best_sz, best = len(d), (i, j)
        return best

    def to_state(doms):
        return tuple(frozenset(doms[(i, j)]) for i in range(n) for j in range(n))

    def from_state(state):
        d = {}
        idx = 0
        for i in range(n):
            for j in range(n):
                d[(i, j)] = set(state[idx]); idx += 1
        return d

    initial = init_domains()

    yield Step("init",
        f"A* Search: initialising {n}×{n} grid. "
        f"Given cells loaded; running initial constraint propagation...",
        _domains_to_grid(initial, n), _copy_domains(initial), kind="info")

    # Show propagation steps before the heap search begins
    yield from _astar_propagate_steps(puzzle, initial, n)

    h0 = heuristic(initial)

    # If propagation already solved it, emit done immediately (with explanation)
    if h0 == 0:
        final = _domains_to_grid(initial, n)
        if puzzle.is_valid(final):
            yield Step("done",
                f"✓ A* solved by initial propagation alone — no search needed! "
                f"All {n*n} cells uniquely determined by constraint propagation.",
                final, _copy_domains(initial),
                highlight=list(initial.keys()), kind="done")
            return

    yield Step("expand",
        f"Propagation fixpoint reached. Remaining undetermined cells: "
        f"{h0}. Starting best-first search with h={h0}.",
        _domains_to_grid(initial, n), _copy_domains(initial), kind="info")

    counter = 0
    heap = [(h0, counter, to_state(initial))]
    visited = set()
    expansions = 0

    while heap:
        f, _, state = heapq.heappop(heap)
        if state in visited:
            continue
        visited.add(state)
        expansions += 1
        doms = from_state(state)

        if all(len(d) == 1 for d in doms.values()):
            final = _domains_to_grid(doms, n)
            if puzzle.is_valid(final):
                yield Step("done",
                    f"✓ A* solved in {expansions} node expansion(s)! f={f}",
                    final, _copy_domains(doms),
                    highlight=list(doms.keys()), kind="done")
                return

        cell = mrv(doms)
        if cell is None:
            continue
        i, j = cell

        yield Step("expand",
            f"A* expanding node #{expansions}: f={f}. "
            f"MRV chose cell({i+1},{j+1}), domain={sorted(doms[(i,j)])}.",
            _domains_to_grid(doms, n), _copy_domains(doms),
            highlight=[(i, j)], kind="info")

        for v in sorted(doms[(i, j)]):
            child = _copy_domains(doms)
            child[(i, j)] = {v}
            ok = propagate(child)
            if not ok:
                yield Step("prune",
                    f"  Branch Val({i+1},{j+1})={v} pruned: propagation → contradiction.",
                    _domains_to_grid(child, n), _copy_domains(child),
                    highlight=[(i, j)], kind="backtrack")
                continue
            h_new = heuristic(child)
            new_state = to_state(child)
            if new_state in visited:
                continue
            counter += 1
            heapq.heappush(heap, (h_new + 1, counter, new_state))
            yield Step("assign",
                f"  Branch Val({i+1},{j+1})={v}: h={h_new}, pushed to open set.",
                _domains_to_grid(child, n), _copy_domains(child),
                highlight=[(i, j)], kind="assign")

    yield Step("conflict", "A* found no solution.", {}, {}, kind="conflict")


# ══════════════════════════════════════════════
# Brute Force steps
# ══════════════════════════════════════════════

def brute_force_steps(puzzle: FutoshikiPuzzle) -> Generator[Step, None, None]:
    n = puzzle.n

    import math
    grid = puzzle.copy_grid()
    domains = {(i, j): set(range(1, n + 1)) for i in range(n) for j in range(n)}
    candidates = [0]  # valid full-row placements tried
    partial    = [0]  # partial row placements attempted

    yield Step("init",
        f"Brute Force: digit-by-digit row enumeration. "
        f"N={n}  (N!={math.factorial(n):,} permutations/row in worst case). "
        f"Pruning: given clues · h-constraints · column uniqueness · v-constraints.",
        [row[:] for row in grid], _copy_domains(domains), kind="info")

    def row_digits(row_idx, col, used, buf):
        """
        Digit-by-digit generator for row row_idx.
        Uses a local buffer `buf` (list of length n) — never touches grid directly.
        Yields complete row tuples. Prunes on: given-clue, row-duplicate,
        column-uniqueness, h-constraints, and v-constraints (at col==n).
        """
        if col == n:
            # Full row — verify vertical constraints with the row above
            if row_idx > 0:
                for j in range(n):
                    c = puzzle.v_constraints[row_idx - 1][j]
                    if c == 1 and not (grid[row_idx - 1][j] < buf[j]):
                        return
                    if c == -1 and not (grid[row_idx - 1][j] > buf[j]):
                        return
            candidates[0] += 1
            yield tuple(buf)
            return

        given_v = puzzle.grid[row_idx][col]
        choices = [given_v] if given_v != 0 else range(1, n + 1)

        for v in choices:
            partial[0] += 1
            if v in used:
                continue
            # Column uniqueness against already-committed rows
            if any(grid[r][col] == v for r in range(row_idx)):
                continue
            # Horizontal constraint with left neighbour (in buf)
            if col > 0:
                c = puzzle.h_constraints[row_idx][col - 1]
                if c == 1 and not (buf[col - 1] < v):
                    continue
                if c == -1 and not (buf[col - 1] > v):
                    continue
            buf[col] = v
            yield from row_digits(row_idx, col + 1, used | {v}, buf)
            buf[col] = 0

    # Emit a step every STEP_EVERY row placements to keep log readable for large N
    import math as _math
    STEP_EVERY = max(1, _math.factorial(n) // 500)

    def solve_rows(row_idx):
        if row_idx == n:
            yield Step("done",
                f"✓ Brute force solved! "
                f"{candidates[0]:,} complete rows evaluated, "
                f"{partial[0]:,} partial placements attempted.",
                [r[:] for r in grid], _copy_domains(domains),
                highlight=[(r, c) for r in range(n) for c in range(n)], kind="done")
            return True

        buf = [0] * n   # local buffer — never shared with grid
        for perm in row_digits(row_idx, 0, set(), buf):
            grid[row_idx] = list(perm)
            for j in range(n):
                domains[(row_idx, j)] = {perm[j]}
            # Only emit a step every STEP_EVERY placements (avoids flooding the log)
            if candidates[0] % STEP_EVERY == 1 or row_idx == n - 1:
                yield Step("assign",
                    f"Row {row_idx+1} placed: {list(perm)}  "
                    f"[{candidates[0]:,} rows tried, {partial[0]:,} partial placements].",
                    [r[:] for r in grid], _copy_domains(domains),
                    highlight=[(row_idx, j) for j in range(n)], kind="assign")

            result = yield from solve_rows(row_idx + 1)
            if result:
                return True

            grid[row_idx] = puzzle.grid[row_idx][:]
            for j in range(n):
                domains[(row_idx, j)] = set(range(1, n + 1))

        return False

    yield from solve_rows(0)


# ══════════════════════════════════════════════
# Registry
# ══════════════════════════════════════════════

STEP_GENERATORS = {
    "fc":    ("Forward Chaining",  forward_chaining_steps),
    "bc":    ("Backward Chaining", backward_chaining_steps),
    "astar": ("A* Search",         astar_steps),
    "bt":    ("Backtracking",      backtracking_steps),
    "bf":    ("Brute Force",       brute_force_steps),
}
