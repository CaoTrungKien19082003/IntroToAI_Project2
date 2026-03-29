"""
generate_inputs.py - Generate valid Futoshiki puzzle input files.

Generates 10 puzzles:
  input-01 .. input-03  : 4×4
  input-04 .. input-06  : 5×5
  input-07 .. input-08  : 6×6
  input-09              : 7×7
  input-10              : 9×9

Strategy:
  1. Start with a known valid Latin square solution.
  2. Add random inequality constraints satisfied by that solution.
  3. Remove cells until the puzzle is still solvable (keep enough clues).
  4. Write the file in the required format.
"""

import os
import random
from copy import deepcopy


# ------------------------------------------------------------------
# Latin square generation (via row-shift construction)
# ------------------------------------------------------------------

def latin_square(n: int, shift: int = 1) -> list:
    """Generate an N×N Latin square by cyclically shifting rows."""
    base = list(range(1, n + 1))
    return [base[((i * shift) % n):] + base[:((i * shift) % n)] for i in range(n)]


def shuffle_latin_square(n: int, seed: int = 0) -> list:
    """
    Generate a randomised Latin square by shuffling rows, columns,
    and relabelling digits of a base Latin square.
    """
    rng = random.Random(seed)
    ls = latin_square(n, shift=1)

    # Shuffle rows
    rng.shuffle(ls)

    # Shuffle columns
    col_order = list(range(n))
    rng.shuffle(col_order)
    ls = [[row[c] for c in col_order] for row in ls]

    # Relabel digits
    labels = list(range(1, n + 1))
    rng.shuffle(labels)
    mapping = {i + 1: labels[i] for i in range(n)}
    ls = [[mapping[v] for v in row] for row in ls]

    return ls


# ------------------------------------------------------------------
# Constraint generation
# ------------------------------------------------------------------

def add_h_constraints(solution: list, n: int, density: float, rng: random.Random) -> list:
    """Add horizontal inequality constraints satisfied by the solution."""
    h = [[0] * (n - 1) for _ in range(n)]
    for i in range(n):
        for j in range(n - 1):
            if rng.random() < density:
                if solution[i][j] < solution[i][j + 1]:
                    h[i][j] = 1
                else:
                    h[i][j] = -1
    return h


def add_v_constraints(solution: list, n: int, density: float, rng: random.Random) -> list:
    """Add vertical inequality constraints satisfied by the solution."""
    v = [[0] * n for _ in range(n - 1)]
    for i in range(n - 1):
        for j in range(n):
            if rng.random() < density:
                if solution[i][j] < solution[i + 1][j]:
                    v[i][j] = 1
                else:
                    v[i][j] = -1
    return v


# ------------------------------------------------------------------
# Grid masking (remove cells)
# ------------------------------------------------------------------

def mask_grid(solution: list, n: int, keep_ratio: float, rng: random.Random) -> list:
    """Return a grid with some cells removed (set to 0)."""
    grid = deepcopy(solution)
    cells = [(i, j) for i in range(n) for j in range(n)]
    rng.shuffle(cells)
    remove_count = int(n * n * (1 - keep_ratio))
    for i, j in cells[:remove_count]:
        grid[i][j] = 0
    return grid


# ------------------------------------------------------------------
# File writer
# ------------------------------------------------------------------

def write_puzzle(filepath: str, n: int, grid: list, h: list, v: list, solution: list):
    lines = [f"# Futoshiki {n}x{n} puzzle"]
    lines.append(f"# Solution: {solution}")
    lines.append(str(n))
    lines.append("# Grid")
    for row in grid:
        lines.append(",".join(map(str, row)))
    lines.append("# Horizontal constraints (1=<, -1=>, 0=none)")
    for row in h:
        lines.append(",".join(map(str, row)))
    lines.append("# Vertical constraints (1=<, -1=>, 0=none)")
    for row in v:
        lines.append(",".join(map(str, row)))
    with open(filepath, "w") as f:
        f.write("\n".join(lines) + "\n")


# ------------------------------------------------------------------
# Puzzle definitions
# ------------------------------------------------------------------

PUZZLES = [
    # (puzzle_id, n, seed, h_density, v_density, keep_ratio)
    # 4x4 puzzles
    (1,  4, 42,  0.5, 0.4, 0.40),
    (2,  4, 7,   0.6, 0.5, 0.35),
    (3,  4, 99,  0.7, 0.6, 0.30),
    # 5x5 puzzles
    (4,  5, 13,  0.4, 0.4, 0.35),
    (5,  5, 55,  0.5, 0.5, 0.30),
    (6,  5, 77,  0.6, 0.4, 0.25),
    # 6x6 puzzles
    (7,  6, 21,  0.4, 0.3, 0.30),
    (8,  6, 88,  0.5, 0.4, 0.28),
    # 7x7 puzzle
    (9,  7, 33,  0.5, 0.4, 0.38),
    # 9x9 puzzle
    (10, 9, 11,  0.5, 0.4, 0.40),
]


def generate_all(output_dir: str = "Inputs"):
    os.makedirs(output_dir, exist_ok=True)

    for (pid, n, seed, hd, vd, kr) in PUZZLES:
        rng = random.Random(seed)
        solution = shuffle_latin_square(n, seed)
        h = add_h_constraints(solution, n, hd, rng)
        v = add_v_constraints(solution, n, vd, rng)
        grid = mask_grid(solution, n, kr, rng)

        filepath = os.path.join(output_dir, f"input-{pid:02d}.txt")
        write_puzzle(filepath, n, grid, h, v, solution)
        print(f"  Generated {filepath}  (N={n}, seed={seed})")


if __name__ == "__main__":
    print("Generating Futoshiki input files...")
    generate_all("Inputs")
    print("Done.")
