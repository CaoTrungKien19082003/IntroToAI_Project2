"""
main.py - Futoshiki Solver — Main Entry Point.

Usage:
  python main.py <input_file> [options]

Options:
  -a, --algorithm   Algorithm to run: fc | bc | astar | bt | bf | all
                    (default: all)
  -o, --output      Output directory for solution files
                    (default: Outputs/)
  --kb              Print the generated knowledge base statistics
  --no-display      Suppress solution display

Examples:
  python main.py Inputs/input-01.txt
  python main.py Inputs/input-03.txt -a astar
  python main.py Inputs/input-01.txt --kb
"""

import argparse
import os
import sys
import time
from typing import Optional, List

from futoshiki import FutoshikiPuzzle
from kb import KnowledgeBase
from forward_chaining import ForwardChainingSolver
from backward_chaining import BackwardChainingSolver
from astar_solver import AStarSolver
from backtracking import BacktrackingSolver
from brute_force import BruteForceSolver


# ------------------------------------------------------------------
# Algorithm registry
# ------------------------------------------------------------------

ALGORITHMS = {
    "fc":    ("Forward Chaining",   ForwardChainingSolver),
    "bc":    ("Backward Chaining",  BackwardChainingSolver),
    "astar": ("A* Search",          AStarSolver),
    "bt":    ("Backtracking",       BacktrackingSolver),
    "bf":    ("Brute Force",        BruteForceSolver),
}


# ------------------------------------------------------------------
# Runner
# ------------------------------------------------------------------

def run_solver(name: str, SolverClass, puzzle: FutoshikiPuzzle, display: bool):
    """Run a single solver, print stats, return (solution, elapsed_time)."""
    solver = SolverClass(puzzle)
    start = time.perf_counter()
    solution = solver.solve()
    elapsed = time.perf_counter() - start

    print(f"\n{'─'*52}")
    print(f"  {name}")
    print(f"{'─'*52}")
    print(f"  Time  : {elapsed:.4f} s")
    stats = solver.get_stats()
    for k, v in stats.items():
        print(f"  {k.replace('_',' ').title():<20}: {v}")

    if solution is not None:
        if puzzle.is_valid(solution):
            print("  Status: ✓ SOLVED\n")
        else:
            print("  Status: ✗ INVALID SOLUTION\n")
            solution = None
        if display and solution:
            puzzle.display(solution)
    else:
        print("  Status: ✗ NO SOLUTION FOUND\n")

    return solution, elapsed


def solve_file(
    filepath: str,
    algo: str,
    output_dir: str,
    show_kb: bool,
    display: bool,
):
    """Load a puzzle file and run the requested algorithm(s)."""
    print(f"\n{'═'*52}")
    print(f"  Puzzle : {os.path.basename(filepath)}")

    try:
        puzzle = FutoshikiPuzzle.from_file(filepath)
    except Exception as e:
        print(f"  ERROR reading file: {e}")
        return

    print(f"  Size   : {puzzle.n} × {puzzle.n}")
    print(f"  Given  : {sum(puzzle.grid[i][j] != 0 for i in range(puzzle.n) for j in range(puzzle.n))} cells")
    print(f"{'═'*52}")

    # Show initial puzzle
    print("\n  Initial puzzle:")
    puzzle.display()

    # Print knowledge base info
    if show_kb:
        kb = KnowledgeBase(puzzle)
        kb.generate()
        kb.print_stats()

    # Determine which algorithms to run
    if algo == "all":
        selected = list(ALGORITHMS.items())
    else:
        selected = [(algo, ALGORITHMS[algo])]

    results = {}
    for key, (name, SolverClass) in selected:
        solution, elapsed = run_solver(name, SolverClass, puzzle, display)
        results[key] = (solution, elapsed)

    # Save output (use first successful solution)
    os.makedirs(output_dir, exist_ok=True)
    basename = os.path.splitext(os.path.basename(filepath))[0]
    out_path = os.path.join(output_dir, basename.replace("input", "output") + ".txt")

    saved = False
    for key, (solution, _) in results.items():
        if solution is not None:
            puzzle.save_solution(solution, out_path)
            print(f"\n  Solution saved → {out_path}")
            saved = True
            break
    if not saved:
        print("\n  No solution to save.")

    # Summary table if all algorithms were run
    if algo == "all" and len(results) > 1:
        print(f"\n{'─'*52}")
        print(f"  {'Algorithm':<22} {'Time (s)':>10}  {'Solved':>8}")
        print(f"{'─'*52}")
        for key, (name, _) in selected:
            sol, elapsed = results[key]
            status = "Yes" if sol is not None else "No"
            t = f"{elapsed:.4f}" if elapsed < 1e6 else "timeout"
            print(f"  {name:<22} {t:>10}  {status:>8}")
        print(f"{'─'*52}")


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Futoshiki Solver — CSC14003 Project 02",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "input",
        help="Input puzzle file (e.g. Inputs/input-01.txt), "
             "or a directory to process all input-*.txt files.",
    )
    parser.add_argument(
        "-a", "--algorithm",
        choices=list(ALGORITHMS.keys()) + ["all"],
        default="all",
        help="Algorithm to use (default: all)",
    )
    parser.add_argument(
        "-o", "--output",
        default="Outputs",
        help="Directory for output files (default: Outputs/)",
    )
    parser.add_argument(
        "--kb",
        action="store_true",
        help="Print knowledge base statistics",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Suppress solution display",
    )
    args = parser.parse_args()

    display = not args.no_display
    inp = args.input

    if os.path.isdir(inp):
        # Process all input files in directory
        files = sorted(
            [os.path.join(inp, f) for f in os.listdir(inp)
             if f.startswith("input") and f.endswith(".txt")]
        )
        if not files:
            print(f"No input-*.txt files found in {inp}")
            sys.exit(1)
        for f in files:
            solve_file(f, args.algorithm, args.output, args.kb, display)
    elif os.path.isfile(inp):
        solve_file(inp, args.algorithm, args.output, args.kb, display)
    else:
        print(f"ERROR: '{inp}' is not a valid file or directory.")
        sys.exit(1)


if __name__ == "__main__":
    main()
