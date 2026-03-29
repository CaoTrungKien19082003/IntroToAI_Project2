===========================================================
  Futoshiki Solver — CSC14003 Project 02
  Solving with First-Order Logic & Inference Algorithms
===========================================================

REQUIREMENTS
------------
  Python 3.7 or later.  No external libraries required.

PROJECT STRUCTURE
-----------------
  Source/
    main.py               Entry point (CLI)
    futoshiki.py          Puzzle representation, parsing, display
    kb.py                 FOL → CNF knowledge base generation
    forward_chaining.py   Forward chaining (FC) solver
    backward_chaining.py  Backward chaining (SLD resolution) solver
    astar_solver.py       A* search solver
    backtracking.py       Backtracking with MRV + forward checking
    brute_force.py        Brute-force (row-permutation enumeration)
    generate_inputs.py    Script to (re-)generate test input files

    Inputs/
      input-01.txt  …  input-10.txt   (generated test puzzles)

    Outputs/
      output-01.txt  …                (written after solving)

QUICK START
-----------
  # Solve one puzzle with ALL algorithms and save the output:
  python main.py Inputs/input-01.txt

  # Solve with a specific algorithm:
  python main.py Inputs/input-05.txt -a astar
  python main.py Inputs/input-03.txt -a fc
  python main.py Inputs/input-02.txt -a bc
  python main.py Inputs/input-04.txt -a bt
  python main.py Inputs/input-01.txt -a bf

  # Solve all 10 puzzles silently (no solution display):
  python main.py Inputs/ --no-display

  # Show knowledge base statistics:
  python main.py Inputs/input-01.txt --kb

  # Regenerate the 10 test input files:
  python generate_inputs.py

INPUT FILE FORMAT
-----------------
  Line 1       : N (grid size)
  Lines 2…N+1  : grid rows, comma-separated (0 = empty)
  Lines N+2…2N+1 : horizontal constraints per row, N-1 values
                   (1 = '<', -1 = '>', 0 = none)
  Lines 2N+2…3N : vertical constraints, N-1 rows of N values
                   (1 = '<', -1 = '>', 0 = none)
  Lines starting with '#' are comments and are ignored.

  Example (4×4):
    4
    0,2,0,0
    0,0,0,3
    1,0,0,0
    0,0,4,0
    1,0,-1
    0,0,0
    0,1,0
    -1,0,0
    0,1,0,0
    0,0,-1,0
    -1,0,0,0

OUTPUT FORMAT
-------------
  The solved grid is printed with inline inequality symbols:
    '<' and '>'  for horizontal constraints
    '^'           for top < bottom
    'v'           for top > bottom

  Example output (4×4):
    2 < 3   4 > 1
    v
    1   2   3   4
                ^
    4   1   2   3
    ^
    3   4   1 < 2

ALGORITHMS
----------
  fc    Forward Chaining
        Applies FOL Modus Ponens rules iteratively over cell domains.
        Very fast; combined with backtracking for under-constrained puzzles.

  bc    Backward Chaining (SLD Resolution)
        Prolog-style goal-directed search.  Proves Val(i,j,v) for each
        cell by refuting all integrity-constraint Horn clauses.

  astar A* Search
        Priority queue over partial assignments; heuristic = number of
        cells with domain size > 1 after propagation (admissible).
        Uses MRV + degree for variable selection.

  bt    Backtracking
        Classic DFS with MRV variable ordering and forward checking.

  bf    Brute Force
        Row-permutation enumeration.  Only feasible for N ≤ 6.

NOTES
-----
  * Brute force prints a warning and exits for N > 6.
  * The knowledge base (kb.py) generates CNF clauses suitable for
    passing to any DIMACS-compatible SAT solver.
  * All algorithms produce identical (correct) solutions.
===========================================================
