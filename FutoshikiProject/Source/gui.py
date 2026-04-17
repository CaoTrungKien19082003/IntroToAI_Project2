import tkinter as tk
from tkinter import ttk, filedialog, scrolledtext, messagebox
import os, sys, time, threading, datetime, csv, traceback
from typing import Optional, List, Dict, Tuple, Set, Generator

from forward_chaining  import ForwardChainingSolver
from backward_chaining import BackwardChainingSolver
from astar_solver      import AStarSolver
from backtracking      import BacktrackingSolver
from brute_force       import BruteForceSolver

from futoshiki import FutoshikiPuzzle
from solver_steps import STEP_GENERATORS, Step
import multiprocessing
from batch_worker import run_solver_task


# ──────────────────────────────────────────────
# Colour palette
# ──────────────────────────────────────────────
BG          = "#0f1117"   # near-black background
PANEL_BG    = "#161b22"   # panel background
CARD_BG     = "#1c2128"   # card / inner panel
BORDER      = "#30363d"   # subtle borders
TEXT        = "#e6edf3"   # primary text
MUTED       = "#8b949e"   # muted text
ACCENT      = "#58a6ff"   # blue accent (given cells)
ACCENT2     = "#f78166"   # orange-red (backtrack / conflict)
ACCENT3     = "#56d364"   # green (solved / assign)
ACCENT4     = "#e3b341"   # yellow (prune / highlight2)
ACCENT5     = "#bc8cff"   # purple (search / info)

CELL_BG          = "#21262d"
CELL_GIVEN_BG    = "#0d2238"
CELL_HIGHLIGHT    = "#1f3a5f"   # primary highlight (blue tint)
CELL_HIGHLIGHT2   = "#3b2a1a"   # secondary highlight (amber tint)
CELL_BACKTRACK    = "#2d1a1a"   # backtrack (red tint)
CELL_DONE         = "#122d20"   # done (green tint)
CELL_BORDER       = "#30363d"

FONT_MONO   = ("Consolas", 10)
FONT_TITLE  = ("Consolas", 13, "bold")
FONT_CELL   = ("Consolas", 18, "bold")
FONT_SMALL  = ("Consolas", 9)
FONT_LOG    = ("Consolas", 9)

RULE_COLOURS = {
    "init":      MUTED,
    "A5":        ACCENT,
    "A1":        ACCENT,
    "A2":        ACCENT,
    "A3":        ACCENT4,
    "A6":        ACCENT4,
    "A4":        ACCENT5,
    "A4'":       ACCENT5,
    "A7":        ACCENT5,
    "A7'":       ACCENT5,
    "R9":        ACCENT3,
    "R10":       ACCENT3,
    "assign":    ACCENT3,
    "query":     MUTED,
    "FC":        ACCENT4,
    "search":    ACCENT5,
    "expand":    ACCENT5,
    "prune":     ACCENT4,
    "backtrack": ACCENT2,
    "conflict":  ACCENT2,
    "done":      ACCENT3,
}

# Solver classes used by the batch runner (no step overhead)
BATCH_SOLVERS = {
    "fc":    ("Forward Chaining",  ForwardChainingSolver),
    "bc":    ("Backward Chaining", BackwardChainingSolver),
    "astar": ("A* Search",         AStarSolver),
    "bt":    ("Backtracking",      BacktrackingSolver),
    "bf":    ("Brute Force",       BruteForceSolver),
}
TIMEOUT_SECONDS = 60   # per puzzle × algorithm


# ══════════════════════════════════════════════
# Board Canvas
# ══════════════════════════════════════════════

class BoardCanvas(tk.Canvas):
    """
    Renders the Futoshiki grid.

    Cell layout:
      Each "slot" is CELL_SIZE px wide/tall.
      Between cells there's a GAP for the inequality symbol.
    """
    CELL_SIZE = 56
    GAP       = 22

    def __init__(self, master, puzzle: FutoshikiPuzzle, **kwargs):
        self.puzzle   = puzzle
        self.n        = puzzle.n
        self._domains: Dict[Tuple[int,int], Set[int]] = {}
        self._grid:    List[List[int]] = puzzle.copy_grid()
        self._highlight:  List[Tuple[int,int]] = []
        self._highlight2: List[Tuple[int,int]] = []
        self._step_kind = "info"
        self._selected: Optional[Tuple[int,int]] = None

        C = self.CELL_SIZE
        G = self.GAP
        slot = C + G
        PAD = C // 2
        w = PAD * 2 + slot * self.n - G
        h = w

        super().__init__(master, width=w, height=h,
                         bg=BG, highlightthickness=0, **kwargs)
        self.bind("<Button-1>", self._on_click)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update_state(self, step: Step):
        self._grid       = step.grid
        self._domains    = step.domains
        self._highlight  = step.highlight
        self._highlight2 = step.highlight2
        self._step_kind  = step.kind
        self.redraw()

    def reset(self):
        self._grid       = self.puzzle.copy_grid()
        self._domains    = {}
        self._highlight  = []
        self._highlight2 = []
        self._step_kind  = "info"
        self._selected   = None
        self.redraw()

    def get_selected_domain(self) -> Optional[Set[int]]:
        if self._selected and self._domains:
            return self._domains.get(self._selected)
        return None

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------

    def redraw(self):
        self.delete("all")
        n = self.n
        C = self.CELL_SIZE
        G = self.GAP
        slot = C + G
        PAD = C // 2   # canvas padding so cells are not clipped at the edge

        for i in range(n):
            for j in range(n):
                # Top-left corner of cell (i, j) on the canvas
                x = PAD + j * slot
                y = PAD + i * slot
                self._draw_cell(i, j, x, y, C)

                # Horizontal constraint: centred in the gap between (i,j) and (i,j+1)
                if j < n - 1:
                    hx = x + C + G // 2   # mid-gap x
                    hy = y + C // 2       # mid-cell y
                    c = self.puzzle.h_constraints[i][j]
                    self._draw_h_constraint(hx, hy, c)

                # Vertical constraint: centred in the gap between (i,j) and (i+1,j)
                if i < n - 1:
                    vx = x + C // 2       # mid-cell x
                    vy = y + C + G // 2   # mid-gap y
                    c = self.puzzle.v_constraints[i][j]
                    self._draw_v_constraint(vx, vy, c)

    def _cell_bg(self, i, j):
        given = self.puzzle.grid[i][j] != 0

        if (i, j) in self._highlight:
            if self._step_kind == "backtrack":  return CELL_BACKTRACK
            if self._step_kind == "done":       return CELL_DONE
            if self._step_kind == "conflict":   return CELL_BACKTRACK
            return CELL_HIGHLIGHT

        if (i, j) in self._highlight2:
            return CELL_HIGHLIGHT2

        if (i, j) == self._selected:
            return "#2c3a50"

        return CELL_GIVEN_BG if given else CELL_BG

    def _draw_cell(self, i, j, x, y, C):
        bg = self._cell_bg(i, j)
        r = 6  # corner radius
        self._rounded_rect(x, y, x + C, y + C, r, fill=bg, outline=BORDER, width=1)

        val = self._grid[i][j] if self._grid else 0
        given = self.puzzle.grid[i][j] != 0

        if val != 0:
            colour = ACCENT if given else TEXT
            if (i, j) in self._highlight:
                if self._step_kind == "assign": colour = ACCENT3
                elif self._step_kind in ("backtrack", "conflict"): colour = ACCENT2
            self.create_text(x + C // 2, y + C // 2,
                             text=str(val), font=FONT_CELL, fill=colour)
        elif self._domains and (i, j) in self._domains:
            d = self._domains[(i, j)]
            if 1 < len(d) <= 4:
                # Show small domain hints
                vals = sorted(d)
                hint = " ".join(map(str, vals))
                self.create_text(x + C // 2, y + C // 2,
                                 text=hint, font=("Consolas", 8), fill=MUTED)

        # Domain-size dot (bottom-right corner)
        if self._domains and (i, j) in self._domains and not given:
            d = self._domains[(i, j)]
            dot_colour = ACCENT3 if len(d) == 1 else (ACCENT2 if len(d) == 0 else MUTED)
            self.create_oval(x + C - 10, y + C - 10, x + C - 3, y + C - 3,
                             fill=dot_colour, outline="")

    def _draw_h_constraint(self, cx, cy, c):
        if c == 0:
            return
        sym = "<" if c == 1 else ">"
        self.create_text(cx, cy, text=sym, font=("Consolas", 14, "bold"),
                         fill=ACCENT2)

    def _draw_v_constraint(self, cx, cy, c):
        if c == 0:
            return
        sym = "∧" if c == 1 else "∨"   # ∧ = top<bottom, ∨ = top>bottom
        self.create_text(cx, cy, text=sym, font=("Consolas", 14, "bold"),
                         fill=ACCENT2)

    def _rounded_rect(self, x1, y1, x2, y2, r, **kw):
        self.create_polygon(
            x1+r, y1,   x2-r, y1,
            x2, y1,     x2, y1+r,
            x2, y2-r,   x2, y2,
            x2-r, y2,   x1+r, y2,
            x1, y2,     x1, y2-r,
            x1, y1+r,   x1, y1,
            smooth=True, **kw
        )

    def _on_click(self, event):
        C = self.CELL_SIZE
        G = self.GAP
        slot = C + G
        PAD = C // 2
        col = (event.x - PAD) // slot
        row = (event.y - PAD) // slot
        if 0 <= row < self.n and 0 <= col < self.n:
            self._selected = (row, col)
            self.redraw()
            self.event_generate("<<CellSelected>>")


# ══════════════════════════════════════════════
# KB Log Panel
# ══════════════════════════════════════════════

class KBLogPanel(tk.Frame):
    def __init__(self, master, **kwargs):
        super().__init__(master, bg=PANEL_BG, **kwargs)
        self._build()

    def _build(self):
        hdr = tk.Frame(self, bg=PANEL_BG)
        hdr.pack(fill="x", padx=8, pady=(8, 4))
        tk.Label(hdr, text="  KB INFERENCE LOG", font=FONT_TITLE,
                 bg=PANEL_BG, fg=ACCENT).pack(side="left")
        self._count_lbl = tk.Label(hdr, text="0 steps", font=FONT_SMALL,
                                   bg=PANEL_BG, fg=MUTED)
        self._count_lbl.pack(side="right")

        self._text = scrolledtext.ScrolledText(
            self, font=FONT_LOG, bg=CARD_BG, fg=TEXT,
            insertbackground=TEXT, relief="flat",
            padx=10, pady=6, wrap="word",
            state="disabled"
        )
        self._text.pack(fill="both", expand=True, padx=8, pady=(0, 8))

        # Tag colours
        for rule, colour in RULE_COLOURS.items():
            self._text.tag_config(f"rule_{rule}", foreground=colour, font=("Consolas", 9, "bold"))
        self._text.tag_config("muted",  foreground=MUTED)
        self._text.tag_config("msg",    foreground=TEXT)
        self._text.tag_config("sep",    foreground=BORDER)

        self._step_count = 0

    def clear(self):
        self._text.config(state="normal")
        self._text.delete("1.0", "end")
        self._text.config(state="disabled")
        self._step_count = 0
        self._count_lbl.config(text="0 steps")

    def add_step(self, step: Step):
        self._step_count += 1
        self._count_lbl.config(text=f"{self._step_count} steps")
        colour_tag = f"rule_{step.rule}" if step.rule in RULE_COLOURS else "msg"

        self._text.config(state="normal")
        self._text.insert("end", f"[{self._step_count:>4}] ", "muted")
        self._text.insert("end", f"{step.rule:<10}", colour_tag)
        self._text.insert("end", f"  {step.description}\n", "msg")
        if self._step_count % 20 == 0:
            self._text.insert("end", "─" * 60 + "\n", "sep")
        self._text.config(state="disabled")
        self._text.see("end")


# ══════════════════════════════════════════════
# Stats / Domain Inspector panel
# ══════════════════════════════════════════════

class StatsPanel(tk.Frame):
    def __init__(self, master, **kwargs):
        super().__init__(master, bg=PANEL_BG, **kwargs)
        self._build()

    def _build(self):
        tk.Label(self, text="  INSPECTOR", font=FONT_TITLE,
                 bg=PANEL_BG, fg=ACCENT).pack(anchor="w", padx=8, pady=(8, 4))

        self._card = tk.Frame(self, bg=CARD_BG, padx=12, pady=10)
        self._card.pack(fill="x", padx=8, pady=4)

        self._algo_lbl  = self._row("Algorithm",  "—")
        self._step_lbl  = self._row("Step",       "—")
        self._rule_lbl  = self._row("Rule",       "—")
        self._kind_lbl  = self._row("Kind",       "—")
        self._time_lbl  = self._row("Elapsed",    "—")

        sep = tk.Frame(self, bg=BORDER, height=1)
        sep.pack(fill="x", padx=8, pady=4)

        tk.Label(self, text="  CELL DOMAIN", font=FONT_TITLE,
                 bg=PANEL_BG, fg=ACCENT).pack(anchor="w", padx=8, pady=(4, 2))
        self._domain_frame = tk.Frame(self, bg=PANEL_BG)
        self._domain_frame.pack(fill="x", padx=8, pady=4)
        self._domain_lbl = tk.Label(self._domain_frame, text="Click a cell to inspect its domain.",
                                    font=FONT_SMALL, bg=PANEL_BG, fg=MUTED,
                                    wraplength=200, justify="left")
        self._domain_lbl.pack(anchor="w")

        sep2 = tk.Frame(self, bg=BORDER, height=1)
        sep2.pack(fill="x", padx=8, pady=4)

        tk.Label(self, text="  LEGEND", font=FONT_TITLE,
                 bg=PANEL_BG, fg=ACCENT).pack(anchor="w", padx=8, pady=(4, 2))
        legend = [
            (ACCENT,   "Given clue cell"),
            (ACCENT3,  "Assigned / proved"),
            (ACCENT4,  "Pruned domain"),
            (ACCENT2,  "Backtrack / conflict"),
            (ACCENT5,  "Search expansion"),
            (MUTED,    "Initialisation"),
        ]
        for colour, label in legend:
            row = tk.Frame(self, bg=PANEL_BG)
            row.pack(anchor="w", padx=16, pady=1)
            tk.Label(row, text="■", font=FONT_SMALL, bg=PANEL_BG, fg=colour).pack(side="left")
            tk.Label(row, text=f"  {label}", font=FONT_SMALL, bg=PANEL_BG, fg=MUTED).pack(side="left")

    def _row(self, label, value):
        row = tk.Frame(self._card, bg=CARD_BG)
        row.pack(fill="x", pady=1)
        tk.Label(row, text=f"{label}:", font=FONT_SMALL, bg=CARD_BG, fg=MUTED,
                 width=10, anchor="w").pack(side="left")
        lbl = tk.Label(row, text=value, font=FONT_SMALL, bg=CARD_BG, fg=TEXT, anchor="w")
        lbl.pack(side="left", fill="x", expand=True)
        return lbl

    def update_step(self, algo_name, step_n, step: Step, elapsed: float):
        self._algo_lbl.config(text=algo_name)
        self._step_lbl.config(text=str(step_n))
        self._rule_lbl.config(text=step.rule, fg=RULE_COLOURS.get(step.rule, TEXT))
        self._kind_lbl.config(text=step.kind)
        self._time_lbl.config(text=f"{elapsed:.3f}s")

    def update_domain(self, cell, domain):
        if cell is None or domain is None:
            self._domain_lbl.config(text="Click a cell to inspect its domain.")
            return
        i, j = cell
        if domain:
            text = f"Cell ({i+1},{j+1})\nDomain = {{{', '.join(map(str, sorted(domain)))}}}\n|D| = {len(domain)}"
        else:
            text = f"Cell ({i+1},{j+1})\nDomain = ∅  (contradiction!)"
        self._domain_lbl.config(text=text, fg=TEXT if domain else ACCENT2)



# ══════════════════════════════════════════════
# Batch Run Window
# ══════════════════════════════════════════════

class BatchRunWindow(tk.Toplevel):
    """
    Runs every puzzle file against every algorithm in background threads.
    Each run is limited to TIMEOUT_SECONDS (default 60 s).
    Saves a timestamped log (txt summary + csv table) to Outputs/.
    """

    COL_ALGO   = ["FC", "BC", "A*", "BT", "BF"]
    ALGO_KEYS  = ["fc", "bc", "astar", "bt", "bf"]
    STATUS_SYM = {"solved": "✓", "failed": "✗", "timeout": "⏱", "error": "⚠", "running": "…", "pending": "·"}
    STATUS_FG  = {"solved": ACCENT3, "failed": ACCENT2, "timeout": ACCENT4, "error": ACCENT2,
                  "running": ACCENT5, "pending": MUTED}

    def __init__(self, master, file_list: List[str], output_dir: str):
        super().__init__(master)
        self.title("Batch Run — All Puzzles × All Algorithms")
        self.configure(bg=BG)
        self.resizable(True, True)
        self.minsize(900, 560)

        self._file_list  = file_list
        self._output_dir = output_dir
        self._results: Dict[Tuple[str,str], dict] = {}   # (fname, algo_key) → result dict
        self._cancelled  = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._log_lines: List[str] = []

        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(100, self._start_batch)

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def _build_ui(self):
        # Header
        hdr = tk.Frame(self, bg=PANEL_BG, pady=8)
        hdr.pack(fill="x")
        tk.Label(hdr, text="  ⚡  BATCH RUN", font=FONT_TITLE,
                 bg=PANEL_BG, fg=ACCENT).pack(side="left")
        self._hdr_lbl = tk.Label(hdr, text="Starting…", font=FONT_SMALL,
                                  bg=PANEL_BG, fg=MUTED)
        self._hdr_lbl.pack(side="left", padx=12)
        self._cancel_btn = tk.Button(hdr, text="✕  Cancel", font=FONT_SMALL,
                                     bg=CARD_BG, fg=ACCENT2, relief="flat",
                                     padx=8, command=self._cancel)
        self._cancel_btn.pack(side="right", padx=8)
        self._save_btn = tk.Button(hdr, text="💾  Save Log", font=FONT_SMALL,
                                   bg=CARD_BG, fg=ACCENT3, relief="flat",
                                   padx=8, command=self._save_log, state="disabled")
        self._save_btn.pack(side="right", padx=4)

        # Progress bar
        self._prog_var = tk.DoubleVar(value=0)
        prog_frame = tk.Frame(self, bg=BG, pady=4)
        prog_frame.pack(fill="x", padx=12)
        self._prog_bar = ttk.Progressbar(prog_frame, variable=self._prog_var,
                                          maximum=100, length=860, mode="determinate")
        self._prog_bar.pack(fill="x")
        self._prog_lbl = tk.Label(prog_frame, text="0 / 0 tasks", font=FONT_SMALL,
                                   bg=BG, fg=MUTED)
        self._prog_lbl.pack(anchor="e")

        # Results table (Treeview)
        table_frame = tk.Frame(self, bg=BG)
        table_frame.pack(fill="both", expand=True, padx=12, pady=6)

        cols = ("puzzle", "size") + tuple(self.COL_ALGO) + ("best_time", "summary")
        self._tree = ttk.Treeview(table_frame, columns=cols, show="headings",
                                   height=14)
        widths = {"puzzle": 140, "size": 50,
                  "FC": 90, "BC": 90, "A*": 90, "BT": 90, "BF": 90,
                  "best_time": 90, "summary": 120}
        for col in cols:
            self._tree.heading(col, text=col.upper().replace("_", " "))
            self._tree.column(col, width=widths.get(col, 80), anchor="center")
        self._tree.column("puzzle",   anchor="w")
        self._tree.column("summary",  anchor="w")

        # Row tag colours
        style = ttk.Style()
        style.configure("Treeview", background=CARD_BG, foreground=TEXT,
                         fieldbackground=CARD_BG, rowheight=22,
                         font=FONT_SMALL)
        style.configure("Treeview.Heading", background=PANEL_BG,
                         foreground=MUTED, font=FONT_SMALL)
        style.map("Treeview", background=[("selected", CELL_HIGHLIGHT)])

        vsb = ttk.Scrollbar(table_frame, orient="vertical",
                             command=self._tree.yview)
        self._tree.configure(yscrollcommand=vsb.set)
        self._tree.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")

        # Pre-populate rows
        self._row_ids: Dict[str, str] = {}
        for fpath in self._file_list:
            fname = os.path.basename(fpath)
            iid = self._tree.insert("", "end",
                values=(fname, "…", "·", "·", "·", "·", "·", "—", "pending"),
                tags=("pending",))
            self._row_ids[fname] = iid
        self._tree.tag_configure("pending",  foreground=MUTED)
        self._tree.tag_configure("running",  foreground=ACCENT5)
        self._tree.tag_configure("done_ok",  foreground=ACCENT3)
        self._tree.tag_configure("done_err", foreground=ACCENT2)

        # Log panel
        log_frame = tk.Frame(self, bg=PANEL_BG)
        log_frame.pack(fill="x", padx=12, pady=(0, 8))
        tk.Label(log_frame, text="  RUN LOG", font=("Consolas", 10, "bold"),
                 bg=PANEL_BG, fg=ACCENT).pack(anchor="w", pady=(4, 0))
        self._log_text = scrolledtext.ScrolledText(
            log_frame, font=FONT_LOG, bg=CARD_BG, fg=TEXT,
            height=7, relief="flat", padx=8, pady=4, state="disabled")
        self._log_text.pack(fill="x")
        for tag, col in [("ok", ACCENT3), ("err", ACCENT2), ("timeout", ACCENT4),
                          ("hdr", ACCENT), ("muted", MUTED), ("info", ACCENT5)]:
            self._log_text.tag_config(tag, foreground=col)

    # ------------------------------------------------------------------
    # Batch execution
    # ------------------------------------------------------------------

    def _start_batch(self):
        self._thread = threading.Thread(target=self._run_batch, daemon=True)
        self._thread.start()

    def _run_batch(self):
        total_tasks = len(self._file_list) * len(self.ALGO_KEYS)
        done_tasks  = 0

        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self._append_log(f"Batch run started at {ts}", "hdr")
        self._append_log(
            f"Puzzles: {len(self._file_list)}  ×  Algorithms: {len(self.ALGO_KEYS)}"
            f"  =  {total_tasks} tasks", "info")
        self._append_log(f"Timeout per task: {TIMEOUT_SECONDS}s  "
                         f"(using multiprocessing — hard kill on timeout)", "muted")
        self._append_log("─" * 60, "muted")
        self._log_lines += [
            f"Futoshiki Batch Run — {ts}",
            f"Timeout: {TIMEOUT_SECONDS}s per task (hard-kill via multiprocessing)",
            "=" * 70,
        ]

        for fpath in self._file_list:
            if self._cancelled.is_set():
                break
            fname = os.path.basename(fpath)

            # Load puzzle metadata (lightweight — just for display)
            try:
                puzzle = FutoshikiPuzzle.from_file(fpath)
                n = puzzle.n
                given = sum(puzzle.grid[i][j] != 0
                            for i in range(n) for j in range(n))
            except Exception as e:
                self._update_row(fname, None, None, error=str(e))
                self._append_log(f"[ERROR] {fname}: {e}", "err")
                done_tasks += len(self.ALGO_KEYS)
                self._update_progress(done_tasks, total_tasks)
                continue

            self._append_log(
                f"\n\u25b6  {fname}  [{n}\u00d7{n}, {given} given]", "hdr")
            self._log_lines.append(f"\n{fname}  [{n}x{n}, {given} given]")
            self._update_row_meta(fname, f"{n}\u00d7{n}")
            row_results: Dict[str, dict] = {}

            for algo_key, algo_name in zip(self.ALGO_KEYS, self.COL_ALGO):
                if self._cancelled.is_set():
                    break

                self._append_log(f"  {algo_name:<20}", "info", newline=False)

                # ── Run in a real subprocess so terminate() actually kills it ──
                q: multiprocessing.Queue = multiprocessing.Queue()
                proc = multiprocessing.Process(
                    target=run_solver_task,
                    args=(q, fpath, algo_key),
                    daemon=True,
                )
                t0 = time.perf_counter()
                proc.start()
                proc.join(timeout=TIMEOUT_SECONDS)
                elapsed = time.perf_counter() - t0

                if proc.is_alive():
                    # Hard-kill: the solver exceeded the time limit
                    proc.terminate()
                    proc.join(timeout=2)
                    if proc.is_alive():
                        proc.kill()   # SIGKILL fallback
                        proc.join()
                    status  = "timeout"
                    stats   = {}
                    err_msg = ""
                else:
                    # Process finished — get result from queue
                    try:
                        res     = q.get_nowait()
                        status  = res.get("status", "error")
                        stats   = res.get("stats",  {})
                        err_msg = res.get("error",  "")
                    except Exception:
                        status  = "error"
                        stats   = {}
                        err_msg = "Worker produced no result"

                result = {
                    "status":  status,
                    "elapsed": elapsed,
                    "stats":   stats,
                    "error":   err_msg,
                }
                row_results[algo_key] = result
                self._results[(fname, algo_key)] = result

                sym   = self.STATUS_SYM.get(status, "?")
                t_str = (f"{elapsed:.4f}s" if status != "timeout"
                         else f">{TIMEOUT_SECONDS}s")
                log_col = {"solved": "ok", "failed": "err",
                           "timeout": "timeout", "error": "err",
                           "no_sol": "err"}.get(status, "muted")
                extra = f"  {err_msg}" if err_msg else ""
                self._append_log(f"{sym} {t_str}{extra}", log_col)

                log_row = f"  {algo_name:<22} {sym}  {t_str}"
                if stats:
                    for k, v in list(stats.items())[:2]:
                        log_row += f"  {k}={v}"
                self._log_lines.append(log_row)

                done_tasks += 1
                self._update_progress(done_tasks, total_tasks)
                self._update_row(fname, algo_key, row_results)

            self._finalise_row(fname, row_results)
            self._save_batch_output(fpath, row_results)   # ← write output file

        self._append_log("\n" + "═" * 60, "hdr")
        self._append_log(
            "Batch run complete." if not self._cancelled.is_set()
            else "Batch run cancelled.", "hdr")
        self._log_lines.append("\n" + "=" * 70)
        self._log_lines.append(
            "Run complete." if not self._cancelled.is_set() else "Cancelled.")

        self.after(0, lambda: self._cancel_btn.config(text="Close",
                                                       command=self.destroy))
        self.after(0, lambda: self._save_btn.config(state="normal"))
        self.after(0, lambda: self._hdr_lbl.config(
            text=f"Done — {done_tasks} tasks completed"))

    # ------------------------------------------------------------------
    # UI update helpers (thread-safe via .after())
    # ------------------------------------------------------------------

    def _update_progress(self, done: int, total: int):
        pct = done / total * 100 if total else 0
        self.after(0, lambda: self._prog_var.set(pct))
        self.after(0, lambda: self._prog_lbl.config(text=f"{done} / {total} tasks"))
        self.after(0, lambda: self._hdr_lbl.config(
            text=f"Running… {done}/{total}  ({pct:.0f}%)"))

    def _update_row_meta(self, fname: str, size_str: str):
        iid = self._row_ids.get(fname)
        if not iid:
            return
        def _do():
            vals = list(self._tree.item(iid, "values"))
            vals[1] = size_str
            self._tree.item(iid, values=vals, tags=("running",))
        self.after(0, _do)

    def _update_row(self, fname: str, algo_key: Optional[str],
                    row_results: Optional[dict], error: str = ""):
        iid = self._row_ids.get(fname)
        if not iid:
            return
        ALGO_IDX = {k: i + 2 for i, k in enumerate(self.ALGO_KEYS)}

        def _do():
            if error:
                vals = list(self._tree.item(iid, "values"))
                vals[-1] = f"Error: {error}"
                self._tree.item(iid, values=vals, tags=("done_err",))
                return
            if row_results is None or algo_key is None:
                return
            vals = list(self._tree.item(iid, "values"))
            r = row_results.get(algo_key, {})
            status = r.get("status", "pending")
            elapsed = r.get("elapsed", 0)
            sym = self.STATUS_SYM.get(status, "?")
            t_str = (f"{elapsed:.4f}s" if status != "timeout" else f">{TIMEOUT_SECONDS}s")
            idx = ALGO_IDX.get(algo_key)
            if idx is not None:
                vals[idx] = f"{sym} {t_str}"
            self._tree.item(iid, values=vals)
        self.after(0, _do)

    def _finalise_row(self, fname: str, row_results: dict):
        iid = self._row_ids.get(fname)
        if not iid:
            return
        def _do():
            vals = list(self._tree.item(iid, "values"))
            solved_times = [r["elapsed"] for r in row_results.values()
                            if r.get("status") == "solved"]
            n_solved  = len(solved_times)
            n_timeout = sum(1 for r in row_results.values() if r.get("status") == "timeout")
            n_total   = len(row_results)
            best = f"{min(solved_times):.4f}s" if solved_times else "—"
            summary = f"{n_solved}/{n_total} solved"
            if n_timeout:
                summary += f", {n_timeout} timeout"
            vals[-2] = best
            vals[-1] = summary
            tag = "done_ok" if n_solved == n_total else ("done_err" if n_solved == 0 else "running")
            self._tree.item(iid, values=vals, tags=(tag,))
        self.after(0, _do)

    def _append_log(self, msg: str, tag: str = "muted", newline: bool = True):
        def _do():
            self._log_text.config(state="normal")
            self._log_text.insert("end", msg + ("\n" if newline else "  "), tag)
            self._log_text.config(state="disabled")
            self._log_text.see("end")
        self.after(0, _do)

    # ------------------------------------------------------------------
    # Log saving
    # ------------------------------------------------------------------

    def _save_log(self):
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        os.makedirs(self._output_dir, exist_ok=True)

        # ── Text summary ──────────────────────────────────────────────
        txt_path = os.path.join(self._output_dir, f"batch_run_{ts}.txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write("\n".join(self._log_lines) + "\n")

        # ── CSV table ─────────────────────────────────────────────────
        csv_path = os.path.join(self._output_dir, f"batch_run_{ts}.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "Puzzle", "Size",
                "Status_FC", "Status_BC", "Status_A*", "Status_BT", "Status_BF",
                "Time_FC(s)", "Time_BC(s)", "Time_A*(s)", "Time_BT(s)", "Time_BF(s)",
                "Best_Solved_Time(s)", "Output_Saved",
            ])
            for fpath in self._file_list:
                fname = os.path.basename(fpath)
                try:
                    p = FutoshikiPuzzle.from_file(fpath)
                    size = f"{p.n}x{p.n}"
                except Exception:
                    size = "?"
                statuses, times = [], []
                for k in self.ALGO_KEYS:
                    r = self._results.get((fname, k), {})
                    statuses.append(r.get("status", "pending"))
                    t = r.get("elapsed", 0)
                    times.append(
                        f"{t:.6f}" if r.get("status") != "timeout"
                        else f">{TIMEOUT_SECONDS}"
                    )
                solved_times = [
                    self._results[(fname, k)]["elapsed"]
                    for k in self.ALGO_KEYS
                    if self._results.get((fname, k), {}).get("status") == "solved"
                ]
                best = f"{min(solved_times):.2f}" if solved_times else ""
                stem      = os.path.splitext(fname)[0]
                out_name  = stem.replace("input", "output") + ".txt"
                out_saved = "Yes" if os.path.isfile(
                    os.path.join(self._output_dir, out_name)) else "No"
                writer.writerow(
                    [fname, size] + statuses + times + [best, out_saved]
                )

        # ── Confirmation ──────────────────────────────────────────────
        msg = f"Log saved:\n  {txt_path}\n  {csv_path}"
        messagebox.showinfo("Saved", msg, parent=self)

    # ------------------------------------------------------------------

    def _save_batch_output(self, fpath: str, row_results: dict):
        """Save output-XX.txt for the first algorithm that solved this puzzle."""
        try:
            puzzle = FutoshikiPuzzle.from_file(fpath)
        except Exception:
            return
        for algo_key in self.ALGO_KEYS:
            if row_results.get(algo_key, {}).get("status") == "solved":
                try:
                    sol = BATCH_SOLVERS[algo_key][1](puzzle).solve()
                    if sol and puzzle.is_valid(sol):
                        os.makedirs(self._output_dir, exist_ok=True)
                        stem     = os.path.splitext(os.path.basename(fpath))[0]
                        out_name = stem.replace("input", "output") + ".txt"
                        out_path = os.path.join(self._output_dir, out_name)
                        puzzle.save_solution(sol, out_path)
                        self._append_log(
                            f"    Saved → {os.path.basename(out_path)}", "ok")
                        self._log_lines.append(f"  Saved: {out_path}")
                except Exception as e:
                    self._append_log(f"    Save failed: {e}", "err")
                break

    def _cancel(self):
        self._cancelled.set()
        self._cancel_btn.config(state="disabled", text="Cancelling…")

    def _on_close(self):
        self._cancelled.set()
        self.destroy()


# ══════════════════════════════════════════════
# Main Application
# ══════════════════════════════════════════════

class FutoshikiGUI:
    def __init__(self, root: tk.Tk, initial_file: Optional[str] = None):
        self.root        = root
        self.puzzle:     Optional[FutoshikiPuzzle] = None
        self.board:      Optional[BoardCanvas] = None
        self._generator: Optional[Generator] = None
        self._steps:     List[Step] = []
        self._cur_step   = -1
        self._running    = False
        self._start_time = 0.0
        self._algo_name  = "Forward Chaining"
        self._current_file: Optional[str] = None

        root.title("Futoshiki Solver — FOL Inference Visualiser")
        root.configure(bg=BG)
        root.resizable(True, True)
        root.minsize(1100, 680)

        self._build_ui()
        self._scan_input_files()

        if initial_file and os.path.isfile(initial_file):
            self._load_puzzle(initial_file)
        elif self._file_list:
            self._load_puzzle(self._file_list[0])

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self):
        # ── Top toolbar ───────────────────────────────────────────────
        toolbar = tk.Frame(self.root, bg=PANEL_BG, height=52, pady=8)
        toolbar.pack(fill="x", side="top")
        toolbar.pack_propagate(False)

        tk.Label(toolbar, text="  FUTOSHIKI", font=("Consolas", 15, "bold"),
                 bg=PANEL_BG, fg=ACCENT).pack(side="left", padx=(8, 16))
        tk.Label(toolbar, text="FOL Inference Visualiser",
                 font=("Consolas", 10), bg=PANEL_BG, fg=MUTED).pack(side="left")

        # File selector
        tk.Label(toolbar, text="Puzzle:", font=FONT_SMALL,
                 bg=PANEL_BG, fg=MUTED).pack(side="left", padx=(24, 4))
        self._file_var = tk.StringVar()
        self._file_combo = ttk.Combobox(toolbar, textvariable=self._file_var,
                                        width=18, font=FONT_SMALL, state="readonly")
        self._file_combo.pack(side="left")
        self._file_combo.bind("<<ComboboxSelected>>", self._on_file_selected)

        self._browse_btn = tk.Button(toolbar, text="Browse…", font=FONT_SMALL,
                                     bg=CARD_BG, fg=TEXT, relief="flat",
                                     activebackground=BORDER, padx=8,
                                     command=self._browse_file)
        self._browse_btn.pack(side="left", padx=4)

        # Run-All button (right side of toolbar)
        self._runall_btn = tk.Button(toolbar, text="⚡  Run All",
                                     font=("Consolas", 10, "bold"),
                                     bg="#1f4e2e", fg=ACCENT3,
                                     activebackground="#2a6e3e",
                                     activeforeground=ACCENT3,
                                     relief="flat", padx=12, pady=2,
                                     cursor="hand2",
                                     command=self._open_batch_window)
        self._runall_btn.pack(side="right", padx=12)

        # Algorithm selector
        tk.Label(toolbar, text="Algorithm:", font=FONT_SMALL,
                 bg=PANEL_BG, fg=MUTED).pack(side="left", padx=(16, 4))
        self._algo_var = tk.StringVar(value="fc")
        for key, (label, _) in STEP_GENERATORS.items():
            short = {"fc": "FC", "bc": "BC", "astar": "A*", "bt": "BT", "bf": "BF"}[key]
            rb = tk.Radiobutton(toolbar, text=short, variable=self._algo_var,
                                value=key, font=FONT_SMALL,
                                bg=PANEL_BG, fg=TEXT,
                                selectcolor=CARD_BG, activebackground=PANEL_BG,
                                command=self._on_algo_change)
            rb.pack(side="left", padx=2)

        # ── Main content ──────────────────────────────────────────────
        content = tk.Frame(self.root, bg=BG)
        content.pack(fill="both", expand=True)

        # Left: board + controls
        left = tk.Frame(content, bg=BG)
        left.pack(side="left", fill="y", padx=16, pady=12)

        self._board_frame = tk.Frame(left, bg=BG)
        self._board_frame.pack()

        self._controls_frame = tk.Frame(left, bg=BG, pady=10)
        self._controls_frame.pack(fill="x")
        self._build_controls(self._controls_frame)

        # Middle: KB log
        mid = tk.Frame(content, bg=BG)
        mid.pack(side="left", fill="both", expand=True, padx=(0, 8), pady=12)
        self._log = KBLogPanel(mid)
        self._log.pack(fill="both", expand=True)

        # Right: stats / inspector
        right = tk.Frame(content, bg=PANEL_BG, width=230)
        right.pack(side="right", fill="y", padx=(0, 12), pady=12)
        right.pack_propagate(False)
        self._stats = StatsPanel(right)
        self._stats.pack(fill="both", expand=True)

    def _build_controls(self, parent):
        # Speed slider
        row1 = tk.Frame(parent, bg=BG)
        row1.pack(fill="x", pady=4)
        tk.Label(row1, text="Speed:", font=FONT_SMALL, bg=BG, fg=MUTED).pack(side="left")
        self._speed_var = tk.DoubleVar(value=0.05)
        speed_sl = ttk.Scale(row1, from_=0.001, to=0.8,
                             variable=self._speed_var, orient="horizontal", length=140)
        speed_sl.pack(side="left", padx=6)
        tk.Label(row1, text="Slow", font=FONT_SMALL, bg=BG, fg=MUTED).pack(side="left")

        # Buttons
        row2 = tk.Frame(parent, bg=BG)
        row2.pack(fill="x", pady=4)

        btn_cfg = dict(font=FONT_SMALL, relief="flat", padx=10, pady=5,
                       activebackground=BORDER, cursor="hand2")

        self._solve_btn = tk.Button(row2, text="▶  Auto Solve",
                                    bg=ACCENT, fg="#000000",
                                    activeforeground="#000000",
                                    command=self._start_auto, **btn_cfg)
        self._solve_btn.pack(side="left", padx=2)

        self._step_btn = tk.Button(row2, text="▷  Step",
                                   bg=CARD_BG, fg=TEXT,
                                   command=self._do_step, **btn_cfg)
        self._step_btn.pack(side="left", padx=2)

        self._pause_btn = tk.Button(row2, text="⏸  Pause",
                                    bg=CARD_BG, fg=TEXT,
                                    command=self._pause, state="disabled",
                                    **btn_cfg)
        self._pause_btn.pack(side="left", padx=2)

        self._reset_btn = tk.Button(row2, text="↺  Reset",
                                    bg=CARD_BG, fg=ACCENT2,
                                    command=self._reset, **btn_cfg)
        self._reset_btn.pack(side="left", padx=2)

        # Status bar
        self._status_var = tk.StringVar(value="Load a puzzle to begin.")
        self._status_lbl = tk.Label(parent, textvariable=self._status_var,
                                    font=FONT_SMALL, bg=BG, fg=MUTED,
                                    wraplength=420, justify="left")
        self._status_lbl.pack(anchor="w", pady=4)

    # ------------------------------------------------------------------
    # File management
    # ------------------------------------------------------------------

    def _scan_input_files(self):
        base = os.path.join(os.path.dirname(__file__), "Inputs")
        self._file_list = []
        if os.path.isdir(base):
            self._file_list = sorted(
                os.path.join(base, f)
                for f in os.listdir(base)
                if f.startswith("input") and f.endswith(".txt")
            )
        names = [os.path.basename(f) for f in self._file_list]
        self._file_combo["values"] = names
        if names:
            self._file_combo.set(names[0])

    def _on_file_selected(self, _=None):
        idx = self._file_combo.current()
        if 0 <= idx < len(self._file_list):
            self._load_puzzle(self._file_list[idx])

    def _browse_file(self):
        path = filedialog.askopenfilename(
            title="Open Futoshiki puzzle",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")]
        )
        if path:
            self._load_puzzle(path)

    def _load_puzzle(self, path: str):
        self._reset()
        try:
            puzzle = FutoshikiPuzzle.from_file(path)
        except Exception as e:
            messagebox.showerror("Load error", str(e))
            return
        self.puzzle = puzzle
        self._current_file = path
        self._rebuild_board()
        self._on_algo_change()
        n = puzzle.n
        given = sum(puzzle.grid[i][j] != 0 for i in range(n) for j in range(n))
        self._set_status(f"Loaded {os.path.basename(path)}  [{n}×{n}, {given} given]")

    def _rebuild_board(self):
        for w in self._board_frame.winfo_children():
            w.destroy()
        if self.puzzle is None:
            return
        self.board = BoardCanvas(self._board_frame, self.puzzle)
        self.board.pack()
        self.board.bind("<<CellSelected>>", self._on_cell_selected)
        self.board.redraw()

    # ------------------------------------------------------------------
    # Solver lifecycle
    # ------------------------------------------------------------------

    def _open_batch_window(self):
        """Open the Batch Run window and run all puzzles × all algorithms."""
        if not self._file_list:
            messagebox.showwarning("No puzzles", "No input-*.txt files found in Inputs/.")
            return
        inp_parent = os.path.dirname(os.path.dirname(
            os.path.abspath(self._file_list[0])))
        out_dir = os.path.join(inp_parent, "Outputs")
        os.makedirs(out_dir, exist_ok=True)
        BatchRunWindow(self.root, self._file_list, out_dir)

    def _on_algo_change(self):
        key = self._algo_var.get()
        self._algo_name, gen_fn = STEP_GENERATORS[key]
        if self.puzzle:
            self._generator = gen_fn(self.puzzle)
            self._steps = []
            self._cur_step = -1

    def _prepare_generator(self):
        key = self._algo_var.get()
        self._algo_name, gen_fn = STEP_GENERATORS[key]
        if self.puzzle:
            self._generator = gen_fn(self.puzzle)
        self._steps = []
        self._cur_step = -1
        self._start_time = time.perf_counter()

    def _do_step(self):
        if self.puzzle is None:
            return
        if self._generator is None or self._cur_step == -1 and not self._steps:
            self._prepare_generator()
            self._log.clear()

        try:
            step = next(self._generator)
            self._steps.append(step)
            self._cur_step = len(self._steps) - 1
            self._apply_step(step)
        except StopIteration:
            self._set_status("No more steps.")

    def _apply_step(self, step: Step):
        elapsed = time.perf_counter() - self._start_time
        if self.board:
            self.board.update_state(step)
        self._log.add_step(step)
        self._stats.update_step(self._algo_name, len(self._steps), step, elapsed)
        self._set_status(step.description)

        if step.kind == "done":
            self._running = False
            self._solve_btn.config(state="normal")
            self._pause_btn.config(state="disabled")
            self._set_status(f"✓ {step.description}  [{elapsed:.4f}s]")
            self._save_current_solution(step.grid)   # ← write output file

        if step.kind == "conflict":
            self._running = False
            self._solve_btn.config(state="normal")
            self._pause_btn.config(state="disabled")

    def _save_current_solution(self, grid):
        """Write Outputs/output-XX.txt whenever a solve completes in the GUI."""
        if self.puzzle is None or not self._current_file:
            return
        try:
            inp_abs   = os.path.abspath(self._current_file)
            inp_dir   = os.path.dirname(inp_abs)
            # Outputs/ lives one level up from Inputs/  (Source/Outputs/)
            out_dir   = os.path.join(os.path.dirname(inp_dir), "Outputs")
            if not os.path.isdir(os.path.dirname(inp_dir)):
                out_dir = os.path.join(inp_dir, "Outputs")
            os.makedirs(out_dir, exist_ok=True)
            basename  = os.path.splitext(os.path.basename(inp_abs))[0]
            out_name  = basename.replace("input", "output") + ".txt"
            out_path  = os.path.join(out_dir, out_name)
            self.puzzle.save_solution(grid, out_path)
            # Append save notice to current status
            cur = self._status_var.get()
            self._status_var.set(cur + f"  |  Saved → {os.path.basename(out_path)}")
        except Exception as e:
            self._set_status(f"Warning: could not save output: {e}")

    def _start_auto(self):
        if self.puzzle is None:
            return
        if not self._steps:
            self._prepare_generator()
            self._log.clear()
        self._running = True
        self._solve_btn.config(state="disabled")
        self._pause_btn.config(state="normal")
        self._auto_step()

    def _auto_step(self):
        if not self._running:
            return
        if self._generator is None:
            return
        try:
            step = next(self._generator)
            self._steps.append(step)
            self._cur_step = len(self._steps) - 1
            self._apply_step(step)
            if step.kind not in ("done", "conflict") and self._running:
                delay = max(1, int(self._speed_var.get() * 1000))
                self.root.after(delay, self._auto_step)
        except StopIteration:
            self._running = False
            self._solve_btn.config(state="normal")
            self._pause_btn.config(state="disabled")

    def _pause(self):
        self._running = False
        self._solve_btn.config(state="normal")
        self._pause_btn.config(state="disabled")
        self._set_status("Paused. Press ▶ to continue or ▷ to step.")

    def _reset(self):
        self._running    = False
        self._generator  = None
        self._steps      = []
        self._cur_step   = -1
        self._start_time = 0.0
        if self.board:
            self.board.reset()
        self._log.clear()
        self._solve_btn.config(state="normal")
        self._pause_btn.config(state="disabled")
        self._set_status("Reset. Press ▶ Auto Solve or ▷ Step.")
        if self.puzzle:
            self._on_algo_change()

    # ------------------------------------------------------------------
    # Cell inspector
    # ------------------------------------------------------------------

    def _on_cell_selected(self, _=None):
        if not self.board:
            return
        cell   = self.board._selected
        domain = self.board.get_selected_domain()
        self._stats.update_domain(cell, domain)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _set_status(self, msg: str):
        # Truncate to avoid huge one-liners
        if len(msg) > 120:
            msg = msg[:117] + "…"
        self._status_var.set(msg)

    def _on_algo_change(self):
        key = self._algo_var.get()
        self._algo_name = STEP_GENERATORS[key][0]
        self._generator = None
        self._steps = []
        self._cur_step = -1


# ══════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════

def main():
    initial = sys.argv[1] if len(sys.argv) > 1 else None

    root = tk.Tk()

    # Style ttk widgets to match dark theme
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure("TCombobox",
                    fieldbackground=CARD_BG, background=CARD_BG,
                    foreground=TEXT, selectbackground=BORDER,
                    bordercolor=BORDER, arrowcolor=MUTED)
    style.configure("TScale", background=BG, troughcolor=CARD_BG)
    style.map("TCombobox", fieldbackground=[("readonly", CARD_BG)])

    app = FutoshikiGUI(root, initial_file=initial)
    root.mainloop()


if __name__ == "__main__":
    main()
