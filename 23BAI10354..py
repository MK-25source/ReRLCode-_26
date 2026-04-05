"""
╔══════════════════════════════════════════════════════════════════════════════╗
║          RL TAXI NAVIGATION  —  Q-Learning  (Pure Python + Tkinter)        ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Run:  python rl_taxi.py                                                    ║
║  Requires Python 3.8+  (tkinter is part of the standard library)           ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Controls (Manual mode):                                                    ║
║    Arrow keys  — move taxi                                                  ║
║    P           — pickup passenger                                           ║
║    D           — dropoff passenger                                          ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import tkinter as tk
from tkinter import ttk, font as tkfont
import random
import math
import time
from collections import deque


# ══════════════════════════════════════════════════════════════════════════════
#  ENVIRONMENT
# ══════════════════════════════════════════════════════════════════════════════

ROWS, COLS = 5, 5

# Wall positions: set of (row, col)
WALLS = {(0, 1), (1, 1), (0, 3), (2, 3), (3, 3)}

# Fixed pickup / dropoff candidate spots (corners + centre)
SPOTS = [(0, 0), (0, 4), (4, 0), (4, 4), (2, 2)]

# Actions: 0=Up 1=Down 2=Right 3=Left 4=Pickup 5=Dropoff
ACTIONS      = 6
DIRS         = [(-1, 0), (1, 0), (0, 1), (0, -1)]
DIR_NAMES    = ["↑", "↓", "→", "←"]
ACTION_NAMES = ["↑ Up", "↓ Down", "→ Right", "← Left", "🛎 Pickup", "📍 Dropoff"]

# Rewards
R_STEP    = -1
R_WALL    = -2
R_ILLEGAL = -10
R_PICKUP  = +10
R_DROPOFF = +20


def is_wall(r, c):
    return (r, c) in WALLS


def valid(r, c):
    return 0 <= r < ROWS and 0 <= c < COLS and not is_wall(r, c)


# ══════════════════════════════════════════════════════════════════════════════
#  Q-LEARNING AGENT
# ══════════════════════════════════════════════════════════════════════════════

class TaxiEnv:
    """Stateful taxi environment — call reset() then step() repeatedly."""

    def __init__(self):
        self.reset()

    def reset(self):
        # Random valid taxi start
        while True:
            r, c = random.randrange(ROWS), random.randrange(COLS)
            if not is_wall(r, c):
                self.taxi_r, self.taxi_c = r, c
                break
        # Random distinct pickup / dropoff spots
        self.pickup_idx  = random.randrange(len(SPOTS))
        while True:
            self.dropoff_idx = random.randrange(len(SPOTS))
            if self.dropoff_idx != self.pickup_idx:
                break
        self.has_passenger = False
        self.steps         = 0
        self.ep_reward     = 0
        self.trail         = set()
        return self._state()

    def _state(self):
        return (self.taxi_r, self.taxi_c,
                self.pickup_idx, self.dropoff_idx,
                int(self.has_passenger))

    def step(self, action):
        reward = R_STEP
        done   = False
        info   = ""

        if action < 4:                          # movement
            dr, dc = DIRS[action]
            nr, nc = self.taxi_r + dr, self.taxi_c + dc
            if valid(nr, nc):
                self.trail.add((self.taxi_r, self.taxi_c))
                self.taxi_r, self.taxi_c = nr, nc
            else:
                reward = R_WALL
                info   = "wall"
        elif action == 4:                       # pickup
            pr, pc = SPOTS[self.pickup_idx]
            if not self.has_passenger and self.taxi_r == pr and self.taxi_c == pc:
                self.has_passenger = True
                reward = R_PICKUP
                info   = "pickup"
            else:
                reward = R_ILLEGAL
                info   = "bad_pickup"
        else:                                   # dropoff
            dr, dc = SPOTS[self.dropoff_idx]
            if self.has_passenger and self.taxi_r == dr and self.taxi_c == dc:
                reward = R_DROPOFF
                done   = True
                info   = "delivered"
            else:
                reward = R_ILLEGAL
                info   = "bad_dropoff"

        self.steps     += 1
        self.ep_reward += reward
        return self._state(), reward, done, info


class QLearner:
    """Tabular Q-Learning with ε-greedy exploration."""

    def __init__(self, alpha=0.30, gamma=0.95, eps=1.0,
                 eps_min=0.05, eps_decay=0.015):
        self.alpha     = alpha
        self.gamma     = gamma
        self.eps       = eps
        self.eps_min   = eps_min
        self.eps_decay = eps_decay
        self.Q         = {}          # state -> [q0..q5]

    def _get(self, state):
        if state not in self.Q:
            self.Q[state] = [0.0] * ACTIONS
        return self.Q[state]

    def best_action(self, state):
        q = self._get(state)
        return max(range(ACTIONS), key=lambda a: q[a])

    def choose_action(self, state):
        if random.random() < self.eps:
            return random.randrange(ACTIONS)
        return self.best_action(state)

    def update(self, s, a, r, s2, done):
        q      = self._get(s)
        q2     = self._get(s2)
        target = r + (0 if done else self.gamma * max(q2))
        q[a]  += self.alpha * (target - q[a])

    def decay_eps(self):
        self.eps = max(self.eps_min, self.eps * (1 - self.eps_decay))

    def reset(self):
        self.Q   = {}
        self.eps = 1.0

    @property
    def n_states(self):
        return len(self.Q)


# ══════════════════════════════════════════════════════════════════════════════
#  COLOUR PALETTE
# ══════════════════════════════════════════════════════════════════════════════

BG       = "#1a1a2e"
PANEL    = "#16213e"
ACCENT   = "#0f3460"
TAXI_C   = "#F5B400"
GREEN    = "#00b894"
RED      = "#e17055"
BLUE     = "#74b9ff"
WHITE    = "#f0f0f0"
GRAY     = "#888888"
ROAD     = "#2a2a3d"
WALL_C   = "#111111"
TRAIL_C  = "#2e2a1a"

CELL_BG  = ROAD
TAXI_BG  = "#1a1a2e"
PICK_BG  = "#0d2b24"
DROP_BG  = "#2b1a13"

CHART_LINE = TAXI_C
CHART_FILL = "#332800"
ZERO_LINE  = "#1a4a3a"


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN APPLICATION
# ══════════════════════════════════════════════════════════════════════════════

class App(tk.Tk):

    MAX_STEPS_PER_EP = 200
    LOG_LINES        = 14
    CHART_HISTORY    = 80

    def __init__(self):
        super().__init__()
        self.title("🚕  RL Taxi Navigation — Q-Learning")
        self.configure(bg=BG)
        self.resizable(True, True)
        self.minsize(960, 620)

        # ── State ─────────────────────────────────────────────────────────────
        self.env       = TaxiEnv()
        self.agent     = QLearner()
        self.mode      = "rl"        # "rl" | "manual" | "demo"
        self.running   = False
        self.timer_id  = None

        self.episode       = 0
        self.total_steps   = 0
        self.best_reward   = None
        self.reward_hist   = deque(maxlen=self.CHART_HISTORY)
        self.log_lines     = deque(maxlen=self.LOG_LINES)
        self.manual_reward = 0

        # ── Build UI ──────────────────────────────────────────────────────────
        self._build_fonts()
        self._build_layout()
        self._bind_keys()

        # ── Initial render ────────────────────────────────────────────────────
        self.after(50, self._draw_grid)
        self._update_stats()
        self._draw_chart()
        self._add_log("Ready — press  ▶ Train  to begin Q-learning!", "info")

    # ── Fonts ─────────────────────────────────────────────────────────────────

    def _build_fonts(self):
        self.f_mono_sm  = tkfont.Font(family="Courier",       size=9)
        self.f_mono_md  = tkfont.Font(family="Courier",       size=11)
        self.f_mono_lg  = tkfont.Font(family="Courier",       size=18, weight="bold")
        self.f_sans_sm  = tkfont.Font(family="Helvetica",     size=10)
        self.f_sans_md  = tkfont.Font(family="Helvetica",     size=12)
        self.f_sans_lg  = tkfont.Font(family="Helvetica",     size=14, weight="bold")
        self.f_title    = tkfont.Font(family="Courier",       size=16, weight="bold")
        self.f_emoji    = tkfont.Font(family="Segoe UI Emoji", size=18)

    # ── Layout ────────────────────────────────────────────────────────────────

    def _build_layout(self):
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=3)
        self.grid_columnconfigure(1, weight=0)

        # Left frame
        left = tk.Frame(self, bg=BG)
        left.grid(row=0, column=0, sticky="nsew", padx=0, pady=0)
        left.grid_rowconfigure(1, weight=1)
        left.grid_columnconfigure(0, weight=1)

        # Right panel
        right = tk.Frame(self, bg=PANEL, width=320)
        right.grid(row=0, column=1, sticky="nsew")
        right.grid_propagate(False)
        right.grid_columnconfigure(0, weight=1)

        self._build_left(left)
        self._build_right(right)

    # ─────────────────────────── LEFT ─────────────────────────────────────────

    def _build_left(self, parent):
        # Header
        hdr = tk.Frame(parent, bg=BG)
        hdr.grid(row=0, column=0, sticky="ew", padx=20, pady=(16, 8))

        tk.Label(hdr, text="🚕  RL Taxi Navigation", font=self.f_title,
                 bg=BG, fg=TAXI_C).pack(side="left")

        self.phase_var = tk.StringVar(value="IDLE")
        self.phase_lbl = tk.Label(hdr, textvariable=self.phase_var,
                                  font=self.f_mono_sm, bg=ACCENT, fg=GRAY,
                                  padx=8, pady=3, relief="flat")
        self.phase_lbl.pack(side="left", padx=12)

        self.eps_lbl = tk.Label(hdr, text="ε: 1.00", font=self.f_mono_sm,
                                bg=BG, fg=GRAY)
        self.eps_lbl.pack(side="right")

        # Grid canvas
        grid_wrap = tk.Frame(parent, bg=ACCENT, bd=0)
        grid_wrap.grid(row=1, column=0, sticky="nsew", padx=20, pady=4)
        grid_wrap.grid_rowconfigure(0, weight=1)
        grid_wrap.grid_columnconfigure(0, weight=1)

        self.grid_canvas = tk.Canvas(grid_wrap, bg=ACCENT, highlightthickness=0)
        self.grid_canvas.grid(row=0, column=0, sticky="nsew", padx=16, pady=16)
        self.grid_canvas.bind("<Configure>", lambda e: self._draw_grid())

        # Legend
        leg = tk.Frame(parent, bg=BG)
        leg.grid(row=2, column=0, sticky="ew", padx=20, pady=(4, 2))
        for txt, clr in [("Taxi", TAXI_C), ("Pickup", GREEN),
                          ("Dropoff", RED), ("Wall", "#555"), ("Trail", "#554")]:
            dot = tk.Canvas(leg, width=10, height=10, bg=BG, highlightthickness=0)
            dot.create_oval(1, 1, 9, 9, fill=clr, outline="")
            dot.pack(side="left", padx=(4, 2))
            tk.Label(leg, text=txt, font=self.f_sans_sm, bg=BG,
                     fg=GRAY).pack(side="left", padx=(0, 10))

        # Chart
        chart_lbl = tk.Label(parent, text="EPISODE REWARD HISTORY",
                              font=self.f_mono_sm, bg=BG, fg=GRAY)
        chart_lbl.grid(row=3, column=0, sticky="w", padx=22, pady=(6, 2))

        self.chart_canvas = tk.Canvas(parent, bg=ACCENT, height=80,
                                      highlightthickness=0, bd=0)
        self.chart_canvas.grid(row=4, column=0, sticky="ew",
                               padx=20, pady=(0, 16))

    # ─────────────────────────── RIGHT ────────────────────────────────────────

    def _build_right(self, parent):
        pad = {"padx": 14, "pady": 4}

        row = 0

        # ── Stats ──────────────────────────────────────────────────────────
        tk.Label(parent, text="STATISTICS", font=self.f_mono_sm,
                 bg=PANEL, fg=TAXI_C).grid(row=row, column=0,
                                            sticky="w", **pad, pady=(16, 2))
        row += 1

        stat_frame = tk.Frame(parent, bg=PANEL)
        stat_frame.grid(row=row, column=0, sticky="ew", **pad)
        stat_frame.grid_columnconfigure((0, 1), weight=1)
        row += 1

        self.sv_ep    = tk.StringVar(value="0")
        self.sv_steps = tk.StringVar(value="0")
        self.sv_rew   = tk.StringVar(value="0")
        self.sv_best  = tk.StringVar(value="—")
        self.sv_total = tk.StringVar(value="0")
        self.sv_qst   = tk.StringVar(value="0")

        specs = [
            ("Episode",   self.sv_ep,    TAXI_C,  0, 0),
            ("Ep Steps",  self.sv_steps, WHITE,   0, 1),
            ("Ep Reward", self.sv_rew,   WHITE,   1, 0),
            ("Best",      self.sv_best,  GREEN,   1, 1),
            ("Total Steps",self.sv_total,WHITE,   2, 0),
            ("Q-States",  self.sv_qst,   TAXI_C,  2, 1),
        ]
        self.rew_lbl = None
        for label, var, clr, r, c in specs:
            f = tk.Frame(stat_frame, bg=ACCENT, padx=8, pady=6)
            f.grid(row=r, column=c, sticky="ew", padx=3, pady=3)
            tk.Label(f, text=label.upper(), font=self.f_mono_sm,
                     bg=ACCENT, fg=GRAY).pack(anchor="w")
            lbl = tk.Label(f, textvariable=var, font=self.f_mono_lg,
                           bg=ACCENT, fg=clr)
            lbl.pack(anchor="w")
            if label == "Ep Reward":
                self.rew_lbl = lbl

        # Epsilon bar
        self.eps_bar_var = tk.DoubleVar(value=1.0)
        eps_bar_frame = tk.Frame(parent, bg=PANEL)
        eps_bar_frame.grid(row=row, column=0, sticky="ew", padx=14, pady=(4, 0))
        eps_bar_frame.grid_columnconfigure(0, weight=1)
        row += 1

        self.eps_canvas = tk.Canvas(eps_bar_frame, height=7, bg=ACCENT,
                                    highlightthickness=0)
        self.eps_canvas.grid(row=0, column=0, sticky="ew")
        self.eps_canvas.bind("<Configure>", lambda e: self._draw_eps_bar())

        tk.Label(parent, text="Exploration ε (decays toward 0.05)",
                 font=self.f_mono_sm, bg=PANEL, fg=GRAY).grid(
            row=row, column=0, sticky="w", padx=14, pady=(2, 6))
        row += 1

        # ── Hyperparameters ────────────────────────────────────────────────
        sep1 = tk.Frame(parent, bg=ACCENT, height=1)
        sep1.grid(row=row, column=0, sticky="ew", padx=14, pady=6)
        row += 1

        tk.Label(parent, text="HYPERPARAMETERS", font=self.f_mono_sm,
                 bg=PANEL, fg=TAXI_C).grid(row=row, column=0,
                                            sticky="w", **pad, pady=(2, 2))
        row += 1

        hp_frame = tk.Frame(parent, bg=PANEL)
        hp_frame.grid(row=row, column=0, sticky="ew", padx=14)
        hp_frame.grid_columnconfigure(1, weight=1)
        row += 1

        self.sv_alpha = tk.DoubleVar(value=0.30)
        self.sv_gamma = tk.DoubleVar(value=0.95)
        self._hp_row(hp_frame, "α (learning rate)",  self.sv_alpha, 0.01, 0.99, 0, self._on_alpha)
        self._hp_row(hp_frame, "γ (discount)",        self.sv_gamma, 0.50, 0.99, 1, self._on_gamma)

        # ── Mode tabs ──────────────────────────────────────────────────────
        sep2 = tk.Frame(parent, bg=ACCENT, height=1)
        sep2.grid(row=row, column=0, sticky="ew", padx=14, pady=6)
        row += 1

        tk.Label(parent, text="CONTROLS", font=self.f_mono_sm,
                 bg=PANEL, fg=TAXI_C).grid(row=row, column=0,
                                            sticky="w", **pad, pady=(2, 4))
        row += 1

        tabs = tk.Frame(parent, bg=PANEL)
        tabs.grid(row=row, column=0, sticky="ew", padx=14, pady=(0, 6))
        row += 1

        self.btn_tab_rl     = self._tab_btn(tabs, "🤖 Auto RL",  lambda: self.set_mode("rl"),     True)
        self.btn_tab_manual = self._tab_btn(tabs, "🕹 Manual",   lambda: self.set_mode("manual"), False)
        self.btn_tab_rl.pack(side="left", padx=(0, 4))
        self.btn_tab_manual.pack(side="left")

        # RL control buttons
        self.rl_frame = tk.Frame(parent, bg=PANEL)
        self.rl_frame.grid(row=row, column=0, sticky="ew", padx=14)
        row += 1

        btn_row1 = tk.Frame(self.rl_frame, bg=PANEL)
        btn_row1.pack(fill="x", pady=(0, 4))
        self.btn_train = self._btn(btn_row1, "▶  Train",       self.start_training, TAXI_C, "#111")
        self.btn_stop  = self._btn(btn_row1, "⏸  Pause",       self.stop_training,  ACCENT, WHITE)
        self.btn_train.pack(side="left", expand=True, fill="x", padx=(0, 4))
        self.btn_stop.pack(side="left",  expand=True, fill="x")

        btn_row2 = tk.Frame(self.rl_frame, bg=PANEL)
        btn_row2.pack(fill="x", pady=(0, 4))
        self._btn(btn_row2, "🎯 Demo (Greedy)", self.run_demo,  ACCENT, WHITE, sm=True).pack(
            side="left", expand=True, fill="x", padx=(0, 4))
        self._btn(btn_row2, "↺ Full Reset",     self.reset_all, ACCENT, WHITE, sm=True).pack(
            side="left", expand=True, fill="x")

        speed_row = tk.Frame(self.rl_frame, bg=PANEL)
        speed_row.pack(fill="x")
        tk.Label(speed_row, text="Speed", font=self.f_sans_sm,
                 bg=PANEL, fg=GRAY).pack(side="left")
        self.speed_var = tk.IntVar(value=40)
        tk.Scale(speed_row, from_=1, to=300, orient="horizontal",
                 variable=self.speed_var, bg=PANEL, fg=WHITE,
                 troughcolor=ACCENT, highlightthickness=0,
                 showvalue=False, length=120).pack(side="left", padx=6)
        self.speed_lbl = tk.Label(speed_row, text="40 ms",
                                  font=self.f_mono_sm, bg=PANEL, fg=GRAY)
        self.speed_lbl.pack(side="left")
        self.speed_var.trace_add("write", lambda *_: self.speed_lbl.config(
            text=f"{self.speed_var.get()} ms"))

        # Manual controls
        self.manual_frame = tk.Frame(parent, bg=PANEL)
        self.manual_frame.grid(row=row, column=0, sticky="ew", padx=14)
        row += 1

        tk.Label(self.manual_frame,
                 text="Arrow keys · P = pickup · D = dropoff",
                 font=self.f_sans_sm, bg=PANEL, fg=GRAY).pack(pady=(0, 6))

        dpad = tk.Frame(self.manual_frame, bg=PANEL)
        dpad.pack()
        self._dpad_btn(dpad, "↑", lambda: self.manual_move(0)).grid(row=0, column=1, padx=3, pady=3)
        self._dpad_btn(dpad, "←", lambda: self.manual_move(3)).grid(row=1, column=0, padx=3, pady=3)
        self._dpad_btn(dpad, "→", lambda: self.manual_move(2)).grid(row=1, column=2, padx=3, pady=3)
        self._dpad_btn(dpad, "↓", lambda: self.manual_move(1)).grid(row=2, column=1, padx=3, pady=3)

        act_row = tk.Frame(self.manual_frame, bg=PANEL)
        act_row.pack(fill="x", pady=6)
        self._btn(act_row, "🛎 Pickup (P)",   lambda: self.manual_action(4), TAXI_C, "#111", sm=True).pack(
            side="left", expand=True, fill="x", padx=(0, 4))
        self._btn(act_row, "📍 Dropoff (D)",  lambda: self.manual_action(5), ACCENT, WHITE, sm=True).pack(
            side="left", expand=True, fill="x")
        self._btn(self.manual_frame, "↺ New Episode", self.reset_episode, ACCENT, WHITE, sm=True).pack(
            fill="x")

        self.manual_rew_lbl = tk.Label(self.manual_frame,
                                       text="Manual reward: 0",
                                       font=self.f_mono_sm, bg=PANEL, fg=TAXI_C)
        self.manual_rew_lbl.pack(pady=(4, 0))

        self.manual_frame.grid_remove()   # hidden by default

        # ── Event log ──────────────────────────────────────────────────────
        sep3 = tk.Frame(parent, bg=ACCENT, height=1)
        sep3.grid(row=row, column=0, sticky="ew", padx=14, pady=6)
        row += 1

        tk.Label(parent, text="EVENT LOG", font=self.f_mono_sm,
                 bg=PANEL, fg=TAXI_C).grid(row=row, column=0,
                                            sticky="w", **pad, pady=(2, 2))
        row += 1

        log_frame = tk.Frame(parent, bg=ACCENT, bd=0)
        log_frame.grid(row=row, column=0, sticky="ew", padx=14, pady=(0, 6))
        log_frame.grid_columnconfigure(0, weight=1)
        row += 1

        self.log_text = tk.Text(log_frame, height=7, bg=ACCENT, fg=GRAY,
                                font=self.f_mono_sm, bd=0, relief="flat",
                                state="disabled", wrap="word",
                                insertbackground=WHITE)
        self.log_text.grid(row=0, column=0, sticky="ew", padx=8, pady=6)
        self.log_text.tag_config("info",     foreground=BLUE)
        self.log_text.tag_config("reward",   foreground=GREEN)
        self.log_text.tag_config("penalty",  foreground=RED)
        self.log_text.tag_config("delivery", foreground=TAXI_C)

        # ── Q-table preview ────────────────────────────────────────────────
        sep4 = tk.Frame(parent, bg=ACCENT, height=1)
        sep4.grid(row=row, column=0, sticky="ew", padx=14, pady=6)
        row += 1

        tk.Label(parent, text="Q-TABLE PREVIEW (top states)",
                 font=self.f_mono_sm, bg=PANEL, fg=TAXI_C).grid(
            row=row, column=0, sticky="w", **pad, pady=(2, 2))
        row += 1

        self.qtable_text = tk.Text(parent, height=5, bg=ACCENT, fg=GRAY,
                                   font=self.f_mono_sm, bd=0, relief="flat",
                                   state="disabled", wrap="none")
        self.qtable_text.grid(row=row, column=0, sticky="ew", padx=14, pady=(0, 10))
        row += 1

    # ── Widget helpers ─────────────────────────────────────────────────────────

    def _hp_row(self, parent, label, var, lo, hi, row, cmd):
        tk.Label(parent, text=label, font=self.f_sans_sm,
                 bg=PANEL, fg=GRAY).grid(row=row, column=0, sticky="w", pady=2)
        sc = tk.Scale(parent, from_=lo, to=hi, resolution=0.01,
                      orient="horizontal", variable=var, command=cmd,
                      bg=PANEL, fg=WHITE, troughcolor=ACCENT,
                      highlightthickness=0, showvalue=True, length=160,
                      digits=3)
        sc.grid(row=row, column=1, sticky="ew", padx=(8, 0), pady=2)

    def _btn(self, parent, text, cmd, bg=ACCENT, fg=WHITE, sm=False):
        f = self.f_sans_sm if sm else self.f_sans_md
        b = tk.Button(parent, text=text, command=cmd, bg=bg, fg=fg,
                      font=f, relief="flat", bd=0, padx=10, pady=5,
                      activebackground=BLUE, activeforeground="#111",
                      cursor="hand2")
        return b

    def _tab_btn(self, parent, text, cmd, active):
        bg = TAXI_C if active else ACCENT
        fg = "#111" if active else GRAY
        b  = tk.Button(parent, text=text, command=cmd, bg=bg, fg=fg,
                       font=self.f_sans_sm, relief="flat", bd=0,
                       padx=10, pady=4, cursor="hand2")
        return b

    def _dpad_btn(self, parent, sym, cmd):
        return tk.Button(parent, text=sym, command=cmd, bg=ACCENT, fg=WHITE,
                         font=self.f_sans_lg, width=3, relief="flat", bd=0,
                         padx=6, pady=6, cursor="hand2",
                         activebackground=TAXI_C, activeforeground="#111")

    # ── Hyperparameter callbacks ───────────────────────────────────────────────

    def _on_alpha(self, _=None):
        self.agent.alpha = round(self.sv_alpha.get(), 2)

    def _on_gamma(self, _=None):
        self.agent.gamma = round(self.sv_gamma.get(), 2)

    # ── Key bindings ───────────────────────────────────────────────────────────

    def _bind_keys(self):
        self.bind("<Up>",    lambda e: self.manual_move(0))
        self.bind("<Down>",  lambda e: self.manual_move(1))
        self.bind("<Right>", lambda e: self.manual_move(2))
        self.bind("<Left>",  lambda e: self.manual_move(3))
        self.bind("p",       lambda e: self.manual_action(4))
        self.bind("P",       lambda e: self.manual_action(4))
        self.bind("d",       lambda e: self.manual_action(5))
        self.bind("D",       lambda e: self.manual_action(5))

    # ══════════════════════════════════════════════════════════════════════════
    #  RENDERING
    # ══════════════════════════════════════════════════════════════════════════

    def _draw_grid(self, event=None):
        c   = self.grid_canvas
        env = self.env
        W   = c.winfo_width()
        H   = c.winfo_height()
        if W < 10 or H < 10:
            self.after(50, self._draw_grid)
            return

        c.delete("all")

        cell_w = W / COLS
        cell_h = H / ROWS
        pad    = 3

        pr, pc = SPOTS[env.pickup_idx]
        dr, dc = SPOTS[env.dropoff_idx]

        for row in range(ROWS):
            for col in range(COLS):
                x1 = col * cell_w + pad
                y1 = row * cell_h + pad
                x2 = x1 + cell_w - pad * 2
                y2 = y1 + cell_h - pad * 2
                cx = (x1 + x2) / 2
                cy = (y1 + y2) / 2

                is_taxi  = (row == env.taxi_r  and col == env.taxi_c)
                is_pick  = (row == pr and col == pc and not env.has_passenger)
                is_drop  = (row == dr and col == dc)
                is_trail = ((row, col) in env.trail and not is_taxi)

                # Background
                if is_wall(row, col):
                    fill = WALL_C
                elif is_taxi and is_pick:
                    fill = "#0d4a3a"
                elif is_taxi and is_drop:
                    fill = "#4a2010"
                elif is_taxi:
                    fill = TAXI_BG
                elif is_pick:
                    fill = PICK_BG
                elif is_drop:
                    fill = DROP_BG
                elif is_trail:
                    fill = TRAIL_C
                else:
                    fill = CELL_BG

                outline = ""
                if is_pick and not is_taxi:
                    outline = GREEN
                elif is_drop and not is_taxi:
                    outline = RED
                elif is_taxi:
                    outline = TAXI_C

                c.create_rectangle(x1, y1, x2, y2, fill=fill,
                                   outline=outline, width=1 if outline else 0,
                                   tags="cell")

                if is_wall(row, col):
                    c.create_text(cx, cy, text="▪", fill="#333",
                                  font=self.f_sans_lg)
                    continue

                # Glow for taxi
                if is_taxi:
                    glow_clr = GREEN if is_pick else (RED if is_drop else TAXI_C)
                    c.create_oval(x1 + 4, y1 + 4, x2 - 4, y2 - 4,
                                  fill="", outline=glow_clr,
                                  width=2, tags="glow")

                # Emoji content
                emoji = ""
                if is_taxi:
                    emoji = "🚕" if env.has_passenger else "🚗"
                elif is_pick:
                    emoji = "🟢"
                elif is_drop:
                    emoji = "🔴"

                if emoji:
                    c.create_text(cx, cy, text=emoji, font=self.f_emoji)

                # Policy arrow from Q-table
                state = (row, col, env.pickup_idx,
                         env.dropoff_idx, int(env.has_passenger))
                if state in self.agent.Q and not is_taxi:
                    ba = self.agent.best_action(state)
                    if ba < 4:
                        arr_clr = "rgba" if False else "#3a3a5a"
                        c.create_text(cx, cy + (0 if not emoji else 0),
                                      text=DIR_NAMES[ba],
                                      fill="#4a4a7a",
                                      font=self.f_mono_sm)

    # ── Epsilon bar ────────────────────────────────────────────────────────────

    def _draw_eps_bar(self, _=None):
        c = self.eps_canvas
        W = c.winfo_width()
        H = c.winfo_height() or 7
        c.delete("all")
        c.create_rectangle(0, 0, W, H, fill=ACCENT, outline="")
        filled = int(W * self.agent.eps)
        if filled > 0:
            c.create_rectangle(0, 0, filled, H, fill=TAXI_C, outline="")

    # ── Reward chart ───────────────────────────────────────────────────────────

    def _draw_chart(self, _=None):
        c = self.chart_canvas
        W = c.winfo_width()
        H = c.winfo_height() or 80
        c.delete("all")
        c.create_rectangle(0, 0, W, H, fill=ACCENT, outline="")

        hist = list(self.reward_hist)
        if len(hist) < 2:
            c.create_text(W // 2, H // 2, text="No data yet",
                          fill=GRAY, font=self.f_mono_sm)
            return

        mn = min(hist)
        mx = max(hist)
        rng = (mx - mn) or 1
        pad = 8

        def yx(i, v):
            x = pad + (i / (len(hist) - 1)) * (W - pad * 2)
            y = H - pad - ((v - mn) / rng) * (H - pad * 2)
            return x, y

        # Fill
        pts = [yx(i, v) for i, v in enumerate(hist)]
        fill_pts = list(pts) + [(W - pad, H - pad), (pad, H - pad)]
        flat = [coord for p in fill_pts for coord in p]
        c.create_polygon(flat, fill=CHART_FILL, outline="")

        # Line
        for i in range(len(pts) - 1):
            c.create_line(*pts[i], *pts[i + 1],
                          fill=CHART_LINE, width=1.5, smooth=True)

        # Zero line
        if mn < 0 < mx:
            zy = H - pad - ((0 - mn) / rng) * (H - pad * 2)
            c.create_line(pad, zy, W - pad, zy,
                          fill=ZERO_LINE, dash=(4, 4), width=1)

        # Latest value label
        lv = hist[-1]
        lx, ly = pts[-1]
        c.create_text(lx - 4, max(ly - 8, 12),
                      text=f"{lv:+.0f}", fill=TAXI_C, font=self.f_mono_sm,
                      anchor="e")

    # ══════════════════════════════════════════════════════════════════════════
    #  STATS & LOG
    # ══════════════════════════════════════════════════════════════════════════

    def _update_stats(self):
        self.sv_ep.set(str(self.episode))
        self.sv_steps.set(str(self.env.steps))
        rew = self.env.ep_reward
        self.sv_rew.set(str(rew))
        if self.rew_lbl:
            self.rew_lbl.config(fg=GREEN if rew >= 0 else RED)
        self.sv_best.set("—" if self.best_reward is None else str(self.best_reward))
        self.sv_total.set(f"{self.total_steps:,}")
        self.sv_qst.set(str(self.agent.n_states))
        self.eps_lbl.config(text=f"ε: {self.agent.eps:.2f}")
        self._draw_eps_bar()
        self._update_qtable()

    def _add_log(self, msg, tag=""):
        self.log_text.config(state="normal")
        self.log_lines.appendleft((msg, tag))
        self.log_text.delete("1.0", "end")
        for m, t in self.log_lines:
            self.log_text.insert("end", m + "\n", t)
        self.log_text.config(state="disabled")

    def _update_qtable(self):
        Q = self.agent.Q
        top = sorted(Q.items(),
                     key=lambda kv: max(kv[1]), reverse=True)[:5]
        self.qtable_text.config(state="normal")
        self.qtable_text.delete("1.0", "end")
        if not top:
            self.qtable_text.insert("end", "Train to populate the Q-table…")
        else:
            for state, vals in top:
                bar = " ".join(
                    f"{'↑↓→←🛎📍'[i]}:{v:+.0f}" for i, v in enumerate(vals)
                )
                self.qtable_text.insert("end", f"{str(state):30s}  {bar}\n")
        self.qtable_text.config(state="disabled")

    def _set_phase(self, text, clr=GRAY):
        self.phase_var.set(text)
        self.phase_lbl.config(fg=clr)

    # ══════════════════════════════════════════════════════════════════════════
    #  CONTROL LOGIC
    # ══════════════════════════════════════════════════════════════════════════

    def set_mode(self, m):
        self.stop_training()
        self.mode = m
        self.btn_tab_rl.config(bg=TAXI_C if m == "rl" else ACCENT,
                               fg="#111" if m == "rl" else GRAY)
        self.btn_tab_manual.config(bg=TAXI_C if m == "manual" else ACCENT,
                                   fg="#111" if m == "manual" else GRAY)
        if m == "rl":
            self.rl_frame.grid()
            self.manual_frame.grid_remove()
        else:
            self.rl_frame.grid_remove()
            self.manual_frame.grid()
            self.manual_reward = 0
            self.manual_rew_lbl.config(text="Manual reward: 0")
        self.reset_episode()
        self._set_phase("IDLE")

    def reset_episode(self):
        self.env.reset()
        self.manual_reward = 0
        self.manual_rew_lbl.config(text="Manual reward: 0")
        self._draw_grid()
        self._update_stats()

    def reset_all(self):
        self.stop_training()
        self.agent.reset()
        self.episode     = 0
        self.total_steps = 0
        self.best_reward = None
        self.reward_hist.clear()
        self.reset_episode()
        self._draw_chart()
        self._set_phase("IDLE")
        self._add_log("↺  Full reset — Q-table cleared.", "info")

    # ── Training ───────────────────────────────────────────────────────────────

    def start_training(self):
        if self.running:
            return
        self.running = True
        self.mode    = "rl"
        self._set_phase("TRAINING", TAXI_C)
        self._schedule_step()

    def stop_training(self):
        self.running = False
        if self.timer_id:
            self.after_cancel(self.timer_id)
            self.timer_id = None
        if self.mode not in ("demo",):
            self._set_phase("PAUSED", GRAY)

    def _schedule_step(self):
        delay = self.speed_var.get()
        self.timer_id = self.after(delay, self._rl_step)

    def _rl_step(self):
        if not self.running:
            return
        state  = self.env._state()
        action = self.agent.choose_action(state)
        next_s, reward, done, info = self.env.step(action)
        self.agent.update(state, action, reward, next_s, done)
        self.total_steps += 1

        self._draw_grid()
        self._update_stats()

        # Log notable events
        if info == "pickup":
            self._add_log(f"  🛎 Picked up passenger  +{R_PICKUP}", "reward")
        elif info == "delivered":
            self._add_log(f"  ✅ Delivered!  ep={self.episode}  steps={self.env.steps}  rew={self.env.ep_reward}", "delivery")
        elif info in ("bad_pickup", "bad_dropoff"):
            self._add_log(f"  ⚠  Illegal action '{ACTION_NAMES[action]}'  {R_ILLEGAL}", "penalty")
        elif info == "wall":
            pass  # silent

        if done or self.env.steps >= self.MAX_STEPS_PER_EP:
            self._end_episode(done)
        else:
            self._schedule_step()

    def _end_episode(self, delivered):
        ep_rew = self.env.ep_reward
        self.reward_hist.append(ep_rew)
        if self.best_reward is None or ep_rew > self.best_reward:
            self.best_reward = ep_rew
        self.agent.decay_eps()
        self.episode += 1
        if not delivered:
            self._add_log(f"  ⏱ Timeout  ep={self.episode}  rew={ep_rew}", "info")
        self._draw_chart()
        self._update_stats()
        self.after(60, lambda: [self.reset_episode(),
                                self._schedule_step() if self.running else None])

    # ── Demo ───────────────────────────────────────────────────────────────────

    def run_demo(self):
        self.stop_training()
        self.running = True
        self.mode    = "demo"
        self._set_phase("DEMO (GREEDY)", GREEN)
        self.reset_episode()
        self._add_log("🎯  Running greedy demo…", "info")
        saved_eps       = self.agent.eps
        self.agent.eps  = 0.0

        def demo_step():
            if not self.running:
                return
            state  = self.env._state()
            action = self.agent.best_action(state)
            _, reward, done, info = self.env.step(action)
            self.total_steps += 1
            self._draw_grid()
            self._update_stats()

            if info == "pickup":
                self._add_log("  🛎 Picked up passenger!", "reward")
            if done or self.env.steps > 80:
                self.running    = False
                self.agent.eps  = saved_eps
                self._set_phase("IDLE")
                if done:
                    self._add_log(f"  🏁 Demo complete!  steps={self.env.steps}  rew={self.env.ep_reward}", "delivery")
                else:
                    self._add_log("  ⏱ Demo timeout — train more episodes.", "penalty")
            else:
                self.timer_id = self.after(130, demo_step)

        self.timer_id = self.after(80, demo_step)

    # ── Manual ─────────────────────────────────────────────────────────────────

    def manual_move(self, direction):
        if self.mode != "manual":
            return
        _, reward, done, info = self.env.step(direction)
        self.manual_reward += reward
        self.total_steps   += 1
        self.manual_rew_lbl.config(text=f"Manual reward: {self.manual_reward}")
        self._draw_grid()
        self._update_stats()
        if info == "wall":
            self._add_log(f"  ↯ Wall!  {R_WALL}", "penalty")
        if done:
            self._add_log(f"  🏁 You delivered the passenger!  +{R_DROPOFF}", "delivery")

    def manual_action(self, action):
        if self.mode != "manual":
            return
        _, reward, done, info = self.env.step(action)
        self.manual_reward += reward
        self.total_steps   += 1
        self.manual_rew_lbl.config(text=f"Manual reward: {self.manual_reward}")
        self._draw_grid()
        self._update_stats()
        if info == "pickup":
            self._add_log(f"  🛎 Picked up passenger!  +{R_PICKUP}", "reward")
        elif info in ("bad_pickup", "bad_dropoff"):
            self._add_log(f"  ⚠  Illegal action  {R_ILLEGAL}", "penalty")
        elif done:
            self._add_log(f"  🏁 Delivered!  +{R_DROPOFF}", "delivery")


# ══════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    app = App()
    app.mainloop()
