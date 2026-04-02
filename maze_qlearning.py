import tkinter as tk
from tkinter import ttk
import numpy as np
import random
import time
import threading
from collections import deque

# ─── MAZE CONFIGURATION ──────────────────────────────────────────────────────
MAZE = [
    [0, 1, 0, 0, 0, 0, 0, 1, 0, 0],
    [0, 1, 0, 1, 1, 1, 0, 1, 0, 1],
    [0, 0, 0, 1, 0, 0, 0, 0, 0, 1],
    [1, 1, 0, 1, 0, 1, 1, 1, 0, 0],
    [0, 0, 0, 0, 0, 1, 0, 0, 0, 1],
    [0, 1, 1, 1, 0, 1, 0, 1, 1, 0],
    [0, 1, 0, 0, 0, 0, 0, 1, 0, 0],
    [0, 1, 0, 1, 1, 1, 0, 1, 0, 1],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [1, 1, 1, 1, 0, 1, 1, 1, 0, 0],
]

ROWS = len(MAZE)
COLS = len(MAZE[0])
START = (0, 0)
GOAL  = (9, 9)

ACTIONS = [(-1,0),(1,0),(0,-1),(0,1)]   # up, down, left, right
ACTION_NAMES = ["↑","↓","←","→"]

# ─── Q-LEARNING PARAMS ───────────────────────────────────────────────────────

ALPHA   = 0.3      # learning rate
GAMMA   = 0.95     # discount
EPSILON = 1.0      # initial exploration
EPS_MIN = 0.01
EPS_DECAY = 0.997
EPISODES = 800
MAX_STEPS = 300

# ─── COLORS / THEME ──────────────────────────────────────────────────────────
BG         = "#0a0a12"
WALL_COLOR = "#1a1a2e"
WALL_GLOW  = "#16213e"
PATH_COLOR = "#0f3460"
CELL_EMPTY = "#111122"
START_COL  = "#00ff88"
GOAL_COL   = "#ff6b35"
AGENT_COL  = "#e94560"
TRAIL_COL  = "#533483"
BEST_COL   = "#ffd700"
GRID_LINE  = "#1e1e3a"
TEXT_COL   = "#e0e0ff"
ACCENT     = "#00d4ff"
PANEL_BG   = "#080810"

CELL = 58   # px per cell
PAD  = 20   # canvas padding


class QLearningMaze:
    def __init__(self):
        self.q_table = np.zeros((ROWS, COLS, 4))
        self.epsilon = EPSILON
        self.episode = 0
        self.best_path = None
        self.best_len   = float("inf")
        self.rewards_history = []

    def choose_action(self, r, c):
        if random.random() < self.epsilon:
            return random.randint(0, 3)
        return int(np.argmax(self.q_table[r, c]))

    def step(self, r, c, a):
        dr, dc = ACTIONS[a]
        nr, nc = r + dr, c + dc
        if nr < 0 or nr >= ROWS or nc < 0 or nc >= COLS or MAZE[nr][nc] == 1:
            return r, c, -5, False          # hit wall
        if (nr, nc) == GOAL:
            return nr, nc, 100, True        # reached goal
        # Manhattan distance shaping
        dist_before = abs(r - GOAL[0]) + abs(c - GOAL[1])
        dist_after  = abs(nr - GOAL[0]) + abs(nc - GOAL[1])
        reward = 0.5 if dist_after < dist_before else -0.3
        return nr, nc, reward, False

    def train_episode(self):
        r, c = START
        path = [START]
        total_reward = 0
        visited = set()
        visited.add(START)

        for _ in range(MAX_STEPS):
            a = self.choose_action(r, c)
            nr, nc, reward, done = self.step(r, c, a)

            # revisit penalty
            if (nr, nc) in visited and (nr, nc) != GOAL:
                reward -= 1

            old_q = self.q_table[r, c, a]
            next_max = np.max(self.q_table[nr, nc])
            self.q_table[r, c, a] = old_q + ALPHA * (reward + GAMMA * next_max - old_q)

            r, c = nr, nc
            total_reward += reward
            visited.add((r, c))

            if (r, c) not in path:
                path.append((r, c))

            if done:
                break

        self.epsilon = max(EPS_MIN, self.epsilon * EPS_DECAY)
        self.episode += 1
        self.rewards_history.append(total_reward)
        return path, total_reward, (r, c) == GOAL

    def greedy_path(self):
        r, c = START
        path = [START]
        visited = set()
        visited.add(START)
        for _ in range(MAX_STEPS * 2):
            a = int(np.argmax(self.q_table[r, c]))
            nr, nc = r + ACTIONS[a][0], c + ACTIONS[a][1]
            if (nr, nc) in visited or nr < 0 or nr >= ROWS or nc < 0 or nc >= COLS or MAZE[nr][nc] == 1:
                break
            r, c = nr, nc
            path.append((r, c))
            visited.add((r, c))
            if (r, c) == GOAL:
                break
        return path


# ─── GUI ─────────────────────────────────────────────────────────────────────
class MazeApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Q-Learning Maze  ·  Neural Pathfinder")
        self.configure(bg=BG)
        self.resizable(False, False)

        self.agent   = QLearningMaze()
        self.running = False
        self.animating = False
        self.trail   = []
        self.agent_pos = START
        self.best_path_cells = []

        self._build_ui()
        self._draw_maze()

    # ── Layout ────────────────────────────────────────────────────────────────
    def _build_ui(self):
        # Header
        hdr = tk.Frame(self, bg=BG)
        hdr.pack(fill="x", padx=20, pady=(16, 4))
        tk.Label(hdr, text="⬡ NEURAL PATHFINDER", font=("Courier New", 18, "bold"),
                 bg=BG, fg=ACCENT).pack(side="left")
        tk.Label(hdr, text="Q-Learning Maze Solver", font=("Courier New", 9),
                 bg=BG, fg="#555577").pack(side="left", padx=12, pady=4)

        # Main area: canvas + side panel
        body = tk.Frame(self, bg=BG)
        body.pack(padx=20, pady=8)

        canvas_w = COLS * CELL + 2 * PAD
        canvas_h = ROWS * CELL + 2 * PAD

        self.canvas = tk.Canvas(body, width=canvas_w, height=canvas_h,
                                bg=BG, highlightthickness=0)
        self.canvas.pack(side="left")

        # Side panel
        side = tk.Frame(body, bg=PANEL_BG, width=220)
        side.pack(side="left", fill="y", padx=(14, 0))
        side.pack_propagate(False)

        def stat_row(parent, label, var):
            f = tk.Frame(parent, bg=PANEL_BG)
            f.pack(fill="x", padx=14, pady=4)
            tk.Label(f, text=label, font=("Courier New", 8), bg=PANEL_BG,
                     fg="#666688", anchor="w").pack(fill="x")
            tk.Label(f, textvariable=var, font=("Courier New", 13, "bold"),
                     bg=PANEL_BG, fg=ACCENT, anchor="w").pack(fill="x")

        tk.Label(side, text="STATISTICS", font=("Courier New", 9, "bold"),
                 bg=PANEL_BG, fg="#333355").pack(pady=(16, 6))

        self.var_ep    = tk.StringVar(value="0")
        self.var_eps   = tk.StringVar(value=f"{EPSILON:.3f}")
        self.var_best  = tk.StringVar(value="—")
        self.var_rwd   = tk.StringVar(value="—")
        self.var_status = tk.StringVar(value="IDLE")

        stat_row(side, "EPISODE",   self.var_ep)
        stat_row(side, "EPSILON",   self.var_eps)
        stat_row(side, "BEST PATH", self.var_best)
        stat_row(side, "REWARD",    self.var_rwd)
        stat_row(side, "STATUS",    self.var_status)

        # Progress bar
        tk.Label(side, text="TRAINING PROGRESS", font=("Courier New", 8),
                 bg=PANEL_BG, fg="#666688").pack(padx=14, pady=(16, 4), anchor="w")
        style = ttk.Style()
        style.theme_use("default")
        style.configure("Neon.Horizontal.TProgressbar",
                        troughcolor=WALL_COLOR, background=ACCENT,
                        darkcolor=ACCENT, lightcolor=ACCENT, bordercolor=PANEL_BG)
        self.progress = ttk.Progressbar(side, style="Neon.Horizontal.TProgressbar",
                                        orient="horizontal", length=190,
                                        maximum=EPISODES, mode="determinate")
        self.progress.pack(padx=14)

        # Mini reward chart
        tk.Label(side, text="REWARD CURVE", font=("Courier New", 8),
                 bg=PANEL_BG, fg="#666688").pack(padx=14, pady=(16, 4), anchor="w")
        self.chart = tk.Canvas(side, width=192, height=80, bg="#0d0d1a",
                               highlightthickness=1, highlightbackground="#1e1e3a")
        self.chart.pack(padx=14)

        # Legend
        def legend(parent, color, text):
            f = tk.Frame(parent, bg=PANEL_BG)
            f.pack(fill="x", padx=14, pady=2)
            tk.Canvas(f, width=12, height=12, bg=color,
                      highlightthickness=0).pack(side="left")
            tk.Label(f, text=text, font=("Courier New", 8),
                     bg=PANEL_BG, fg="#888899").pack(side="left", padx=6)

        tk.Label(side, text="LEGEND", font=("Courier New", 8, "bold"),
                 bg=PANEL_BG, fg="#333355").pack(pady=(18, 4))
        legend(side, START_COL, "Start")
        legend(side, GOAL_COL,  "Goal")
        legend(side, AGENT_COL, "Agent")
        legend(side, TRAIL_COL, "Trail")
        legend(side, BEST_COL,  "Best Path")
        legend(side, WALL_COLOR, "Wall")

        # Buttons
        btn_frame = tk.Frame(self, bg=BG)
        btn_frame.pack(pady=12)

        def mkbtn(text, cmd, color=ACCENT):
            b = tk.Button(btn_frame, text=text, command=cmd,
                          font=("Courier New", 10, "bold"),
                          bg=WALL_COLOR, fg=color, activebackground=PATH_COLOR,
                          activeforeground=color, relief="flat",
                          padx=18, pady=8, cursor="hand2",
                          highlightthickness=1, highlightbackground=color)
            b.pack(side="left", padx=6)
            return b

        self.btn_train  = mkbtn("▶  TRAIN", self._start_training, ACCENT)
        self.btn_run    = mkbtn("⚡ SHOW BEST PATH", self._animate_best, BEST_COL)
        self.btn_reset  = mkbtn("↺  RESET", self._reset, "#ff6b6b")
        self.btn_run.config(state="disabled")

    # ── Drawing ───────────────────────────────────────────────────────────────
    def _cell_rect(self, r, c):
        x0 = PAD + c * CELL
        y0 = PAD + r * CELL
        return x0, y0, x0 + CELL, y0 + CELL

    def _draw_maze(self):
        self.canvas.delete("all")
        self.cell_ids = {}

        for r in range(ROWS):
            for c in range(COLS):
                x0, y0, x1, y1 = self._cell_rect(r, c)
                if MAZE[r][c] == 1:
                    # Wall with subtle inner glow
                    self.canvas.create_rectangle(x0, y0, x1, y1,
                                                  fill=WALL_COLOR, outline=WALL_GLOW, width=1)
                    # Diagonal hatch pattern
                    for i in range(0, CELL * 2, 12):
                        self.canvas.create_line(x0 + i, y0, x0, y0 + i,
                                                fill="#1c1c35", width=1)
                        self.canvas.create_line(x1, y0 + i, x0 + i, y1,
                                                fill="#1c1c35", width=1)
                else:
                    cid = self.canvas.create_rectangle(x0, y0, x1, y1,
                                                        fill=CELL_EMPTY, outline=GRID_LINE, width=1)
                    self.cell_ids[(r, c)] = cid

        # Start cell
        r, c = START
        x0, y0, x1, y1 = self._cell_rect(r, c)
        self.canvas.create_rectangle(x0+2, y0+2, x1-2, y1-2,
                                      fill=START_COL, outline="", stipple="")
        self.canvas.create_text((x0+x1)//2, (y0+y1)//2, text="S",
                                  font=("Courier New", 11, "bold"), fill=BG)

        # Goal cell
        r, c = GOAL
        x0, y0, x1, y1 = self._cell_rect(r, c)
        self.canvas.create_rectangle(x0+2, y0+2, x1-2, y1-2,
                                      fill=GOAL_COL, outline="")
        self.canvas.create_text((x0+x1)//2, (y0+y1)//2, text="G",
                                  font=("Courier New", 11, "bold"), fill=BG)

        # Agent
        self._draw_agent(START)

    def _draw_agent(self, pos):
        self.canvas.delete("agent")
        r, c = pos
        x0, y0, x1, y1 = self._cell_rect(r, c)
        cx, cy = (x0+x1)//2, (y0+y1)//2
        rad = CELL // 2 - 8
        # Outer glow ring
        self.canvas.create_oval(cx-rad-4, cy-rad-4, cx+rad+4, cy+rad+4,
                                  fill="", outline=AGENT_COL, width=2,
                                  tags="agent")
        # Inner agent circle
        self.canvas.create_oval(cx-rad, cy-rad, cx+rad, cy+rad,
                                  fill=AGENT_COL, outline="", tags="agent")

    def _color_cell(self, pos, color, tag="trail"):
        if pos in (START, GOAL):
            return
        r, c = pos
        x0, y0, x1, y1 = self._cell_rect(r, c)
        self.canvas.create_rectangle(x0+2, y0+2, x1-2, y1-2,
                                      fill=color, outline="", tags=tag)

    def _update_chart(self):
        self.chart.delete("all")
        hist = self.agent.rewards_history
        if len(hist) < 2:
            return
        sample = hist[-192:] if len(hist) > 192 else hist
        mn, mx = min(sample), max(sample)
        rng = mx - mn if mx != mn else 1
        w, h = 192, 80
        pts = []
        for i, v in enumerate(sample):
            x = int(i / (len(sample)-1) * (w-4)) + 2
            y = int((1 - (v - mn) / rng) * (h-6)) + 3
            pts.append((x, y))
        # Line
        for i in range(len(pts)-1):
            self.chart.create_line(*pts[i], *pts[i+1], fill=ACCENT, width=1, smooth=True)
        # Endpoint dot
        if pts:
            x, y = pts[-1]
            self.chart.create_oval(x-3, y-3, x+3, y+3, fill=ACCENT, outline="")

    # ── Training ──────────────────────────────────────────────────────────────
    def _start_training(self):
        if self.running:
            return
        self.running = True
        self.btn_train.config(state="disabled")
        self.btn_run.config(state="disabled")
        self.var_status.set("TRAINING…")
        threading.Thread(target=self._train_loop, daemon=True).start()

    def _train_loop(self):
        for ep in range(EPISODES):
            if not self.running:
                break
            path, reward, solved = self.agent.train_episode()

            if solved and len(path) < self.agent.best_len:
                self.agent.best_len  = len(path)
                self.agent.best_path = path[:]

            # Live update every 10 episodes
            if ep % 10 == 0:
                self.after(0, self._update_stats, ep, reward, path)

        self.running = False
        self.after(0, self._training_done)

    def _update_stats(self, ep, reward, path):
        self.var_ep.set(str(ep))
        self.var_eps.set(f"{self.agent.epsilon:.4f}")
        bl = self.agent.best_len if self.agent.best_len < float('inf') else "—"
        self.var_best.set(str(bl))
        self.var_rwd.set(f"{reward:.1f}")
        self.progress["value"] = ep
        self._update_chart()
        # Flash current episode path lightly
        self.canvas.delete("ep_flash")
        for pos in path[1:-1]:
            r, c = pos
            x0, y0, x1, y1 = self._cell_rect(r, c)
            self.canvas.create_rectangle(x0+3, y0+3, x1-3, y1-3,
                                          fill="#1a1a4a", outline="", tags="ep_flash")

    def _training_done(self):
        self.var_status.set("DONE ✓")
        self.var_ep.set(str(EPISODES))
        self.progress["value"] = EPISODES
        self.btn_train.config(state="normal")
        self.btn_run.config(state="normal")
        self._update_chart()
        # Show Q-value heat on cells
        self._draw_qheat()

    def _draw_qheat(self):
        self.canvas.delete("qheat")
        q = self.agent.q_table
        mx = q.max()
        if mx == 0:
            return
        for r in range(ROWS):
            for c in range(COLS):
                if MAZE[r][c] == 1 or (r,c) in (START, GOAL):
                    continue
                v = q[r, c].max() / mx
                intensity = max(0, int(v * 40))
                col = f"#{intensity:02x}{intensity:02x}{min(intensity*3, 80):02x}"
                x0, y0, x1, y1 = self._cell_rect(r, c)
                self.canvas.create_rectangle(x0+2, y0+2, x1-2, y1-2,
                                              fill=col, outline="", tags="qheat")
        self._draw_agent(self.agent_pos)

    # ── Animate best path ─────────────────────────────────────────────────────
    def _animate_best(self):
        if self.animating:
            return
        path = self.agent.greedy_path()
        if not path or path[-1] != GOAL:
            self.var_status.set("NO PATH YET")
            return
        self.animating = True
        self.btn_run.config(state="disabled")
        self.canvas.delete("trail")
        self.canvas.delete("best")
        self.canvas.delete("ep_flash")
        self.var_status.set("ANIMATING…")
        threading.Thread(target=self._run_animation, args=(path,), daemon=True).start()

    def _run_animation(self, path):
        # First: draw gold best path
        for pos in path[1:-1]:
            self.after(0, self._color_cell, pos, BEST_COL, "best")
            time.sleep(0.04)

        time.sleep(0.3)
        self.canvas.delete("best")

        # Then animate agent
        for i, pos in enumerate(path):
            self.after(0, self._step_agent, pos, i, len(path))
            time.sleep(0.18)

        time.sleep(0.4)
        self.animating = False
        self.after(0, lambda: self.btn_run.config(state="normal"))
        self.after(0, lambda: self.var_status.set(f"DONE — {len(path)-1} steps"))

    def _step_agent(self, pos, step_idx, total):
        # Trail fade
        if step_idx > 0:
            self._color_cell(self.agent_pos, TRAIL_COL, "trail")
        self.agent_pos = pos
        self._draw_agent(pos)
        pct = int((step_idx / max(total-1, 1)) * 100)
        self.var_ep.set(f"step {step_idx}/{total-1}")
        self.progress["value"] = int((self.agent.episode / EPISODES) * EPISODES)

    # ── Reset ─────────────────────────────────────────────────────────────────
    def _reset(self):
        self.running   = False
        self.animating = False
        self.agent     = QLearningMaze()
        self.agent_pos = START
        self.var_ep.set("0")
        self.var_eps.set(f"{EPSILON:.3f}")
        self.var_best.set("—")
        self.var_rwd.set("—")
        self.var_status.set("IDLE")
        self.progress["value"] = 0
        self.chart.delete("all")
        self.btn_train.config(state="normal")
        self.btn_run.config(state="disabled")
        self._draw_maze()


# ─── ENTRY POINT ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = MazeApp()
    app.mainloop()
