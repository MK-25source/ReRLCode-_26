import tkinter as tk

CELL_SIZE = 70

class ParkingUI:
    def __init__(self, env):
        self.env = env
        self.size = env.size

        self.root = tk.Tk()
        self.root.title("🚗 Smart Parking AI Dashboard")

        # Main frame
        self.frame = tk.Frame(self.root, bg="#1e1e2f")
        self.frame.pack()

        # Canvas
        self.canvas = tk.Canvas(
            self.frame,
            width=self.size * CELL_SIZE,
            height=self.size * CELL_SIZE,
            bg="#2b2b3c",
            highlightthickness=0
        )
        self.canvas.grid(row=0, column=0, padx=10, pady=10)

        # Info panel
        self.info = tk.Frame(self.frame, bg="#1e1e2f")
        self.info.grid(row=0, column=1, padx=10)

        self.title = tk.Label(
            self.info, text="Smart Parking System",
            font=("Arial", 16, "bold"),
            fg="white", bg="#1e1e2f"
        )
        self.title.pack(pady=10)

        self.status = tk.Label(
            self.info, text="Searching...",
            font=("Arial", 12),
            fg="cyan", bg="#1e1e2f"
        )
        self.status.pack(pady=5)

        self.steps_label = tk.Label(
            self.info, text="Steps: 0",
            font=("Arial", 12),
            fg="white", bg="#1e1e2f"
        )
        self.steps_label.pack(pady=5)

        self.reward_label = tk.Label(
            self.info, text="Reward: 0",
            font=("Arial", 12),
            fg="white", bg="#1e1e2f"
        )
        self.reward_label.pack(pady=5)

    def draw_grid(self):
        self.canvas.delete("all")

        for i in range(self.size):
            for j in range(self.size):
                x1 = j * CELL_SIZE
                y1 = i * CELL_SIZE
                x2 = x1 + CELL_SIZE
                y2 = y1 + CELL_SIZE

                # Decide color + label
                if [i, j] == self.env.agent_pos:
                    color = "#ff6b6b"
                    text = "🚗"
                elif [i, j] == self.env.goal:
                    color = "#ffe66d"
                    text = "G"
                elif self.env.grid[i][j] == -1:
                    color = "#444"
                    text = "X"
                else:
                    color = "#4ecdc4"
                    text = ""

                # Draw cell
                self.canvas.create_rectangle(
                    x1, y1, x2, y2,
                    fill=color,
                    outline="#1e1e2f",
                    width=2
                )

                # Add label
                if text:
                    self.canvas.create_text(
                        (x1 + x2) // 2,
                        (y1 + y2) // 2,
                        text=text,
                        font=("Arial", 16, "bold")
                    )

    def update(self, steps=0, reward=0, parked=False):
        self.draw_grid()

        self.steps_label.config(text=f"Steps: {steps}")
        self.reward_label.config(text=f"Reward: {reward}")

        if parked:
            self.status.config(text="✅ Parked Successfully", fg="lightgreen")
        else:
            self.status.config(text="🔍 Searching...", fg="cyan")

        self.root.update_idletasks()
        self.root.update()