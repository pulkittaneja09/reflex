"""A full-screen test board of lettered buttons that reports every click.

Reads commands on stdin: `shuffle [seed]`, `move LABEL`, `tick` (changes the clock
only), `quit`. Writes JSON lines on stdout: {"ev": "click", "label": ..., "t": ...}.
Each layout is also appended to LAYOUT_FILE with its time, so the simulated model
can see the board as it was when a frame was captured.
"""
import json
import random
import sys
import threading
import tkinter as tk
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import skydive  # noqa: F401  (sets DPI awareness before any window exists)
from skydive.clock import now
from skydive.model import LAYOUT_FILE

LABELS = "ABCDEFGHJKLM"
W, H = 150, 100


def out(**kw):
    sys.stdout.write(json.dumps(kw) + "\n")
    sys.stdout.flush()


class Board:
    def __init__(self):
        self.root = tk.Tk()
        # `--top N` leaves the top N pixels of the screen free (for a demo caption bar).
        top = int(sys.argv[sys.argv.index("--top") + 1]) if "--top" in sys.argv else 0
        if top:
            self.root.overrideredirect(True)
            sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
            self.root.geometry(f"{sw}x{sh - top}+0+{top}")
        else:
            self.root.attributes("-fullscreen", True)
        self.root.attributes("-topmost", True)
        self.root.configure(bg="#f4f4f4")
        self.sw, self.sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight() - top
        self.canvas = tk.Canvas(self.root, bg="#f4f4f4", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Button-1>", self.on_click)
        self.clock = self.canvas.create_text(self.sw - 40, self.sh - 30, text="0", font=("Consolas", 24), anchor="e")
        self.boxes = {}
        self.hidden = set()
        self.ticking = False
        self.rng = random.Random(0)
        LAYOUT_FILE.write_text("")
        self.shuffle()
        threading.Thread(target=self.read_stdin, daemon=True).start()
        out(ev="ready", w=self.sw, h=self.sh)

    def read_stdin(self):
        for line in sys.stdin:
            parts = line.split()
            if parts:
                self.root.after(0, self.command, parts)

    def command(self, parts):
        if parts[0] == "shuffle":
            if len(parts) > 1:
                self.rng.seed(int(parts[1]))
            self.shuffle()
        elif parts[0] == "move":
            self.move(parts[1])
        elif parts[0] == "hide":
            for item in self.boxes[parts[1]]["items"]:
                self.canvas.itemconfigure(item, state="hidden")
            self.hidden.add(parts[1])
            self.publish()
        elif parts[0] == "show":
            for item in self.boxes[parts[1]]["items"]:
                self.canvas.itemconfigure(item, state="normal")
            self.hidden.discard(parts[1])
            self.publish()
        elif parts[0] == "ticker":
            self.ticking = parts[1] == "on"
            if self.ticking:
                self.tick()
        elif parts[0] == "tick":
            self.canvas.itemconfigure(self.clock, text=str(int(now() * 10) % 100000))
            self.root.update_idletasks()
        elif parts[0] == "quit":
            self.root.destroy()

    def tick(self):
        """A clock that changes ten times a second: screen activity that means nothing."""
        if self.ticking:
            self.canvas.itemconfigure(self.clock, text=f"{now() % 1000:07.1f}")
            self.root.after(100, self.tick)

    def free_spot(self, taken):
        for _ in range(500):
            x = self.rng.randrange(40, self.sw - W - 40)
            y = self.rng.randrange(40, self.sh - H - 80)
            if all(x + W + 30 < a or a + W + 30 < x or y + H + 30 < b or b + H + 30 < y for a, b in taken):
                return x, y
        raise RuntimeError("no room")

    def draw(self, label, x, y):
        for item in self.boxes.get(label, {}).get("items", []):
            self.canvas.delete(item)
        r = self.canvas.create_rectangle(x, y, x + W, y + H, fill="#2f6fde", outline="#1b3f80", width=3)
        t = self.canvas.create_text(x + W / 2, y + H / 2, text=label, fill="white", font=("Segoe UI", 40, "bold"))
        self.boxes[label] = {"box": (x, y, x + W, y + H), "items": [r, t]}

    def shuffle(self):
        self.hidden.clear()
        taken = []
        for label in LABELS:
            x, y = self.free_spot(taken)
            taken.append((x, y))
            self.draw(label, x, y)
        self.publish()

    def move(self, label):
        taken = [b["box"][:2] for k, b in self.boxes.items() if k != label]
        old = self.boxes[label]["box"]
        taken.append(old[:2])  # never land where it was
        self.draw(label, *self.free_spot(taken))
        self.publish()

    def publish(self):
        # Stay in front, or the agent's clicks land on some other window.
        self.root.lift()
        self.root.attributes("-topmost", True)
        self.root.focus_force()
        self.root.update_idletasks()
        self.root.update()
        x0, y0 = self.root.winfo_rootx(), self.root.winfo_rooty()
        targets = {k: [b["box"][0] + x0, b["box"][1] + y0, b["box"][2] + x0, b["box"][3] + y0]
                   for k, b in self.boxes.items() if k not in self.hidden}
        rec = {"t": now(), "targets": targets}
        with LAYOUT_FILE.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        out(ev="layout", **rec)

    def on_click(self, e):
        t = now()
        hit = next((k for k, b in self.boxes.items() if k not in self.hidden and b["box"][0] <= e.x <= b["box"][2] and b["box"][1] <= e.y <= b["box"][3]), None)
        out(ev="click", label=hit, t=t, x=e.x, y=e.y)
        if hit:
            self.canvas.itemconfigure(self.boxes[hit]["items"][0], fill="#18a058")
            self.root.after(150, lambda: self.canvas.itemconfigure(self.boxes[hit]["items"][0], fill="#2f6fde"))


if __name__ == "__main__":
    Board().root.mainloop()
