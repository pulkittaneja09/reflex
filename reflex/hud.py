"""A small always-on-top panel that shows what the agent hears, plans and does, for demos."""
from __future__ import annotations

import queue
import threading
import tkinter as tk


class Hud:
    def __init__(self, lines: int = 9):
        self.q: queue.Queue = queue.Queue()
        self.lines = lines
        threading.Thread(target=self._run, name="hud", daemon=True).start()

    def show(self, text: str, colour: str = "#e8e8e8") -> None:
        self.q.put((text, colour))

    def _run(self) -> None:
        root = tk.Tk()
        root.overrideredirect(True)
        root.attributes("-topmost", True)
        root.attributes("-alpha", 0.88)
        w, h = 620, 24 * self.lines + 16
        root.geometry(f"{w}x{h}+{root.winfo_screenwidth() - w - 12}+{root.winfo_screenheight() - h - 60}")
        root.configure(bg="#111")
        labels = [tk.Label(root, text="", anchor="w", bg="#111", fg="#e8e8e8", font=("Consolas", 12))
                  for _ in range(self.lines)]
        for lab in labels:
            lab.pack(fill="x", padx=8)
        history: list[tuple[str, str]] = []

        def poll():
            while not self.q.empty():
                history.append(self.q.get_nowait())
                del history[: -self.lines]
            for lab, (text, colour) in zip(labels, history + [("", "#e8e8e8")] * self.lines):
                lab.configure(text=text, fg=colour)
            root.after(30, poll)

        poll()
        root.mainloop()
