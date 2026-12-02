"""The glowing orb window: appears when Jarvis wakes, animates, then hides.

Built with tkinter, which comes with Python on Windows (nothing to install).

Threads: the voice loop runs on the main thread and only calls `set_state()`,
which drops the new state into a queue. The window has its own thread that
owns everything Tk (Tk objects must only be touched by the thread that made
them). About 30 times a second it checks the queue and redraws the frame.
"""

import queue
import sys
import threading
import time
import tkinter as tk

from jarvis.ui.orb_frames import BACKGROUND, CAPTIONS, SIZE, STATE_COLORS, orb_shapes

FRAME_MS = 33  # about 30 frames per second
_BG = "#{:02x}{:02x}{:02x}".format(*BACKGROUND)


class Orb:
    def __init__(self) -> None:
        self._states: queue.Queue[str] = queue.Queue()
        self._ready = threading.Event()
        threading.Thread(target=self._run, daemon=True, name="orb").start()
        self._ready.wait(timeout=5)

    def set_state(self, state: str) -> None:
        """'listening', 'thinking', 'speaking' show the orb; anything else hides it."""
        self._states.put(state)

    # ----- everything below runs on the orb thread -----

    def _run(self) -> None:
        root = tk.Tk()
        root.title("Jarvis")
        root.overrideredirect(True)  # no title bar or borders
        root.attributes("-topmost", True)  # stay above other windows
        root.configure(bg=_BG)
        if sys.platform == "win32":
            root.attributes("-transparentcolor", _BG)  # the background becomes see-through
        height = SIZE + 30
        x = root.winfo_screenwidth() - SIZE - 30
        root.geometry(f"{SIZE}x{height}+{x}+40")  # top-right corner

        canvas = tk.Canvas(root, width=SIZE, height=SIZE, bg=_BG, highlightthickness=0)
        canvas.pack()
        caption = tk.Label(root, text="", bg=_BG, fg="#9fe8ff", font=("Segoe UI", 12))
        caption.pack()
        root.withdraw()  # start hidden

        state = "hidden"
        started = time.perf_counter()

        def tick() -> None:
            nonlocal state
            while not self._states.empty():
                new = self._states.get()
                if new in STATE_COLORS and state not in STATE_COLORS:
                    root.deiconify()  # appear
                    root.attributes("-topmost", True)
                elif new not in STATE_COLORS:
                    root.withdraw()  # hide
                state = new
                caption.configure(text=CAPTIONS.get(state, ""))
            if state in STATE_COLORS:
                draw(canvas, state, time.perf_counter() - started)
            root.after(FRAME_MS, tick)

        root.after(FRAME_MS, tick)
        self._ready.set()
        root.mainloop()


def draw(canvas: tk.Canvas, state: str, t: float) -> None:
    canvas.delete("all")
    for shape in orb_shapes(state, t):
        if shape.kind == "arc":
            canvas.create_arc(
                *shape.bbox(),
                start=shape.start,
                extent=shape.extent,
                style="arc",
                outline=shape.color,
                width=shape.width,
            )
        elif shape.filled:
            canvas.create_oval(*shape.bbox(), fill=shape.color, outline="")
        else:
            canvas.create_oval(*shape.bbox(), outline=shape.color, width=shape.width)
