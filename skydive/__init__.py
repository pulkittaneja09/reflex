"""Skydive: a computer-use agent whose perception, speech, inference and execution run concurrently."""
import ctypes
import sys

if sys.platform == "win32":
    # Screen pixels, mouse coordinates and window sizes must all be physical pixels.
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        pass
