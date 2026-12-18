"""Show where the model points for a chain instruction, against the true button centres."""
import asyncio, json, subprocess, sys, time
from pathlib import Path
import mss
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from skydive.commands import parse
from skydive.frames import grab
from skydive.model import GeminiBackend
ROOT = Path(__file__).resolve().parent.parent

async def main(seed, instruction, res="low", width=1024):
    p = subprocess.Popen([sys.executable, str(ROOT / "bench" / "board.py")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    while json.loads(p.stdout.readline())["ev"] != "ready": pass
    p.stdin.write(f"shuffle {seed}\n"); p.stdin.flush()
    while True:
        ev = json.loads(p.stdout.readline())
        if ev["ev"] == "layout": layout = ev["targets"]; break
    time.sleep(0.5)
    with mss.mss() as sct: f = grab(sct, sct.monitors[1], 1)
    p.stdin.write("quit\n"); p.stdin.flush(); p.wait()
    b = GeminiBackend(media_resolution=res, max_width=int(width))
    text = await b.complete(f.jpeg(b.max_width), "image/jpeg", instruction, [], f)
    print(repr(text))
    for c in (parse(l) for l in text.splitlines()):
        if c and c.kind == "CLICK":
            x, y = c.point[0] * f.width, c.point[1] * f.height
            near = min(layout, key=lambda k: ((layout[k][0]+layout[k][2])/2-x)**2 + ((layout[k][1]+layout[k][3])/2-y)**2)
            bx = layout[near]; inside = bx[0] <= x <= bx[2] and bx[1] <= y <= bx[3]
            print(f"  {c.raw:16} -> ({x:.0f},{y:.0f}) nearest {near} {'HIT' if inside else 'MISS by %.0f px' % min(abs(x-(bx[0]+bx[2])/2)-75, abs(y-(bx[1]+bx[3])/2)-50)}")

asyncio.run(main(int(sys.argv[1]), sys.argv[2], *sys.argv[3:]))
