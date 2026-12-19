"""Mix the spoken WAVs back into the screen recording, in sync, and encode the final MP4.

demo.py records the screen with wall-clock timestamps and logs when each WAV started,
so each clip's delay is exact: (WAV start time) - (first video frame time).
"""
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from demo import AUDIO, OUT, find_ffmpeg  # noqa: E402

ffmpeg = find_ffmpeg()
ffprobe = str(Path(ffmpeg).with_name("ffprobe.exe"))
start = float(subprocess.check_output([ffprobe, "-v", "error", "-show_entries", "format=start_time",
                                       "-of", "csv=p=0", str(OUT / "raw.mkv")], text=True))
played = json.loads((OUT / "audio_times.json").read_text())
cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(OUT / "raw.mkv")]
for p in played:
    cmd += ["-i", str(AUDIO / f"{p['wav']}.wav")]
chains = [f"[{i + 1}:a]adelay={int((p['t'] - start) * 1000)}:all=1[a{i}]" for i, p in enumerate(played)]
mix = "".join(f"[a{i}]" for i in range(len(played))) + f"amix=inputs={len(played)}:normalize=0[aout]"
cmd += ["-filter_complex", ";".join(["[0:v]setpts=PTS-STARTPTS[v]", *chains, mix]),
        "-map", "[v]", "-map", "[aout]", "-c:v", "libx264", "-preset", "slow", "-crf", "24",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart",
        str(OUT / "skydive-demo.mp4")]
subprocess.run(cmd, check=True)
print(OUT / "skydive-demo.mp4")
