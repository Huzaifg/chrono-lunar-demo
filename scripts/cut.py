"""Overlay synchronized telemetry on fresh Blender frames. Each source index corresponds to one solver capture."""

import csv
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from terrain import detail_height
from timeline import sequence

W, H = 1280, 720
S = 2
white = "#f7f9fb"
quiet = "#c1cfd6"
yellow = "#ffd07b"
cyan = "#8bdeff"
with open("drive/telemetry.csv") as f:
    rows = [{k: float(v) for k, v in line.items()} for line in csv.DictReader(f)]
with open("drive/check.csv") as f:
    check = next(csv.DictReader(f), None)
track = [(r["x0"], r["y0"]) for r in rows]
mode_names = {
    "HIGH": "Crater approach",
    "BOWL": "Crater crossing",
    "MAST": "VIPER deck camera",
    "FRONT": "Front right wheel",
    "SPH": "Rear right wheel",
    "TRAIL": "Leaving the crater",
    "CHASE": "Traverse",
    "TURN": "First turn",
    "CROSS": "Crossing earlier tracks",
    "OUT": "Return leg",
}
movie = Path("VIPER-Mons-Mouton-CRM.mp4")
profile_x = np.linspace(4.0, 16.0, 270)
profile_y = detail_height(profile_x, 0)
inputs = list(sequence())


@lru_cache(None)
def font(size, kind):
    file = Path("/System/Library/Fonts") / ("Menlo.ttc" if kind == "mono" else "HelveticaNeue.ttc")
    idx = {"norm": 0, "mid": 10, "bold": 1, "mono": 0}[kind]
    if not file.exists():
        file = next(
            Path("/usr/share/fonts").rglob(
                "DejaVuSans"
                + ("Mono" if kind == "mono" else "")
                + ("-Bold" if kind in ("mid", "bold") else "")
                + ".ttf"
            )
        )
        idx = 0
    return ImageFont.truetype(str(file), size * S, index=idx)


class Strip:
    def __init__(self, w, h, fill):
        self.im = Image.new("RGBA", (w * S, h * S), fill)
        self.d = ImageDraw.Draw(self.im)
        self.size = w, h

    def line(self, pts, color, width=1):
        self.d.line(
            [(int(x * S), int(y * S)) for x, y in pts], fill=color, width=max(1, int(width * S)), joint="curve"
        )

    def text(self, x, y, s, size, color=white, style="mid", anchor="ls"):
        self.d.text((x * S, y * S), s, font=font(size, style), fill=color, anchor=anchor)

    def dot(self, x, y, r, color):
        self.d.ellipse(((x - r) * S, (y - r) * S, (x + r) * S, (y + r) * S), fill=color)

    def finish(self):
        return self.im.resize(self.size, Image.Resampling.LANCZOS)


def place(im, a, x, y):
    strip = a.finish()
    im.paste(strip, (x, y), strip)


def hud(im, k, mode, play):
    d = rows[k]
    t = d["sim_s"]
    head = Strip(358, 65, (10, 14, 19, 219))
    head.line([(1, 0), (1, 65)], yellow, 4)
    head.text(16, 27, "VIPER   /   Mons Mouton", 22, white, "bold")
    label = "LROC NOBILE04   +   synthetic craters"
    head.text(16, 51, label, 16, quiet)
    place(im, head, 17, 16)
    card = Strip(333, 65, (10, 14, 19, 219))
    name = mode_names[mode]
    card.text(14, 27, name, 21, white, "bold")
    if mode == "HIGH":
        phase = "Lunar gravity   ·   1.62 m/s²"
    elif mode == "BOWL":
        phase = "5.1 m diameter   ·   0.37 m depth"
    elif mode in ("FRONT", "SPH"):
        corner = "fz1" if mode == "FRONT" else "fz3"
        phase = ("Replay" if t < 40 else "Second pass") + f"   ·   Vertical soil force   {round(d[corner])} N"
    elif mode == "MAST" and t < 40:
        phase = "Crater crossing   /   Replay"
    elif mode == "TRAIL":
        phase = "691,200 CRM soil particles"
    elif mode == "MAST":
        phase = "Return to earlier tracks"
    elif mode == "TURN":
        phase = "7.5 × 7.5 m moving terrain window"
    elif mode == "CROSS" and check and t >= float(check["time_s"]):
        phase = f"Restored tile   ·   {int(check['markers']) - int(check['mismatched_positions']):,} XYZ matches"
    elif mode == "CROSS":
        phase = "Approaching the outbound tracks"
    elif t < 65:
        phase = "1,580 kg/m³   ·   46° friction   ·   900 Pa"
    else:
        phase = f"{int(d['disk_restores'])} tiles restored from disk"
    card.text(14, 51, phase, 16, quiet)
    card.text(318, 27, str(play) + "×", 19, cyan, "mono", "rs")
    place(im, card, W - 350, 16)
    a = Strip(333, 59, (10, 14, 19, 200))
    palette = np.array(
        [
            [16, 64, 169],
            [38, 158, 238],
            [154, 219, 255],
            [173, 175, 177],
            [251, 209, 120],
            [243, 132, 54],
            [218, 52, 26],
        ]
    )
    for j in range(304):
        v = j / 303 * 6
        l = min(5, int(v))
        a.line(
            [(15 + j, 32), (15 + j, 42)],
            tuple(np.rint(palette[l] * (1 - v + l) + palette[l + 1] * (v - l)).astype(int)),
        )
    for pos, label, anchor in [(14, "−12", "ls"), (166, "Particle Δz  (mm)", "ms"), (318, "+12", "rs")]:
        a.text(pos, 22, label, 15, white, "mono", anchor)
    place(im, a, W - 350, 81)
    keys = ["SPEED", "DISTANCE", "SIM TIME", "WALL TIME", "RTF", "VRAM", "CPU RSS"]
    values = [
        f"{d['speed_mps']:.2f} m/s",
        f"{d['distance_m']:.1f} m",
        f"{t:.1f} s",
        f"{d['wall_s']:.1f} s",
        f"{t / d['wall_s']:.3f}" if t else "—",
        f"{d['vram_bytes'] / 2**20:.0f} MiB",
        f"{d['rss_bytes'] / 2**20:.0f} MiB",
    ]
    bar = Strip(W, 70, (10, 14, 19, 236))
    for j, left in enumerate([20, 156, 298, 423, 562, 669, 814]):
        bar.text(left, 24, keys[j], 14, quiet, "bold")
        bar.text(left, 52, values[j], 20, yellow if j < 2 else white, "mono")
    bar.line([(952, 11), (952, 60)], "#3e4b55")
    if t < 35 and d["x0"] <= 16.0:
        bar.text(971, 22, "CRATER PROFILE", 13, quiet, "bold")
        bar.text(1259, 22, "x " + f"{d['x0']:.1f} m", 15, cyan, "mono", "rs")
        path = [(979 + i, 37 - v * 59) for i, v in enumerate(profile_y)]
        bar.line(path, "#a1afb7", 1.5)
        if d["x0"] >= 4.0:
            cursor = round((d["x0"] - 4.0) / 12.0 * 269)
            if cursor > 0:
                bar.line(path[: cursor + 1], yellow, 1.75)
            bar.dot(*path[cursor], 4, cyan)
    else:
        bar.text(971, 22, "GROUND TRACK", 13, quiet, "bold")
        bar.text(1259, 22, "Z   " + f"{d['z0']:+.2f} m", 15, cyan, "mono", "rs")

        def project(p):
            return 1018 + p[0] * 4.35, 45 - p[1] * 1.6

        pts = [project(p) for p in track[::6]]
        bar.line(pts, "#73828d", 1.3)
        if k > 6:
            bar.line(pts[: 1 + k // 6], yellow, 1.75)
        bar.dot(*project(track[k]), 4.15, cyan)
    place(im, bar, 0, H - 70)
    return im


def main():
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-s",
        f"{W}x{H}",
        "-r",
        "25",
        "-pix_fmt",
        "rgb24",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(movie),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc, open("edit.csv", "w") as f:
        print("frame,video_s,sim_s,view,source_frame,playback", file=f)
        for j, (k, mode, frac, speed) in enumerate(inputs):
            with Image.open(f"frames/{j:04d}.png") as frame:
                if frame.size != (W, H):
                    raise ValueError("Unexpected Blender render size")
                im = frame.convert("RGB")
            enc.stdin.write(hud(im, k, mode, speed).tobytes())
            print(j, j / 25, rows[k]["sim_s"], mode, k, speed, sep=",", file=f)
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError("FFmpeg encoding failed")


if __name__ == "__main__":
    main()
