"""Validate the crater crossing and, for a full run, the return to the outbound tracks."""

import csv
import math
import sys
from pathlib import Path


def check(folder, mode):
    def require(ok, what):
        if not ok:
            raise RuntimeError(what)

    with (folder / "telemetry.csv").open() as stream:
        rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(stream)]
    smoke = mode == "smoke"
    require(len(rows) == (326 if smoke else 2001), "Incomplete recording")
    for i, row in enumerate(rows):
        require(row["step"] == 160 * i and all(map(math.isfinite, row.values())), "Invalid telemetry")
        require(row["ram_bytes"] <= 512 * 1024, "Tile payload cache exceeded its budget")
    first = [r for r in rows if r["sim_s"] <= 26]
    for wheel in range(1, 5):
        x, y = f"x{wheel}", f"y{wheel}"
        require(first[0][x] < 8.45 and first[-1][x] > 13.55, f"Wheel {wheel} did not clear both rims")
        require(min(math.hypot(r[x] - 11, r[y]) for r in first) < 1.15, f"Wheel {wheel} missed the bowl")
    last = rows[-1]
    print(
        f"{last['distance_m']:.2f} m, RTF {last['sim_s'] / last['wall_s']:.3f}, "
        f"{last['shifts']:.0f} shifts, {last['disk_restores']:.0f} disk restores"
    )
    if smoke:
        return
    require(100 < last["distance_m"] < 200, "Unexpected route length")
    require(
        any(r["sim_s"] > 80 and math.hypot(r["x0"] - 22.5, r["y0"]) < 0.5 for r in rows),
        "Missed the outbound tracks",
    )
    with (folder / "check.csv").open() as stream:
        tile = next(csv.DictReader(stream), None)
    require(
        tile and int(tile["loaded_from_disk_in_strip"]) > 0 and int(tile["markers"]) == 27648,
        "Missing disk reload",
    )
    require(
        float(tile["peak_vertical_change_m"]) > 0 and int(tile["mismatched_positions"]) == 0,
        "Deformed tile changed on reload",
    )
    if mode == "record":
        require(
            (folder / "particles.xyz").stat().st_size == len(rows) * 691200 * 3 * 4,
            "Incorrect particle capture size",
        )


if __name__ == "__main__":
    check(Path(sys.argv[1]), sys.argv[2])
