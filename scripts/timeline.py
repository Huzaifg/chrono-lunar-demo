"""A single particle recording viewed from three cameras, followed by the return leg."""

import csv


def sections():
    with open("drive/telemetry.csv") as f:
        rows = list(csv.DictReader(f))

    def first(x):
        return next(i for i, r in enumerate(rows) if float(r["x0"]) >= x)

    n = len(rows)
    start = first(6)
    end = first(16)
    middle = first(11.0)
    cuts = [
        (0, start, 2, "HIGH"),
        (start, end, 1, "BOWL"),
        (first(4.1), end, 1, "MAST"),
        (first(7.0), middle, 1, "FRONT"),
        (middle, end, 1, "SPH"),
        (end, min(end + 75, n), 1, "TRAIL"),
    ]
    if n < 1000:
        return cuts
    turn = max(range(n), key=lambda i: float(rows[i]["x0"]))
    cross = min(range(turn, n), key=lambda i: (float(rows[i]["x0"]) - 22.5) ** 2 + float(rows[i]["y0"]) ** 2)
    if float(rows[cross]["x0"]) < 25.5 and n > cross + 95:
        cuts += [
            (end + 75, turn - 60, 7, "CHASE"),
            (turn - 60, turn + 70, 3, "TURN"),
            (turn + 70, cross - 80, 5, "MAST"),
            (cross - 80, cross + 18, 1, "CROSS"),
            (cross + 18, cross + 85, 1, "SPH"),
            (cross + 85, n - 108, 6, "CHASE"),
            (n - 108, n, 2, "OUT"),
        ]
    else:
        cuts.append((end + 75, n, 6, "OUT"))
    return cuts


def sequence():
    for start, stop, stride, mode in sections():
        indices = range(start, stop, stride)
        for j, i in enumerate(indices):
            yield (
                stop - 1 if j == len(indices) - 1 and mode == "OUT" else i,
                mode,
                j / max(1, len(indices) - 1),
                2 * stride,
            )


def shots():
    return [r[:3] for r in sequence()]
