"""Generate one seeded rock field for both the chase and mast cameras."""

import numpy as np
from terrain import BOWLS


def scatter(rows, elevation):
    rng = np.random.default_rng(7137)
    paths = np.array([[float(r["x0"]), float(r["y0"])] for r in rows[::4]])
    xx = rng.uniform(-31, 86, 4200)
    yy = rng.uniform(-39, 39, len(xx))
    rr = 0.023 * np.exp(2.38 * rng.random(len(xx)) ** 3)
    for cx, cy, radius, _, _ in BOWLS:
        count = int(38 * radius)
        angle = rng.uniform(0, np.pi * 2, count)
        r = radius * rng.uniform(0.87, 1.55, count)
        xx = np.r_[xx, cx + np.cos(angle) * r]
        yy = np.r_[yy, cy + np.sin(angle) * r]
        rr = np.r_[rr, rng.uniform(0.018, 0.10, count) * min(1.55, radius)]
    safe = np.ones(len(xx), bool)
    for x, y in paths:
        safe &= (xx - x) ** 2 + (yy - y) ** 2 > (1.30 + rr) ** 2
    x, y, r = xx[safe], yy[safe], rr[safe]
    z = elevation(x, y)
    centers = np.stack([x, y, z], axis=1)
    # Each irregular stone is a deformed icosahedron.
    q = (1 + np.sqrt(5)) / 2
    v = np.array(
        [
            [-1, q, 0],
            [1, q, 0],
            [-1, -q, 0],
            [1, -q, 0],
            [0, -1, q],
            [0, 1, q],
            [0, -1, -q],
            [0, 1, -q],
            [q, 0, -1],
            [q, 0, 1],
            [-q, 0, -1],
            [-q, 0, 1],
        ]
    ) / np.sqrt(q * q + 1.0)
    face = np.array(
        [
            (0, 11, 5),
            (0, 5, 1),
            (0, 1, 7),
            (0, 7, 10),
            (0, 10, 11),
            (1, 5, 9),
            (5, 11, 4),
            (11, 10, 2),
            (10, 7, 6),
            (7, 1, 8),
            (3, 9, 4),
            (3, 4, 2),
            (3, 2, 6),
            (3, 6, 8),
            (3, 8, 9),
            (4, 9, 5),
            (2, 4, 11),
            (6, 2, 10),
            (8, 6, 7),
            (9, 8, 1),
        ]
    )
    v = v[None, :, :] * r[:, None, None] * rng.uniform(0.7, 1.28, (len(r), 12, 1))
    v[:, :, 2] *= rng.uniform(0.48, 1.04, (len(r), 1))
    v[:, :, 1] *= rng.uniform(0.56, 1.22, (len(r), 1))
    a = rng.uniform(-np.pi, np.pi, (len(r), 1))
    v[:, :, 0], v[:, :, 1] = (
        v[:, :, 0] * np.cos(a) - v[:, :, 1] * np.sin(a),
        v[:, :, 1] * np.cos(a) + v[:, :, 0] * np.sin(a),
    )
    return (
        (v + centers[:, None, :]).reshape(-1, 3),
        (face[None, :, :] + np.arange(len(r))[:, None, None] * 12).reshape(-1, 3),
        rng.integers(0, 4, len(r)).repeat(20),
    )
