"""Coordinate transforms shared by the particle renderer and run verification."""

import csv
from pathlib import Path

import numpy as np

N, C, L = 5, 48, 12
DX = 1.0 / 32
W = N * C
COUNT = W * W * L
PITCH = C * DX
RASTER = np.load("landscape.npy")


def dem(x, y):
    u, v = 115 + np.asarray(x) / 3, 125 + np.asarray(y) / 3
    i, j = np.floor(u).astype(int), np.floor(v).astype(int)
    a, b = u - i, v - j
    return (1 - b) * ((1 - a) * RASTER[j, i] + a * RASTER[j, i + 1]) + b * (
        (1 - a) * RASTER[j + 1, i] + a * RASTER[j + 1, i + 1]
    )


def samples(folder="drive"):
    f = Path(folder)
    with (f / "telemetry.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    if (f / "particles.xyz").stat().st_size != len(rows) * COUNT * 3 * 4:
        raise ValueError("Incomplete or incompatible particle recording")
    data = np.memmap(f / "particles.xyz", mode="r", dtype="<f4", shape=(len(rows), COUNT, 3))
    return rows, data


def material_ids(cx, cy):
    def axis(c):
        z = np.arange(N)
        return ((z - c + N // 2) % N - N // 2 + c)[:, None] * C + (np.arange(C) - C // 2)

    # Record order is tile Y, tile X, depth, row, column.
    ix = np.broadcast_to(axis(cx)[None, :, None, :], (N, N, C, C))
    iy = np.broadcast_to(axis(cy)[:, None, :, None], (N, N, C, C))
    return ix, iy


class Surface:
    """Update the top material layer at its original lattice indices. Retain ruts beyond the window."""

    def __init__(self):
        self.x0, self.y0 = -12, -15
        self.x1, self.y1 = 60, 15
        self.shape = ((self.y1 - self.y0) * 32, (self.x1 - self.x0) * 32)
        self.x = self.x0 + (np.arange(self.shape[1]) + 0.5) * DX
        self.y = self.y0 + (np.arange(self.shape[0]) + 0.5) * DX
        self.h = dem(self.x[None, :], self.y[:, None])
        from terrain import detail_height

        self.h += detail_height(self.x[None, :], self.y[:, None])
        self.h = self.h.astype("f")
        self.dz = np.zeros(self.shape, "f")
        self.moved = np.zeros(self.shape, "f")
        self.frame = None

    def update(self, rec, xyz):
        cx, cy = int(rec["cx"]), int(rec["cy"])
        if (cx, cy) != self.frame:
            self.frame = cx, cy
            ix, iy = material_ids(cx, cy)
            self.index = (iy - 32 * self.y0, ix - 32 * self.x0)
            self.xx = ((ix + 0.5) * DX - cx * PITCH).astype("f")
            self.yy = ((iy + 0.5) * DX - cy * PITCH).astype("f")
            self.zz = self.h[self.index] - np.float32(DX / 2)
        top = xyz.reshape(N, N, L, C, C, 3)[:, :, 0]
        dz = top[..., 2] - self.zz
        self.dz[self.index] = dz
        self.moved[self.index] = np.sqrt((top[..., 0] - self.xx) ** 2 + (top[..., 1] - self.yy) ** 2 + dz**2)

    def zref(self):
        return (self.zz[:, :, None] - DX * np.arange(L, dtype="f")[None, None, :, None, None]).reshape(-1)
