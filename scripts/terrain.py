"""A bounded extraction from NOBILE04 and deterministic local terrain features."""

import argparse
import hashlib
import json
import math
import struct
import tempfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np

# Local map coordinates, rim radius, floor depth, rim height. Meters.
# These additions are synthetic. The LROC elevations remain available separately.
BOWLS = [
    (11, 0, 2.55, 0.37, 0.04),
    (16.7, 5.9, 3.15, 0.91, 0.2),
    (21.9, -8.6, 3.24, 1.06, 0.19),
    (30, -4.98, 2.66, 0.74, 0.15),
    (40, 4.5, 2.3, 0.7, 0.15),
    (47.6, -7.45, 4.6, 1.2, 0.22),
    (54.8, 6.2, 2.26, 0.6, 0.105),
    (27.5, 16.3, 6.8, 1.8, 0.37),
    (9.1, 17.1, 6.85, 1.75, 0.33),
    (1.3, -4.35, 1.81, 0.48, 0.11),
    (-13.2, 3.7, 5.8, 1.48, 0.32),
    (42.3, 25.6, 8.6, 2.43, 0.51),
    (65.6, -18.2, 11, 2.5, 0.43),
    (-6.2, -18.7, 5.7, 1.65, 0.34),
    (12.2, -15.7, 4.4, 1.1, 0.23),
    (29, -24.6, 8.63, 2.64, 0.52),
    (34.3, 2.2, 0.78, 0.19, 0.043),
    (4.4, 3.3, 1.31, 0.35, 0.08),
    (5.6, -1.97, 0.59, 0.17, 0.04),
    (20.6, 3.24, 0.94, 0.21, 0.05),
    (24.7, -3.61, 1.02, 0.24, 0.041),
    (36.42, -2.42, 0.89, 0.27, 0.053),
    (52.2, -0.44, 1.56, 0.45, 0.077),
    (37.26, -12.4, 1.74, 0.38, 0.104),
    (25, 7.4, 1.47, 0.38, 0.09),
    (-2.1, 3.68, 1.8, 0.54, 0.14),
    (18.1, -6.1, 0.65, 0.15, 0.044),
    (45.3, 5.8, 1.32, 0.32, 0.07),
    (8.9, -11.1, 1.33, 0.38, 0.094),
    (-7.9, -6.5, 1.28, 0.28, 0.07),
    (2.12, 8.14, 2.28, 0.49, 0.084),
    (15.14, 10.33, 1.1, 0.25, 0.064),
    (32.7, -10.63, 0.71, 0.18, 0.037),
    (5.21, -14.6, 1.4, 0.38, 0.087),
    (24.2, 25.32, 1.74, 0.5, 0.083),
    (37, 17, 1.52, 0.35, 0.07),
]


def detail_height(x, y):
    x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    out = 0.0013 * np.sin(3.44 * x + 0.77 * y) * np.cos(2.2 * y - 0.38 * x) + 0.0008 * np.sin(7.6 * y + 5.3 * x)
    out = np.array(out, copy=True)
    for u, v, r, h, k in BOWLS:
        mask = (abs(x - u) < 1.45 * r) & (abs(y - v) < 1.45 * r)
        if not np.any(mask):
            continue
        a, b = x[mask] - u, y[mask] - v
        phi = np.arctan2(b, a)
        t = np.hypot(a, b) / r * (1 + 0.024 * np.cos(5 * phi + u) + 0.016 * np.sin(3 * phi - v))
        relief = -h * np.maximum(1 - t * t, 0) ** 2 + k * np.maximum(1 - ((t - 1) / 0.30) ** 2, 0) ** 2
        out[mask] += relief
    return out


PRODUCT = "NAC_DTM_NOBILE04.TIF"
URL = "https://pds.lroc.im-ldi.com/data/LRO-L-LROC-5-RDR-V1.0/LROLRC_2001/DATA/SDP/NAC_DTM/NOBILE04/" + PRODUCT
SHA256 = "072c4e027f9edaabf1e6a94e1be78b6fd737ba0f6345041b6d715780b5f4cc6f"


def verify(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != SHA256:
        raise ValueError(f"{path} does not match the NOBILE04 source raster")


def source(path):
    if path.is_file():
        verify(path)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {URL} (686 MiB)", flush=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as stage:
        tmp = Path(stage) / PRODUCT
        with urlopen(URL, timeout=120) as response, tmp.open("wb") as f:
            for chunk in iter(lambda: response.read(1024 * 1024), b""):
                f.write(chunk)
        verify(tmp)
        tmp.replace(path)
    return path


def extract(src, col, row, extent=125):
    import tifffile

    with tifffile.TiffFile(src) as f:
        p = f.pages[0]
        g = f.geotiff_metadata
        if p.compression != 1 or p.rowsperstrip != 1 or f.byteorder != "<":
            raise ValueError("Expected an uncompressed, little-endian LROC image")
        if list(g["ModelPixelScale"][:2]) != [3.0, 3.0] or g["ProjNatOriginLatGeoKey"] != -90.0:
            raise ValueError("Expected south polar stereographic meters at 3 m spacing")
        x0, y0 = g["ModelTiepoint"][3:5]
        ex = x0 + 3 * (col + 0.5)
        ny = y0 - 3 * (row + 0.5)
        # The rover starts 10 pixels west of the crop center. TIFF strips are stored out of row order.
        with open(src, "rb") as stream:

            def read(i):
                stream.seek(p.dataoffsets[i] + (col - extent + 10) * 4)
                return np.fromfile(stream, "<f4", 2 * extent + 1)

            a = np.stack([read(i) for i in range(row + extent, row - extent - 1, -1)])
        if not np.isfinite(a).all() or abs(a).max() >= 10000:
            raise ValueError("Missing elevation data")
        lat = math.degrees(2 * math.atan2(math.hypot(ex, ny), 2 * g["GeogSemiMajorAxisGeoKey"])) - 90
        lon = math.degrees(math.atan2(ex, ny))
    return a, ex, ny, lat, lon


def write(path, mat, x0, y0):
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII3d", b"LRO1", mat.shape[1], mat.shape[0], x0, y0, 3.0))
        np.asarray(mat, "<f4").tofile(f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dem", type=Path, default=Path("data") / PRODUCT, help="Local LROC GeoTIFF, downloaded if absent"
    )
    parser.add_argument("--output", type=Path, default=Path("data"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    src = source(args.dem)
    col, row = 6464, 7399
    a, x, y, lat, lon = extract(src, col, row)
    h0 = float(a[125, 115])
    np.save(args.output / "landscape.npy", a - h0)
    write(args.output / "route.dem", a[115:136, 107:139], -24, -30)
    with open(args.output / "craters.txt", "w") as f:
        for line in BOWLS:
            print(*line, file=f)
    site = dict(
        crossing_crater_x_y_radius_depth_rim_m=BOWLS[0],
        raster_sha256=SHA256,
        source="https://data.lroc.im-ldi.com/lroc/view_rdr_product/NAC_DTM_NOBILE04",
        origin_row=row,
        origin_col=col,
        spacing_m=3,
        x0_m=x,
        y0_m=y,
        z0_m=h0,
        lat_lon_deg=[lat, lon],
        projection="South polar stereographic, local map meters",
        added="Synthetic crater and roughness overlay in terrain.py and craters.txt. Rocks for rendering only.",
    )
    (args.output / "site.json").write_text(json.dumps(site, indent=2) + "\n")
    print(site)
