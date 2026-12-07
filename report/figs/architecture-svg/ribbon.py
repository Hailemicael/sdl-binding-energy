"""Render a real PDB backbone as a depth-shaded SVG ribbon.

Pure numpy + stdlib. Coordinates are the deposited ones: the trace is a
Catmull-Rom spline through the Ca atoms, projected onto the first two
principal axes, with the third axis used for depth sorting and shading.
Nothing here invents geometry.
"""
from __future__ import annotations
import numpy as np


def load_ca(path: str, chain: str):
    xyz, resi = [], []
    with open(path) as fh:
        for line in fh:
            if line.startswith("ATOM") and line[12:16].strip() == "CA" and line[21] == chain:
                alt = line[16]
                if alt not in (" ", "A"):
                    continue
                xyz.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
                resi.append(int(line[22:26]))
    return np.asarray(xyz, float), np.asarray(resi, int)


def principal_frame(xyz: np.ndarray, roll: float = 0.0):
    c = xyz.mean(0)
    u, s, vt = np.linalg.svd(xyz - c, full_matrices=False)
    R = vt  # rows: principal axes
    if roll:
        t = np.radians(roll)
        rot = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
        R = rot @ R
    return c, R


def catmull_rom(points: np.ndarray, n: int = 8):
    """Subdivide a polyline with a centripetal Catmull-Rom spline."""
    p = np.vstack([points[0], points, points[-1]])
    out = []
    for i in range(len(p) - 3):
        p0, p1, p2, p3 = p[i], p[i + 1], p[i + 2], p[i + 3]
        for j in range(n):
            t = j / n
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t +
                              (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 +
                              (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    out.append(p[-2])
    return np.asarray(out)


def _mix(c1, c2, t):
    return tuple(round(a + (b - a) * t) for a, b in zip(c1, c2))


def _hex(c):
    return "#%02x%02x%02x" % c


def ribbon_svg(path, chain, box, base_rgb, *, highlight=None, hl_rgb=None,
               width=3.4, roll=0.0, flip=False, sub=10, halo=True, fade=0.72,
               scale=None, center=None):
    """Return (svg_fragment, projected_xy_by_residue).

    box: (x0, y0, x1, y1) target box in SVG units; the trace is fitted inside,
    aspect preserved. highlight: (first, last) residue numbers drawn in hl_rgb.
    """
    xyz, resi = load_ca(path, chain)
    c, R = principal_frame(xyz, roll)
    proj = (xyz - c) @ R.T
    x, y, z = proj[:, 0], proj[:, 1], proj[:, 2]
    if flip:
        x = -x

    # fit into the box, preserving aspect; or honour a shared scale so that
    # two structures in one panel are directly comparable in size
    x0, y0, x1, y1 = box
    if scale is None:
        sx = (x1 - x0) / max(np.ptp(x), 1e-6)
        sy = (y1 - y0) / max(np.ptp(y), 1e-6)
        s = min(sx, sy)
    else:
        s = scale
    tx, ty = center if center else ((x0 + x1) / 2, (y0 + y1) / 2)
    cx = tx - s * (x.min() + x.max()) / 2
    cy = ty + s * (y.min() + y.max()) / 2
    px = s * x + cx
    py = -s * y + cy                      # SVG y grows downward

    pts = np.column_stack([px, py, z])
    dense = catmull_rom(pts, sub)
    dx, dy, dz = dense[:, 0], dense[:, 1], dense[:, 2]

    # residue index along the dense trace, for highlighting
    ridx = np.interp(np.linspace(0, len(resi) - 1, len(dense)),
                     np.arange(len(resi)), resi.astype(float))

    zmin, zmax = dz.min(), dz.max()
    span = max(zmax - zmin, 1e-6)

    segs = []
    for i in range(len(dense) - 1):
        zm = (dz[i] + dz[i + 1]) / 2
        t = (zm - zmin) / span                     # 0 = far, 1 = near
        inhl = highlight is not None and highlight[0] <= ridx[i] <= highlight[1]
        segs.append((zm, i, t, inhl))
    segs.sort(key=lambda s: s[0])                  # far first

    white = (255, 255, 255)
    out = []
    if halo:
        d = " ".join(f"{'M' if i == 0 else 'L'}{dx[i]:.1f},{dy[i]:.1f}"
                     for i in range(len(dense)))
        out.append(f'<path d="{d}" fill="none" stroke="#ffffff" '
                   f'stroke-width="{width + 2.6:.1f}" stroke-linecap="round" '
                   f'stroke-linejoin="round" opacity="0.9"/>')
    for zm, i, t, inhl in segs:
        rgb = hl_rgb if (inhl and hl_rgb) else base_rgb
        col = _mix(_mix(white, rgb, fade), rgb, t)   # far = washed out
        w = width * (0.80 + 0.30 * t)
        if inhl:
            w *= 1.30
        out.append(f'<path d="M{dx[i]:.1f},{dy[i]:.1f}L{dx[i+1]:.1f},{dy[i+1]:.1f}" '
                   f'fill="none" stroke="{_hex(col)}" stroke-width="{w:.2f}" '
                   f'stroke-linecap="round"/>')
    xy = {int(r): (float(a), float(b)) for r, a, b in zip(resi, px, py)}
    return "\n".join(out), {"xy": xy, "scale": float(s)}
