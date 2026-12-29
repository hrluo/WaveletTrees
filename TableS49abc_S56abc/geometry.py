"""Signal masks, mesh distance and randomized integration for the regional comparisons."""
from pathlib import Path
import sys
import numpy as np
from numba import njit
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "benchmark/src"))
from reference_models import _vertices, _faces

SIGNALS = [family + str(i) for family in "ABC" for i in range(1, 4)]
RATIOS = ("0.1", "0.3", "0.5")
# Reproducible independent scrambles. The random states used in the reported experiment are unavailable.
SEEDS = (20261228, 20261229, 20261230, 20261231)


def masks(grid):
    i, j = cKDTree(grid["coordinates"]).query_pairs(
        2*np.sin(np.deg2rad(5)/2), output_type="ndarray").T
    for sig in SIGNALS:
        y = grid[sig]
        mag = np.abs(y - np.median(y))
        sharp = np.zeros_like(y)
        delta = np.abs(y[i] - y[j])
        np.maximum.at(sharp, i, delta)
        np.maximum.at(sharp, j, delta)
        ml, mh = np.quantile(mag, [.25, .75])
        sl, sh = np.quantile(sharp, [.25, .75])
        high = (mag >= mh) & (mag > ml) & (sharp >= sh) & (sharp > sl)
        low = (mag <= ml) & (sharp <= sl)
        if not high.any() or not low.any() or (high & low).any():
            raise ValueError(sig)
        yield sig, dict(all=np.ones(len(y), bool), high_sharp=high, small_flat=low)


def face_geometry():
    triangles = _vertices[np.asarray(_faces)]
    centers = triangles.mean(1)
    centers /= np.linalg.norm(centers, axis=1)[:, None]
    # Reflection in each coordinate plane preserves this icosahedron. Four face
    # interiors meet the positive octant. Their Voronoi sites are the face normals.
    use = (centers >= 0).all(axis=1)
    triangles, centers = triangles[use], centers[use]
    normals = np.cross(triangles, np.roll(triangles, -1, axis=1))
    normals /= np.linalg.norm(normals, axis=2)[:, :, None]
    normals *= np.sign((normals * centers[:, None, :]).sum(2))[:, :, None]
    if len(centers) != 4:
        raise ValueError("Unexpected mesh orientation")
    return centers, normals


@njit
def bands(points, rotations, centers, normals):
    # Within a convex spherical face the nearest boundary distance is the
    # minimum inward great-circle distance. Comparing sines avoids arcsin.
    near, far = np.sin(np.deg2rad(5.)), np.sin(np.deg2rad(15.))
    out = np.zeros((len(rotations), len(points)), np.int8)
    for r, rot in enumerate(rotations):
        for j, p in enumerate(points):
            x = abs(rot[0,0]*p[0] + rot[0,1]*p[1] + rot[0,2]*p[2])
            y = abs(rot[1,0]*p[0] + rot[1,1]*p[1] + rot[1,2]*p[2])
            z = abs(rot[2,0]*p[0] + rot[2,1]*p[1] + rot[2,2]*p[2])
            best, face = -1., 0
            for k in range(4):
                d = x*centers[k,0] + y*centers[k,1] + z*centers[k,2]
                if d > best:
                    best, face = d, k
            dist = 1.
            for k in range(3):
                n = normals[face,k]
                dist = min(dist, x*n[0]+y*n[1]+z*n[2])
            out[r,j] = 1 if dist <= near else -1 if dist > far else 0
    return out


def observed(folder, family):
    geometry = face_geometry()
    grids = [np.fromfile(folder / f"{family}_{rep:02d}.bin", "<f8").reshape(12288,3,order="F")
             for rep in range(20)]
    return np.vstack([bands(np.ascontiguousarray(g), np.eye(3)[None], *geometry) for g in grids])


def uniform_rotations(seed):
    u, v, w = qmc.Sobol(3, scramble=True, seed=seed).random_base2(14).T
    a, b = 2*np.pi*v, 2*np.pi*w
    quaternions = np.stack([np.sqrt(1-u)*np.sin(a), np.sqrt(1-u)*np.cos(a),
                            np.sqrt(u)*np.sin(b), np.sqrt(u)*np.cos(b)], axis=1)
    return Rotation.from_quat(quaternions).as_matrix()


def integrate(grid, masks_by_signal):
    """Return raw weight sums and accepted orientation counts, by scramble and signal."""
    coords = grid["coordinates"]
    used = np.logical_or.reduce([m["high_sharp"] for m in masks_by_signal.values()])
    indices = {s: np.flatnonzero(m["high_sharp"][used]) for s, m in masks_by_signal.items()}
    points = np.ascontiguousarray(coords[used])
    geometry = face_geometry()
    result = {}
    for s, ix in indices.items():
        result[s] = np.zeros((len(SEEDS), 2, len(ix)), dtype=float)
        result[s+"_n"] = np.zeros(len(SEEDS), dtype=int)
    for a, seed in enumerate(SEEDS):
        for rotations in np.split(uniform_rotations(seed), 32):
            group = bands(points, rotations, *geometry)
            for sig, ix in indices.items():
                b = group[:, ix]
                masks2 = (b == 1, b == -1)
                totals = [m.sum(axis=1) for m in masks2]
                ok = (totals[0] > 0) & (totals[1] > 0)
                result[sig+"_n"][a] += ok.sum()
                for k in range(2):
                    result[sig][a,k] += np.einsum("ij,i->j", masks2[k],
                                                  ok / np.maximum(1, totals[k]))
        print(f"Completed Sobol scramble {a+1} of {len(SEEDS)}", flush=True)
    return result
