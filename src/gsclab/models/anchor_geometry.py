"""A description of each anchor's decoded neighbourhood that means the same in every scene (the dictionary theme:
a query for an external dictionary in a space shared across scenes).

COSA codes the anchors' integer grid coordinates first (losslessly, octree or G-PCC), so the encoder and the decoder
hold the same anchor set before any attribute is coded; nothing in COSA's entropy model looks at it beyond each
anchor's own position (a smooth coordinate MLP). This module describes the anchors around each anchor:

- unit: the scene's typical anchor spacing d0, the median distance from an anchor to its nearest other anchor in
  grid units (anchors are sparse on the grid: d0 is 3 to 8 grid units on mipnerf360 and DL3DV), so the
  description does not depend on the scene's size or its grid;
- scales s_j = max(1, round(d0 * 2^j)), j = 0 .. scales - 1: the anchors in the 3 x 3 x 3 cells of size s_j around
  the anchor's cell;
- per scale, 5 numbers that do not depend on the scene's orientation: log(count), the log of the three sorted
  eigenvalues of the neighbours' covariance in units of s_j^2 (+ 1/12, a cell's own variance, so that empty
  directions stay finite), and the distance from the anchor to the neighbours' centroid in units of s_j.

The moments are summed in int64 and centred at the anchor before the division (exact), then the covariance is
taken in float64 on the CPU; the result is a deterministic function of the set of coordinates (not of their order),
so the decoder rebuilds the encoder's description exactly.
"""
import numpy as np
import torch
from scipy.spatial import cKDTree

FEATURES_PER_SCALE = 5
EIGEN_FLOOR = 1.0 / 12.0
NEIGHBOUR_CELLS = np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)], dtype=np.int64)


def typical_spacing(coords: np.ndarray) -> float:
    """d0: the median over anchors of the distance to the nearest other anchor (grid units; 1 for a single anchor)."""
    unique = np.unique(coords, axis=0)
    if len(unique) < 2:
        return 1.0
    distance, _ = cKDTree(unique.astype(np.float64)).query(unique.astype(np.float64), k=2)
    return float(np.median(distance[:, 1]))


def cell_sizes(spacing: float, scales: int) -> list[int]:
    return [max(1, int(round(spacing * 2 ** j))) for j in range(scales)]


def _keys(cells: np.ndarray, low: np.ndarray, span: np.ndarray) -> np.ndarray:
    shifted = cells - low
    return (shifted[:, 0] * span[1] + shifted[:, 1]) * span[2] + shifted[:, 2]


def scale_features(coords: np.ndarray, size: int) -> np.ndarray:
    """(N, 5) features of the anchors in the 3 x 3 x 3 cells of `size` around each anchor's cell."""
    n = len(coords)
    cells = np.floor_divide(coords, size)
    low = cells.min(0) - 1
    span = cells.max(0) - low + 2                        # room for the neighbours of the outermost cells
    keys = _keys(cells, low, span)
    unique, inverse = np.unique(keys, return_inverse=True)
    x = coords.astype(np.int64)
    count = np.bincount(inverse, minlength=len(unique)).astype(np.int64)
    first = np.zeros((len(unique), 3), dtype=np.int64)
    second = np.zeros((len(unique), 3, 3), dtype=np.int64)
    for i in range(3):
        np.add.at(first[:, i], inverse, x[:, i])
        for j in range(i, 3):
            np.add.at(second[:, i, j], inverse, x[:, i] * x[:, j])
    for i in range(3):
        for j in range(i):
            second[:, i, j] = second[:, j, i]
    m0 = np.zeros(n, dtype=np.int64)
    m1 = np.zeros((n, 3), dtype=np.int64)
    m2 = np.zeros((n, 3, 3), dtype=np.int64)
    for offset in NEIGHBOUR_CELLS:
        neighbour = _keys(cells + offset, low, span)
        index = np.searchsorted(unique, neighbour)
        index = np.minimum(index, len(unique) - 1)
        present = unique[index] == neighbour
        rows = index[present]
        m0[present] += count[rows]
        m1[present] += first[rows]
        m2[present] += second[rows]
    # centre at the anchor (exact in int64): sum (x - a), sum (x - a)(x - a)^T
    c1 = m1 - m0[:, None] * x
    c2 = m2 - x[:, :, None] * m1[:, None, :] - m1[:, :, None] * x[:, None, :] + m0[:, None, None] * (x[:, :, None] * x[:, None, :])
    total = m0.astype(np.float64)
    mean = c1 / total[:, None]
    covariance = c2 / total[:, None, None] - mean[:, :, None] * mean[:, None, :]
    eigen = np.linalg.eigvalsh(covariance)[:, ::-1]      # descending
    eigen = np.clip(eigen, 0.0, None) / size ** 2
    return np.column_stack((np.log(total), np.log(eigen + EIGEN_FLOOR), np.linalg.norm(mean, axis=1) / size))


def describe(coords, scales: int = 5) -> torch.Tensor:
    """(N, 5 * scales) float32 description of every anchor's neighbourhood, from (N, 3) integer grid coordinates."""
    if isinstance(coords, torch.Tensor):
        coords = coords.detach().cpu().numpy()
    coords = np.asarray(coords, dtype=np.int64)
    assert coords.ndim == 2 and coords.shape[1] == 3 and len(coords) > 0
    spacing = typical_spacing(coords)
    parts = [scale_features(coords, size) for size in cell_sizes(spacing, scales)]
    return torch.from_numpy(np.concatenate(parts, 1).astype(np.float32))


def signature(coords: torch.Tensor) -> tuple:
    """A cheap key of an anchor set (count and two weighted coordinate sums): a description is rebuilt when it
    changes (pruning, decoding)."""
    c = coords.to(torch.int64)
    return (int(c.shape[0]), int(c.sum()), int((c[:, 0] * 3 + c[:, 1] * 5 + c[:, 2] * 7).sum()))
