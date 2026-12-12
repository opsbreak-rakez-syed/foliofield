"""Estimate local graphs over axis planes from one CT crop.

All arrays use z, y, x order. One graph represents a single oriented
papyrus/air boundary. No fitted geometry is shared between input crops.
"""
from dataclasses import dataclass
import numpy as np
from scipy import ndimage as nd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


@dataclass
class Chart:
    axis: int
    sign: int
    corner: tuple[int, int]
    depth: np.ndarray
    support: np.ndarray

    def flip(self):
        # With z pointing down the writing, fix the handedness of the image.
        return self.sign == (1 if self.axis != 1 else -1)

    def box(self):
        return tuple(slice(i, i + n) for i, n in zip(self.corner, self.depth.shape))


def sampling_grid(chart):
    """Return chart origin and outward unit normal for each image pixel.

    Components are in the order of the two lateral axes, then depth.
    """
    v, u = np.indices(chart.depth.shape, dtype=np.float32)
    origin = np.stack((v + chart.corner[0], u + chart.corner[1], chart.depth))
    dv, du = np.gradient(chart.depth)
    normal = np.stack((-dv, -du, np.ones_like(dv)))
    normal *= chart.sign / np.sqrt((normal * normal).sum(0))
    return origin, normal


def coarse_field(volume):
    """Local scale, half-resolution mean, smoothed derivatives."""
    small = volume[::3, ::3, ::3]
    lo, hi = np.percentile(small, (5, 99))
    if not np.isfinite([lo, hi]).all():
        raise ValueError("Non-finite CT intensity")
    if hi <= lo:
        # A sparse crop can contain one thin sheet and mostly air.
        hi = volume.max()
        if hi <= lo:
            return None
    # Pull the input into a scale where a typical edge is about 100.
    d, h, w = [i // 2 for i in volume.shape]
    a = np.asarray(volume[:2*d, :2*h, :2*w], dtype=np.float32)
    s = (a[0::2] + a[1::2])
    s = (s[:, 0::2] + s[:, 1::2])
    s = (s[:, :, 0::2] + s[:, :, 1::2])
    s = np.clip((s * .125 - lo) * (128 / (hi - lo)), -32., 180.).astype(np.float32)
    nd.gaussian_filter(s, .85, output=s, mode="nearest")
    g = np.gradient(s)
    amp2 = sum(t*t for t in g)
    return g, amp2


def components(a, gate, minimum, slopes):
    """Connect neighboring peaks of a common sign on two lateral axes."""
    dn = a[..., 1:-1]
    maxima = ((dn >= a[..., :-2]) & (dn > a[..., 2:]) & gate[..., 1:-1])
    v, u, k = np.nonzero(maxima)
    if len(k) < minimum:
        return
    k += 1
    p = np.arange(len(v), dtype=np.int32)
    peak = a[v, u, k]
    left, right = a[v, u, k-1], a[v, u, k+1]
    offset = .5 * (right - left) / np.maximum(2 * peak - left - right, 1e-6)
    mask = np.full(a.shape, -1, dtype=np.int32)
    mask[v, u, k] = p
    edges = []
    for coord, dv, du in [(v, 1, 0), (u, 0, 1)]:
        source = p[coord < a.shape[du] - 1]
        slope = slopes[du][v, u, k] / peak
        for delta in (0, 1, -1):
            target = mask[v[source]+dv, u[source]+du, k[source]+delta]
            # A jump to another sheet can be only a few voxels. Reject
            # a link when its slope disagrees with the local normals.
            change = delta + offset[target] - offset[source]
            error = abs(change - .5 * (slope[source] + slope[target]))
            ok = (target >= 0) & (error < .65) & (abs(change) < 1.30)
            edges.append((source[ok], target[ok], error[ok]))
            source = source[~ok]
    i, j, cost = (np.concatenate(side) for side in zip(*edges))
    # Components can connect around a pore or at a sheet contact. Tighten
    # the tangent tolerance only on components with multiple peaks per ray.
    pending = np.ones(len(p), dtype=bool)
    for tolerance in (.42, .27, .18, .125):
        ok = (cost < tolerance) & pending[i] & pending[j]
        if ok.sum() < minimum - 1:
            break
        adjacency = coo_matrix((np.ones(int(ok.sum()), np.uint8),
                                (i[ok], j[ok])), shape=(len(p), len(p)))
        nc, labels = connected_components(adjacency, directed=False)
        counts = np.bincount(labels, minlength=nc)
        pending[:] = False
        for label in np.flatnonzero(counts >= minimum):
            sel = np.flatnonzero(labels == label)
            y, x, z = v[sel], u[sel], k[sel]
            pixels = y * a.shape[1] + x
            if np.unique(pixels).size < .96 * len(y):
                pending[sel] = True
                continue
            # Keep the strongest response for each remaining double hit.
            order = np.lexsort((-peak[sel], pixels))
            ix = order[np.r_[True, np.diff(pixels[order]) != 0]]
            yield y[ix], x[ix], z[ix].astype(np.float32) + offset[sel[ix]], peak[sel[ix]]
        if not pending.any():
            break


def extent(indices, size):
    start, stop = int(indices.min()) * 2, int(indices.max()) * 2 + 2
    length = min(size, max(96, ((stop - start + 32 + 31) // 32) * 32))
    first = max(0, min(size - length, (start + stop - length) // 2))
    return first - first % 2, length


def graph(y, x, z, peak, plane, axis, sign):
    """Interpolate a height graph, damp extrapolation, reject folds."""
    p, h = extent(y, plane[0])
    q, w = extent(x, plane[1])
    depth = np.zeros((h, w), np.float32)
    weight = np.zeros_like(depth)
    v, u = 2*y-p, 2*x-q
    depth[v, u] = 2*z+.5
    weight[v, u] = np.minimum(peak / 26, 1)
    # Fit a local plane by Gaussian-weighted regression. Centering the
    # predictors helps retain the slope at crop boundaries and at holes.
    # Work on the coarse lattice for the moment calculations.
    small = weight[::2, ::2]
    height = depth[::2, ::2]
    a, b = np.indices(small.shape, dtype=np.float32)
    a -= a.shape[0] / 2
    b -= b.shape[1] / 2
    mass = nd.gaussian_filter(small, 5., mode="constant")

    def mean(field):
        return nd.gaussian_filter(small * field, 5., mode="constant") / np.maximum(mass, 1e-8)

    ma, mb, mz = mean(a), mean(b), mean(height)
    aa, bb, ab = mean(a*a) - ma*ma + .25, mean(b*b) - mb*mb + .25, mean(a*b) - ma*mb
    az, bz = mean(a*height) - ma*mz, mean(b*height) - mb*mz
    det = np.maximum(aa*bb - ab*ab, .01)
    sa, sb = (bb*az - ab*bz) / det, (aa*bz - ab*az) / det
    fitted = mz + sa*(a-ma) + sb*(b-mb)
    # Trust only a small correction to the measured sheet. Inward is
    # opposite to the direction of decreasing CT density.
    close = nd.gaussian_filter(small, 1.6, mode="constant")
    near = nd.gaussian_filter(small * height, 1.6, mode="constant") / np.maximum(close, 1e-8)
    limit = 3 + 8 * np.clip(1 - close/.2, 0, 1)
    corrected = near + np.clip(fitted - near, -limit, limit)
    # A wider fit bridges a short, low-contrast gap only if a coherent
    # surface surrounds the gap. High depth scatter is evidence of a fold.
    variance = np.maximum(0, mean(height**2) - mz*mz - sa*az - sb*bz)
    bridge = np.clip((mass - .13) / .32, 0, 1) * np.clip((10-variance)/6, 0, 1)
    blend = np.clip(close/.08, 0, 1)
    fitted += (corrected - fitted) * blend
    valid = (close > .08) | (bridge > .02)
    nearest = nd.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    pos = (np.indices((h, w), dtype=np.float32) - .5) / 2
    d = nd.map_coordinates(fitted[tuple(nearest)], pos, order=1, mode="nearest")
    d = nd.gaussian_filter(d, 1.5) - sign * 1.
    # Confidence fades at contact zones and chart edges.
    reliable = np.maximum(np.clip((close-.08) / .30, 0, 1), .88*bridge)
    support = nd.map_coordinates(reliable, pos, order=1, mode="nearest")
    return Chart(axis, sign, (p, q), d, support)


def charts(volume):
    """Yield local patches with sufficient context to read a stroke."""
    field = coarse_field(volume)
    if field is None:
        return
    g, amp2 = field
    for axis in (2, 1, 0):
        plane = np.moveaxis(volume, axis, -1).shape[:2]
        for sign in (-1, 1):
            # Outward is toward lower attenuation. Require a dominant
            # component, with overlap near a change of coordinate chart.
            a = -sign * g[axis]
            gate = (a > 11) & (a*a > .39 * amp2)
            if gate.sum() < 400:
                continue
            for y, x, z, peak in components(np.moveaxis(a, axis, -1),
                                             np.moveaxis(gate, axis, -1), 400,
                                             [sign * np.moveaxis(g[i], axis, -1)
                                              for i in range(3) if i != axis]):
                if len(y) < 950 or np.ptp(y) < 22 or np.ptp(x) < 22:
                    continue
                ch = graph(y, x, z, peak, plane, axis, sign)
                if ch.support.mean() > .18:
                    yield ch
