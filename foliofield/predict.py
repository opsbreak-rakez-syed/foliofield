"""Single-crop inference for FolioField."""
from collections import defaultdict
import numpy as np
from scipy import ndimage as nd
import torch
from torch.nn import functional as F

from .geometry import charts, sampling_grid


def sample(volume, chart):
    """Unroll 17 planes using normals inferred in the same crop."""
    origin, normal = sampling_grid(chart)
    voxels = np.moveaxis(volume, chart.axis, -1)
    steps = range(-8, 9)
    slab = np.stack([nd.map_coordinates(voxels, origin + k*normal, order=1,
                                          mode="nearest", output=np.float32)
                     for k in steps])
    if chart.flip():
        slab = slab[:, :, ::-1]
    return slab


@torch.inference_mode()
def sample_batch(tensor, group):
    """Sample multiple charts from one device-resident volume, in XYZ grid order."""
    # Combine origin and normal on the host. Transfer once per group instead
    # of sending a coordinate array for each of the 17 depth planes.
    lines = []
    for chart in group:
        plane = [axis for axis in range(3) if axis != chart.axis] + [chart.axis]
        order = [plane.index(i) for i in (2, 1, 0)]
        line = np.stack(sampling_grid(chart))[:, order]
        if chart.flip():
            line = line[..., ::-1]
        lines.append(line.transpose(0, 2, 3, 1))
    dev = tensor.device
    coords = torch.from_numpy(np.stack(lines)).to(dev)
    center, normal = coords.unbind(1)
    scale = 2 / (torch.tensor(tensor.shape[::-1], device=dev, dtype=torch.float32) - 1)
    steps = torch.arange(-8, 9, device=dev, dtype=torch.float32)[None, :, None, None, None]
    grid = (center[:, None] + normal[:, None] * steps) * scale - 1
    block = tensor[None, None].expand(len(group), 1, -1, -1, -1)
    return F.grid_sample(block, grid, padding_mode="border", align_corners=True)[:, 0]


def scatter(output, chart, image):
    """Keep the strongest supported observation near the boundary."""
    if chart.flip():
        image = image[:, ::-1]
    target = np.moveaxis(output, chart.axis, -1)[chart.box()]
    z = chart.depth
    dv, du = np.gradient(z)
    scale = np.sqrt(1 + dv*dv + du*du)
    weight = chart.support * np.clip((image - .26) / .64, 0, 1)
    y, x = np.nonzero(weight)
    h = z[y, x]
    w = weight[y, x]
    s = scale[y, x] * 1.4
    for delta in range(-5, 6):
        k = np.rint(h).astype(np.int32) + delta
        good = (k >= 0) & (k < target.shape[2])
        ix = (y[good], x[good], k[good])
        vals = w[good] * np.exp(-.5 * ((k[good]-h[good])/s[good]) ** 2)
        target[ix] = np.maximum(target[ix], vals)


def infer_crop(volume, reader, batch=2):
    """Accept one isotropic 8–9.6 µm volume and return a float32 ZYX field."""
    if volume.ndim != 3 or any(n < 64 or n > 256 or n % 32 for n in volume.shape):
        raise ValueError("Each crop dimension must be a multiple of 32 from 64 to 256")
    if batch < 1:
        raise ValueError("Batch size must be positive")
    if not np.isfinite(volume).all():
        raise ValueError("Intensity must be finite")
    output = np.zeros_like(volume, dtype=np.float32)
    pending = defaultdict(list)

    tensor = None
    if getattr(reader, "device", torch.device("cpu")).type == "cuda":
        tensor = torch.as_tensor(np.ascontiguousarray(volume, dtype=np.float32), device=reader.device)

    def apply(group):
        if tensor is None:
            x = np.stack([sample(volume, ch) for ch in group])
        else:
            x = sample_batch(tensor, group)
        pred = reader(x)
        for ch, image in zip(group, pred):
            scatter(output, ch, image)

    for chart in charts(volume):
        group = pending[chart.depth.shape]
        group.append(chart)
        if len(group) == batch:
            apply(group)
            group.clear()
    for group in pending.values():
        if group:
            apply(group)
    return output
