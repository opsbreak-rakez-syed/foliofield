"""Small deterministic phantoms and integration tests. No model download."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import zarr

from foliofield.geometry import charts, Chart, sampling_grid
from foliofield.predict import sample, scatter, infer_crop, sample_batch
from foliofield.reader import normalize, verify
from foliofield.volume import run, read_block, plan


def phantom():
    y, x, d = np.ogrid[:96, :96, :96]
    wall = 27 + .12 * x + 2 * np.sin(y / 15.)
    return np.where((d >= wall) & (d <= wall + 14), 140, 30).astype("u1"), wall[:, :, 0]


class Geometry(unittest.TestCase):
    def test_constant_and_nonfinite(self):
        blank = np.zeros((64,)*3, np.float32)
        self.assertFalse(infer_crop(blank, self.fail).any())
        blank[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            infer_crop(blank, self.fail)

    def test_axes_and_signs(self):
        volume, wall = phantom()
        for axis in range(3):
            raw = np.moveaxis(volume, -1, axis)
            cc = list(charts(raw))
            for sign in [-1, 1]:
                surface = max((c for c in cc if c.axis == axis and c.sign == sign),
                              key=lambda c: c.support.sum())
                self.assertGreater(surface.support.mean(), .92)
                error = surface.depth - wall[surface.box()] - (14 if sign > 0 else 0)
                self.assertLess(np.abs(error).mean(), 1.6)
                origin, normal = sampling_grid(surface)
                np.testing.assert_allclose((normal**2).sum(0), 1, atol=2e-6)
                slab = sample(raw, surface)
                self.assertEqual(slab.shape, (17, *surface.depth.shape))
                self.assertGreater(slab[4].mean() - slab[-4].mean(), 90)

    def test_device_sampling_matches_cpu_interpolation(self):
        rng = np.random.default_rng(31)
        raw = rng.uniform(0, 255, size=(96, 128, 160)).astype("f")
        v, u = np.indices((64, 64), dtype="f")
        d = 10 + .42*u + 4*np.cos(v*.1)
        group = [Chart(axis, sign, (4, 16), d, np.ones_like(d))
                 for axis in range(3) for sign in (1, -1)]
        expected = np.stack([sample(raw, ch) for ch in group])
        actual = sample_batch(torch.from_numpy(raw), group).numpy()
        np.testing.assert_allclose(actual, expected, atol=.01, rtol=0)

    def test_two_nearby_sheets(self):
        raw, _ = phantom()
        raw[:, :, 58:72] = 140
        surfaces = list(charts(raw))
        self.assertGreaterEqual(sum(c.axis == 2 and c.sign == -1 for c in surfaces), 2)

    def test_voxel_deposition(self):
        d = np.full((32, 32), 27., dtype="f")
        for axis in range(3):
            for sign in [-1, 1]:
                ch = Chart(axis, sign, (1, 2), d, np.ones_like(d))
                img = np.zeros_like(d)
                img[8, 10] = .9
                field = np.zeros((48,)*3, dtype="f")
                scatter(field, ch, img)
                local = np.moveaxis(field, axis, -1)
                y, x = 9, 2 + (21 if ch.flip() else 10)
                self.assertAlmostEqual(float(local[y, x, 27]), 1., places=5)
                self.assertLess(local[y, x, 32], .01)
                self.assertEqual(np.count_nonzero(local[:, :, 27]), 1)

    def test_invalid_shape(self):
        with self.assertRaises(ValueError):
            infer_crop(np.zeros((288, 64, 64), "u1"), self.fail)

    def test_end_to_end_stub(self):
        raw, _ = phantom()
        def reader(patches):
            return np.full(patches[:, 0].shape, .8, dtype="f")
        ans = infer_crop(raw, reader)
        self.assertEqual(ans.shape, raw.shape)
        self.assertGreater(ans.max(), .7)
        self.assertFalse(ans[:, :, :12].any())
        self.assertFalse(ans[:, :, 60:].any())
        np.testing.assert_array_equal(ans, infer_crop(raw, reader, batch=1))


class ReaderAdapter(unittest.TestCase):
    def test_batch_independence(self):
        x = torch.arange(1000, dtype=torch.float32).view(1, 10, 10, 10)
        together = normalize(torch.cat([x, x*41-60, x*0], dim=0))
        torch.testing.assert_close(together[0], normalize(x)[0])
        torch.testing.assert_close(together[1], together[0], atol=1e-5, rtol=1e-5)
        self.assertFalse(together[2].any())

    def test_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            invalid = Path(tmp) / "bad.pth"
            invalid.write_bytes(b"invalid")
            with self.assertRaises(ValueError):
                verify(invalid)


class Streaming(unittest.TestCase):
    def test_plan(self):
        size = (292, 230, 190)
        src = np.random.default_rng(2).integers(0, 255, size, dtype=np.uint8)
        out = np.zeros((265, *size[1:]), dtype="u1")
        visits = np.zeros_like(out)
        for _, low, high, region in plan(size, 14, 279):
            block, inner = read_block(src, low, high)
            self.assertEqual(block.shape, (256,)*3)
            out[region] = block[inner]
            visits[region] += 1
        np.testing.assert_array_equal(visits, 1)
        np.testing.assert_array_equal(out, src[14:279])

    def test_stream_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src, dst = root / "scan.npy", root / "ink.zarr"
            raw = np.random.default_rng(3).integers(0, 255, (65, 67, 290), dtype="u1")
            np.save(src, raw)
            calls = []
            def predict(v):
                calls.append(True)
                if len(calls) == 2:
                    raise RuntimeError("interrupt")
                return v.astype("f") / 255
            with self.assertRaises(RuntimeError):
                run(src, dst, predict, 5, 52, verbose=False)
            self.assertEqual(run(src, dst, predict, 5, 52, True, False), (1, 1))
            np.testing.assert_array_equal(zarr.open_group(dst, mode="r")["0"][:], raw[5:52])
            self.assertEqual(run(src, dst, self.fail, 5, 52, True, False), (0, 2))
            with self.assertRaises(ValueError):
                run(src, dst, self.fail, 5, 51, True, False)
            with self.assertRaises(FileExistsError):
                run(src, dst, self.fail, 5, 52, verbose=False)

    def test_empty_zarr(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "empty.zarr", Path(tmp) / "out.zarr"
            g = zarr.open_group(src, mode="w-")
            g.create_array("0", shape=(64, 64, 64), dtype="u1", fill_value=0)
            self.assertEqual(run(src, dst, self.fail, verbose=False), (1, 0))
            self.assertFalse(zarr.open_group(dst, mode="r")["0"][:].any())
            with self.assertRaises(ValueError):
                run(src, dst, self.fail, start=64, verbose=False)


if __name__ == "__main__":
    unittest.main()
