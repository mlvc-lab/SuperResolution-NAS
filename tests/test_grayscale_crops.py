"""Regression tests for aligned grayscale training crops; no external data/GPU.

Run from repository root: python -m unittest discover -s tests -p 'test_grayscale_crops.py' -v
"""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data import common
from data.srdata import SRData
import imageio

class CropRegression(unittest.TestCase):
    @staticmethod
    def paired(scale, channels):
        a = np.arange(6 * 8, dtype=np.uint8).reshape(6, 8)
        if channels == 3:
            a = np.stack((a, a + 10, a + 20), axis=-1)
        b = np.repeat(np.repeat(a, scale, axis=0), scale, axis=1)
        return a, b

    def check_crop(self, scale, channels, multi=False, large=False, wrap=False):
        a, b = self.paired(1 if large else scale, channels)
        ip = 4 if multi or large else 4 // scale
        tp = ip if large else ip * scale
        x, y = 8-ip, 6-ip
        tx, ty = (x, y) if large else (x*scale, y*scale)
        source = lambda x: x if not wrap else [{"image": x}]
        with patch.object(common.random, "randrange", side_effect=[x, y]):
            l, h = common.get_patch(source(a), source(b), patch_size=4,
                                    scale=scale, multi=multi, input_large=large)
        a = a[..., None] if channels == 1 else a
        b = b[..., None] if channels == 1 else b
        self.assertEqual(l.shape, (ip, ip, channels))
        self.assertEqual(h.shape, (tp, tp, channels))
        np.testing.assert_array_equal(l, a[y:y+ip, x:x+ip])
        np.testing.assert_array_equal(h, b[ty:ty+tp, tx:tx+tp])

    def test_grayscale_scale_two(self): self.check_crop(2, 1)
    def test_rgb_control(self): self.check_crop(2, 3)
    def test_grayscale_multiscale(self): self.check_crop(3, 1, multi=True)
    def test_grayscale_input_large(self): self.check_crop(2, 1, large=True)
    def test_wrapped_grayscale(self): self.check_crop(2, 1, wrap=True)
    def test_wrapped_rgb_control(self): self.check_crop(2, 3, wrap=True)

    def test_mixed_channels(self):
        a, b = self.paired(2, 1)
        color_b = np.stack([b, b, b], axis=-1)
        with patch.object(common.random, "randrange", side_effect=[2, 1]):
            l, h = common.get_patch(a, color_b, patch_size=4, scale=2)
        self.assertEqual(l.shape, (2, 2, 1))
        self.assertEqual(h.shape, (4, 4, 3))
        np.testing.assert_array_equal(l[...,0], h[::2, ::2, 0])

    def test_augmentation_preserves_alignment(self):
        a, b = self.paired(2, 1)
        with patch.object(common.random, "randrange", side_effect=[2, 1]):
            l, h = common.get_patch(a, b, patch_size=4, scale=2)
        with patch.object(common.random, "random", return_value=0.0):
            l, h = common.augment(l, h)
        np.testing.assert_array_equal(l, h[::2, ::2, :])

class DatasetRegression(unittest.TestCase):
    def check_dataset(self, channels, n_colors, no_augment):
        a, b = CropRegression.paired(2, channels)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/"fixture"/"HR").mkdir(parents=True)
            (root/"fixture"/"LR_bicubic"/"X2").mkdir(parents=True)
            imageio.imwrite(root/"fixture"/"HR"/"sample.png", b)
            imageio.imwrite(root/"fixture"/"LR_bicubic"/"X2"/"samplex2.png", a)
            args = SimpleNamespace(model="EDSR", scale=[2], dir_data=d, ext="img",
                                   batch_size=1, test_every=1, data_train=["fixture"],
                                   patch_size=4, no_augment=no_augment,
                                   n_colors=n_colors, rgb_range=255)
            dataset = SRData(args, name="fixture", train=True)
            with patch.object(common.random, "randrange", side_effect=[2, 1]), \
                 patch.object(common.random, "random", return_value=0.0):
                l, h, name = dataset[0]
            self.assertEqual(name, "sample")
            self.assertEqual(tuple(l.shape), (n_colors, 2, 2))
            self.assertEqual(tuple(h.shape), (n_colors, 4, 4))
            expected = a[1:3, 2:4]
            if channels == 1: expected = expected[..., None]
            if channels == 1 and n_colors == 3: expected = np.repeat(expected, 3, axis=-1)
            if not no_augment: expected = expected[::-1, ::-1].transpose(1, 0, 2)
            np.testing.assert_array_equal(l.numpy(), expected.transpose(2,0,1))
            np.testing.assert_array_equal(l.numpy(), h.numpy()[:,::2,::2])
    def test_native_gray_single_channel(self): self.check_dataset(1,1,True)
    def test_native_gray_rgb_conversion(self): self.check_dataset(1,3,False)
    def test_native_rgb_control(self): self.check_dataset(3,3,False)

if __name__ == "__main__":
    unittest.main()
