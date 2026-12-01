import unittest

import numpy as np

from kernels.native import (
    INT8_KERNELS,
    KERNELS,
    VARIANTS,
    matmul,
    matmul_int8,
    unsigned_matmul,
)


class MatmulTest(unittest.TestCase):
    def test_every_kernel_matches_numpy_on_odd_shapes(self) -> None:
        rng = np.random.default_rng(0)
        for inner in (53, 300):
            a = rng.normal(size=(37, inner)).astype(np.float32)
            b = rng.normal(size=(inner, 29)).astype(np.float32)
            for variant in VARIANTS:
                for kernel in KERNELS:
                    with self.subTest(
                        inner=inner, variant=variant, kernel=kernel
                    ):
                        np.testing.assert_allclose(
                            matmul(a, b, kernel, variant, block=16), a @ b,
                            rtol=1e-4, atol=1e-3,
                        )

    def test_rejects_mismatched_inner_dimension(self) -> None:
        a = np.zeros((3, 4), dtype=np.float32)
        b = np.zeros((5, 2), dtype=np.float32)
        with self.assertRaises(ValueError):
            matmul(a, b, "ijk")


class MatmulInt8Test(unittest.TestCase):
    def test_every_kernel_matches_exact_integer_product(self) -> None:
        rng = np.random.default_rng(0)
        for inner in (53, 1030):
            a = rng.integers(0, 256, size=(37, inner), dtype=np.uint8)
            b = rng.integers(-128, 128, size=(inner, 29), dtype=np.int8)
            expected = a.astype(np.int64) @ b.astype(np.int64)
            for kernel in INT8_KERNELS:
                with self.subTest(inner=inner, kernel=kernel):
                    np.testing.assert_array_equal(
                        matmul_int8(a, b, kernel), expected
                    )

    def test_extreme_values_do_not_saturate(self) -> None:
        a = np.full((6, 1000), 255, dtype=np.uint8)
        b = np.full((1000, 16), -128, dtype=np.int8)
        for kernel in INT8_KERNELS:
            with self.subTest(kernel=kernel):
                out = matmul_int8(a, b, kernel)
                self.assertTrue(np.all(out == 255 * -128 * 1000))


class UnsignedMatmulTest(unittest.TestCase):
    def test_matches_numpy_for_non_negative_left_side(self) -> None:
        rng = np.random.default_rng(0)
        a = rng.integers(0, 128, size=(20, 27), dtype=np.int8)
        b = rng.integers(-127, 128, size=(27, 32), dtype=np.int8)
        np.testing.assert_array_equal(
            unsigned_matmul(a, b), a.astype(np.int32) @ b.astype(np.int32)
        )

    def test_rejects_negative_left_side(self) -> None:
        a = np.array([[1, -1]], dtype=np.int8)
        b = np.ones((2, 3), dtype=np.int8)
        with self.assertRaisesRegex(ValueError, "non-negative"):
            unsigned_matmul(a, b)


if __name__ == "__main__":
    unittest.main()
