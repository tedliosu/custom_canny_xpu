"""
CPU filtering-stage tests.
"""

# Private helper direct testing is justified temporarily because public
# numerical path is not wired yet. Tests should be reconsidered once public
# stage behavior covers the same areas as the following tests.

from typing import cast

import numpy as npy
import pytest

from custom_canny_xpu._cpu import (
    Float32Array1D,
    Float32Array2D,
    _gaussian_filter_2d,
    _gaussian_kernel_1d,
    _separable_convolve_2d,
)


@pytest.mark.parametrize(
    "sigma, gaussian_radius, expected_width",
    [
        (1e-200, 0, 1),
        (0.1, 0, 1),
        (0.5, 2, 5),
        (1.5, 6, 13),
    ],
)
def test_gaussian_kernel_1d_invariants_properties(
    sigma: float, gaussian_radius: int, expected_width: int
) -> None:
    """
    Checks to make sure that key properties of the gaussian 1d kernel hold

    Args:
        sigma: size of a single standard deviation of the gaussian kernel
            in number of pixels
        gaussian_radius: radius of the gaussian kernel in number of pixels
        expected_width: the expected width of the gaussian kernel according
            to the corresponding radius
    Returns:
        None.
    """
    gaussian_kernel = _gaussian_kernel_1d(sigma, gaussian_radius)

    assert gaussian_kernel.dtype == npy.dtype(npy.float32)
    assert gaussian_kernel.shape == (expected_width,)
    assert npy.all(gaussian_kernel > 0.0)
    npy.testing.assert_equal(gaussian_kernel, npy.flip(gaussian_kernel, axis=0))
    npy.testing.assert_allclose(
        gaussian_kernel.sum(dtype=npy.float32),
        npy.float32(1.0),
        rtol=0,
        atol=1e-6,
        strict=True,
    )


# The explicit FP32 oracle names each intermediate operation for clarity.
# pylint: disable-next=too-many-locals
def _reference_separable_convolve_fp32(
    image: npy.ndarray,
    horizontal_kernel: npy.ndarray,
    vertical_kernel: npy.ndarray,
) -> npy.ndarray:
    """
    Compute a simple nearest-boundary FP32 separable-convolution reference.

    Args:
        image: two-dimensional float32 input image
        horizontal_kernel: odd-length float32 horizontal kernel
        vertical_kernel: odd-length float32 vertical kernel
    Returns:
        newly allocated two-dimensional float32 convolution result
    """
    height, width = image.shape
    horizontal_radius = horizontal_kernel.size // 2
    vertical_radius = vertical_kernel.size // 2

    intermediate = npy.empty_like(image)
    output = npy.empty_like(image)

    for row in range(height):
        for column in range(width):
            accumulator = npy.float32(0.0)
            for kernel_index in range(horizontal_kernel.size):
                source_column = min(
                    max(column - horizontal_radius + kernel_index, 0),
                    width - 1,
                )
                product = npy.float32(
                    image[row, source_column] * horizontal_kernel[kernel_index]
                )
                accumulator = npy.float32(accumulator + product)
            intermediate[row, column] = accumulator

    for row in range(height):
        for column in range(width):
            accumulator = npy.float32(0.0)
            for kernel_index in range(vertical_kernel.size):
                source_row = min(
                    max(row - vertical_radius + kernel_index, 0),
                    height - 1,
                )
                product = npy.float32(
                    intermediate[source_row, column] * vertical_kernel[kernel_index]
                )
                accumulator = npy.float32(accumulator + product)
            output[row, column] = accumulator

    return output


def test_separable_convolution_uses_scalar_vertical_tail() -> None:
    """
    Verify a width below eight uses the scalar vertical path correctly.

    Returns:
        None.
    """
    image = cast(
        Float32Array2D,
        npy.arange(20, dtype=npy.float32).reshape(4, 5) / npy.float32(64.0),
    )
    kernel = cast(Float32Array1D, npy.array([0.25, 0.5, 0.25], dtype=npy.float32))
    intermediate = npy.empty_like(image)
    output = npy.empty_like(image)

    _separable_convolve_2d(
        image,
        kernel,
        kernel,
        output,
        intermediate,
    )

    expected = _reference_separable_convolve_fp32(image, kernel, kernel)
    npy.testing.assert_array_equal(output, expected, strict=True)


def test_separable_convolution_combines_block_and_tail() -> None:
    """
    Verify an eight-column block and scalar tail produce one correct result.

    Returns:
        None.
    """
    image = cast(
        Float32Array2D,
        npy.arange(44, dtype=npy.float32).reshape(4, 11) / npy.float32(64.0),
    )
    smoothing_kernel = cast(
        Float32Array1D,
        npy.array(
            [0.25, 0.5, 0.25],
            dtype=npy.float32,
        ),
    )
    derivative_kernel = cast(
        Float32Array1D,
        npy.array(
            [-1.0, 0.0, 1.0],
            dtype=npy.float32,
        ),
    )
    intermediate = npy.empty_like(image)
    output = npy.empty_like(image)

    _separable_convolve_2d(
        image,
        smoothing_kernel,
        derivative_kernel,
        output,
        intermediate,
    )

    expected = _reference_separable_convolve_fp32(
        image,
        smoothing_kernel,
        derivative_kernel,
    )
    npy.testing.assert_array_equal(output, expected, strict=True)


def test_separable_convolution_supports_radius_six_minimum_shape() -> None:
    """
    Verify the minimum shape for the default radius-six Gaussian kernel.

    Returns:
        None.
    """
    image = cast(
        Float32Array2D,
        npy.arange(12 * 13, dtype=npy.float32).reshape(12, 13)
        / npy.float32(256.0),
    )
    kernel = cast(
        Float32Array1D,
        npy.full(
            13,
            npy.float32(1.0 / 16.0),
            dtype=npy.float32,
        ),
    )
    intermediate = npy.full_like(image, npy.nan)
    output = npy.full_like(image, npy.nan)

    _separable_convolve_2d(
        image,
        kernel,
        kernel,
        output,
        intermediate,
    )

    expected = _reference_separable_convolve_fp32(
        image,
        kernel,
        kernel,
    )
    npy.testing.assert_array_equal(output, expected, strict=True)


def test_gaussian_2d_filtering_positive_sigma() -> None:
    """
    Test to check for agreement between Gaussian 2D filter used by Canny
        operator and an equivalent operation using the separable 2D
        convolution oracle with a positive sigma based filtering

    Returns:
        None.
    """
    sigma = 1.5
    gaussian_radius = 6
    image = cast(
        Float32Array2D,
        npy.arange(12 * 13, dtype=npy.float32).reshape(12, 13) / npy.float32(256.0),
    )
    kernel = _gaussian_kernel_1d(sigma, gaussian_radius)
    intermediate = npy.full_like(image, npy.nan)
    output = npy.full_like(image, npy.nan)

    _gaussian_filter_2d(image, sigma, gaussian_radius, output, intermediate)

    expected = _reference_separable_convolve_fp32(
        image,
        kernel,
        kernel,
    )
    assert output.dtype == expected.dtype == npy.dtype(npy.float32)
    npy.testing.assert_array_max_ulp(output, expected, maxulp=4)


def test_gaussian_2d_filtering_zero_sigma() -> None:
    """
    Test to check for agreement between Gaussian 2D filter input and output
        when the sigma is requested to be zero, and that the input and output
        don't alias each other after the filtering operation.

    Returns:
        None.
    """
    sigma = 0.0
    gaussian_radius = 0
    image_expected = cast(
        Float32Array2D,
        npy.arange(4 * 5, dtype=npy.float32).reshape(4, 5) / npy.float32(20.0),
    )
    intermediate = npy.full_like(image_expected, npy.nan)
    output = npy.full_like(image_expected, npy.nan)

    _gaussian_filter_2d(image_expected, sigma, gaussian_radius, output, intermediate)

    npy.testing.assert_array_equal(output, image_expected, strict=True)
    assert not npy.shares_memory(output, image_expected)
