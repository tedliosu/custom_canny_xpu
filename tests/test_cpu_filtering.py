"""
CPU filtering-stage tests.
"""

# Private helper direct testing is justified temporarily because public
# numerical path is not wired yet. Tests should be reconsidered once public
# stage behavior covers the same areas as the following tests.

from typing import cast

import numpy as npy

from custom_canny_xpu._cpu import (
    Float32Array1D,
    Float32Array2D,
    _separable_convolve_2d,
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
