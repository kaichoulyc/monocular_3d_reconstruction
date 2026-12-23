"""Unit tests for pure flow aggregation and RGBA encoding."""

from __future__ import annotations

import numpy as np

from water_flow.flow_encode import (
    aggregate_and_encode_flow,
    aggregate_flow_stack,
)


def test_aggregate_flow_stack_zeros_outside_mask() -> None:
    flows = np.zeros((4, 32, 32, 2), dtype=np.float32)
    flows[:, :, :, 1] = 3.0  # downward flow everywhere
    flows[0, :, :, 0] = 0.5
    flows[1, :, :, 0] = -0.5
    mask = np.zeros((32, 32), dtype=np.float32)
    mask[16:, :] = 1.0  # only lower half is water
    norm_uv, turb = aggregate_flow_stack(flows, mask)
    assert np.allclose(norm_uv[:16, :], 0.0)
    assert np.allclose(turb[:16], 0.0)
    assert float(norm_uv[20, 10, 1]) > 0.8


def test_aggregate_and_encode_flow_rgba_shape_and_resize() -> None:
    flows = np.zeros((3, 16, 16, 2), dtype=np.float32)
    flows[:, :, :, 0] = 2.0
    mask = np.ones((16, 16), dtype=np.float32)
    rgba = aggregate_and_encode_flow(flows, mask, out_hw=(32, 48))
    assert rgba.shape == (32, 48, 4)
    assert rgba.dtype == np.uint8
    assert int(rgba[10, 10, 0]) > 200  # strong +vx in R channel
    assert int(rgba[10, 10, 3]) == 255  # full water mask in A channel
