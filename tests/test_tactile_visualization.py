"""Headless visual and numerical compatibility checks for shared rendering."""

import cv2
import numpy as np
import pytest

import read_tactile_dual_threaded as legacy_dual
import read_tactile_threaded as legacy_single
from tactile_processing import estimate_baseline, subtract_baseline
from tactile_visualization import (
    render_tactile,
    selected_sensor_indices,
    to_scan_orientation,
)


def normalized_frame(protocol):
    shape = (12, 32) if protocol == "single" else (2, 12, 32)
    return (1900 + np.arange(np.prod(shape)).reshape(shape) * 2).astype(np.uint16)


@pytest.mark.parametrize("protocol", ["single", "dual"])
@pytest.mark.parametrize("case", [
    "raw", "header", "values", "dynamic", "delta", "delta_dynamic",
    "flat", "flat_delta",
])
def test_images_match_original_viewers_exactly(protocol, case):
    frame = normalized_frame(protocol)
    options = dict(display_threshold=500.0, received_fps=539.7, display_fps=58.4)
    baseline = None
    if case in {"header", "values", "delta"}:
        options.update(show_header=True, counter=np.uint32(0xFFFFFFFF))
    if case in {"values", "delta", "delta_dynamic"}:
        options["show_values"] = True
    if case in {"dynamic", "delta_dynamic", "flat", "flat_delta"}:
        options["dynamic"] = True
    if case in {"delta", "delta_dynamic"}:
        # Include negative, subthreshold and suprathreshold fractional changes.
        changes = np.resize(np.array([-850.75, -0.5, 499.5, 500.5, 1500.25]), frame.shape)
        baseline = frame.astype(np.float32) - changes.astype(np.float32)
    if case in {"flat", "flat_delta"}:
        frame.fill(2500)
        if case == "flat_delta":
            baseline = np.full(frame.shape, 3000.5, dtype=np.float32)

    scan_frame = to_scan_orientation(frame)
    scan_baseline = None if baseline is None else to_scan_orientation(baseline)
    if protocol == "single":
        expected = legacy_single.matrix_to_image(
            scan_frame, baseline_matrix=scan_baseline, **options,
        )
    else:
        expected = legacy_dual.dual_matrices_to_image(
            scan_frame, baseline_matrix=scan_baseline, **options,
        )
    actual = render_tactile(frame, protocol=protocol, baseline=baseline, **options)
    np.testing.assert_array_equal(actual, expected)


def test_single_exact_firmware_taxel_locations_without_extra_mirror():
    frame = np.empty((12, 32), dtype=np.uint16)
    # Construct shared coordinates independently of the orientation helper.
    for column in range(32):
        for row in range(12):
            frame[row, 31 - column] = column * 12 + row
    image = render_tactile(frame, raw_vmin=0, raw_vmax=1024)
    assert image.shape == (300, 960, 3)
    lookup = cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(256, 1), cv2.COLORMAP_VIRIDIS)
    for column in range(32):
        for row in range(12):
            value = column * 12 + row
            color = lookup[int(value * 255 / 1024), 0]
            np.testing.assert_array_equal(image[row * 25 + 12, (31 - column) * 30 + 15], color)


@pytest.mark.parametrize("selection,indices", [
    ("left", (0,)), ("right", (1,)), ("both", (0, 1)),
])
def test_dual_exact_firmware_taxel_locations_and_identity(selection, indices, monkeypatch):
    frame = np.empty((2, 12, 32), dtype=np.uint16)
    for sensor in range(2):
        for column in range(32):
            for row in range(12):
                frame[sensor, row, 31 - column] = sensor * 512 + column * 12 + row
    labels = []
    put_text = cv2.putText

    def capture_text(image, text, *args, **kwargs):
        labels.append(text)
        return put_text(image, text, *args, **kwargs)

    monkeypatch.setattr(cv2, "putText", capture_text)
    image = render_tactile(frame, protocol="dual", sensor=selection, raw_vmin=0, raw_vmax=1024)
    assert image.shape == (860, 300 * len(indices) + 15 * (len(indices) - 1), 3)
    assert [text for text in labels if text.endswith(" SENSOR")] == [
        ("LEFT", "RIGHT")[sensor] + " SENSOR" for sensor in indices
    ]
    lookup = cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(256, 1), cv2.COLORMAP_VIRIDIS)
    for panel, sensor in enumerate(indices):
        for column in range(32):
            for row in range(12):
                value = sensor * 512 + column * 12 + row
                color = lookup[int(value * 255 / 1024), 0]
                np.testing.assert_array_equal(
                    image[60 + column * 25 + 12, panel * 315 + row * 25 + 12], color,
                )


@pytest.mark.parametrize("selection,start", [("left", 0), ("right", 315)])
def test_dual_dynamic_scale_is_shared_even_when_other_sensor_is_hidden(selection, start):
    frame = normalized_frame("dual")
    both = render_tactile(frame, protocol="dual", dynamic=True)
    selected = render_tactile(frame, protocol="dual", sensor=selection, dynamic=True)
    np.testing.assert_array_equal(selected[60:], both[60:, start:start + 300])


@pytest.mark.parametrize("protocol", ["single", "dual"])
def test_scan_orientation_preserves_values_dtype_and_contiguity(protocol):
    frame = normalized_frame(protocol)
    saved = to_scan_orientation(frame)
    assert saved.dtype == np.uint16
    assert saved.flags.c_contiguous
    if protocol == "single":
        assert saved.shape == (32, 12)
        for column in range(32):
            for row in range(12):
                assert saved[column, row] == frame[row, 31 - column]
    else:
        assert saved.shape == (2, 32, 12)
        for sensor in range(2):
            for column in range(32):
                for row in range(12):
                    assert saved[sensor, column, row] == frame[sensor, row, 31 - column]
    fractional = frame.astype(np.float32) - 0.5
    assert to_scan_orientation(fractional).dtype == np.float32


@pytest.mark.parametrize("protocol", ["single", "dual"])
def test_baseline_median_and_signed_subtraction_preserve_inputs(protocol):
    frame = normalized_frame(protocol)
    frames = [frame + 10, frame + 100, frame + 20, frame + 30]
    original = [array.copy() for array in frames]
    baseline = estimate_baseline(iter(frames))
    assert baseline.shape == frame.shape
    assert baseline.dtype == np.float32
    np.testing.assert_array_equal(baseline, frame.astype(np.float32) + 25)
    delta = subtract_baseline(frame, baseline)
    assert delta.dtype == np.float32
    np.testing.assert_array_equal(delta, np.full(frame.shape, -25, dtype=np.float32))
    for actual, expected in zip(frames, original):
        np.testing.assert_array_equal(actual, expected)
    delta.fill(42)
    np.testing.assert_array_equal(baseline, frame.astype(np.float32) + 25)


@pytest.mark.parametrize("protocol", ["single", "dual"])
def test_threshold_changes_colors_without_changing_signed_labels(protocol, monkeypatch):
    frame = normalized_frame(protocol)
    changes = np.resize(np.array([-20.75, 100.75, 499.75, 500.75], dtype=np.float32), frame.shape)
    baseline = frame.astype(np.float32) - changes
    labels = []
    monkeypatch.setattr(cv2, "putText", lambda image, text, *args, **kwargs: labels.append(text))
    image = render_tactile(frame, protocol=protocol, baseline=baseline, show_values=True)
    numeric = [text for text in labels if text.lstrip("-").isdigit()]
    expected_labels = {"-20", "100", "499", "500"} if protocol == "single" else {"-21", "101", "500", "501"}
    assert set(numeric) == expected_labels
    lookup = cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(256, 1), cv2.COLORMAP_VIRIDIS)
    for column in range(4):
        expected_level = 0 if column < 3 else int(500.75 * 255 / 2100)
        # The first four normalized columns become the bottom four screen
        # rows in a dual panel; single mode uses normalized rows directly.
        if protocol == "single":
            pixel = image[12, column * 30 + 15]
        else:
            pixel = image[60 + (31 - column) * 25 + 12, 12]
        np.testing.assert_array_equal(pixel, lookup[expected_level, 0])
    np.testing.assert_array_equal(subtract_baseline(frame, baseline), changes)


def test_selection_validation_and_single_sensor_identity():
    assert selected_sensor_indices("single", "both") == (0,)
    assert selected_sensor_indices("dual", "left") == (0,)
    assert selected_sensor_indices("dual", "right") == (1,)
    assert selected_sensor_indices("dual", "both") == (0, 1)
    for protocol, sensor in [("single", "left"), ("single", "right"), ("dual", "other"), ("other", "both")]:
        with pytest.raises(ValueError):
            selected_sensor_indices(protocol, sensor)


@pytest.mark.parametrize("frames", [[], [np.zeros((2, 3)), np.zeros((3, 2))]])
def test_invalid_baseline_samples_are_rejected(frames):
    with pytest.raises(ValueError):
        estimate_baseline(frames)


def test_shape_mismatch_is_rejected_without_broadcasting():
    with pytest.raises(ValueError, match="identical shapes"):
        subtract_baseline(np.zeros((12, 32)), np.zeros((1, 32)))
    with pytest.raises(ValueError, match="identical shapes"):
        render_tactile(np.zeros((12, 32)), baseline=np.zeros((32, 12)))
    with pytest.raises(ValueError, match="frame shape"):
        render_tactile(np.zeros((32, 12)))
    with pytest.raises(ValueError, match="frame shape"):
        render_tactile(np.zeros((12, 32)), protocol="dual")
    with pytest.raises(ValueError, match="Expected"):
        to_scan_orientation(np.zeros((32, 12)))


@pytest.mark.parametrize("options", [
    {"raw_vmin": 20, "raw_vmax": 20}, {"cell_width": 0},
    {"cell_height": -1}, {"cell_width": 1.5},
])
def test_invalid_display_dimensions_and_fixed_scale_are_rejected(options):
    with pytest.raises(ValueError):
        render_tactile(normalized_frame("single"), **options)


def test_dual_custom_cell_sizes_match_legacy():
    frame = normalized_frame("dual")
    options = dict(cell_width=33, cell_height=27, show_header=True, show_values=True)
    actual = render_tactile(frame, protocol="dual", **options)
    expected = legacy_dual.dual_matrices_to_image(to_scan_orientation(frame), **options)
    np.testing.assert_array_equal(actual, expected)
