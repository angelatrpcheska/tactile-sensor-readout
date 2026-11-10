"""Headless heatmap rendering for the shared tactile acquisition module.

Inputs use ``TactilePacketReader``'s default mirrored column coordinates:
single ``[row, mirrored_column]`` (12, 32), or dual
``[sensor, row, mirrored_column]`` (2, 12, 32), LEFT before RIGHT. Firmware
sample ``[column, row]`` is therefore at input ``[row, 31-column]``.

Single images show those input coordinates directly in landscape orientation.
Dual images rotate each normalized matrix 90 degrees counterclockwise, so a
firmware sample appears at screen row=column, screen column=row. This rotation
is for rendering only. ``to_scan_orientation`` reverses the reader's mirror
and transpose for legacy snapshot arrays; it must not be applied before
``render_tactile``. No physical LEFT/RIGHT identity is assigned in single mode.
"""

import cv2
import numpy as np

from tactile_processing import subtract_baseline


SENSOR_NAMES = ("LEFT", "RIGHT")


def selected_sensor_indices(protocol="single", sensor="both"):
    """Return acquired sensor indices without changing LEFT/RIGHT identity."""
    if protocol == "single":
        if sensor != "both":
            raise ValueError("Single protocol has one sensor; select 'both'.")
        return (0,)
    if protocol != "dual":
        raise ValueError("Protocol must be 'single' or 'dual'.")
    try:
        return {"left": (0,), "right": (1,), "both": (0, 1)}[sensor]
    except KeyError:
        raise ValueError("Sensor selection must be 'left', 'right' or 'both'.") from None


def to_scan_orientation(frame):
    """Return contiguous legacy scan-order arrays, preserving numerical dtype.

    Shared single (12, 32) becomes (32, 12); shared dual (2, 12, 32)
    becomes (2, 32, 12). Values are unchanged; only their indices change.
    """
    frame = np.asarray(frame)
    if frame.shape == (12, 32):
        return np.ascontiguousarray(np.fliplr(frame).T)
    if frame.shape == (2, 12, 32):
        return np.ascontiguousarray(np.flip(frame, axis=2).transpose(0, 2, 1))
    raise ValueError("Expected a single (12, 32) or dual (2, 12, 32) frame.")


def render_tactile(
    frame,
    *,
    protocol="single",
    sensor="both",
    baseline=None,
    dynamic=False,
    counter=None,
    display_fps=0.0,
    received_fps=0.0,
    show_values=False,
    show_header=False,
    raw_vmin=1900.0,
    raw_vmax=4050.0,
    signal_vmax=2100.0,
    display_threshold=500.0,
    cell_width=None,
    cell_height=None,
):
    """Render shared-reader frames as a BGR image without opening any windows.

    Color thresholding affects only positive baseline-subtracted colors, never
    the signed numerical labels or statistics. Dual dynamic color limits use
    both acquired sensors even when only one panel is selected.
    """
    indices = selected_sensor_indices(protocol, sensor)
    frame = np.asarray(frame)
    expected_shape = (12, 32) if protocol == "single" else (2, 12, 32)
    if frame.shape != expected_shape:
        raise ValueError(f"Expected {protocol} frame shape {expected_shape}.")
    width = (30 if protocol == "single" else 25) if cell_width is None else cell_width
    height = 25 if cell_height is None else cell_height
    if not isinstance(width, (int, np.integer)) or width <= 0:
        raise ValueError("Cell width must be a positive integer.")
    if not isinstance(height, (int, np.integer)) or height <= 0:
        raise ValueError("Cell height must be a positive integer.")

    if baseline is None:
        display = frame.astype(np.float32)
        colors = display
        vmin, vmax = raw_vmin, raw_vmax
        mode = "raw"
    else:
        display = subtract_baseline(frame, baseline)
        positive = np.clip(display, 0.0, None)
        colors = np.where(positive >= display_threshold, positive, 0.0)
        vmin, vmax = 0.0, signal_vmax
        mode = "delta"

    if dynamic:
        vmin, vmax = float(colors.min()), float(colors.max())
    elif vmax <= vmin:
        raise ValueError("Display maximum must be larger than display minimum.")

    # Keep each legacy renderer's arithmetic order to preserve exact colors.
    if protocol == "single":
        if dynamic and vmax <= vmin:
            normalized = np.zeros_like(colors)
        else:
            normalized = (colors - vmin) * 255.0 / (vmax - vmin)
        normalized = np.clip(normalized, 0, 255).astype(np.uint8)
        return _render_single(
            display, normalized, mode, width, height, counter, display_fps,
            received_fps, show_values, show_header,
        )

    if dynamic and vmax <= vmin:
        vmax = vmin + 1
    normalized = np.clip((colors - vmin) * (255.0 / (vmax - vmin)), 0, 255)
    return _render_dual(
        np.rot90(display, axes=(1, 2)),
        np.rot90(normalized, axes=(1, 2)), indices, mode.upper(), width,
        height, counter, display_fps, received_fps, show_values, show_header,
    )


def _render_single(display, normalized, mode, cell_w, cell_h, counter,
                   display_fps, received_fps, show_values, show_header):
    rows, cols = display.shape
    grid_w, grid_h = cols * cell_w, rows * cell_h
    header_h = 40 if show_header else 0
    colored = cv2.applyColorMap(normalized, cv2.COLORMAP_VIRIDIS)
    grid = cv2.resize(colored, (grid_w, grid_h), interpolation=cv2.INTER_NEAREST)
    if show_header:
        image = np.full((header_h + grid_h, grid_w, 3), (30, 30, 30), dtype=np.uint8)
        image[header_h:, :] = grid
        prefix = "" if counter is None else f"frame={counter}  "
        title = (
            f"{prefix}mode={mode}  recv={received_fps:.1f} Hz  "
            f"disp={display_fps:.1f} Hz  min={int(display.min())}  "
            f"max={int(display.max())}  mean={display.mean():.1f}"
        )
        cv2.putText(image, title, (10, 27), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (255, 255, 255), 2, cv2.LINE_AA)
    else:
        image = grid
    for row in range(rows):
        for col in range(cols):
            x, y = col * cell_w, header_h + row * cell_h
            cv2.rectangle(image, (x, y), (x + cell_w, y + cell_h), (40, 40, 40), 1)
            if show_values:
                color = (255, 255, 255) if normalized[row, col] < 130 else (0, 0, 0)
                cv2.putText(image, str(int(display[row, col])), (x + 3, y + 17),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)
    return image


def _render_dual(display, normalized, indices, mode, cell_w, cell_h, counter,
                 display_fps, received_fps, show_values, show_header):
    rows, cols = display.shape[1:]
    grid_w, grid_h = cols * cell_w, rows * cell_h
    panel_gap = 15
    header_h = 88 if show_header else 60
    width = len(indices) * grid_w + (len(indices) - 1) * panel_gap
    image = np.full((header_h + grid_h, width, 3), (28, 28, 28), dtype=np.uint8)
    title = (f"Frame {counter if counter is not None else '-'}   {mode}"
             f"  |  received {received_fps:.1f} Hz  |  display {display_fps:.1f} Hz")
    title_width = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0][0]
    title_scale = 0.55 * min(1.0, (width - 24) / max(1, title_width))
    cv2.putText(image, title, (12, 20), cv2.FONT_HERSHEY_SIMPLEX,
                title_scale, (235, 235, 235), 1, cv2.LINE_AA)

    for panel, sensor in enumerate(indices):
        x = panel * (grid_w + panel_gap)
        cv2.putText(image, f"{SENSOR_NAMES[sensor]} SENSOR", (x + 10, 47),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (245, 245, 245), 2, cv2.LINE_AA)
        if show_header:
            view = display[sensor]
            summary = (f"min {view.min():.0f} | mean {view.mean():.1f} | "
                       f"max {view.max():.0f}")
            cv2.putText(image, summary, (x + 10, 72), cv2.FONT_HERSHEY_SIMPLEX,
                        0.50, (200, 200, 200), 1, cv2.LINE_AA)
        colored = cv2.applyColorMap(normalized[sensor].astype(np.uint8), cv2.COLORMAP_VIRIDIS)
        grid = cv2.resize(colored, (grid_w, grid_h), interpolation=cv2.INTER_NEAREST)
        image[header_h:, x:x + grid_w] = grid
        for col in range(cols + 1):
            xx = x + col * cell_w
            cv2.line(image, (xx, header_h), (xx, header_h + grid_h), (45, 45, 45), 1)
        for row in range(rows + 1):
            yy = header_h + row * cell_h
            cv2.line(image, (x, yy), (x + grid_w, yy), (45, 45, 45), 1)
        if show_values:
            font_scale = 0.33 if cell_w < 30 else 0.38
            for row in range(rows):
                for col in range(cols):
                    value = int(round(float(display[sensor, row, col])))
                    color = ((255, 255, 255) if normalized[sensor, row, col] < 130
                             else (0, 0, 0))
                    cv2.putText(image, str(value),
                                (x + col * cell_w + 2, header_h + row * cell_h + 17),
                                cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 1, cv2.LINE_AA)
    return image
