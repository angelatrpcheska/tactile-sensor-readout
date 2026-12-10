#!/usr/bin/env python3
"""Interactive single/dual viewer using the shared acquisition receiver.

Examples:
    python view_tactile.py
    python view_tactile.py --port PORT --protocol single
    python view_tactile.py --port PORT --protocol dual --sensor both
    python view_tactile.py --port PORT --protocol dual --wire-format delta4
    python view_tactile.py --port PORT --protocol dual --wire-format fixed

The receiver already supplies mirrored row/column arrays. Single frames are
displayed directly in landscape orientation; dual frames are rotated once
counterclockwise for vertical fingers. Sensor selection changes presentation
only: both dual sensors are acquired, calibrated and saved numerically.

Calibration uses a median of fresh preview snapshots, not consecutive USB
frames. Display refresh defaults to 60 Hz; --display_hz 0 removes that cap.
Snapshots save three fixed-scale PNGs and scan-oriented numerical data. The
numerical NPZ retains the original dual viewer's keys and coordinate ordering;
it is also available in single mode. No finite recording session is started.
"""

import argparse
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import serial

from tactile_processing import estimate_baseline, subtract_baseline
from tactile_reader import ContinuousReceiver
from tactile_visualization import render_tactile, to_scan_orientation


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="/dev/cu.usbmodem2077388A45461")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--protocol", choices=("single", "dual"), default="dual",
                        help="Sensor layout: single or paired LEFT/RIGHT (default: dual)")
    parser.add_argument("--wire-format", choices=("fixed", "delta4"), default=None,
                        help="Packet encoding (default: delta4 for dual, fixed for single)")
    parser.add_argument("--sensor", choices=("left", "right", "both"), default=None,
                        help="Dual-mode display selection; defaults to both")
    parser.add_argument("--dynamic", action="store_true", help="Dynamic color range; shared across both dual sensors")
    parser.add_argument("--no_display", action="store_true", help="Receive and print diagnostics without a window")
    parser.add_argument("--show_adc", action="store_true", help="Show signed numerical taxel values")
    parser.add_argument("--show_header", action="store_true", help="Show additional frame statistics")
    parser.add_argument("--baseline_frames", type=int, default=180,
                        help="Number of fresh preview frames for the unloaded median baseline")
    parser.add_argument("--no_baseline", action="store_true", help="Start in raw mode without calibration")
    parser.add_argument("--raw_vmin", type=float, default=1900.0)
    parser.add_argument("--raw_vmax", type=float, default=4050.0)
    parser.add_argument("--signal_vmax", type=float, default=2100.0)
    parser.add_argument("--display_threshold", type=float, default=500.0)
    parser.add_argument("--snapshot_dir", default=None)
    parser.add_argument("--cell_width", type=int, default=None)
    parser.add_argument("--cell_height", type=int, default=25)
    parser.add_argument("--display_hz", type=float, default=60.0,
                        help="Maximum GUI refresh rate; 0 means uncapped (does not change acquisition)")
    args = parser.parse_args(argv)

    if args.wire_format is None:
        args.wire_format = "delta4" if args.protocol == "dual" else "fixed"
    if args.wire_format == "delta4" and args.protocol != "dual":
        parser.error("--wire-format delta4 requires --protocol dual")
    if args.protocol == "single" and args.sensor is not None:
        parser.error("--sensor is only valid with --protocol dual")
    args.sensor = args.sensor or "both"
    if args.cell_width is None:
        args.cell_width = 30 if args.protocol == "single" else 25
    if args.snapshot_dir is None:
        args.snapshot_dir = "tactile_snapshots_iou" if args.protocol == "single" else "tactile_snapshots_dual"
    if args.baud <= 0:
        parser.error("--baud must be positive")
    if args.baseline_frames <= 0:
        parser.error("--baseline_frames must be positive")
    for name in ("raw_vmin", "raw_vmax", "signal_vmax", "display_threshold", "display_hz"):
        if not math.isfinite(getattr(args, name)):
            parser.error(f"--{name} must be finite")
    if args.raw_vmax <= args.raw_vmin:
        parser.error("--raw_vmax must be larger than --raw_vmin")
    if args.signal_vmax <= 0:
        parser.error("--signal_vmax must be positive")
    if args.display_threshold < 0:
        parser.error("--display_threshold cannot be negative")
    if args.display_hz < 0:
        parser.error("--display_hz cannot be negative")
    if args.cell_width < 12 or args.cell_height < 16:
        parser.error("Cells must be at least 12 pixels wide and 16 pixels high")
    return args


def _render(args, frame, baseline, counter, display_fps, received_fps, *, dynamic=None, raw_limits=None):
    lo, hi = raw_limits if raw_limits is not None else (args.raw_vmin, args.raw_vmax)
    return render_tactile(
        frame, protocol=args.protocol, sensor=args.sensor, baseline=baseline,
        dynamic=args.dynamic if dynamic is None else dynamic, counter=counter,
        display_fps=display_fps, received_fps=received_fps,
        show_values=args.show_adc, show_header=args.show_header,
        raw_vmin=lo, raw_vmax=hi, signal_vmax=args.signal_vmax,
        display_threshold=args.display_threshold,
        cell_width=args.cell_width, cell_height=args.cell_height,
    )


def save_snapshot(args, snapshot, baseline, display_fps=0.0, received_fps=0.0):
    """Save selected views and all acquired sensor data, in legacy scan order.

    NPZ raw/baseline/delta use [column,row] or [sensor,column,row], not the
    receiver's mirrored [row,column] arrays. Signed delta is never clipped or
    thresholded. LEFT/RIGHT data remain present when only one panel is shown.
    """
    if baseline is None:
        raise ValueError("Cannot save processed view without a baseline; capture one with b")
    delta = subtract_baseline(snapshot.frame, baseline)
    timestamp = time.strftime("%Y%m%d_%H%M%S") + f"_{time.time_ns() % 1_000_000_000:09d}"
    directory = Path(args.snapshot_dir) / f"{timestamp}_frame_{int(snapshot.counter)}"
    directory.mkdir(parents=True, exist_ok=False)
    views = (
        (f"01_processed_delta_threshold_{args.display_threshold:.0f}.png", baseline, None),
        (f"02_raw_focused_{args.raw_vmin:.0f}_{args.raw_vmax:.0f}.png", None, None),
        ("03_raw_full_0_4095.png", None, (0.0, 4095.0)),
    )
    for name, view_baseline, limits in views:
        image = _render(
            args, snapshot.frame, view_baseline, snapshot.counter, display_fps, received_fps,
            dynamic=False, raw_limits=limits,
        )
        if not cv2.imwrite(str(directory / name), image):
            raise OSError(f"Could not save snapshot image: {directory / name}")

    np.savez_compressed(
        directory / "tactile_data.npz",
        frame_counter=np.uint32(snapshot.counter),
        raw=to_scan_orientation(snapshot.frame),
        baseline=to_scan_orientation(np.asarray(baseline, dtype=np.float32)),
        delta=to_scan_orientation(delta),
        sensor_names=np.array(("SINGLE",) if args.protocol == "single" else ("LEFT", "RIGHT")),
        protocol=np.array(args.protocol), wire_format=np.array(args.wire_format),
        selected_sensor=np.array(args.sensor),
        host_received_at=np.float64(snapshot.host_received_at), sequence=np.uint64(snapshot.sequence),
    )
    return directory


def _print_diagnostics(args, stats, previous, elapsed, rendered, omitted, latest, now):
    def change(name):
        return stats.get(name, 0) - previous.get(name, 0)

    received_fps = change("valid_frames_discarded") / elapsed
    display_fps = rendered / elapsed
    age = (f"{max(0.0, now - latest.host_received_at):.3f} s"
           if latest is not None and latest.host_received_at else "unknown")
    units = "paired Hz" if args.protocol == "dual" else "Hz"
    compression = ""
    if args.wire_format == "delta4":
        decoded = change("full_frames") + change("delta_frames")
        average_bytes = change("packet_bytes") / decoded if decoded else 0.0
        compression = (
            f"full/delta frames: {change('full_frames')}/{change('delta_frames')} | "
            f"reference misses: {change('reference_misses')} | "
            f"decoded packet average: {average_bytes:.0f} bytes | "
        )
    print(
        f"Received: {received_fps:.1f} {units} | displayed: {display_fps:.1f} Hz | "
        f"preview omitted valid frames: {omitted} | "
        f"counter gaps: {change('lifetime_counter_skips')} | "
        f"discontinuities: {change('lifetime_counter_discontinuities')} | "
        f"CRC errors: {change('crc_errors')} | format errors: {change('format_errors')} | "
        f"{compression}"
        f"sync bytes discarded: {change('sync_bytes_discarded')} | "
        f"serial timeouts: {change('timeouts')} | host receipt age: {age}"
    )
    return received_fps, display_fps


def run_viewer(args):
    """Run one serial owner and a latest-frame GUI, with cleanup on startup errors."""
    ser = None
    receiver = None
    window_attempted = False
    window = "Tactile Matrix 32x12" if args.protocol == "single" else "Dual tactile sensors (LEFT | RIGHT)"
    try:
        ser = serial.Serial(args.port, args.baud, timeout=0.005)
        ser.reset_input_buffer()
        if args.protocol == "single":
            ser.reset_output_buffer()
        receiver = ContinuousReceiver.from_serial(
            ser, protocol=args.protocol, wire_format=args.wire_format,
        )
        receiver.start()
        if not args.no_display:
            window_attempted = True
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)

        packet_description = (
            f"{receiver.reader.min_packet_size}–{receiver.reader.max_packet_size}"
            if args.wire_format == "delta4" else str(receiver.reader.packet_size)
        )
        print(f"Listening on {args.port}; protocol={args.protocol}, "
              f"wire_format={args.wire_format}, packet={packet_description} bytes.")
        if args.wire_format == "delta4":
            print("Waiting for a full frame; delta decoding resumes at the next full frame after a lost reference.")
        if args.no_display:
            print("Headless acquisition; press Ctrl+C to stop.")
        else:
            print("q=quit  b=recapture baseline  r=raw/delta  s=save snapshot")
            if args.protocol == "dual":
                print("1=LEFT  2=RIGHT  3=BOTH; keep BOTH sensors unloaded during calibration.")

        baseline = None
        baseline_samples = []
        # Preserve each legacy viewer's headless calibration behavior.
        collecting = not args.no_baseline and (args.protocol == "single" or not args.no_display)
        show_delta = collecting
        if collecting:
            print(f"Keep the sensor(s) unloaded for {args.baseline_frames} fresh preview frames...")
        latest = None
        last_sequence = 0
        dirty = False
        resize_pending = args.protocol == "dual"
        interval = 1.0 / args.display_hz if args.display_hz > 0 and not args.no_display else 0.0
        next_display_at = 0.0
        stats_t0 = time.perf_counter()
        previous_stats = receiver.snapshot_stats()
        received_fps = display_fps = 0.0
        rendered = omitted = 0
        no_packets_warned = False

        while True:
            key = (cv2.waitKey(1) & 0xFF) if not args.no_display else -1
            if key == ord("q") or (args.protocol == "dual" and key == 27):
                break
            if args.protocol == "dual" and key in (ord("1"), ord("2"), ord("3")):
                args.sensor = {ord("1"): "left", ord("2"): "right", ord("3"): "both"}[key]
                dirty = resize_pending = True
            elif key == ord("b"):
                baseline = None
                baseline_samples.clear()
                collecting = show_delta = True
                dirty = True
                print(f"Recapturing baseline from {args.baseline_frames} fresh preview frames; remove all contact.")
            elif key == ord("r"):
                show_delta = not show_delta if baseline is not None else False
                dirty = True
                print("Displaying baseline-subtracted response." if show_delta else "Displaying raw ADC values.")
            elif key == ord("s"):
                try:
                    if latest is None:
                        raise ValueError("No valid frame is available yet")
                    directory = save_snapshot(args, latest, baseline, display_fps, received_fps)
                    print(f"Saved 3 heatmaps and numerical data in: {directory}")
                except (OSError, ValueError) as error:
                    print(f"Snapshot failed: {error}", file=sys.stderr)

            now = time.perf_counter()
            if now >= next_display_at:
                fresh = receiver.get_latest_frame(after_sequence=last_sequence)
                if fresh is not None:
                    omitted += max(0, fresh.sequence - last_sequence - 1)
                    latest = fresh
                    last_sequence = fresh.sequence
                    dirty = True
                    if collecting:
                        baseline_samples.append(fresh.frame)
                        if len(baseline_samples) >= args.baseline_frames:
                            baseline = estimate_baseline(baseline_samples)
                            baseline_samples.clear()
                            collecting = False
                            show_delta = True
                            print("Baseline captured. Displaying baseline-subtracted response.")

                if not args.no_display and latest is not None and dirty:
                    image = _render(
                        args, latest.frame, baseline if show_delta else None,
                        latest.counter, display_fps, received_fps,
                    )
                    if resize_pending:
                        cv2.resizeWindow(window, image.shape[1], image.shape[0])
                        resize_pending = False
                    cv2.imshow(window, image)
                    rendered += 1
                    dirty = False
                next_display_at = now + interval

            elapsed = now - stats_t0
            if elapsed >= 1.0:
                stats = receiver.snapshot_stats()
                received_fps, display_fps = _print_diagnostics(
                    args, stats, previous_stats, elapsed, rendered, omitted, latest, now,
                )
                if latest is None and not no_packets_warned:
                    print("No valid USB packets yet; check the port and selected firmware protocol.")
                    no_packets_warned = True
                previous_stats = stats
                stats_t0 = now
                rendered = omitted = 0
            if args.no_display:
                time.sleep(0.001)
        return 0
    finally:
        try:
            if receiver is not None:
                receiver.stop()
        finally:
            try:
                if ser is not None:
                    ser.close()
            finally:
                if window_attempted:
                    try:
                        cv2.destroyAllWindows()
                    except cv2.error:
                        pass


def main(argv=None):
    args = parse_args(argv)
    try:
        return run_viewer(args)
    except KeyboardInterrupt:
        print("\nStopping...")
        return 0
    except (serial.SerialException, RuntimeError, OSError, ValueError, cv2.error) as error:
        detail = f" ({error.__cause__})" if error.__cause__ is not None else ""
        print(f"Viewer error: {error}{detail}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
