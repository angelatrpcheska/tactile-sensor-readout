#!/usr/bin/env python3
"""Threaded dual-tactile USB CDC viewer for the STM32G474.

Based on read_tactile_threaded(3).py (single sensor), adapted for the
four-ADC firmware in four_adc_dual_tactile/tactile_scan.c.

Wire protocol (1160 bytes per paired frame):
    AA 55                       sync (2 bytes)
    frame_counter               uint32 little-endian (4 bytes)
    packed ADC readings         1152 bytes: 2 x 32 x 12, 12 bits/value
    CRC-16/CCITT-FALSE          uint16 little-endian (2 bytes)

CRC covers frame_counter + packed readings, NOT the sync bytes.
Data order: sensor (LEFT, RIGHT), column, row; displayed as rows x columns,
horizontally flipped to match the original single-sensor viewer, then rotated
90 degrees counterclockwise for the vertical finger-mounted heatmaps.

Usage examples:
    pip install numpy pyserial opencv-python
    python3 read_tactile_dual_threaded.py --port /dev/ttyACM0
    python3 read_tactile_dual_threaded.py --port /dev/cu.usbmodem2077388A45461
    python3 read_tactile_dual_threaded.py --port /dev/ttyACM0 --no_display
    python3 read_tactile_dual_threaded.py --self_test

Keys (with display): q quit | b recapture baseline | r raw/delta | s snapshots
"""

import argparse
import binascii
import struct
import threading
import time
from pathlib import Path

import cv2
import numpy as np

NUM_SENSORS = 2
NUM_COLS = 32
NUM_ROWS = 12
NUM_VALUES = NUM_SENSORS * NUM_COLS * NUM_ROWS
SYNC = b"\xAA\x55"
HEADER_SIZE = 6
DATA_SIZE = NUM_VALUES * 3 // 2
CRC_SIZE = 2
PACKET_SIZE = HEADER_SIZE + DATA_SIZE + CRC_SIZE
SENSOR_NAMES = ("LEFT", "RIGHT")

assert NUM_VALUES % 2 == 0
assert DATA_SIZE == 1152 and PACKET_SIZE == 1160


def crc16_ccitt_false(data: bytes) -> int:
    """CRC-16/CCITT-FALSE: poly=0x1021, init=0xFFFF, no reflection, xorout=0.

    binascii.crc_hqx runs the same CRC in compiled C (faster than Python loops).
    """
    return binascii.crc_hqx(data, 0xFFFF)


def unpack_12bit_payload(payload: bytes) -> np.ndarray:
    """Return uint16 matrix shaped (2, 32, 12), in MCU scan order."""
    if len(payload) != DATA_SIZE:
        raise ValueError(f"Expected {DATA_SIZE} payload bytes; got {len(payload)}")
    triples = np.frombuffer(payload, dtype=np.uint8).reshape(-1, 3).astype(np.uint16)
    values = np.empty(NUM_VALUES, dtype=np.uint16)
    values[0::2] = triples[:, 0] | ((triples[:, 1] & 0x0F) << 8)
    values[1::2] = (triples[:, 1] >> 4) | (triples[:, 2] << 4)
    return values.reshape((NUM_SENSORS, NUM_COLS, NUM_ROWS)).copy()


def parse_received_bytes(rxbuf: bytearray):
    """Parse all complete packets, return latest only plus diagnostic counters.

    Tolerates arbitrary USB read boundaries, garbage, and CRC errors.
    The last byte is preserved if it might begin the next sync marker.
    """
    counters = []
    latest_matrix = None
    crc_errors = 0
    discarded_bytes = 0

    while True:
        sync_idx = rxbuf.find(SYNC)
        if sync_idx == -1:
            keep = 1 if rxbuf and rxbuf[-1] == SYNC[0] else 0
            discarded_bytes += len(rxbuf) - keep
            if keep:
                del rxbuf[:-1]
            else:
                rxbuf.clear()
            break

        if sync_idx:
            discarded_bytes += sync_idx
            del rxbuf[:sync_idx]

        if len(rxbuf) < PACKET_SIZE:
            break

        packet = bytes(rxbuf[:PACKET_SIZE])
        expected_crc = struct.unpack_from("<H", packet, PACKET_SIZE - CRC_SIZE)[0]
        computed_crc = crc16_ccitt_false(packet[2:-2])
        if expected_crc != computed_crc:
            crc_errors += 1
            discarded_bytes += 1
            del rxbuf[:1]  # resynchronize without losing a possible later marker
            continue

        del rxbuf[:PACKET_SIZE]
        counters.append(struct.unpack_from("<I", packet, 2)[0])
        latest_matrix = unpack_12bit_payload(packet[HEADER_SIZE:-CRC_SIZE])

    return counters, latest_matrix, crc_errors, discarded_bytes


def serial_reader_thread(ser, state: dict, lock: threading.Lock,
                         stop_event: threading.Event):
    """Read continuously, keeping only the latest complete paired frame."""
    rxbuf = bytearray()
    last_received_counter = None

    try:
        while not stop_event.is_set():
            n = ser.in_waiting
            chunk = ser.read(min(n, 65536) if n else 1)
            if not chunk:
                continue
            rxbuf.extend(chunk)
            counters, matrix, bad_crc, discarded = parse_received_bytes(rxbuf)

            # Compare each valid wire counter (not only the latest displayed one),
            # so multiple packets in the same read do not hide missing frames.
            missing = 0
            resets = 0
            for counter in counters:
                if last_received_counter is not None:
                    delta = (counter - last_received_counter) & 0xFFFFFFFF
                    if delta == 0:
                        pass  # unexpected duplicate, but don't count as a gap
                    elif delta > 1_000_000:
                        resets += 1  # likely MCU reset / counter restart
                    else:
                        missing += delta - 1
                last_received_counter = counter

            if counters or bad_crc or discarded:
                with lock:
                    if counters:
                        state["counter"] = counters[-1]
                        state["matrix"] = matrix
                        state["received_frames"] += len(counters)
                        state["reader_dropped_frames"] += max(0, len(counters) - 1)
                    state["crc_errors"] += bad_crc
                    state["discarded_bytes"] += discarded
                    state["stm32_counter_skips"] += missing
                    state["counter_resets"] += resets
    except Exception as exc:
        with lock:
            state["reader_error"] = str(exc)
        stop_event.set()


def to_display_orientation(matrix: np.ndarray) -> np.ndarray:
    """MCU [sensor, column, row] -> display [sensor, row, column] with x flip."""
    return np.flip(np.transpose(matrix, (0, 2, 1)), axis=2).astype(np.float32)


def dual_matrices_to_image(
    matrix,
    *,
    baseline_matrix=None,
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
    cell_width=25,
    cell_height=25,
):
    """Create a side-by-side heatmap using a SHARED color scale for both sensors."""
    raw = to_display_orientation(matrix)

    if baseline_matrix is not None:
        display = raw - to_display_orientation(baseline_matrix)
        positive = np.clip(display, 0, None)
        color_data = np.where(positive >= display_threshold, positive, 0)
        vmin, vmax = 0.0, signal_vmax
        mode = "DELTA"
    else:
        display = raw
        color_data = raw
        vmin, vmax = raw_vmin, raw_vmax
        mode = "RAW"

    if dynamic:
        vmin = float(color_data.min())
        vmax = float(color_data.max())
        if vmax <= vmin:
            vmax = vmin + 1

    normalized = np.clip((color_data - vmin) * (255.0 / (vmax - vmin)), 0, 255)
    # Rotate only the rendered views; acquisition and baseline arrays stay in scan order.
    display = np.rot90(display, axes=(1, 2))
    normalized = np.rot90(normalized, axes=(1, 2))
    display_rows, display_cols = display.shape[1:]
    colored = np.stack(
        [cv2.applyColorMap(normalized[s].astype(np.uint8), cv2.COLORMAP_VIRIDIS)
         for s in range(NUM_SENSORS)], axis=0)

    grid_w = display_cols * cell_width
    grid_h = display_rows * cell_height
    panel_gap = 15
    header_h = 88 if show_header else 60
    width = 2 * grid_w + panel_gap
    img = np.full((header_h + grid_h, width, 3), (28, 28, 28), dtype=np.uint8)

    title = (f"Frame {counter if counter is not None else '-'}   {mode}"
             f"  |  received {received_fps:.1f} Hz  |  display {display_fps:.1f} Hz")
    title_width = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0][0]
    title_scale = 0.55 * min(1.0, (width - 24) / max(1, title_width))
    cv2.putText(img, title, (12, 20), cv2.FONT_HERSHEY_SIMPLEX,
                title_scale, (235, 235, 235), 1, cv2.LINE_AA)

    for sensor in range(NUM_SENSORS):
        x = sensor * (grid_w + panel_gap)
        cv2.putText(img, f"{SENSOR_NAMES[sensor]} SENSOR", (x + 10, 47),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (245, 245, 245), 2, cv2.LINE_AA)
        if show_header:
            view = display[sensor]
            summary = (f"min {view.min():.0f} | mean {view.mean():.1f} | "
                       f"max {view.max():.0f}")
            cv2.putText(img, summary, (x + 10, 72), cv2.FONT_HERSHEY_SIMPLEX,
                        0.50, (200, 200, 200), 1, cv2.LINE_AA)

        grid = cv2.resize(colored[sensor], (grid_w, grid_h),
                          interpolation=cv2.INTER_NEAREST)
        img[header_h:header_h + grid_h, x:x + grid_w] = grid

        # Draw lines at taxel boundaries; only draw values when requested.
        for c in range(display_cols + 1):
            xx = x + c * cell_width
            cv2.line(img, (xx, header_h), (xx, header_h + grid_h), (45, 45, 45), 1)
        for r in range(display_rows + 1):
            yy = header_h + r * cell_height
            cv2.line(img, (x, yy), (x + grid_w, yy), (45, 45, 45), 1)

        if show_values:
            font_scale = 0.33 if cell_width < 30 else 0.38
            for r in range(display_rows):
                for c in range(display_cols):
                    val = int(round(float(display[sensor, r, c])))
                    color = (255, 255, 255) if normalized[sensor, r, c] < 130 else (0, 0, 0)
                    cv2.putText(img, str(val),
                                (x + c * cell_width + 2, header_h + r * cell_height + 17),
                                cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 1, cv2.LINE_AA)

    return img


def save_snapshot(args, matrix, baseline, counter, recv_fps, display_fps):
    if baseline is None:
        print("Cannot save processed snapshot: no baseline yet. Press 'b' to capture one.")
        return
    timestamp = time.strftime("%Y%m%d_%H%M%S") + f"_{time.time_ns() % 1_000_000_000:09d}"
    save_dir = Path(args.snapshot_dir) / f"{timestamp}_frame_{counter}"
    save_dir.mkdir(parents=True, exist_ok=False)

    kwargs = dict(matrix=matrix, dynamic=False, counter=counter,
                  display_fps=display_fps, received_fps=recv_fps,
                  show_values=args.show_adc, show_header=args.show_header,
                  signal_vmax=args.signal_vmax,
                  display_threshold=args.display_threshold,
                  cell_width=args.cell_width, cell_height=args.cell_height)

    images = {
        f"01_processed_delta_threshold_{args.display_threshold:.0f}.png":
            dual_matrices_to_image(**kwargs, baseline_matrix=baseline,
                                   raw_vmin=args.raw_vmin, raw_vmax=args.raw_vmax),
        f"02_raw_focused_{args.raw_vmin:.0f}_{args.raw_vmax:.0f}.png":
            dual_matrices_to_image(**kwargs, baseline_matrix=None,
                                   raw_vmin=args.raw_vmin, raw_vmax=args.raw_vmax),
        "03_raw_full_0_4095.png":
            dual_matrices_to_image(**kwargs, baseline_matrix=None,
                                   raw_vmin=0.0, raw_vmax=4095.0),
    }
    for name, image in images.items():
        if not cv2.imwrite(str(save_dir / name), image):
            print(f"WARNING: unable to write {save_dir / name}")

    # Save numerical data too; useful for thesis analysis and reproducing plots.
    np.savez_compressed(save_dir / "tactile_data.npz",
                        frame_counter=np.uint32(counter),
                        raw=matrix.copy(),
                        baseline=baseline.copy(),
                        delta=matrix.astype(np.float32) - baseline,
                        sensor_names=np.array(SENSOR_NAMES))
    print(f"Saved 3 paired heatmap images + numeric data: {save_dir}")


def self_test():
    """Exercise packing, CRC, chunked parsing, garbage and corruption locally."""
    assert crc16_ccitt_false(b"123456789") == 0x29B1

    def pack(counter, mat):
        vals = mat.reshape(-1).astype(np.uint16)
        triples = np.empty((NUM_VALUES // 2, 3), dtype=np.uint8)
        a, b = vals[0::2], vals[1::2]
        triples[:, 0] = a & 0xFF
        triples[:, 1] = ((a >> 8) & 0x0F) | ((b & 0x0F) << 4)
        triples[:, 2] = b >> 4
        body = struct.pack("<I", counter) + triples.tobytes()
        return SYNC + body + struct.pack("<H", crc16_ccitt_false(body))

    vals = np.arange(NUM_VALUES, dtype=np.uint16).reshape(NUM_SENSORS, NUM_COLS, NUM_ROWS)
    vals[0] += 1900
    vals[1] += 2500
    a, b = pack(17, vals), pack(18, vals + 1)
    broken = bytearray(pack(999, vals))
    broken[100] ^= 0x40
    stream = b"garbage" + a + bytes(broken) + b
    buffer = bytearray()
    seen = []
    bad = 0
    for k in range(0, len(stream), 79):
        buffer.extend(stream[k:k + 79])
        counters, mat, errs, _ = parse_received_bytes(buffer)
        seen.extend(counters)
        bad += errs
        if counters:
            expected = vals if counters[-1] == 17 else vals + 1
            np.testing.assert_array_equal(mat, expected)
    assert seen == [17, 18], seen
    assert bad >= 1, bad
    rendered = dual_matrices_to_image(vals, baseline_matrix=vals.astype(np.float32))
    assert rendered.shape == (60 + NUM_COLS * 25, 2 * NUM_ROWS * 25 + 15, 3)
    print(f"PASS: CRC, fragmented USB data, corrupted frame rejection, "
          f"left/right ordering and visualization ({PACKET_SIZE}-byte frames)")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", default="/dev/cu.usbmodem2077388A45461",
                        help="STM32 USB CDC port (default matches your original Mac script)")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--dynamic", action="store_true", help="Dynamic SHARED color range across both sensors")
    parser.add_argument("--no_display", action="store_true", help="Only receive data and print rate/CRC stats")
    parser.add_argument("--show_adc", action="store_true", help="Show individual ADC values inside cells")
    parser.add_argument("--show_header", action="store_true", help="Add per-sensor statistics above each map")
    parser.add_argument("--baseline_frames", type=int, default=180,
                        help="Number of displayed paired frames for the unloaded baseline")
    parser.add_argument("--no_baseline", action="store_true", help="Start with raw ADC values")
    parser.add_argument("--raw_vmin", type=float, default=1900.0)
    parser.add_argument("--raw_vmax", type=float, default=4050.0)
    parser.add_argument("--signal_vmax", type=float, default=2100.0)
    parser.add_argument("--display_threshold", type=float, default=500.0)
    parser.add_argument("--snapshot_dir", default="tactile_snapshots_dual")
    parser.add_argument("--cell_width", type=int, default=25)
    parser.add_argument("--cell_height", type=int, default=25)
    parser.add_argument("--self_test", action="store_true", help="Run packet/CRC/display tests without hardware")
    args = parser.parse_args()

    if args.baseline_frames <= 0:
        parser.error("--baseline_frames must be positive")
    if args.raw_vmax <= args.raw_vmin:
        parser.error("--raw_vmax must exceed --raw_vmin")
    if args.signal_vmax <= 0 or args.display_threshold < 0:
        parser.error("--signal_vmax must be positive and --display_threshold nonnegative")
    if args.cell_width < 12 or args.cell_height < 16:
        parser.error("Cell dimensions are too small")
    if args.self_test:
        self_test()
        return

    try:
        import serial
    except ImportError as exc:
        raise SystemExit("pyserial is missing. Run: pip install pyserial") from exc

    try:
        ser = serial.Serial(args.port, args.baud, timeout=0.005)
    except serial.SerialException as exc:
        raise SystemExit(f"Cannot open {args.port}: {exc}\n"
                         "List ports with: python3 -m serial.tools.list_ports") from exc

    # Some boards don't finish USB enumeration until the host connects.
    ser.reset_input_buffer()
    state = dict(counter=None, matrix=None, received_frames=0,
                 reader_dropped_frames=0, stm32_counter_skips=0,
                 crc_errors=0, discarded_bytes=0, counter_resets=0,
                 reader_error=None)
    lock = threading.Lock()
    stop_event = threading.Event()
    reader = threading.Thread(target=serial_reader_thread,
                              args=(ser, state, lock, stop_event), daemon=True)
    reader.start()

    baseline = None
    baseline_samples = []
    collecting_baseline = not args.no_baseline and not args.no_display
    show_delta = collecting_baseline
    last_displayed_counter = None
    display_skipped_frames = 0
    display_frames = 0
    t_stats = time.perf_counter()
    no_packets_warned = False
    recv_fps = 0.0
    display_fps = 0.0

    print(f"Listening on {args.port}; {PACKET_SIZE}-byte packets, two sensors (LEFT/RIGHT).")
    if args.no_display:
        print("Headless test running; press Ctrl+C to stop.")
    else:
        print("q=quit  b=recapture baseline  r=raw/delta  s=save snapshots")
        if collecting_baseline:
            print(f"Keep BOTH sensors unloaded for {args.baseline_frames} displayed frames.")
        cv2.namedWindow("Dual tactile sensors (LEFT | RIGHT)", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Dual tactile sensors (LEFT | RIGHT)",
                         2 * NUM_ROWS * args.cell_width + 15,
                         NUM_COLS * args.cell_height + (88 if args.show_header else 60))

    try:
        while not stop_event.is_set():
            with lock:
                counter = state["counter"]
                matrix = None if state["matrix"] is None else state["matrix"].copy()
                reader_error = state["reader_error"]

            if reader_error:
                print("Serial reader stopped:", reader_error)
                break

            if not args.no_display:
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:
                    break
                if key == ord("b"):
                    baseline = None
                    baseline_samples.clear()
                    collecting_baseline = True
                    show_delta = True
                    print("Recollecting baseline: remove ALL contact from both sensors.")
                elif key == ord("r"):
                    if baseline is None:
                        show_delta = False
                        print("Baseline not available; showing raw readings.")
                    else:
                        show_delta = not show_delta
                        print("Mode:", "baseline-subtracted" if show_delta else "raw ADC")
                elif key == ord("s"):
                    if matrix is not None and counter is not None:
                        save_snapshot(args, matrix, baseline, counter, recv_fps, display_fps)

            now = time.perf_counter()
            dt = now - t_stats
            if dt >= 1.0:
                with lock:
                    received = state["received_frames"]
                    reader_dropped = state["reader_dropped_frames"]
                    skipped = state["stm32_counter_skips"]
                    crc_bad = state["crc_errors"]
                    resets = state["counter_resets"]
                    state["received_frames"] = 0
                    state["reader_dropped_frames"] = 0
                    state["stm32_counter_skips"] = 0
                    state["crc_errors"] = 0
                    state["discarded_bytes"] = 0
                    state["counter_resets"] = 0
                recv_fps = received / dt
                display_fps = display_frames / dt
                print(f"Received: {recv_fps:7.1f} paired Hz | displayed: {display_fps:5.1f} Hz | "
                      f"counter gaps: {skipped} | CRC errors: {crc_bad} | "
                      f"viewer skipped: {display_skipped_frames} | "
                      f"within-read dropped: {reader_dropped} | resets: {resets}")
                if counter is None and not no_packets_warned and now - t_stats >= 1.0:
                    print("No valid USB packets yet. Verify USB CDC port, MCU transmission, "
                          "packet size, and USB TxState; opening a Python reader does not "
                          "guarantee the STM32 CDC transfer completes.")
                    no_packets_warned = True
                t_stats = now
                display_frames = 0
                display_skipped_frames = 0

            if matrix is None or args.no_display or counter == last_displayed_counter:
                time.sleep(0.001)
                continue

            if last_displayed_counter is not None:
                step = (counter - last_displayed_counter) & 0xFFFFFFFF
                if 1 < step < 1_000_000:
                    display_skipped_frames += step - 1
            last_displayed_counter = counter
            display_frames += 1

            if collecting_baseline:
                baseline_samples.append(matrix.astype(np.float32))
                if len(baseline_samples) >= args.baseline_frames:
                    baseline = np.median(np.stack(baseline_samples, axis=0), axis=0)
                    baseline_samples.clear()
                    collecting_baseline = False
                    show_delta = True
                    print("Baseline captured independently for BOTH sensors.")

            frame_img = dual_matrices_to_image(
                matrix, baseline_matrix=baseline if show_delta and baseline is not None else None,
                dynamic=args.dynamic, counter=counter,
                display_fps=display_fps, received_fps=recv_fps,
                show_values=args.show_adc, show_header=args.show_header,
                raw_vmin=args.raw_vmin, raw_vmax=args.raw_vmax,
                signal_vmax=args.signal_vmax,
                display_threshold=args.display_threshold,
                cell_width=args.cell_width, cell_height=args.cell_height,
            )
            cv2.imshow("Dual tactile sensors (LEFT | RIGHT)", frame_img)

    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        stop_event.set()
        reader.join(timeout=1.0)
        ser.close()
        if not args.no_display:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
