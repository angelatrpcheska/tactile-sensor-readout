"""Headless application tests for the shared latest-frame tactile viewer.

The serial and HighGUI boundaries are replaced, while snapshot tests write real
PNG/NPZ files under pytest's temporary directory. No physical port is opened.
"""

from collections import deque
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import tactile_reader as acquisition
import tactile_visualization as visualization
import view_tactile as viewer
from test_tactile_acquisition import make_packet as make_single_packet
from test_tactile_dual_protocol import make_packet as make_dual_packet, scan_matrix
from test_tactile_reader_dual import expected_dual_matrix
from test_tactile_receiver_dual import TrackedSerial


def snapshot(protocol, sequence=1, value=100, counter=None):
    shape = (12, 32) if protocol == "single" else (2, 12, 32)
    frame = np.full(shape, value, dtype=np.uint16)
    if protocol == "dual":
        frame[1] += np.uint16(1000)
    return acquisition.LatestFrame(
        frame, np.uint32(sequence if counter is None else counter),
        100.0 + sequence / 1000.0, sequence,
    )


@pytest.mark.parametrize("options,protocol,wire_format", [
    ([], "dual", "delta4"),
    (["--wire-format", "delta4"], "dual", "delta4"),
    (["--wire-format", "fixed"], "dual", "fixed"),
    (["--protocol", "dual", "--wire-format", "fixed"], "dual", "fixed"),
    (["--protocol", "single"], "single", "fixed"),
    (["--protocol", "single", "--wire-format", "fixed"], "single", "fixed"),
])
def test_firmware_defaults_and_explicit_legacy_overrides(options, protocol, wire_format):
    args = viewer.parse_args(options)
    assert args.protocol == protocol and args.wire_format == wire_format
    assert args.port == "/dev/cu.usbmodem2077388A45461"
    with pytest.raises(SystemExit):
        viewer.parse_args(["--protocol", "single", "--wire-format", "delta4"])
    with pytest.raises(SystemExit):
        viewer.parse_args(["--protocol", "dual", "--wire-format", "auto"])


def test_delta4_viewer_forwards_format_and_reports_recovery(harness, capsys):
    harness.receiver.reader.min_packet_size = 395
    harness.receiver.reader.max_packet_size = 1163
    harness.inputs.extend([snapshot("dual"), KeyboardInterrupt()])
    assert viewer.main(["--no_display"]) == 0
    assert harness.factory_options == [{"protocol": "dual", "wire_format": "delta4"}]
    assert harness.open_calls[0][0] == ("/dev/cu.usbmodem2077388A45461", 115200)
    output = capsys.readouterr().out
    assert "395–1163" in output and "Waiting for a full frame" in output
    harness.assert_closed()


def test_delta4_diagnostics_expose_reference_misses_and_sizes(capsys):
    args = viewer.parse_args(["--protocol", "dual", "--wire-format", "delta4"])
    stats = dict(full_frames=1, delta_frames=2, reference_misses=3,
                 packet_bytes=1953, valid_frames_discarded=3)
    viewer._print_diagnostics(args, stats, {}, 1.0, 0, 0, None, 10.0)
    output = capsys.readouterr().out
    assert "full/delta frames: 1/2" in output
    assert "reference misses: 3" in output and "651 bytes" in output


def test_delta4_snapshot_records_encoding_without_changing_sensor_layout(tmp_path):
    args = viewer.parse_args([
        "--protocol", "dual", "--wire-format", "delta4", "--snapshot_dir", str(tmp_path),
    ])
    latest = snapshot("dual", value=2500)
    directory = viewer.save_snapshot(args, latest, np.zeros_like(latest.frame))
    with np.load(directory / "tactile_data.npz") as saved:
        assert saved["wire_format"].item() == "delta4"
        assert saved["protocol"].item() == "dual"
        assert saved["raw"].shape == (2, 32, 12)


class ViewerHarness:
    """A finite sequence of latest snapshots and keyboard events."""

    def __init__(self, monkeypatch):
        self.events = []
        self.inputs = deque()
        self.keys = deque()
        self.rendered = []
        self.after_sequences = []
        self.factory_options = []
        self.open_calls = []
        self.start_error = None
        self.stop_error = None
        self.factory_error = None
        self.open_error = None
        self.running = False
        self.port = SimpleNamespace(
            close=self.close,
            reset_input_buffer=lambda: self.events.append("reset_input"),
            reset_output_buffer=lambda: self.events.append("reset_output"),
        )
        self.receiver = SimpleNamespace(
            start=self.start, stop=self.stop, get_latest_frame=self.get_latest_frame,
            snapshot_stats=self.snapshot_stats,
            reader=SimpleNamespace(packet_size=584, min_packet_size=395, max_packet_size=1163),
        )
        monkeypatch.setattr(viewer.serial, "Serial", self.open)
        monkeypatch.setattr(viewer.ContinuousReceiver, "from_serial", self.factory)
        monkeypatch.setattr(viewer.cv2, "namedWindow", self.named_window)
        monkeypatch.setattr(viewer.cv2, "resizeWindow", lambda *args: None)
        monkeypatch.setattr(viewer.cv2, "imshow", self.imshow)
        monkeypatch.setattr(viewer.cv2, "waitKey", self.wait_key)
        monkeypatch.setattr(viewer.cv2, "destroyAllWindows", self.destroy_windows)
        monkeypatch.setattr(viewer, "render_tactile", self.render)
        # All interactive tests use an uncapped display; idle sleeps need no delay.
        monkeypatch.setattr(viewer.time, "sleep", lambda seconds: None)

    def open(self, *args, **kwargs):
        self.events.append("open")
        self.open_calls.append((args, kwargs))
        if self.open_error is not None:
            raise self.open_error
        return self.port

    def factory(self, port, **kwargs):
        assert port is self.port
        self.events.append("factory")
        self.factory_options.append(kwargs)
        if self.factory_error is not None:
            raise self.factory_error
        return self.receiver

    def start(self):
        self.events.append("start")
        if self.start_error is not None:
            raise self.start_error
        self.running = True

    def stop(self):
        self.events.append("stop")
        self.running = False
        if self.stop_error is not None:
            raise self.stop_error

    def close(self):
        self.events.append("close")

    def get_latest_frame(self, *, after_sequence=None):
        assert self.running
        self.after_sequences.append(after_sequence)
        if not self.inputs:
            raise AssertionError("Viewer consumed more snapshots than the test supplied")
        result = self.inputs.popleft()
        if isinstance(result, BaseException):
            raise result
        if result is not None and after_sequence is not None:
            assert result.sequence > after_sequence
        return result

    def snapshot_stats(self):
        return dict(
            crc_errors=0, format_errors=0, sync_bytes_discarded=0, timeouts=0,
            valid_frames_discarded=len(self.after_sequences),
            lifetime_counter_skips=0, lifetime_counter_discontinuities=0,
        )

    def named_window(self, *args, **kwargs):
        self.events.append("window")

    def imshow(self, *args, **kwargs):
        self.events.append("imshow")

    def wait_key(self, *args, **kwargs):
        if not self.keys:
            raise AssertionError("Viewer polled more keyboard events than supplied")
        return self.keys.popleft()

    def destroy_windows(self):
        self.events.append("destroy")

    def render(self, frame, **kwargs):
        options = dict(kwargs)
        if options.get("baseline") is not None:
            options["baseline"] = options["baseline"].copy()
        self.rendered.append((frame.copy(), options))
        return np.zeros((2, 2, 3), dtype=np.uint8)

    def assert_closed(self):
        assert self.events.count("open") == 1
        assert self.events.count("stop") == 1
        assert self.events.count("close") == 1
        assert self.events.index("stop") < self.events.index("close")
        assert not self.running


@pytest.fixture
def harness(monkeypatch):
    return ViewerHarness(monkeypatch)


@pytest.mark.parametrize(
    "protocol,width,directory", [
        ("single", 30, "tactile_snapshots_iou"),
        ("dual", 25, "tactile_snapshots_dual"),
    ],
)
def test_protocol_specific_cli_defaults(protocol, width, directory):
    args = viewer.parse_args(["--protocol", protocol])
    assert args.protocol == protocol
    assert args.sensor == "both"
    assert args.baseline_frames == 180
    assert args.cell_width == width
    assert args.cell_height == 25
    assert args.snapshot_dir == directory
    assert args.display_hz == 60.0
    assert (args.raw_vmin, args.raw_vmax) == (1900.0, 4050.0)
    assert args.signal_vmax == 2100.0
    assert args.display_threshold == 500.0
    assert args.wire_format == ("fixed" if protocol == "single" else "delta4")
    assert viewer.parse_args([]).protocol == "dual"


@pytest.mark.parametrize("sensor", ["left", "right", "both"])
def test_explicit_sensor_selection_requires_dual_protocol(sensor):
    args = viewer.parse_args(["--protocol", "dual", "--sensor", sensor])
    assert args.sensor == sensor
    with pytest.raises(SystemExit) as error:
        viewer.parse_args(["--protocol", "single", "--sensor", sensor])
    assert error.value.code == 2


@pytest.mark.parametrize(
    "options", [
        ["--protocol", "auto"], ["--baseline_frames", "0"],
        ["--baud", "0"], ["--cell_width", "0"], ["--cell_height", "-1"],
        ["--display_hz", "-1"], ["--display_hz", "nan"],
        ["--raw_vmin", "4050"], ["--signal_vmax", "0"],
        ["--display_threshold", "-1"],
    ],
)
def test_invalid_cli_values_fail_before_opening_serial(options):
    with pytest.raises(SystemExit) as error:
        viewer.parse_args(options)
    assert error.value.code == 2


def test_explicit_display_options_and_uncapped_rate():
    args = viewer.parse_args([
        "--protocol", "dual", "--sensor", "right", "--dynamic", "--show_adc",
        "--show_header", "--no_baseline", "--display_hz", "0",
        "--cell_width", "12", "--cell_height", "16",
        "--raw_vmin", "100", "--raw_vmax", "3000", "--signal_vmax", "1500",
        "--display_threshold", "50", "--port", "test-port", "--baud", "9600",
    ])
    assert args.sensor == "right"
    assert args.dynamic and args.show_adc and args.show_header and args.no_baseline
    assert args.display_hz == 0
    assert (args.cell_width, args.cell_height) == (12, 16)
    assert (args.raw_vmin, args.raw_vmax, args.signal_vmax) == (100.0, 3000.0, 1500.0)
    assert args.port == "test-port" and args.baud == 9600


@pytest.mark.parametrize("protocol", ["single", "dual"])
def test_fresh_snapshots_calibrate_once_and_stale_reads_do_not(harness, protocol):
    first = snapshot(protocol, sequence=1, value=100, counter=0xFFFFFFFF)
    second = snapshot(protocol, sequence=2, value=200, counter=0)
    harness.inputs.extend([first, None, second, None, None])
    harness.keys.extend([-1, -1, -1, ord("r"), ord("r"), ord("q")])
    args = viewer.parse_args([
        "--protocol", protocol, "--baseline_frames", "2", "--display_hz", "0",
    ])

    assert viewer.run_viewer(args) == 0

    harness.assert_closed()
    assert len(harness.factory_options) == 1
    assert harness.factory_options[0]["protocol"] == protocol
    assert harness.after_sequences[1:] == [1, 1, 2, 2]
    assert all(np.array_equal(frame, first.frame) or np.array_equal(frame, second.frame)
               for frame, _ in harness.rendered)
    calibrated = [options["baseline"] for _, options in harness.rendered
                  if options.get("baseline") is not None]
    assert calibrated
    expected = (first.frame.astype(np.float32) + second.frame.astype(np.float32)) / 2
    for baseline in calibrated:
        np.testing.assert_array_equal(baseline, expected)
        assert baseline.dtype == np.float32
    # Delta -> raw -> delta switching redraws cached data without a new serial read.
    baseline_modes = [options.get("baseline") is not None for _, options in harness.rendered]
    assert any(a and not b and c for a, b, c in zip(
        baseline_modes, baseline_modes[1:], baseline_modes[2:],
    ))


def test_dual_selection_changes_cached_display_without_reopening_port(harness):
    latest = snapshot("dual", value=123)
    harness.inputs.extend([latest, None, None, None])
    harness.keys.extend([-1, ord("1"), ord("2"), ord("3"), ord("q")])
    args = viewer.parse_args(["--protocol", "dual", "--no_baseline", "--display_hz", "0"])

    assert viewer.run_viewer(args) == 0

    harness.assert_closed()
    sensors = [options["sensor"] for _, options in harness.rendered]
    assert {"left", "right", "both"} <= set(sensors)
    for frame, options in harness.rendered:
        np.testing.assert_array_equal(frame, latest.frame)
        assert options["protocol"] == "dual"
    assert harness.after_sequences == [None, 1, 1, 1] or harness.after_sequences == [0, 1, 1, 1]


def test_recapture_waits_for_new_measurements_and_calibrates_hidden_sensor(harness):
    first = snapshot("dual", sequence=1, value=10)
    second = snapshot("dual", sequence=2, value=30)
    harness.inputs.extend([first, None, None, None, second, None])
    harness.keys.extend([-1, ord("1"), ord("b"), -1, -1, ord("3"), ord("q")])
    args = viewer.parse_args([
        "--protocol", "dual", "--baseline_frames", "1", "--display_hz", "0",
    ])

    assert viewer.run_viewer(args) == 0

    harness.assert_closed()
    baselines = [options["baseline"] for _, options in harness.rendered
                 if options.get("baseline") is not None]
    assert any(np.array_equal(baseline, first.frame) for baseline in baselines)
    assert any(np.array_equal(baseline, second.frame) for baseline in baselines)
    assert baselines[-1].shape == (2, 12, 32)
    np.testing.assert_array_equal(baselines[-1], second.frame)
    assert harness.after_sequences[1:] == [1, 1, 1, 1, 2]


def test_default_display_cap_polls_only_at_deadlines_and_keeps_keys_responsive(
    harness, monkeypatch,
):
    args = viewer.parse_args(["--protocol", "dual", "--baseline_frames", "2"])
    assert args.display_hz == 60.0
    first = snapshot("dual", sequence=1, value=100)
    second = snapshot("dual", sequence=2, value=200)
    harness.inputs.extend([first, second, None])
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(viewer.time, "perf_counter", lambda: clock.now)
    # Several UI iterations fit inside each 1/60-second display period. Sensor
    # keys must take effect immediately even when no preview is due to be read.
    schedule = deque([
        (0.000, -1, "both"),
        (0.004, ord("1"), "both"),
        (0.008, ord("2"), "left"),
        (0.012, ord("3"), "right"),
        (0.016, -1, "both"),
        (0.020, -1, "both"),
        (0.024, ord("r"), "both"),
        (0.028, ord("r"), "both"),
        (0.032, ord("1"), "both"),
        (0.036, ord("2"), "left"),
        (0.040, ord("3"), "right"),
        (0.044, ord("q"), "both"),
    ])

    def keyboard(*unused):
        assert schedule, "Viewer exceeded the bounded virtual-time schedule"
        now, key, prior_sensor = schedule.popleft()
        assert args.sensor == prior_sensor
        clock.now = now
        return key

    monkeypatch.setattr(viewer.cv2, "waitKey", keyboard)
    polled_at, rendered_at = [], []
    original_get = harness.get_latest_frame
    original_render = harness.render

    def get_latest_frame(**kwargs):
        polled_at.append(clock.now)
        return original_get(**kwargs)

    def render(frame, **kwargs):
        rendered_at.append(clock.now)
        return original_render(frame, **kwargs)

    harness.receiver.get_latest_frame = get_latest_frame
    monkeypatch.setattr(viewer, "render_tactile", render)

    assert viewer.run_viewer(args) == 0

    harness.assert_closed()
    assert not schedule
    assert len(harness.factory_options) == 1
    assert polled_at == pytest.approx([0.000, 0.020, 0.040])
    assert rendered_at == pytest.approx(polled_at)
    assert harness.after_sequences == [0, 1, 2]
    assert harness.rendered[0][1]["baseline"] is None
    expected = (first.frame.astype(np.float32) + second.frame.astype(np.float32)) / 2
    for _, options in harness.rendered[1:]:
        np.testing.assert_array_equal(options["baseline"], expected)
    assert args.sensor == "both"


@pytest.mark.parametrize("protocol,sensor", [("single", "both"), ("dual", "left"), ("dual", "right"), ("dual", "both")])
def test_snapshots_preserve_signed_numeric_data_and_all_sensor_identity(
    tmp_path, protocol, sensor, scan_matrix,
):
    options = ["--protocol", protocol, "--snapshot_dir", str(tmp_path), "--cell_width", "12", "--cell_height", "16"]
    if protocol == "dual":
        options.extend(["--sensor", sensor])
    args = viewer.parse_args(options)
    full_frame = expected_dual_matrix(scan_matrix)
    frame = full_frame[0] if protocol == "single" else full_frame
    # Both signs and fractional baselines must survive saving; no uint16 wrap,
    # display thresholding, clipping, sensor filtering, or second mirroring.
    baseline = frame.astype(np.float32) + np.where(frame % 2 == 0, 0.5, -1.5)
    baseline = baseline.astype(np.float32)
    latest = acquisition.LatestFrame(frame, np.uint32(0xFFFFFFFF), 123.456, 77)
    original_frame, original_baseline = frame.copy(), baseline.copy()

    saved = viewer.save_snapshot(args, latest, baseline, display_fps=12.0, received_fps=540.0)

    assert saved.is_dir() and saved.parent == tmp_path
    pngs = {path.name for path in saved.glob("*.png")}
    assert pngs == {
        "01_processed_delta_threshold_500.png", "02_raw_focused_1900_4050.png",
        "03_raw_full_0_4095.png",
    }
    archives = list(saved.glob("*.npz"))
    assert len(archives) == 1
    expected_scan = scan_matrix[0] if protocol == "single" else scan_matrix

    def independently_to_scan(values):
        result = np.empty_like(expected_scan, dtype=values.dtype)
        if protocol == "single":
            for column in range(32):
                for row in range(12):
                    result[column, row] = values[row, 31 - column]
        else:
            for index in range(2):
                for column in range(32):
                    for row in range(12):
                        result[index, column, row] = values[index, row, 31 - column]
        return result

    with np.load(archives[0], allow_pickle=False) as data:
        np.testing.assert_array_equal(data["raw"], expected_scan)
        np.testing.assert_array_equal(data["baseline"], independently_to_scan(baseline))
        np.testing.assert_array_equal(data["delta"], independently_to_scan(frame.astype(np.float32) - baseline))
        assert data["raw"].dtype == np.uint16
        assert data["baseline"].dtype == data["delta"].dtype == np.float32
        assert data["frame_counter"].shape == ()
        assert data["frame_counter"].dtype == np.uint32
        assert int(data["frame_counter"]) == 0xFFFFFFFF
        assert data["sensor_names"].tolist() == (["SINGLE"] if protocol == "single" else ["LEFT", "RIGHT"])
        assert data["protocol"].item() == protocol
        assert data["selected_sensor"].item() == sensor
        assert data["host_received_at"].item() == 123.456
        assert data["sequence"].item() == 77

    expected_images = {
        "01_processed_delta_threshold_500.png": dict(baseline=baseline),
        "02_raw_focused_1900_4050.png": dict(raw_vmin=1900.0, raw_vmax=4050.0),
        "03_raw_full_0_4095.png": dict(raw_vmin=0.0, raw_vmax=4095.0),
    }
    for filename, extra in expected_images.items():
        expected = visualization.render_tactile(
            frame, protocol=protocol, sensor=sensor, counter=int(latest.counter),
            display_fps=12.0, received_fps=540.0, cell_width=12, cell_height=16,
            **extra,
        )
        np.testing.assert_array_equal(cv2.imread(str(saved / filename)), expected)
    np.testing.assert_array_equal(frame, original_frame)
    np.testing.assert_array_equal(baseline, original_baseline)


def test_snapshot_without_baseline_does_not_write_files(tmp_path):
    args = viewer.parse_args(["--snapshot_dir", str(tmp_path)])
    with pytest.raises(ValueError, match="baseline"):
        viewer.save_snapshot(args, snapshot("single"), None)
    assert list(tmp_path.iterdir()) == []


def test_save_key_uses_latest_snapshot_and_failure_does_not_stop_live_viewer(harness, monkeypatch, capsys):
    latest = snapshot("dual", sequence=9, counter=37)
    harness.inputs.extend([latest, None])
    harness.keys.extend([-1, ord("s"), ord("q")])
    calls = []

    def fail_save(args, saved_snapshot, baseline, *rates, **kwargs):
        calls.append((saved_snapshot, baseline.copy()))
        raise OSError("snapshot disk unavailable")

    monkeypatch.setattr(viewer, "save_snapshot", fail_save)
    args = viewer.parse_args([
        "--protocol", "dual", "--sensor", "right", "--baseline_frames", "1", "--display_hz", "0",
    ])
    assert viewer.run_viewer(args) == 0
    harness.assert_closed()
    assert len(calls) == 1
    assert calls[0][0] is latest
    np.testing.assert_array_equal(calls[0][1], latest.frame)
    captured = capsys.readouterr()
    assert "snapshot disk unavailable" in captured.out + captured.err


@pytest.mark.parametrize("protocol", ["single", "dual"])
def test_headless_operation_never_draws_and_keyboard_interrupt_cleans_up(harness, protocol):
    harness.inputs.extend([snapshot(protocol), None, KeyboardInterrupt()])
    assert viewer.main(["--protocol", protocol, "--no_display", "--display_hz", "0"]) == 0
    harness.assert_closed()
    assert harness.rendered == []
    assert not {"window", "imshow"}.intersection(harness.events)


@pytest.mark.parametrize("failure_stage", ["factory", "start", "read", "render"])
def test_errors_propagate_and_open_serial_is_always_closed(harness, monkeypatch, failure_stage):
    error = RuntimeError(f"{failure_stage} failed")
    if failure_stage == "factory":
        harness.factory_error = error
    elif failure_stage == "start":
        harness.start_error = error
    elif failure_stage == "read":
        # Cached/stale data must not hide an acquisition worker failure.
        harness.inputs.extend([snapshot("single"), None, error])
        harness.keys.extend([-1, -1, -1])
    else:
        harness.inputs.append(snapshot("single"))
        harness.keys.append(-1)

        def fail_render(*args, **kwargs):
            raise error

        monkeypatch.setattr(viewer, "render_tactile", fail_render)

    args = viewer.parse_args(["--protocol", "single", "--no_baseline", "--display_hz", "0"])
    with pytest.raises(RuntimeError, match=f"{failure_stage} failed"):
        viewer.run_viewer(args)
    assert harness.events.count("close") == 1
    if failure_stage != "factory":
        harness.assert_closed()
    else:
        assert "stop" not in harness.events


@pytest.mark.parametrize("error", [RuntimeError("worker failed"), cv2.error("GUI unavailable")])
def test_main_reports_runtime_errors_with_nonzero_status(harness, error, capsys):
    harness.inputs.append(error)
    harness.keys.append(-1)
    assert viewer.main(["--display_hz", "0"]) == 1
    harness.assert_closed()
    assert str(error) in capsys.readouterr().err


def test_main_reports_serial_open_failure_without_attempting_receiver(harness, capsys):
    harness.open_error = viewer.serial.SerialException("port unavailable")
    assert viewer.main([]) == 1
    assert "factory" not in harness.events
    assert "close" not in harness.events
    assert "port unavailable" in capsys.readouterr().err


def test_window_initialization_failure_stops_worker_and_closes_port(harness, monkeypatch):
    def fail_window(*args, **kwargs):
        raise cv2.error("window creation failed")

    monkeypatch.setattr(viewer.cv2, "namedWindow", fail_window)
    with pytest.raises(cv2.error, match="window creation failed"):
        viewer.run_viewer(viewer.parse_args([]))
    harness.assert_closed()
    assert "destroy" in harness.events


def test_failed_worker_shutdown_still_closes_port_and_window(harness):
    harness.keys.append(ord("q"))
    harness.stop_error = RuntimeError("worker shutdown failed")
    with pytest.raises(RuntimeError, match="worker shutdown failed"):
        viewer.run_viewer(viewer.parse_args([]))
    harness.assert_closed()
    assert "destroy" in harness.events


@pytest.mark.parametrize("protocol", ["single", "dual"])
def test_real_acquisition_continues_during_rendering_and_snapshot_saving(
    monkeypatch, tmp_path, protocol, scan_matrix,
):
    serial_port = TrackedSerial()
    receiver = acquisition.ContinuousReceiver.from_serial(serial_port, protocol=protocol)
    original_start = receiver.start
    produced = []

    def feed(counter):
        if protocol == "single":
            packet = make_single_packet(counter, scan_matrix[0])
        else:
            packet = make_dual_packet(counter, scan_matrix)
        serial_port.feed_and_wait(packet)
        produced.append(counter)

    def start_with_frame():
        original_start()
        serial_port.wait_until_reading()
        feed(1)

    receiver.start = start_with_frame
    monkeypatch.setattr(viewer.serial, "Serial", lambda *args, **kwargs: serial_port)
    monkeypatch.setattr(serial_port, "reset_output_buffer", lambda: None, raising=False)
    monkeypatch.setattr(viewer.ContinuousReceiver, "from_serial", lambda *args, **kwargs: receiver)
    monkeypatch.setattr(viewer.cv2, "namedWindow", lambda *args, **kwargs: None)
    monkeypatch.setattr(viewer.cv2, "resizeWindow", lambda *args: None)
    monkeypatch.setattr(viewer.cv2, "imshow", lambda *args, **kwargs: None)
    monkeypatch.setattr(viewer.cv2, "destroyAllWindows", lambda: None)
    keys = iter([-1, ord("s"), ord("q")])
    monkeypatch.setattr(viewer.cv2, "waitKey", lambda *args: next(keys))

    def rendering(frame, **kwargs):
        if produced == [1]:
            # Feed-and-wait cannot complete if rendering holds the receiver lock
            # or acquisition has been moved into the UI loop.
            feed(2)
            assert receiver.get_latest_frame().counter == 2
        return np.zeros((2, 2, 3), dtype=np.uint8)

    def saving(*args, **kwargs):
        feed(3)
        assert receiver.get_latest_frame().counter == 3
        assert receiver._thread.is_alive()
        assert receiver.mode == receiver.DISCARD
        assert receiver._frames == []
        return tmp_path

    monkeypatch.setattr(viewer, "render_tactile", rendering)
    monkeypatch.setattr(viewer, "save_snapshot", saving)
    args = viewer.parse_args([
        "--protocol", protocol, "--wire-format", "fixed",
        "--baseline_frames", "1", "--display_hz", "0",
    ])
    try:
        assert viewer.run_viewer(args) == 0
    finally:
        # Ensure a failing assertion never leaves this real worker running.
        receiver.stop()
    assert produced == [1, 2, 3]
    assert serial_port.close_calls == 1
    assert not receiver._thread.is_alive()
