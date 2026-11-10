"""Dual finite-capture integration tests using a real receiver worker thread."""

import threading

import numpy as np
import pytest

import tactile_reader as acquisition
from test_tactile_acquisition import (
    ControlledClock,
    ContinuousFakeSerial,
    make_packet as make_single_packet,
)
from test_tactile_dual_protocol import make_packet, scan_matrix
from test_tactile_reader_dual import expected_dual_matrix


class TrackedSerial(ContinuousFakeSerial):
    """Distinguish read cancellation from closing the caller-owned port."""

    def __init__(self):
        super().__init__()
        self.cancel_calls = 0
        self.close_calls = 0

    def cancel_read(self):
        self.cancel_calls += 1
        super().cancel_read()

    def close(self):
        self.close_calls += 1


@pytest.fixture
def running_receiver(monkeypatch, request):
    clock = ControlledClock()
    monkeypatch.setattr(acquisition.time, "perf_counter", clock)
    serial_port = TrackedSerial()
    if getattr(request, "param", "factory") == "injected":
        reader = acquisition.TactilePacketReader(serial_port, 12, 32, protocol="dual")
        receiver = acquisition.ContinuousReceiver(reader)
    else:
        receiver = acquisition.ContinuousReceiver.from_serial(serial_port, protocol="dual")
    try:
        receiver.start()
        serial_port.wait_until_reading()
        yield receiver, serial_port, clock
    finally:
        receiver.stop()
        assert not receiver._thread.is_alive()
        assert serial_port.close_calls == 0


def finish_capture(receiver, clock):
    clock.advance(1.0)
    return receiver.stop_recording()


def feed_pairs(serial_port, counters, scans):
    serial_port.feed_and_wait(b"".join(
        make_packet(counter, scan) for counter, scan in zip(counters, scans)
    ))


@pytest.mark.parametrize("options", [{}, {"protocol": "single"}])
def test_factory_preserves_single_default_and_does_not_start_or_own_port(monkeypatch, options):
    clock = ControlledClock()
    monkeypatch.setattr(acquisition.time, "perf_counter", clock)
    serial_port = TrackedSerial()

    def forbidden_serial_open(*args, **kwargs):
        raise AssertionError("Factory must use the supplied open serial object")

    monkeypatch.setattr(acquisition.serial, "Serial", forbidden_serial_open)
    receiver = acquisition.ContinuousReceiver.from_serial(serial_port, **options)
    try:
        assert receiver.reader.ser is serial_port
        assert receiver.reader.protocol == "single"
        assert receiver.reader.packet_size == 584
        assert receiver.mode == receiver.DISCARD
        assert not receiver._started
        assert not receiver._thread.is_alive()
        assert serial_port.reset_calls == serial_port.cancel_calls == serial_port.close_calls == 0
        receiver.start()
        serial_port.wait_until_reading()
        receiver.start_recording(10.0)
        serial_port.feed_and_wait(make_single_packet(100, np.full(384, 222, dtype=np.uint16)))
        frames, _, stats = finish_capture(receiver, clock)
        assert frames.shape == (1, 12, 32)
        assert frames.dtype == np.uint16
        np.testing.assert_array_equal(frames, np.full((1, 12, 32), 222))
        np.testing.assert_array_equal(stats["counters"], [100])
    finally:
        receiver.stop()
    assert not receiver._thread.is_alive()
    assert serial_port.close_calls == 0
    assert serial_port.reset_calls == 0


@pytest.mark.parametrize("flip_lr", [True, False])
def test_factory_forwards_dual_protocol_and_reader_options(flip_lr):
    serial_port = TrackedSerial()
    receiver = acquisition.ContinuousReceiver.from_serial(
        serial_port, protocol="dual", flip_lr=flip_lr, adc_max=3000,
    )
    assert receiver.reader.ser is serial_port
    assert receiver.reader.protocol == "dual"
    assert receiver.reader.packet_size == 1160
    assert receiver.reader.num_sensors == 2
    assert receiver.reader.flip_lr is flip_lr
    assert receiver.reader.adc_max == 3000
    assert not receiver._started
    assert serial_port.reset_calls == serial_port.cancel_calls == serial_port.close_calls == 0
    receiver.stop()
    assert serial_port.cancel_calls == 0


@pytest.mark.parametrize("options", [{"protocol": "auto"}, {"protocol": "dual", "crc_size": 0}])
def test_factory_uses_shared_protocol_validation(options):
    serial_port = TrackedSerial()
    with pytest.raises(ValueError):
        acquisition.ContinuousReceiver.from_serial(serial_port, **options)
    assert serial_port.reset_calls == serial_port.cancel_calls == serial_port.close_calls == 0


@pytest.mark.parametrize("running_receiver", ["factory", "injected"], indirect=True)
def test_recording_keeps_every_distinct_pair_while_caller_does_not_consume(
    running_receiver, scan_matrix,
):
    receiver, serial_port, clock = running_receiver
    scans = [scan_matrix + np.uint16(index) for index in range(128)]
    receiver.start_recording(10.0)
    # The caller never consumes frames between these separately drained bursts.
    feed_pairs(serial_port, range(100, 164), scans[:64])
    feed_pairs(serial_port, range(164, 228), scans[64:])
    frames, fps, stats = finish_capture(receiver, clock)
    assert frames.shape == (128, 2, 12, 32)
    assert frames.dtype == np.uint16
    assert frames.flags.c_contiguous
    assert stats["counters"].dtype == np.uint32
    np.testing.assert_array_equal(stats["counters"], np.arange(100, 228, dtype=np.uint32))
    for frame, scan in zip(frames, scans):
        np.testing.assert_array_equal(frame, expected_dual_matrix(scan))
    assert stats["counter_skips"] == stats["counter_discontinuities"] == 0
    assert stats["host_discarded_valid_frames"] == 0
    assert stats["counter_span_frames"] == 128
    assert stats["valid_frame_fraction"] == 1.0
    assert fps == 128.0  # Controlled host-clock interval, not a hardware rate.
    assert serial_port.reset_calls == 0


@pytest.mark.parametrize("split", [1, 4, 582, 1159])
def test_fragmented_pairs_survive_sync_counter_sensor_and_crc_splits(
    running_receiver, scan_matrix, split,
):
    receiver, serial_port, clock = running_receiver
    first = make_packet(100, scan_matrix)
    second_scan = scan_matrix + np.uint16(1)
    receiver.start_recording(10.0)
    serial_port.feed_and_wait(first[:split])
    assert receiver.reader.rxbuf == first[:split]
    serial_port.feed_and_wait(first[split:] + make_packet(101, second_scan))
    frames, _, stats = finish_capture(receiver, clock)
    np.testing.assert_array_equal(stats["counters"], [100, 101])
    assert frames.shape == (2, 2, 12, 32)
    np.testing.assert_array_equal(frames[0], expected_dual_matrix(scan_matrix))
    np.testing.assert_array_equal(frames[1], expected_dual_matrix(second_scan))
    assert stats["crc_errors"] == stats["format_errors"] == 0


def test_partial_pair_crossing_discard_to_record_boundary_is_preserved(
    running_receiver, scan_matrix,
):
    receiver, serial_port, clock = running_receiver
    packet = make_packet(200, scan_matrix)
    serial_port.feed_and_wait(packet[:583])
    assert receiver.reader.rxbuf == packet[:583]
    receiver.start_recording(10.0)
    assert receiver.reader.rxbuf == packet[:583]
    serial_port.feed_and_wait(packet[583:])
    frames, _, stats = finish_capture(receiver, clock)
    np.testing.assert_array_equal(stats["counters"], [200])
    np.testing.assert_array_equal(frames[0], expected_dual_matrix(scan_matrix))
    assert stats["pre_capture_frames_discarded"] == 0
    assert serial_port.reset_calls == 0


def test_discard_and_repeated_capture_windows_remain_separate(running_receiver, scan_matrix):
    receiver, serial_port, clock = running_receiver
    feed_pairs(serial_port, [90, 91], [scan_matrix] * 2)
    assert receiver.snapshot_stats()["valid_frames_discarded"] == 2
    receiver.start_recording(10.0, settling_frames_discarded=1)
    first_scan = scan_matrix + np.uint16(1)
    feed_pairs(serial_port, [100, 101], [first_scan] * 2)
    first, _, first_stats = finish_capture(receiver, clock)
    assert receiver.mode == receiver.DISCARD
    feed_pairs(serial_port, [102, 103], [scan_matrix] * 2)
    assert receiver.snapshot_stats()["valid_frames_discarded"] == 4

    receiver.start_recording(10.0)
    second_scan = scan_matrix + np.uint16(2)
    feed_pairs(serial_port, [200, 201], [second_scan] * 2)
    second, _, second_stats = finish_capture(receiver, clock)
    np.testing.assert_array_equal(first_stats["counters"], [100, 101])
    np.testing.assert_array_equal(second_stats["counters"], [200, 201])
    for frame in first:
        np.testing.assert_array_equal(frame, expected_dual_matrix(first_scan))
    for frame in second:
        np.testing.assert_array_equal(frame, expected_dual_matrix(second_scan))
    assert not np.shares_memory(first, second)
    assert first_stats["pre_capture_frames_discarded"] == 2
    assert first_stats["settling_frames_discarded"] == 1
    assert second_stats["pre_capture_frames_discarded"] == 4
    assert first_stats["counter_skips"] == second_stats["counter_skips"] == 0
    assert serial_port.reset_calls == 0


@pytest.mark.parametrize(
    "counters,missing,span",
    [([100, 101, 104, 105], 2, 6), ([0xFFFFFFFE, 0xFFFFFFFF, 0, 1], 0, 4)],
)
def test_gap_and_wrap_diagnostics_count_paired_packets(running_receiver, scan_matrix, counters, missing, span):
    receiver, serial_port, clock = running_receiver
    scans = [scan_matrix + np.uint16(index) for index in range(4)]
    receiver.start_recording(10.0)
    feed_pairs(serial_port, counters[:2], scans[:2])
    feed_pairs(serial_port, counters[2:], scans[2:])
    frames, _, stats = finish_capture(receiver, clock)
    np.testing.assert_array_equal(stats["counters"], np.asarray(counters, dtype=np.uint32))
    for frame, scan in zip(frames, scans):
        np.testing.assert_array_equal(frame, expected_dual_matrix(scan))
    assert stats["counter_skips"] == missing
    assert stats["counter_discontinuities"] == bool(missing)
    assert stats["counter_span_frames"] == span
    assert stats["valid_frame_fraction"] == 4 / span
    assert receiver.snapshot_stats()["lifetime_counter_skips"] == missing
    assert stats["host_discarded_valid_frames"] == 0


def test_crc_failures_recover_and_capture_stats_exclude_discard_errors(running_receiver, scan_matrix):
    receiver, serial_port, clock = running_receiver
    zero_scan = np.zeros((2, 32, 12), dtype=np.uint16)
    bad_before = bytearray(make_packet(90, zero_scan))
    bad_before[-1] ^= 1
    serial_port.feed_and_wait(bad_before + make_packet(91, zero_scan))
    assert receiver.snapshot_stats()["crc_errors"] == 1
    receiver.start_recording(10.0)
    bad_during = bytearray(make_packet(101, zero_scan))
    bad_during[-1] ^= 1
    later = scan_matrix + np.uint16(1)
    serial_port.feed_and_wait(make_packet(100, scan_matrix) + bad_during + make_packet(102, later))
    frames, _, stats = finish_capture(receiver, clock)
    np.testing.assert_array_equal(stats["counters"], [100, 102])
    np.testing.assert_array_equal(frames[0], expected_dual_matrix(scan_matrix))
    np.testing.assert_array_equal(frames[1], expected_dual_matrix(later))
    assert stats["crc_errors"] == 1
    assert stats["format_errors"] == 0
    assert stats["counter_skips"] == 1
    assert receiver.snapshot_stats()["crc_errors"] == 2


def test_exact_deadline_excludes_later_pairs_and_keeps_discarding(running_receiver, scan_matrix):
    receiver, serial_port, clock = running_receiver
    receiver.start_recording(1.0)
    clock.advance(0.5)
    feed_pairs(serial_port, [100, 101], [scan_matrix] * 2)
    clock.advance(0.5)
    feed_pairs(serial_port, [102, 103], [scan_matrix] * 2)
    frames, fps, stats = receiver.wait_for_recording()
    assert frames.shape == (2, 2, 12, 32)
    np.testing.assert_array_equal(stats["counters"], [100, 101])
    assert stats["host_capture_start"] == 100.0
    assert stats["host_capture_end"] == 101.0
    assert stats["actual_duration_s"] == 1.0
    assert fps == 2.0
    feed_pairs(serial_port, [104], [scan_matrix])
    assert receiver.snapshot_stats()["valid_frames_discarded"] == 3
    assert stats["host_discarded_valid_frames"] == 0


def test_predeadline_pair_receipts_are_kept_when_parsing_finishes_late(
    running_receiver, scan_matrix, monkeypatch,
):
    receiver, serial_port, clock = running_receiver
    receiver.start_recording(1.0)
    parsing_started = threading.Event()
    release_parser = threading.Event()
    original_parse = receiver.reader._parse_buffer
    pause_once = [True]
    producer_errors = []

    def paused_parse(*args, **kwargs):
        if pause_once[0] and len(receiver.reader.rxbuf) >= receiver.reader.packet_size:
            pause_once[0] = False
            parsing_started.set()
            if not release_parser.wait(2.0):
                raise AssertionError("Test did not release the predeadline parser")
        return original_parse(*args, **kwargs)

    def producer():
        try:
            feed_pairs(serial_port, [100, 101], [scan_matrix] * 2)
        except Exception as error:
            producer_errors.append(error)

    monkeypatch.setattr(receiver.reader, "_parse_buffer", paused_parse)
    thread = threading.Thread(target=producer)
    thread.start()
    try:
        assert parsing_started.wait(2.0)
        clock.advance(1.5)
        release_parser.set()
        thread.join(2.0)
        assert not thread.is_alive()
        assert producer_errors == []
        frames, _, stats = receiver.wait_for_recording()
    finally:
        release_parser.set()
        thread.join(2.0)
    assert frames.shape == (2, 2, 12, 32)
    np.testing.assert_array_equal(stats["counters"], [100, 101])
    assert stats["host_capture_end"] == 101.0
    assert stats["receiver_finalized_at"] == 101.5
    assert stats["capture_stop_lag_s"] == 0.5


def test_idle_timeouts_do_not_stop_recording_before_deadline(running_receiver, scan_matrix):
    receiver, serial_port, clock = running_receiver
    receiver.start_recording(10.0)
    with serial_port.condition:
        initial_idle_reads = serial_port.idle_reads
        assert serial_port.condition.wait_for(
            lambda: serial_port.idle_reads >= initial_idle_reads + 2, timeout=2.0,
        )
    assert receiver.mode == receiver.RECORD
    feed_pairs(serial_port, [100], [scan_matrix])
    frames, _, stats = finish_capture(receiver, clock)
    assert frames.shape == (1, 2, 12, 32)
    assert stats["timeouts"] >= 1


@pytest.mark.parametrize("failure_site", ["serial", "parser"])
def test_worker_exceptions_propagate_and_shutdown_joins(
    running_receiver, scan_matrix, monkeypatch, failure_site,
):
    receiver, serial_port, _ = running_receiver
    receiver.start_recording(10.0)
    feed_pairs(serial_port, [100, 101], [scan_matrix] * 2)
    failure_seen = threading.Event()
    failure = (acquisition.serial.SerialException("Synthetic dual USB disconnect")
               if failure_site == "serial" else RuntimeError("Synthetic dual parser failure"))

    def fail(*args, **kwargs):
        failure_seen.set()
        raise failure

    if failure_site == "serial":
        monkeypatch.setattr(serial_port, "read", fail)
    else:
        monkeypatch.setattr(receiver.reader, "_parse_buffer", fail)
    assert failure_seen.wait(2.0)
    with pytest.raises(RuntimeError, match="Serial receiver failed") as raised:
        receiver.wait_for_recording()
    assert raised.value.__cause__ is failure
    receiver.stop()
    assert not receiver._thread.is_alive()
    assert receiver.mode == receiver.DISCARD
    assert serial_port.close_calls == serial_port.reset_calls == 0


def test_clean_idle_shutdown_cancels_read_and_joins_without_closing_port(running_receiver):
    receiver, serial_port, _ = running_receiver
    assert receiver._thread.is_alive()
    receiver.stop()
    assert not receiver._thread.is_alive()
    assert serial_port.cancel_calls == 1
    assert serial_port.close_calls == serial_port.reset_calls == 0
    # Repeated shutdown remains safe and does not touch port ownership.
    receiver.stop()
    assert serial_port.cancel_calls == 1
