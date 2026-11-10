"""Latest snapshots from the existing single serial-owner receiver thread."""

import threading
import weakref

import numpy as np
import pytest

import tactile_reader as acquisition
from test_tactile_acquisition import ControlledClock, make_packet as make_single_packet
from test_tactile_dual_protocol import make_packet as make_dual_packet, scan_matrix
from test_tactile_reader_dual import expected_dual_matrix
from test_tactile_receiver_dual import TrackedSerial


class LiveInput:
    """Independent packet inputs and synchronized access to a running receiver."""

    def __init__(self, protocol, scan, clock):
        self.protocol = protocol
        self.scan = scan
        self.clock = clock
        self.serial = TrackedSerial()
        self.receiver = acquisition.ContinuousReceiver.from_serial(
            self.serial, protocol=protocol,
        )

    def packet(self, counter, offset=0):
        scan = self.scan + np.uint16(offset)
        if self.protocol == "single":
            return make_single_packet(counter, scan[0])
        return make_dual_packet(counter, scan)

    def expected(self, offset=0):
        expected = expected_dual_matrix(self.scan + np.uint16(offset))
        return expected[0] if self.protocol == "single" else expected

    def feed(self, *counter_offsets):
        self.serial.feed_and_wait(b"".join(
            self.packet(counter, offset) for counter, offset in counter_offsets
        ))


@pytest.fixture(params=["single", "dual"])
def live_input(request, monkeypatch, scan_matrix):
    clock = ControlledClock()
    monkeypatch.setattr(acquisition.time, "perf_counter", clock)
    live = LiveInput(request.param, scan_matrix, clock)
    try:
        live.receiver.start()
        live.serial.wait_until_reading()
        yield live
    finally:
        live.receiver.stop()
        assert not live.receiver._thread.is_alive()
        assert live.serial.close_calls == 0


def test_snapshot_before_first_frame_and_repeated_copies(live_input):
    live = live_input
    assert live.receiver.mode == live.receiver.DISCARD
    assert live.receiver.get_latest_frame() is None
    live.clock.advance(0.25)
    live.feed((0x12345678, 1))

    first = live.receiver.get_latest_frame()
    assert isinstance(first, acquisition.LatestFrame)
    assert isinstance(first.counter, np.uint32)
    assert first.counter == 0x12345678
    assert first.sequence == 1
    assert first.host_received_at == 100.25
    assert first.frame.dtype == np.uint16
    assert first.frame.flags.c_contiguous
    assert first.frame.flags.writeable
    np.testing.assert_array_equal(first.frame, live.expected(1))
    assert first.frame.shape == ((12, 32) if live.protocol == "single" else (2, 12, 32))
    with pytest.raises(AttributeError):
        first.counter = np.uint32(0)

    second = live.receiver.get_latest_frame()
    assert second is not first
    assert second.sequence == first.sequence
    assert second.counter == first.counter
    assert second.host_received_at == first.host_received_at
    assert not np.shares_memory(first.frame, second.frame)
    first.frame.fill(4095)
    np.testing.assert_array_equal(second.frame, live.expected(1))
    third = live.receiver.get_latest_frame()
    np.testing.assert_array_equal(third.frame, live.expected(1))
    assert live.receiver.get_latest_frame(after_sequence=third.sequence) is None
    assert live.receiver.get_latest_frame(after_sequence=third.sequence + 1) is None


def test_freshness_sequence_survives_counter_wrap_and_duplicate(live_input):
    live = live_input
    live.feed((0xFFFFFFFE, 0), (0xFFFFFFFF, 1), (0, 2))
    latest = live.receiver.get_latest_frame()
    assert latest.sequence == 3
    assert latest.counter == 0
    np.testing.assert_array_equal(latest.frame, live.expected(2))
    assert live.receiver.get_latest_frame(after_sequence=latest.sequence) is None

    # Another valid packet is fresh even when the MCU counter and host clock match.
    live.feed((0, 3))
    duplicate = live.receiver.get_latest_frame(after_sequence=latest.sequence)
    assert duplicate.sequence == 4
    assert duplicate.counter == latest.counter
    assert duplicate.host_received_at == latest.host_received_at
    np.testing.assert_array_equal(duplicate.frame, live.expected(3))


def test_partial_corrupt_and_idle_reads_do_not_refresh_latest(live_input):
    live = live_input
    live.feed((10, 0))
    original = live.receiver.get_latest_frame()
    live.clock.advance(0.5)

    bad = bytearray(live.packet(11, 1))
    bad[-1] ^= 1
    live.serial.feed_and_wait(bad)
    assert live.receiver.snapshot_stats()["crc_errors"] >= 1
    assert live.receiver.get_latest_frame(after_sequence=original.sequence) is None

    next_packet = live.packet(12, 2)
    live.serial.feed_and_wait(next_packet[:4])
    assert live.receiver.get_latest_frame(after_sequence=original.sequence) is None
    with live.serial.condition:
        initial_idle_reads = live.serial.idle_reads
        assert live.serial.condition.wait_for(
            lambda: live.serial.idle_reads >= initial_idle_reads + 2, timeout=2.0,
        )
    stale = live.receiver.get_latest_frame()
    assert stale.sequence == original.sequence
    assert stale.counter == original.counter
    assert stale.host_received_at == original.host_received_at
    assert live.clock.now - stale.host_received_at == 0.5
    np.testing.assert_array_equal(stale.frame, live.expected())

    live.serial.feed_and_wait(next_packet[4:])
    latest = live.receiver.get_latest_frame(after_sequence=original.sequence)
    assert latest.counter == 12
    assert latest.sequence == 2
    assert latest.host_received_at == 100.5
    np.testing.assert_array_equal(latest.frame, live.expected(2))


def test_discard_retains_only_bounded_frame_references(live_input, monkeypatch):
    live = live_input
    references = []
    original_convert = live.receiver.reader._values_to_matrix

    def observe_frame(values):
        frame = original_convert(values)
        references.append(weakref.ref(frame))
        return frame

    monkeypatch.setattr(live.receiver.reader, "_values_to_matrix", observe_frame)
    for index in range(48):
        live.feed((index, index))
        assert live.receiver._frames == []
        assert live.receiver._counters == []
        assert len(live.receiver.reader._read_receipts) <= len(live.receiver.reader.rxbuf)
        # Any worker-local batch reference is bounded too; no frame history grows.
        assert sum(reference() is not None for reference in references) <= 2
    assert all(reference() is None for reference in references[:-2])
    assert live.receiver.snapshot_stats()["valid_frames_discarded"] == 48
    latest = live.receiver.get_latest_frame()
    assert latest.sequence == 48
    np.testing.assert_array_equal(latest.frame, live.expected(47))


class BlockingCopyArray(np.ndarray):
    """Pause only caller copying, exposing accidental producer copies/lock holds."""

    def __array_finalize__(self, source):
        if source is not None:
            self.copy_entered = getattr(source, "copy_entered", None)
            self.release_copy = getattr(source, "release_copy", None)

    def copy(self, order="C"):
        self.copy_entered.set()
        if not self.release_copy.wait(2.0):
            raise AssertionError("Test did not release the snapshot copy")
        return super().copy(order)


def test_snapshot_copy_is_consistent_while_worker_publishes_new_frame(live_input, monkeypatch):
    live = live_input
    copy_entered = threading.Event()
    release_copy = threading.Event()
    original_convert = live.receiver.reader._values_to_matrix
    wrap_once = [True]

    def wrap_first_frame(values):
        frame = original_convert(values)
        if wrap_once[0]:
            wrap_once[0] = False
            frame = frame.view(BlockingCopyArray)
            frame.copy_entered = copy_entered
            frame.release_copy = release_copy
        return frame

    monkeypatch.setattr(live.receiver.reader, "_values_to_matrix", wrap_first_frame)
    live.feed((100, 1))
    # Publishing retains the decoded frame, without a producer-side array copy.
    assert not copy_entered.is_set()
    snapshots, errors = [], []

    def read_snapshot():
        try:
            snapshots.append(live.receiver.get_latest_frame())
        except Exception as error:
            errors.append(error)

    consumer = threading.Thread(target=read_snapshot)
    consumer.start()
    try:
        assert copy_entered.wait(2.0)
        live.clock.advance(0.25)
        # The drain barrier can complete only if copying releases the receiver lock.
        live.feed((101, 2))
        release_copy.set()
        consumer.join(2.0)
        assert not consumer.is_alive()
        assert errors == []
        assert len(snapshots) == 1
    finally:
        release_copy.set()
        consumer.join(2.0)

    old = snapshots[0]
    assert old.counter == 100
    assert old.sequence == 1
    assert old.host_received_at == 100.0
    assert old.frame.flags.writeable
    np.testing.assert_array_equal(old.frame, live.expected(1))
    new = live.receiver.get_latest_frame(after_sequence=old.sequence)
    assert new.counter == 101
    assert new.sequence == 2
    assert new.host_received_at == 100.25
    np.testing.assert_array_equal(new.frame, live.expected(2))


def test_receipt_timestamp_precedes_delayed_parsing(live_input, monkeypatch):
    live = live_input
    live.clock.advance(0.25)
    parsing_started = threading.Event()
    release_parser = threading.Event()
    original_parse = live.receiver.reader._parse_buffer
    pause_once = [True]
    errors = []

    def paused_parse(*args, **kwargs):
        if pause_once[0] and len(live.receiver.reader.rxbuf) >= live.receiver.reader.packet_size:
            pause_once[0] = False
            parsing_started.set()
            if not release_parser.wait(2.0):
                raise AssertionError("Test did not release delayed parsing")
        return original_parse(*args, **kwargs)

    def produce():
        try:
            live.feed((200, 1))
        except Exception as error:
            errors.append(error)

    monkeypatch.setattr(live.receiver.reader, "_parse_buffer", paused_parse)
    producer = threading.Thread(target=produce)
    producer.start()
    try:
        assert parsing_started.wait(2.0)
        assert live.receiver.get_latest_frame() is None
        live.clock.advance(1.25)
        release_parser.set()
        producer.join(2.0)
        assert not producer.is_alive()
        assert errors == []
    finally:
        release_parser.set()
        producer.join(2.0)
    latest = live.receiver.get_latest_frame()
    assert latest.counter == 200
    assert latest.host_received_at == 100.25
    assert live.clock.now == 101.5
    np.testing.assert_array_equal(latest.frame, live.expected(1))


@pytest.mark.parametrize("protocol", ["single", "dual"])
def test_prebuffered_packet_keeps_data_receipt_time_after_idle_reads(
    protocol, monkeypatch, scan_matrix,
):
    clock = ControlledClock()
    monkeypatch.setattr(acquisition.time, "perf_counter", clock)
    live = LiveInput(protocol, scan_matrix, clock)
    # An injected reader may already hold a complete packet before startup.
    with live.serial.condition:
        live.serial.data.extend(live.packet(400, 1))
    live.receiver.reader._read_more()
    assert live.receiver.reader.last_data_read_completed_at == 100.0
    clock.advance(5.0)
    with pytest.raises(acquisition.FrameTimeoutError):
        live.receiver.reader._read_more()
    assert live.receiver.reader.last_read_completed_at == 105.0
    assert live.receiver.reader.last_data_read_completed_at == 100.0

    initial_idle_reads = live.serial.idle_reads
    try:
        live.receiver.start()
        # The first idle read precedes parsing the prebuffered packet; the
        # second proves that parsing and snapshot publication have completed.
        with live.serial.condition:
            assert live.serial.condition.wait_for(
                lambda: live.serial.idle_reads >= initial_idle_reads + 2,
                timeout=2.0,
            )
        latest = live.receiver.get_latest_frame()
        assert latest.counter == 400
        assert latest.sequence == 1
        assert latest.host_received_at == 100.0
        assert clock.now - latest.host_received_at == 5.0
        np.testing.assert_array_equal(latest.frame, live.expected(1))
        assert live.receiver.reader.last_read_completed_at == 105.0
        assert live.receiver.get_latest_frame(after_sequence=latest.sequence) is None
    finally:
        live.receiver.stop()
        assert not live.receiver._thread.is_alive()
    assert live.serial.close_calls == 0


@pytest.mark.parametrize("protocol", ["single", "dual"])
@pytest.mark.parametrize("suffix_kind", ["garbage", "partial-next"])
def test_prebuffered_packet_keeps_receipt_time_when_newer_bytes_are_appended(
    protocol, suffix_kind, monkeypatch, scan_matrix,
):
    clock = ControlledClock()
    monkeypatch.setattr(acquisition.time, "perf_counter", clock)
    live = LiveInput(protocol, scan_matrix, clock)
    next_packet = live.packet(401, 2)
    suffix = b"garbage" if suffix_kind == "garbage" else next_packet[:4]
    with live.serial.condition:
        live.serial.data.extend(live.packet(400, 1))
    live.receiver.reader._read_more()
    clock.advance(5.0)
    with live.serial.condition:
        live.serial.data.extend(suffix)

    initial_idle_reads = live.serial.idle_reads
    try:
        live.receiver.start()
        with live.serial.condition:
            assert live.serial.condition.wait_for(
                lambda: live.serial.idle_reads >= initial_idle_reads + 2,
                timeout=2.0,
            )
        latest = live.receiver.get_latest_frame()
        assert latest.counter == 400
        assert latest.sequence == 1
        assert latest.host_received_at == 100.0
        np.testing.assert_array_equal(latest.frame, live.expected(1))
        assert live.receiver.reader.last_data_read_completed_at == 105.0
        assert len(live.receiver.reader._read_receipts) <= len(live.receiver.reader.rxbuf)

        clock.advance(5.0)
        remaining = next_packet if suffix_kind == "garbage" else next_packet[4:]
        live.serial.feed_and_wait(remaining)
        completed = live.receiver.get_latest_frame(after_sequence=latest.sequence)
        assert completed.counter == 401
        assert completed.sequence == 2
        assert completed.host_received_at == 110.0
        np.testing.assert_array_equal(completed.frame, live.expected(2))
        assert live.receiver.reader.rxbuf == b""
        assert not live.receiver.reader._read_receipts
    finally:
        live.receiver.stop()
        assert not live.receiver._thread.is_alive()


@pytest.mark.parametrize("protocol", ["single", "dual"])
def test_read_frame_preserves_each_buffered_packet_receipt_time(
    protocol, monkeypatch, scan_matrix,
):
    clock = ControlledClock()
    monkeypatch.setattr(acquisition.time, "perf_counter", clock)
    live = LiveInput(protocol, scan_matrix, clock)
    reader = live.receiver.reader
    later_packet = live.packet(402, 3)
    try:
        with live.serial.condition:
            live.serial.data.extend(live.packet(400, 1) + live.packet(401, 2))
        reader._read_more()
        clock.advance(5.0)
        with live.serial.condition:
            live.serial.data.extend(later_packet[:4])
        reader._read_more()
        assert reader.last_data_read_completed_at == 105.0

        for counter, offset in [(400, 1), (401, 2)]:
            frame, actual_counter = reader.read_frame()
            assert actual_counter == counter
            np.testing.assert_array_equal(frame, live.expected(offset))
            assert reader.last_frame_received_at == 100.0
            assert len(reader._read_receipts) <= len(reader.rxbuf)

        clock.advance(5.0)
        with live.serial.condition:
            live.serial.data.extend(later_packet[4:])
        frame, counter = reader.read_frame()
        assert counter == 402
        np.testing.assert_array_equal(frame, live.expected(3))
        assert reader.last_frame_received_at == 110.0
        assert reader.rxbuf == b""
        assert not reader._read_receipts
    finally:
        live.receiver.stop()


@pytest.mark.parametrize("protocol", ["single", "dual"])
def test_directly_injected_bytes_have_unknown_receipt_time(
    protocol, monkeypatch, scan_matrix,
):
    clock = ControlledClock()
    monkeypatch.setattr(acquisition.time, "perf_counter", clock)
    live = LiveInput(protocol, scan_matrix, clock)
    reader = live.receiver.reader
    try:
        reader.rxbuf.extend(live.packet(400, 1))
        clock.advance(5.0)
        with live.serial.condition:
            live.serial.data.extend(live.packet(401, 2)[:4])
        reader._read_more()
        frame, counter = reader.read_frame()
        assert counter == 400
        np.testing.assert_array_equal(frame, live.expected(1))
        assert reader.last_frame_received_at == 0.0
        assert len(reader._read_receipts) <= len(reader.rxbuf)
    finally:
        live.receiver.stop()


def test_snapshots_do_not_change_finite_recording_or_its_arrays(live_input):
    live = live_input
    live.feed((90, 0))
    before_recording = live.receiver.get_latest_frame()
    live.receiver.start_recording(10.0)
    live.feed((100, 1), (101, 2), (102, 3))
    during = live.receiver.get_latest_frame(after_sequence=before_recording.sequence)
    assert during.counter == 102
    assert during.sequence == 4
    during.frame.fill(4095)
    live.feed((103, 4))
    live.clock.advance(1.0)
    frames, _, stats = live.receiver.stop_recording()
    assert frames.shape == ((4, 12, 32) if live.protocol == "single" else (4, 2, 12, 32))
    assert frames.dtype == np.uint16
    np.testing.assert_array_equal(stats["counters"], [100, 101, 102, 103])
    assert stats["counter_skips"] == stats["host_discarded_valid_frames"] == 0
    for index, frame in enumerate(frames):
        np.testing.assert_array_equal(frame, live.expected(index + 1))
    captured = frames.copy()

    assert live.receiver.mode == live.receiver.DISCARD
    live.feed((104, 5))
    after = live.receiver.get_latest_frame(after_sequence=during.sequence)
    assert after.counter == 104
    assert after.sequence == 6
    after.frame.fill(0)
    np.testing.assert_array_equal(frames, captured)
    np.testing.assert_array_equal(live.receiver.get_latest_frame().frame, live.expected(5))


def test_latest_continues_updating_beyond_recording_deadline(live_input):
    live = live_input
    live.receiver.start_recording(1.0)
    live.clock.advance(0.25)
    live.feed((100, 1))
    first = live.receiver.get_latest_frame()
    live.clock.advance(0.75)
    live.feed((101, 2))
    frames, _, stats = live.receiver.wait_for_recording()
    assert len(frames) == 1
    np.testing.assert_array_equal(stats["counters"], [100])
    np.testing.assert_array_equal(frames[0], live.expected(1))
    assert stats["host_capture_end"] == 101.0
    latest = live.receiver.get_latest_frame(after_sequence=first.sequence)
    assert latest.counter == 101
    assert latest.sequence == 2
    assert latest.host_received_at == 101.0
    np.testing.assert_array_equal(latest.frame, live.expected(2))


@pytest.mark.parametrize("failure_site", ["serial", "parser"])
def test_snapshot_getter_propagates_worker_failures_before_stale_check(
    live_input, monkeypatch, failure_site,
):
    live = live_input
    live.feed((100, 0))
    before = live.receiver.get_latest_frame()
    failure_seen = threading.Event()
    failure = (acquisition.serial.SerialException("Synthetic latest-frame USB failure")
               if failure_site == "serial" else RuntimeError("Synthetic latest-frame parser failure"))

    def fail(*args, **kwargs):
        failure_seen.set()
        raise failure

    if failure_site == "serial":
        monkeypatch.setattr(live.serial, "read", fail)
    else:
        monkeypatch.setattr(live.receiver.reader, "_parse_buffer", fail)
    assert failure_seen.wait(2.0)
    # The cause is stored after the failing operation; wait for worker termination.
    live.receiver._thread.join(2.0)
    assert not live.receiver._thread.is_alive()
    with pytest.raises(RuntimeError, match="Serial receiver failed") as raised:
        live.receiver.get_latest_frame(after_sequence=before.sequence)
    assert raised.value.__cause__ is failure


@pytest.mark.parametrize("protocol", ["single", "dual"])
def test_snapshot_getter_rejects_unstarted_and_stopped_receiver(protocol):
    serial_port = TrackedSerial()
    receiver = acquisition.ContinuousReceiver.from_serial(serial_port, protocol=protocol)
    try:
        with pytest.raises(RuntimeError, match="Serial receiver is not running"):
            receiver.get_latest_frame()
        receiver.start()
        serial_port.wait_until_reading()
        assert receiver.get_latest_frame() is None
        receiver.stop()
        assert not receiver._thread.is_alive()
        assert serial_port.cancel_calls == 1
        with pytest.raises(RuntimeError, match="Serial receiver is not running"):
            receiver.get_latest_frame()
    finally:
        receiver.stop()
    assert serial_port.close_calls == 0
