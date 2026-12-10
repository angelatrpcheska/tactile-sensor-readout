"""Independent wire vectors and acquisition tests for the nine-byte delta4 format."""

import struct

import numpy as np
import pytest

import tactile_reader as acquisition
from tactile_reader import FrameTimeoutError, TactilePacketReader
from test_tactile_acquisition import ControlledClock, ContinuousFakeSerial
from test_tactile_dual_protocol import crc_reference, make_packet as fixed_packet
from test_tactile_reader_dual import FakeSerial, expected_dual_matrix


def packet(mode, counter, payload):
    body = struct.pack("<BIH", mode, counter, len(payload)) + payload
    return b"\xAA\x55" + body + crc_reference(body).to_bytes(2, "little")


def full(counter, scan):
    return packet(0, counter, fixed_packet(counter, scan)[6:-2])


def pack_nibbles(codes):
    codes = list(codes)
    if len(codes) % 2:
        codes.append(0)
    return bytes((a << 4) | b for a, b in zip(codes[::2], codes[1::2]))


def delta(counter, previous, current):
    codes = []
    for before, after in zip(previous.flat, current.flat):
        difference = int(after) - int(before)
        if -7 <= difference <= 7:
            codes.append(difference % 16)
        else:
            value = int(after)
            codes.extend((8, value >> 8, (value >> 4) % 16, value % 16))
    return packet(1, counter, pack_nibbles(codes))


def reader(data=b"", **options):
    return TactilePacketReader(
        FakeSerial(data), 12, 32, protocol="dual", wire_format="delta4", **options,
    )


@pytest.fixture
def scan():
    return np.arange(768, dtype=np.uint16).reshape(2, 32, 12) + 1000


def drain(r, data):
    r.ser.feed(data)
    return r.read_available_frames()


def test_explicit_configuration_and_legacy_defaults():
    r = reader()
    assert (r.header_size, r.payload_size) == (9, 1152)
    assert (r.min_packet_size, r.max_packet_size, r.packet_size) == (395, 1163, 1163)
    assert r.num_sensors == 2 and r.num_values == 768
    assert TactilePacketReader(FakeSerial(), 12, 32).packet_size == 584
    assert TactilePacketReader(FakeSerial(), 12, 32, protocol="dual").packet_size == 1160


@pytest.mark.parametrize("options", [
    {"protocol": "single"}, {"wire_format": "auto"}, {"header_size": 6},
    {"crc_size": 0}, {"payload_format": "uint16"}, {"order": "row-major"},
    {"rows": 11},
])
def test_incompatible_settings_are_rejected(options):
    settings = dict(rows=12, cols=32, protocol="dual", wire_format="delta4")
    settings.update(options)
    with pytest.raises(ValueError):
        TactilePacketReader(FakeSerial(), **settings)


@pytest.mark.parametrize("flip", [True, False])
def test_exact_full_header_packing_and_orientation(scan, flip):
    scan[0, 0, :2] = (0xABC, 0x123)
    encoded = full(0x12345678, scan)
    assert encoded[:12] == bytes.fromhex("aa 55 00 78 56 34 12 80 04 bc 3a 12")
    assert len(encoded) == 1163
    r = reader(encoded, flip_lr=flip)
    frames, counters = r.read_available_frames()
    assert counters == [0x12345678]
    np.testing.assert_array_equal(frames[0], expected_dual_matrix(scan, flip))
    assert frames[0].dtype == np.uint16 and frames[0].flags.c_contiguous


def test_handwritten_signed_and_escape_wire_vector():
    base = np.full((2, 32, 12), 2500, dtype=np.uint16)
    target = base.copy()
    target.flat[:3] = (2503, 2100, 2499)
    # +3 -> 3; -400 -> 8, 8, 3, 4; -1 -> F. Remaining samples: zero.
    payload = bytes.fromhex("38 83 4f") + bytes(383)
    r = reader(full(0, base) + packet(1, 1, payload))
    frames, counters = r.read_available_frames()
    assert counters == [0, 1]
    np.testing.assert_array_equal(frames[-1], expected_dual_matrix(target))
    assert r.full_frames == r.delta_frames == 1
    assert r.packet_bytes == 1163 + 397


def test_every_signed_code_and_absolute_extremes(scan):
    target = scan.copy()
    target.flat[:15] = scan.ravel()[:15].astype(np.int32) + np.arange(-7, 8)
    target.flat[20:23] = (0, 4095, 0x888)
    r = reader(full(0, scan) + delta(1, scan, target))
    frames, counters = r.read_available_frames()
    assert counters == [0, 1]
    np.testing.assert_array_equal(frames[-1], expected_dual_matrix(target))


@pytest.mark.parametrize("kind", ["full", "plain_delta", "escaped_delta"])
def test_every_two_read_split(scan, kind):
    changed = scan + 1
    if kind == "escaped_delta":
        changed.flat[383] = 0x888
    encoded = full(30, changed) if kind == "full" else delta(31, scan, changed)
    for split in range(1, len(encoded)):
        r = reader()
        if kind != "full":
            drain(r, full(30, scan))
        frames, counters = drain(r, encoded[:split])
        assert frames == counters == [], split
        assert r.rxbuf == encoded[:split], split
        frames, counters = drain(r, encoded[split:])
        assert counters == [30 if kind == "full" else 31], split
        np.testing.assert_array_equal(frames[0], expected_dual_matrix(changed))
        assert not r.rxbuf


@pytest.mark.parametrize("chunk", [1, 3, 64, 583])
def test_small_chunks_garbage_embedded_sync_and_concatenated_packets(scan, chunk):
    scan[0, 0, :2] = (0x5AA, 0x005)  # AA55 in full payload.
    scans = [scan, scan + 1, scan + 2, scan + 3]
    stream = b"\x00\xAA\x00\x55\xAA" + full(0, scans[0])
    stream += delta(1, scans[0], scans[1]) + full(2, scans[2])
    stream += delta(3, scans[2], scans[3])
    r = reader()
    seen = []
    for start in range(0, len(stream), chunk):
        frames, counters = drain(r, stream[start:start + chunk])
        for frame, counter in zip(frames, counters):
            np.testing.assert_array_equal(frame, expected_dual_matrix(scans[counter]))
        seen.extend(counters)
    assert seen == [0, 1, 2, 3]
    assert r.crc_errors == r.format_errors == r.reference_misses == 0


def test_crc_failure_breaks_chain_and_full_frame_recovers(scan):
    scans = [scan + i for i in range(5)]
    bad = bytearray(delta(1, scans[0], scans[1]))
    bad[3] ^= 1  # Counter is included in CRC.
    r = reader(full(0, scans[0]) + bad + delta(2, scans[1], scans[2])
               + full(3, scans[3]) + delta(4, scans[3], scans[4]))
    frames, counters = r.read_available_frames()
    assert counters == [0, 3, 4]
    assert r.crc_errors >= 1 and r.reference_misses == 1
    np.testing.assert_array_equal(frames[-1], expected_dual_matrix(scans[4]))


def test_starting_midstream_waits_for_full_frame(scan):
    r = reader(delta(41, scan, scan + 1) + full(100, scan + 2)
               + delta(101, scan + 2, scan + 3))
    frames, counters = r.read_available_frames()
    assert counters == [100, 101] and r.reference_misses == 1
    np.testing.assert_array_equal(frames[-1], expected_dual_matrix(scan + 3))


def test_wraparound_and_reboot_full_frames(scan):
    r = reader(full(0xFFFFFFFF, scan) + delta(0, scan, scan + 1)
               + full(0, scan + 2) + delta(1, scan + 2, scan + 3))
    frames, counters = r.read_available_frames()
    assert counters == [0xFFFFFFFF, 0, 0, 1]
    assert r.reference_misses == 0
    np.testing.assert_array_equal(frames[-1], expected_dual_matrix(scan + 3))


@pytest.mark.parametrize("counter", [9, 10, 12])
def test_out_of_order_duplicate_and_missing_counter_require_recovery(scan, counter):
    r = reader(full(10, scan) + delta(counter, scan, scan + 1)
               + delta(13, scan + 1, scan + 2) + full(14, scan + 3))
    _, counters = r.read_available_frames()
    assert counters == [10, 14] and r.reference_misses == 2


@pytest.mark.parametrize("mode,size", [(2, 0), (0, 0), (0, 1151), (0, 65535),
                                       (1, 383), (1, 1152), (1, 65535)])
def test_bad_header_is_rejected_without_waiting_for_claimed_length(scan, mode, size):
    bad_header = b"\xAA\x55" + struct.pack("<BIH", mode, 0, size)
    r = reader(bad_header + full(10, scan))
    frames, counters = r.read_available_frames()
    assert counters == [10] and r.format_errors >= 1
    np.testing.assert_array_equal(frames[0], expected_dual_matrix(scan))


@pytest.mark.parametrize("kind", ["truncated_escape", "padding", "extra_bytes"])
def test_malformed_delta_does_not_commit_partial_reference(scan, kind):
    if kind == "truncated_escape":
        payload = b"\x80" + bytes(383)
    else:
        payload = bytearray(pack_nibbles([8, 0xA, 0xB, 0xC] + [0] * 767))
        if kind == "padding":
            payload[-1] |= 1
        else:
            payload.extend(b"\x00")
    r = reader(full(0, scan) + packet(1, 1, payload)
               + delta(2, scan, scan + 1) + full(3, scan + 2))
    _, counters = r.read_available_frames()
    assert counters == [0, 3]
    assert r.format_errors == r.reference_misses == 1


@pytest.mark.parametrize("base,code", [(0, 15), (4095, 1)])
def test_signed_reconstruction_rejects_adc_underflow_and_overflow(base, code):
    scan = np.full((2, 32, 12), base, dtype=np.uint16)
    r = reader(full(0, scan) + packet(1, 1, pack_nibbles([code] + [0] * 767)))
    _, counters = r.read_available_frames()
    assert counters == [0] and r.format_errors == 1


def test_caller_cannot_mutate_reference_and_max_frames_preserves_chain(scan):
    r = reader(full(0, scan) + delta(1, scan, scan + 1) + delta(2, scan + 1, scan + 2))
    r._read_more()
    frames, counters = r._parse_buffer(max_frames=1)
    assert counters == [0]
    frames[0][:] = 0
    frames, counters = r._parse_buffer(max_frames=1)
    assert counters == [1]
    np.testing.assert_array_equal(frames[0], expected_dual_matrix(scan + 1))
    frames, counters = r._parse_buffer()
    assert counters == [2] and not r.rxbuf


def test_complete_small_delta_is_parsed_after_serial_timeout(scan):
    r = reader(full(0, scan))
    r.read_available_frames()
    r.rxbuf.extend(delta(1, scan, scan + 1))
    frames, counters = r.read_available_frames()
    assert counters == [1]
    np.testing.assert_array_equal(frames[0], expected_dual_matrix(scan + 1))
    with pytest.raises(FrameTimeoutError):
        r.read_available_frames()


def test_latest_receipt_tracks_decoded_frame_not_later_skipped_packet(monkeypatch, scan):
    clock = ControlledClock()
    monkeypatch.setattr(acquisition.time, "perf_counter", clock)
    r = reader(full(0, scan))
    r._read_more()
    clock.advance(1.0)
    r.ser.feed(delta(2, scan, scan + 1))
    r._read_more()
    _, counters = r._parse_buffer()
    assert counters == [0] and r.last_frame_received_at == 100.0
    assert not r._read_receipts


def test_receiver_decodes_every_delta_across_preview_and_record_boundaries(monkeypatch, scan):
    clock = ControlledClock()
    monkeypatch.setattr(acquisition.time, "perf_counter", clock)
    port = ContinuousFakeSerial()
    receiver = acquisition.ContinuousReceiver.from_serial(
        port, protocol="dual", wire_format="delta4",
    )
    try:
        receiver.start()
        port.wait_until_reading()
        port.feed_and_wait(full(0, scan) + delta(1, scan, scan + 1))
        assert receiver.get_latest_frame().counter == 1
        assert receiver.snapshot_stats()["valid_frames_discarded"] == 2

        receiver.start_recording(10.0)
        port.feed_and_wait(delta(2, scan + 1, scan + 2) + delta(3, scan + 2, scan + 3))
        clock.advance(1.0)
        frames, _, stats = receiver.stop_recording()
        assert frames.shape == (2, 2, 12, 32)
        np.testing.assert_array_equal(stats["counters"], [2, 3])
        np.testing.assert_array_equal(frames[-1], expected_dual_matrix(scan + 3))

        port.feed_and_wait(delta(4, scan + 3, scan + 4))
        latest = receiver.get_latest_frame()
        assert latest.counter == 4 and latest.sequence == 5
        np.testing.assert_array_equal(latest.frame, expected_dual_matrix(scan + 4))
        assert receiver.snapshot_stats()["reference_misses"] == 0
        assert port.reset_calls == 0
    finally:
        receiver.stop()
