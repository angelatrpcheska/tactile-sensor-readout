"""Ordered dual-packet decoding through the shared acquisition module."""

import numpy as np
import pytest

from tactile_reader import TactilePacketReader
# Import only independent helpers and fixtures, never the viewer's test cases.
from test_tactile_dual_protocol import crc_reference, make_packet, packet, scan_matrix


class FakeSerial:
    """In-memory serial input; each read returns currently available bytes."""

    def __init__(self, data=b""):
        self.buffer = bytearray(data)
        self.timeout = 0.005
        self.read_sizes = []

    @property
    def in_waiting(self):
        return len(self.buffer)

    def read(self, size):
        self.read_sizes.append(size)
        chunk = bytes(self.buffer[:size])
        del self.buffer[:size]
        return chunk

    def feed(self, data):
        self.buffer.extend(data)


def make_reader(serial_port, **options):
    return TactilePacketReader(serial_port, rows=12, cols=32, protocol="dual", **options)


def expected_dual_matrix(scan, flip_lr=True):
    """Map indices explicitly, independently of production reshape/transposes."""
    frame = np.empty((2, 12, 32), dtype=np.uint16)
    for sensor in range(2):
        for column in range(32):
            for row in range(12):
                destination = 31 - column if flip_lr else column
                frame[sensor, row, destination] = scan[sensor, column, row]
    return frame


@pytest.mark.parametrize("options", [{}, {"protocol": "single"}])
def test_single_defaults_and_explicit_selection_are_compatible(scan_matrix, options):
    # Reuse the independent packed LEFT block, then checksum the single body.
    dual_packet = make_packet(0x12345678, scan_matrix)
    body = dual_packet[2:582]
    single_packet = b"\xAA\x55" + body + crc_reference(body).to_bytes(2, "little")
    serial_port = FakeSerial(single_packet)
    reader = TactilePacketReader(serial_port, rows=12, cols=32, **options)
    frames, counters = reader.read_available_frames()
    assert reader.protocol == "single"
    assert reader.num_sensors == 1
    assert reader.num_values == 384
    assert reader.packet_size == 584
    assert counters == [0x12345678]
    assert len(frames) == 1
    assert frames[0].shape == (12, 32)
    assert frames[0].dtype == np.uint16
    np.testing.assert_array_equal(frames[0], expected_dual_matrix(scan_matrix)[0])


def test_original_positional_constructor_arguments_still_work():
    reader = TactilePacketReader(
        FakeSerial(), 12, 32, 6, 2, "packed12", "col-major", False, 4095,
    )
    assert reader.protocol == "single"
    assert reader.packet_size == 584
    assert reader.flip_lr is False


@pytest.mark.parametrize("protocol", ["auto", "unknown"])
def test_unknown_protocol_is_rejected(protocol):
    with pytest.raises(ValueError, match="protocol"):
        TactilePacketReader(FakeSerial(), rows=12, cols=32, protocol=protocol)


@pytest.mark.parametrize(
    "incompatible", [
        {"rows": 11}, {"cols": 31}, {"header_size": 7},
        {"crc_size": 0}, {"payload_format": "uint16"}, {"order": "row-major"},
    ],
)
def test_dual_protocol_rejects_incompatible_wire_settings(incompatible):
    options = {"rows": 12, "cols": 32, "protocol": "dual", **incompatible}
    with pytest.raises(ValueError, match="dual"):
        TactilePacketReader(FakeSerial(), **options)


@pytest.mark.parametrize("flip_lr", [True, False])
def test_dual_sensor_and_adc_row_identity(packet, scan_matrix, flip_lr):
    reader = make_reader(FakeSerial(packet), flip_lr=flip_lr)
    frames, counters = reader.read_available_frames()
    assert reader.protocol == "dual"
    assert reader.num_sensors == 2
    assert reader.num_values == 768
    assert reader.payload_size == 1152
    assert reader.packet_size == 1160
    assert counters == [0x12345678]
    assert len(frames) == 1
    frame = frames[0]
    assert frame.shape == (2, 12, 32)
    assert frame.dtype == np.uint16
    assert frame.flags.c_contiguous
    np.testing.assert_array_equal(frame, expected_dual_matrix(scan_matrix, flip_lr))
    first_column, last_column = (31, 0) if flip_lr else (0, 31)
    # Firmware LEFT=0/RIGHT=1, with separate ADC sequences on rows 0..5/6..11.
    assert (int(frame[0, 5, first_column]), int(frame[0, 6, first_column])) == (5, 6)
    assert (int(frame[1, 5, first_column]), int(frame[1, 6, first_column])) == (2053, 2054)
    assert (int(frame[0, 11, last_column]), int(frame[1, 0, first_column])) == (383, 2048)


def test_shared_decoder_accepts_known_packet_crc_and_12bit_extremes():
    scan = np.zeros((2, 32, 12), dtype=np.uint16)
    scan[0, 0, :2] = (0xABC, 0x123)
    encoded = make_packet(0x12345678, scan)
    assert encoded[:9] == b"\xAA\x55\x78\x56\x34\x12\xBC\x3A\x12"
    assert encoded[1158:] == b"\x27\x8B"
    reader = make_reader(FakeSerial(encoded))
    frames, counters = reader.read_available_frames()
    assert counters == [0x12345678]
    np.testing.assert_array_equal(frames[0], expected_dual_matrix(scan))

    scan[0, 0, :2] = (0, 4095)
    scan[1, 31, 10:] = (4095, 0)
    reader.ser.feed(make_packet(0xFFFFFFFF, scan))
    frames, counters = reader.read_available_frames()
    assert counters == [0xFFFFFFFF]
    np.testing.assert_array_equal(frames[0], expected_dual_matrix(scan))
    assert frames[0].dtype == np.uint16


def test_every_packet_split_preserves_buffer_and_decodes(packet, scan_matrix):
    expected = expected_dual_matrix(scan_matrix)
    for split in range(1, 1160):
        serial_port = FakeSerial(packet[:split])
        reader = make_reader(serial_port)
        frames, counters = reader.read_available_frames()
        assert frames == [], split
        assert counters == [], split
        assert reader.rxbuf == packet[:split], split
        serial_port.feed(packet[split:])
        frames, counters = reader.read_available_frames()
        assert counters == [0x12345678], split
        assert len(frames) == 1, split
        np.testing.assert_array_equal(frames[0], expected, err_msg=f"split={split}")
        assert reader.rxbuf == b"", split
        assert reader.crc_errors == reader.format_errors == 0, split


@pytest.mark.parametrize("chunk_size", [1, 79])
def test_garbage_and_payload_sync_markers_across_many_reads(chunk_size):
    scan = np.zeros((2, 32, 12), dtype=np.uint16)
    scan[:, 10, :2] = (0x5AA, 0x005)  # Packed AA 55 00 inside both sensors.
    encoded = make_packet(22, scan)
    assert encoded[186:189] == encoded[762:765] == b"\xAA\x55\x00"
    garbage = b"\x00\xAA\x00\x55\xAA"
    stream = garbage + encoded
    serial_port = FakeSerial()
    reader = make_reader(serial_port)
    all_frames, all_counters = [], []
    for offset in range(0, len(stream), chunk_size):
        serial_port.feed(stream[offset:offset + chunk_size])
        frames, counters = reader.read_available_frames()
        all_frames.extend(frames)
        all_counters.extend(counters)
    assert all_counters == [22]
    assert len(all_frames) == 1
    np.testing.assert_array_equal(all_frames[0], expected_dual_matrix(scan))
    assert reader.crc_errors == reader.format_errors == 0
    assert reader.sync_bytes_discarded == len(garbage)
    assert reader.rxbuf == b""


@pytest.mark.parametrize(
    "offset", [2, 5, 6, 581, 582, 1157, 1158, 1159],
    ids=["counter-low", "counter-high", "left-start", "left-end",
         "right-start", "right-end", "crc-low", "crc-high"],
)
def test_corrupt_packet_recovery_keeps_all_surviving_frames(scan_matrix, offset):
    bad = bytearray(make_packet(101, scan_matrix))
    bad[offset] ^= 1
    later = scan_matrix + np.uint16(2)
    stream = make_packet(100, scan_matrix) + bad + make_packet(102, later)
    serial_port = FakeSerial()
    reader = make_reader(serial_port)
    all_frames, all_counters = [], []
    for start in range(0, len(stream), 79):
        serial_port.feed(stream[start:start + 79])
        frames, counters = reader.read_available_frames()
        all_frames.extend(frames)
        all_counters.extend(counters)
    assert all_counters == [100, 102]
    assert len(all_frames) == 2
    np.testing.assert_array_equal(all_frames[0], expected_dual_matrix(scan_matrix))
    np.testing.assert_array_equal(all_frames[1], expected_dual_matrix(later))
    assert reader.crc_errors >= 1
    assert reader.format_errors == 0
    assert reader.rxbuf == b""


def test_adc_limit_still_rejects_invalid_dual_values(scan_matrix):
    bad = scan_matrix.copy()
    bad[1, 4, 6] = 4095
    reader = make_reader(FakeSerial(make_packet(1, bad) + make_packet(2, scan_matrix)), adc_max=3000)
    frames, counters = reader.read_available_frames()
    assert counters == [2]
    assert len(frames) == 1
    np.testing.assert_array_equal(frames[0], expected_dual_matrix(scan_matrix))
    assert reader.format_errors >= 1
    assert reader.crc_errors == 0


def test_batch_returns_every_distinct_pair_and_preserves_partial_tail(scan_matrix):
    scans = [scan_matrix + np.uint16(index) for index in range(4)]
    packets = [make_packet(100 + index, scan) for index, scan in enumerate(scans)]
    serial_port = FakeSerial(b"".join(packets[:3]) + packets[3][:583])
    reader = make_reader(serial_port)
    frames, counters = reader.read_available_frames()
    assert counters == [100, 101, 102]
    assert len(frames) == 3
    for frame, scan in zip(frames, scans):
        np.testing.assert_array_equal(frame, expected_dual_matrix(scan))
    assert not np.shares_memory(frames[0], frames[1])
    assert reader.rxbuf == packets[3][:583]

    serial_port.feed(packets[3][583:])
    frames, counters = reader.read_available_frames()
    assert counters == [103]
    assert len(frames) == 1
    np.testing.assert_array_equal(frames[0], expected_dual_matrix(scans[3]))
    assert reader.rxbuf == b""


def test_read_frame_preserves_other_frames_and_partial_tail(scan_matrix):
    scans = [scan_matrix + np.uint16(index) for index in range(3)]
    packets = [make_packet(200 + index, scan) for index, scan in enumerate(scans)]
    serial_port = FakeSerial(packets[0] + packets[1] + packets[2][:583])
    reader = make_reader(serial_port)
    for index in range(2):
        frame, counter = reader.read_frame()
        assert counter == 200 + index
        np.testing.assert_array_equal(frame, expected_dual_matrix(scans[index]))
    assert len(serial_port.read_sizes) == 1
    assert reader.rxbuf == packets[2][:583]

    serial_port.feed(packets[2][583:])
    frame, counter = reader.read_frame()
    assert counter == 202
    np.testing.assert_array_equal(frame, expected_dual_matrix(scans[2]))
    assert reader.rxbuf == b""


def test_uint32_wraparound_keeps_every_pair_in_order(scan_matrix):
    expected_counters = [0xFFFFFFFE, 0xFFFFFFFF, 0, 1]
    scans = [scan_matrix + np.uint16(index) for index in range(4)]
    stream = b"".join(make_packet(counter, scan)
                      for counter, scan in zip(expected_counters, scans))
    reader = make_reader(FakeSerial(stream))
    frames, counters = reader.read_available_frames()
    assert counters == expected_counters
    assert len(frames) == 4
    for frame, scan in zip(frames, scans):
        np.testing.assert_array_equal(frame, expected_dual_matrix(scan))


def test_large_dual_batch_does_not_discard_intermediate_pairs(scan_matrix):
    serial_port = FakeSerial(b"".join(
        make_packet(index, scan_matrix + np.uint16(index)) for index in range(128)
    ))
    reader = make_reader(serial_port)
    frames, counters = reader.read_available_frames()
    assert counters == list(range(128))
    assert len(frames) == 128
    expected = expected_dual_matrix(scan_matrix)
    for index, frame in enumerate(frames):
        np.testing.assert_array_equal(frame, expected + np.uint16(index))
        assert frame.dtype == np.uint16
        assert frame.flags.c_contiguous
    assert len(serial_port.read_sizes) == 1
    assert reader.rxbuf == b""


def test_complete_buffered_dual_packet_survives_serial_timeout(packet, scan_matrix):
    reader = make_reader(FakeSerial())
    reader.rxbuf.extend(packet)
    frames, counters = reader.read_available_frames()
    assert counters == [0x12345678]
    assert len(frames) == 1
    np.testing.assert_array_equal(frames[0], expected_dual_matrix(scan_matrix))
    assert reader.timeouts == 1
    assert reader.rxbuf == b""


def test_dual_selection_does_not_auto_detect_a_single_packet(scan_matrix):
    encoded = make_packet(77, scan_matrix)
    body = encoded[2:582]
    single_packet = b"\xAA\x55" + body + crc_reference(body).to_bytes(2, "little")
    reader = make_reader(FakeSerial(single_packet))
    frames, counters = reader.read_available_frames()
    assert frames == []
    assert counters == []
    assert reader.protocol == "dual"
    assert reader.packet_size == 1160
    assert reader.rxbuf == single_packet
    assert reader.crc_errors == 0
