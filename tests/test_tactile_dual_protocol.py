"""Headless regression tests for the current 1160-byte dual-sensor protocol.

The independent encoder follows Tactile_SendFrameUSB() in the reviewed
firmware_reference/dual_sensor/tactile_scan.c: LEFT then RIGHT, columns 0..31,
rows 0..11, packed12, and a little-endian CRC over counter plus payload.
The reference files are documentation only; tests never read them at runtime.
"""

from collections import deque
import threading

import cv2
import numpy as np
import pytest

import read_tactile_dual_threaded as reader


SCAN_SHAPE = (2, 32, 12)
PACKET_SIZE = 1160


def crc_reference(data):
    """Independent, bitwise CRC-16/CCITT-FALSE; no production CRC calls."""
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            high_bit = crc & 0x8000
            crc = (crc << 1) & 0xFFFF
            if high_bit:
                crc ^= 0x1021
    return crc


def make_packet(counter, matrix):
    """Encode with explicit firmware loop order, independently of the reader."""
    assert matrix.shape == SCAN_SHAPE
    payload = bytearray()
    first = None
    for sensor in range(2):
        for column in range(32):
            for row in range(12):
                value = int(matrix[sensor, column, row])
                assert 0 <= value <= 0xFFF
                if first is None:
                    first = value
                else:
                    payload.extend((
                        first & 0xFF,
                        (first >> 8) | ((value & 0xF) << 4),
                        value >> 4,
                    ))
                    first = None
    assert first is None
    body = counter.to_bytes(4, "little") + payload
    return b"\xAA\x55" + body + crc_reference(body).to_bytes(2, "little")


@pytest.fixture(scope="module")
def scan_matrix():
    # Every taxel has a unique value, with disjoint LEFT and RIGHT ranges.
    return np.fromfunction(
        lambda sensor, column, row: 2048 * sensor + 12 * column + row,
        SCAN_SHAPE, dtype=int,
    ).astype(np.uint16)


@pytest.fixture(scope="module")
def packet(scan_matrix):
    return make_packet(0x12345678, scan_matrix)


def test_protocol_dimensions_and_sensor_names():
    assert reader.NUM_SENSORS == 2
    assert reader.NUM_COLS == 32
    assert reader.NUM_ROWS == 12
    assert reader.NUM_VALUES == 768
    assert reader.SYNC == b"\xAA\x55"
    assert reader.HEADER_SIZE == 6
    assert reader.DATA_SIZE == 1152
    assert reader.CRC_SIZE == 2
    assert reader.PACKET_SIZE == PACKET_SIZE
    assert reader.SENSOR_NAMES == ("LEFT", "RIGHT")


def test_crc_known_answer():
    assert crc_reference(b"123456789") == 0x29B1
    assert reader.crc16_ccitt_false(b"123456789") == 0x29B1


@pytest.mark.parametrize("body", [b"", bytes(1156), b"\xFF" * 1156, bytes(range(256)) * 5])
def test_crc_matches_independent_reference(body):
    assert reader.crc16_ccitt_false(body) == crc_reference(body)


def test_exact_packet_layout_and_known_crc():
    matrix = np.zeros(SCAN_SHAPE, dtype=np.uint16)
    matrix[0, 0, :2] = (0xABC, 0x123)
    encoded = make_packet(0x12345678, matrix)

    # Fixed full-packet vector also checks the test encoder and CRC reference.
    assert len(encoded) == 1160
    assert encoded[:2] == b"\xAA\x55"
    assert encoded[2:6] == b"\x78\x56\x34\x12"
    assert encoded[6:1158] == b"\xBC\x3A\x12" + bytes(1149)
    assert encoded[1158:1160] == b"\x27\x8B"
    assert crc_reference(encoded[2:1158]) == 0x8B27
    assert reader.crc16_ccitt_false(encoded[2:1158]) == 0x8B27

    rxbuf = bytearray(encoded)
    counters, decoded, errors, discarded = reader.parse_received_bytes(rxbuf)
    assert counters == [0x12345678]
    np.testing.assert_array_equal(decoded, matrix)
    assert (errors, discarded) == (0, 0)
    assert rxbuf == b""


@pytest.mark.parametrize(
    "a,b,packed",
    [
        (0, 0, b"\x00\x00\x00"),
        (4095, 4095, b"\xFF\xFF\xFF"),
        (0xABC, 0x123, b"\xBC\x3A\x12"),
        (1, 4095, b"\x01\xF0\xFF"),
        (0x800, 0x79E, b"\x00\xE8\x79"),
    ],
)
def test_known_packed_values_at_both_ends_of_payload(a, b, packed):
    matrix = np.zeros(SCAN_SHAPE, dtype=np.uint16)
    matrix[0, 0, :2] = (a, b)
    matrix[1, 31, 10:] = (a, b)
    encoded = make_packet(7, matrix)
    assert encoded[6:9] == packed
    assert encoded[1155:1158] == packed
    np.testing.assert_array_equal(reader.unpack_12bit_payload(encoded[6:1158]), matrix)


@pytest.mark.parametrize("length", [0, 1151, 1153])
def test_wrong_payload_length_is_rejected(length):
    with pytest.raises(ValueError, match="Expected 1152 payload bytes"):
        reader.unpack_12bit_payload(bytes(length))


def test_sensor_column_and_adc_row_boundaries(packet, scan_matrix):
    counters, matrix, errors, discarded = reader.parse_received_bytes(bytearray(packet))
    assert counters == [0x12345678]
    assert (errors, discarded) == (0, 0)
    assert matrix.shape == (2, 32, 12)
    assert matrix.dtype == np.uint16
    np.testing.assert_array_equal(matrix, scan_matrix)

    # Rows 5/6 cross the two ADC sequences on each sensor.
    assert (int(matrix[0, 0, 5]), int(matrix[0, 0, 6])) == (5, 6)
    assert (int(matrix[1, 0, 5]), int(matrix[1, 0, 6])) == (2053, 2054)
    assert (int(matrix[0, 0, 11]), int(matrix[0, 1, 0])) == (11, 12)
    assert (int(matrix[1, 0, 11]), int(matrix[1, 1, 0])) == (2059, 2060)
    assert (int(matrix[0, 31, 11]), int(matrix[1, 0, 0])) == (383, 2048)
    # The complete LEFT block precedes RIGHT, including the packed boundary.
    assert packet[579:582] == b"\x7E\xF1\x17"  # LEFT samples 382, 383
    assert packet[582:585] == b"\x00\x18\x80"  # RIGHT samples 2048, 2049


def test_every_two_chunk_split_preserves_partial_packet(packet, scan_matrix):
    # Includes sync, every counter byte, packed triples, both ADC row groups,
    # the LEFT/RIGHT boundary at byte 582, and both CRC bytes.
    for split in range(1, PACKET_SIZE):
        rxbuf = bytearray(packet[:split])
        counters, matrix, errors, discarded = reader.parse_received_bytes(rxbuf)
        assert counters == [], split
        assert matrix is None, split
        assert (errors, discarded) == (0, 0), split
        assert rxbuf == packet[:split], split

        rxbuf.extend(packet[split:])
        counters, matrix, errors, discarded = reader.parse_received_bytes(rxbuf)
        assert counters == [0x12345678], split
        np.testing.assert_array_equal(matrix, scan_matrix, err_msg=f"split={split}")
        assert (errors, discarded) == (0, 0), split
        assert rxbuf == b"", split


@pytest.mark.parametrize("chunk_size", [1, 3, 79, 583])
def test_many_small_chunks_with_leading_garbage(packet, scan_matrix, chunk_size):
    garbage = b"\x00\xAA\x00\x55\xAA"
    stream = garbage + packet
    rxbuf = bytearray()
    seen = []
    total_errors = total_discarded = 0
    latest = None
    for start in range(0, len(stream), chunk_size):
        rxbuf.extend(stream[start:start + chunk_size])
        counters, matrix, errors, discarded = reader.parse_received_bytes(rxbuf)
        seen.extend(counters)
        total_errors += errors
        total_discarded += discarded
        if matrix is not None:
            latest = matrix
    assert seen == [0x12345678]
    np.testing.assert_array_equal(latest, scan_matrix)
    assert total_errors == 0
    assert total_discarded == len(garbage)
    assert rxbuf == b""


def test_sync_bytes_inside_valid_payload_are_not_packet_boundaries():
    matrix = np.zeros(SCAN_SHAPE, dtype=np.uint16)
    matrix[:, 10, :2] = (0x5AA, 0x005)  # Encodes AA 55 00 inside each sensor.
    encoded = make_packet(22, matrix)
    assert encoded[186:189] == b"\xAA\x55\x00"
    assert encoded[762:765] == b"\xAA\x55\x00"
    counters, decoded, errors, discarded = reader.parse_received_bytes(bytearray(encoded))
    assert counters == [22]
    np.testing.assert_array_equal(decoded, matrix)
    assert (errors, discarded) == (0, 0)


@pytest.mark.parametrize(
    "offset", [2, 5, 6, 581, 582, 1157, 1158, 1159],
    ids=["counter-low", "counter-high", "left-start", "left-end",
         "right-start", "right-end", "crc-low", "crc-high"],
)
def test_corrupted_packet_is_rejected_and_next_packet_recovers(scan_matrix, offset):
    bad = bytearray(make_packet(30, scan_matrix))
    bad[offset] ^= 0x01
    good_matrix = scan_matrix + np.uint16(1)
    rxbuf = bad + make_packet(31, good_matrix)
    counters, matrix, errors, discarded = reader.parse_received_bytes(rxbuf)
    assert counters == [31]
    np.testing.assert_array_equal(matrix, good_matrix)
    assert errors >= 1
    assert discarded == PACKET_SIZE
    assert rxbuf == b""


def test_batch_returns_all_counters_and_latest_matrix_with_partial_tail(scan_matrix):
    matrices = [scan_matrix + np.uint16(offset) for offset in range(3)]
    packets = [make_packet(100 + index, matrix) for index, matrix in enumerate(matrices)]
    # Keep a trailing packet spanning into RIGHT data, then complete it later.
    rxbuf = bytearray(packets[0] + packets[1] + packets[2][:583])
    counters, matrix, errors, discarded = reader.parse_received_bytes(rxbuf)
    assert counters == [100, 101]
    np.testing.assert_array_equal(matrix, matrices[1])
    assert (errors, discarded) == (0, 0)
    assert rxbuf == packets[2][:583]

    rxbuf.extend(packets[2][583:])
    counters, matrix, errors, discarded = reader.parse_received_bytes(rxbuf)
    assert counters == [102]
    np.testing.assert_array_equal(matrix, matrices[2])
    assert (errors, discarded) == (0, 0)
    assert rxbuf == b""


def test_uint32_counters_survive_wraparound_in_one_batch(scan_matrix):
    expected = [0xFFFFFFFE, 0xFFFFFFFF, 0, 1]
    matrices = [scan_matrix + np.uint16(index) for index in range(4)]
    rxbuf = bytearray(b"".join(
        make_packet(counter, matrix) for counter, matrix in zip(expected, matrices)
    ))
    counters, matrix, errors, discarded = reader.parse_received_bytes(rxbuf)
    assert counters == expected
    np.testing.assert_array_equal(matrix, matrices[-1])
    assert (errors, discarded) == (0, 0)
    assert rxbuf == b""


class ChunkedSerial:
    """Bounded serial input for synchronous reader-loop tests; no real thread."""

    def __init__(self, chunks, stop_event):
        self.chunks = deque(chunks)
        self.stop_event = stop_event

    @property
    def in_waiting(self):
        return len(self.chunks[0]) if self.chunks else 0

    def read(self, size):
        if not self.chunks:
            self.stop_event.set()
            return b""
        chunk = self.chunks.popleft()
        result = chunk[:size]
        if chunk[size:]:
            self.chunks.appendleft(chunk[size:])
        return result


@pytest.mark.parametrize(
    "batches,expected_missing",
    [
        ([(0xFFFFFFFE, 0xFFFFFFFF, 0, 1)], 0),
        ([(0xFFFFFFFE,), (0xFFFFFFFF, 0), (1,)], 0),
        ([(0xFFFFFFFE, 1)], 2),
        ([(100, 103, 104)], 2),
    ],
)
def test_reader_loop_counter_diagnostics_across_batches_and_wrap(
    scan_matrix, batches, expected_missing,
):
    stop_event = threading.Event()
    chunks = [b"".join(make_packet(counter, scan_matrix) for counter in batch)
              for batch in batches]
    state = dict(counter=None, matrix=None, received_frames=0,
                 reader_dropped_frames=0, stm32_counter_skips=0,
                 crc_errors=0, discarded_bytes=0, counter_resets=0,
                 reader_error=None)
    reader.serial_reader_thread(
        ChunkedSerial(chunks, stop_event), state, threading.Lock(), stop_event,
    )
    assert state["reader_error"] is None
    assert state["counter"] == batches[-1][-1]
    np.testing.assert_array_equal(state["matrix"], scan_matrix)
    assert state["received_frames"] == sum(len(batch) for batch in batches)
    assert state["reader_dropped_frames"] == sum(len(batch) - 1 for batch in batches)
    assert state["stm32_counter_skips"] == expected_missing
    assert state["counter_resets"] == 0
    assert state["crc_errors"] == 0
    assert state["discarded_bytes"] == 0


def test_landscape_orientation_preserves_each_sensor(scan_matrix):
    landscape = reader.to_display_orientation(scan_matrix)
    assert landscape.shape == (2, 12, 32)
    assert landscape.dtype == np.float32
    for sensor in range(2):
        for column in range(32):
            for row in range(12):
                assert landscape[sensor, row, 31 - column] == scan_matrix[sensor, column, row]


def assert_rendered_taxel_centers(image, levels, cell_width, cell_height, header_height):
    """Check scan indices directly against pixel positions, without transforms."""
    grid_width = 12 * cell_width
    assert image.shape == (header_height + 32 * cell_height, 2 * grid_width + 15, 3)
    assert image.dtype == np.uint8
    # Use the installed palette rather than pinning an OpenCV version's colors.
    palette = cv2.applyColorMap(
        np.arange(256, dtype=np.uint8).reshape(256, 1), cv2.COLORMAP_VIRIDIS,
    )[:, 0]
    for sensor in range(2):
        for column in range(32):
            for row in range(12):
                x = sensor * (grid_width + 15) + row * cell_width + cell_width // 2
                y = header_height + column * cell_height + cell_height // 2
                np.testing.assert_array_equal(
                    image[y, x], palette[int(levels[sensor, column, row])],
                    err_msg=f"sensor={sensor}, column={column}, row={row}",
                )


@pytest.mark.parametrize("show_header,header_height", [(False, 60), (True, 88)])
def test_raw_rendered_locations_and_left_right_labels(monkeypatch, show_header, header_height):
    levels = np.fromfunction(
        lambda sensor, column, row: (128 * sensor + 3 * column + 7 * row) % 256,
        SCAN_SHAPE, dtype=int,
    )
    matrix = (16 * levels).astype(np.uint16)
    labels = []
    original_put_text = cv2.putText

    def record_panel_label(image, text, origin, *args, **kwargs):
        if text in ("LEFT SENSOR", "RIGHT SENSOR"):
            labels.append((text, origin))
        return original_put_text(image, text, origin, *args, **kwargs)

    monkeypatch.setattr(cv2, "putText", record_panel_label)
    image = reader.dual_matrices_to_image(
        matrix, dynamic=False, show_values=False, show_header=show_header,
        raw_vmin=0, raw_vmax=4080, cell_width=18, cell_height=22,
    )
    # Scale 4080 / 255 = 16 makes expected palette indices exact.
    assert_rendered_taxel_centers(image, levels, 18, 22, header_height)
    assert labels == [("LEFT SENSOR", (10, 47)), ("RIGHT SENSOR", (241, 47))]


def test_delta_rendering_uses_matching_baseline_and_threshold_per_taxel():
    levels = np.fromfunction(
        lambda sensor, column, row: (128 * sensor + 3 * column + 7 * row) % 256,
        SCAN_SHAPE, dtype=int,
    )
    baseline = np.fromfunction(
        lambda sensor, column, row: 1000 + 100 * sensor + 2 * column + row,
        SCAN_SHAPE, dtype=int,
    ).astype(np.float32)
    matrix = (baseline + 8 * levels).astype(np.uint16)
    expected = np.where(levels >= 8, levels, 0)
    for position, delta, color in [
        ((0, 0, 0), -8, 0),
        ((0, 0, 1), 63, 0),
        ((0, 0, 2), 64, 8),
        ((1, 31, 11), 72, 9),
    ]:
        matrix[position] = int(baseline[position]) + delta
        expected[position] = color

    image = reader.dual_matrices_to_image(
        matrix, baseline_matrix=baseline, dynamic=False, show_values=False,
        show_header=False, signal_vmax=2040, display_threshold=64,
        cell_width=18, cell_height=22,
    )
    # Scale 2040 / 255 = 8; negative/subthreshold differences use palette entry 0.
    assert_rendered_taxel_centers(image, expected, 18, 22, 60)
