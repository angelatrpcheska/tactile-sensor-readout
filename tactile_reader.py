"""Tactile packet acquisition and continuous timed captures.

The default single-sensor stream has 584 bytes per 12x32 frame. Explicit
protocol="dual" selection reads 1160-byte paired frames. Both use AA55,
a uint32 counter, packed 12-bit ADCs and CRC16; sync bytes do not identify
the protocol. With protocol="dual", wire_format="delta4" selects the
nine-byte, variable-length full/delta header used by the compressed firmware.
Callers open the serial port and explicitly start and stop
the receiver; importing this module starts no acquisition.
"""

import binascii
from collections import deque
import struct
import threading
import time
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

import numpy as np
import serial

SYNC = b"\xAA\x55"
DEFAULT_ROWS = 12
DEFAULT_COLS = 32
DEFAULT_HEADER_SIZE = 6
DEFAULT_CRC_SIZE = 2
DEFAULT_ADC_MAX = 4095


class FrameTimeoutError(Exception):
    pass


class PacketFormatError(Exception):
    pass


class LatestFrame(NamedTuple):
    """Consistent snapshot with caller-owned, writable uint16 frame data.

    host_received_at uses time.perf_counter() and identifies completion of the
    host read that completed this packet, not MCU sampling or parsing time.
    Packets completed by the same read share that timestamp. Zero indicates
    untracked bytes inserted directly into the parser buffer. sequence counts
    valid packets locally to this receiver, independently of the MCU counter.
    """

    frame: np.ndarray
    counter: np.uint32
    host_received_at: float
    sequence: int


class TactilePacketReader:
    """Decode all valid packets using an explicitly selected wire protocol.

    The default "single" protocol preserves the existing configurable decoder
    and its (rows, cols) output. The "dual" firmware protocol requires 12x32
    packed12 samples per sensor, a six-byte header and two-byte CRC. Its
    output is (2, 12, 32), with LEFT at index 0 and RIGHT at index 1.

    wire_format="delta4" selects the dual compressed stream instead: AA55,
    mode byte, uint32 packet counter, uint16 payload length, payload, CRC16.
    Full payloads retain packed12; deltas use signed nibbles with 8 escaping
    to an absolute 12-bit value. Header integers and CRC are little-endian;
    delta nibbles are high-first. packet_size is the maximum in this mode.
    Reference state follows every decoded packet, including DISCARD mode.

    Both outputs are contiguous uint16 arrays. flip_lr mirrors columns within
    each sensor, matching the existing single-sensor acquisition orientation;
    flip_lr=False preserves logical column indices. The dual viewer instead
    keeps raw (2, 32, 12) scan arrays, so its representation differs here.
    read_available_frames() returns every valid frame and counter in order.
    """

    def __init__(
        self,
        ser: serial.Serial,
        rows: int,
        cols: int,
        header_size: Optional[int] = None,
        crc_size: int = DEFAULT_CRC_SIZE,
        payload_format: str = "packed12",
        order: str = "col-major",
        flip_lr: bool = True,
        adc_max: int = DEFAULT_ADC_MAX,
        *,
        protocol: str = "single",
        wire_format: str = "fixed",
    ):
        self.ser = ser
        self.rows = int(rows)
        self.cols = int(cols)
        self.wire_format = str(wire_format)
        self.header_size = int(header_size) if header_size is not None else (
            9 if self.wire_format == "delta4" else DEFAULT_HEADER_SIZE
        )
        self.crc_size = int(crc_size)
        self.payload_format = str(payload_format)
        self.order = str(order)
        self.flip_lr = bool(flip_lr)
        self.adc_max = int(adc_max)
        self.protocol = str(protocol)
        self.rxbuf = bytearray()
        self._rxbuf_start_offset = 0
        # Read boundaries cover only bytes still buffered, never frame history.
        self._read_receipts = deque()

        if self.protocol not in ("single", "dual"):
            raise ValueError("protocol must be 'single' or 'dual'")
        if self.wire_format not in ("fixed", "delta4"):
            raise ValueError("wire_format must be 'fixed' or 'delta4'")
        if self.wire_format == "delta4" and self.protocol != "dual":
            raise ValueError("delta4 requires protocol='dual'")
        if self.header_size < 6:
            raise ValueError("header_size must be at least 6: AA55 + uint32 frame counter")
        if self.crc_size not in (0, 2):
            raise ValueError("crc_size must be 0 or 2")
        if self.payload_format not in ("packed12", "uint16"):
            raise ValueError("payload_format must be packed12 or uint16")
        if self.order not in ("col-major", "row-major"):
            raise ValueError("order must be col-major or row-major")

        expected_header_size = 9 if self.wire_format == "delta4" else 6
        if self.protocol == "dual" and (
            self.rows != 12 or self.cols != 32 or self.header_size != expected_header_size
            or self.crc_size != 2 or self.payload_format != "packed12"
            or self.order != "col-major"
        ):
            raise ValueError(
                f"dual protocol requires rows=12, cols=32, header_size={expected_header_size}, "
                "crc_size=2, payload_format='packed12' and order='col-major'"
            )

        self.num_sensors = 2 if self.protocol == "dual" else 1
        self.num_values = self.num_sensors * self.rows * self.cols
        if self.payload_format == "packed12":
            if self.num_values % 2 != 0:
                raise ValueError("packed12 requires an even number of ADC values")
            self.payload_size = (self.num_values * 3) // 2
        else:
            self.payload_size = self.num_values * 2

        self.packet_size = self.header_size + self.payload_size + self.crc_size
        # packet_size remains the maximum for compatibility with fixed readers.
        self.max_packet_size = self.packet_size
        self.min_packet_size = (
            self.header_size + self.num_values // 2 + self.crc_size
            if self.wire_format == "delta4" else self.packet_size
        )
        self._reference_values = None
        self._reference_counter = None
        self.full_frames = 0
        self.delta_frames = 0
        self.reference_misses = 0
        self.packet_bytes = 0

        self.crc_errors = 0
        self.format_errors = 0
        self.sync_bytes_discarded = 0
        self.timeouts = 0
        self.last_batch_rxbuf_bytes = 0
        self.last_read_completed_at = 0.0
        self.last_data_read_completed_at = 0.0
        self.last_frame_received_at = 0.0

    def snapshot_stats(self) -> Dict[str, int]:
        stats = {
            "crc_errors": int(self.crc_errors),
            "format_errors": int(self.format_errors),
            "sync_bytes_discarded": int(self.sync_bytes_discarded),
            "timeouts": int(self.timeouts),
        }
        if self.wire_format == "delta4":
            stats.update(
                full_frames=int(self.full_frames), delta_frames=int(self.delta_frames),
                reference_misses=int(self.reference_misses), packet_bytes=int(self.packet_bytes),
            )
        return stats

    @staticmethod
    def crc16_ccitt_false(data: bytes) -> int:
        # Unreflected polynomial 0x1021, initial value 0xFFFF, no xor-out.
        # Use the C implementation to avoid a Python loop per bit.
        return binascii.crc_hqx(data, 0xFFFF)

    def _read_more(self, deadline: Optional[float] = None) -> bool:
        n = self.ser.in_waiting
        original_timeout = self.ser.timeout
        timeout_changed = False
        if deadline is not None:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                return False
            if original_timeout is None or original_timeout > remaining:
                self.ser.timeout = remaining
                timeout_changed = True
        try:
            # Drain the current OS queue in one operation, or wait for one byte
            # when idle. Never wait longer than the remaining capture interval.
            if deadline is not None and time.perf_counter() >= deadline:
                return False
            chunk = self.ser.read(n if n > 0 else 1)
            self.last_read_completed_at = time.perf_counter()
        finally:
            if timeout_changed:
                self.ser.timeout = original_timeout
        if not chunk:
            self.timeouts += 1
            raise FrameTimeoutError("Timeout while waiting for serial data")
        if self.rxbuf and not self._read_receipts:
            # Preserve decoding of directly injected bytes without inventing
            # a receipt time for them when real serial data is appended.
            self._read_receipts.append((self._rxbuf_start_offset + len(self.rxbuf), 0.0))
        self.rxbuf.extend(chunk)
        # Empty reads still update last_read_completed_at for capture deadlines,
        # but must not make previously buffered data appear newly received.
        self.last_data_read_completed_at = self.last_read_completed_at
        self._read_receipts.append((
            self._rxbuf_start_offset + len(self.rxbuf), self.last_data_read_completed_at,
        ))
        return True

    def _unpack_12bit_payload(self, payload: bytes) -> Optional[np.ndarray]:
        raw = np.frombuffer(payload, dtype=np.uint8)
        if raw.size != self.payload_size:
            return None

        triples = raw.reshape(-1, 3).astype(np.uint16)
        a = triples[:, 0] | ((triples[:, 1] & 0x0F) << 8)
        b = ((triples[:, 1] >> 4) & 0x0F) | (triples[:, 2] << 4)

        values = np.empty(self.num_values, dtype=np.uint16)
        values[0::2] = a & 0x0FFF
        values[1::2] = b & 0x0FFF
        return values

    def _decode_payload(self, payload: bytes) -> np.ndarray:
        if self.payload_format == "packed12":
            values = self._unpack_12bit_payload(payload)
            if values is None:
                raise PacketFormatError("wrong packed12 payload size")
        else:
            values = np.frombuffer(payload, dtype="<u2")
            if values.size != self.num_values:
                raise PacketFormatError("wrong uint16 payload size")

        if int(values.max()) > self.adc_max:
            raise PacketFormatError("ADC value above adc_max")
        return values

    def _values_to_matrix(self, values: np.ndarray) -> np.ndarray:
        if self.protocol == "dual":
            # Firmware serializes complete LEFT then RIGHT column-major blocks.
            frame = values.reshape((2, self.cols, self.rows)).transpose(0, 2, 1)
            if self.flip_lr:
                frame = np.flip(frame, axis=2)
        else:
            if self.order == "col-major":
                frame = values.reshape((self.cols, self.rows)).T
            else:
                frame = values.reshape((self.rows, self.cols))

            if self.flip_lr:
                frame = np.fliplr(frame)

        # uint16 preserves the 12-bit ADC values at half the float32 storage cost.
        return np.ascontiguousarray(frame, dtype=np.uint16)

    def _decode_delta_payload(self, payload: bytes) -> np.ndarray:
        """Reconstruct scan-order ADCs without modifying the committed reference."""
        raw = np.frombuffer(payload, dtype=np.uint8)
        nibbles = np.empty(raw.size * 2, dtype=np.uint8)
        nibbles[0::2] = raw >> 4
        nibbles[1::2] = raw & 0x0F

        if not np.any(nibbles == 8):
            if nibbles.size != self.num_values:
                raise PacketFormatError("wrong delta sample count")
            deltas = nibbles.astype(np.int32)
            deltas[deltas >= 9] -= 16
            values = self._reference_values.astype(np.int32) + deltas
            if int(values.min()) < 0 or int(values.max()) > self.adc_max:
                raise PacketFormatError("delta ADC value outside range")
            return values.astype(np.uint16)

        # Python integer lists avoid NumPy scalar operations in the escape loop.
        codes = nibbles.tolist()
        values = self._reference_values.tolist()
        cursor = 0
        try:
            for i in range(self.num_values):
                code = codes[cursor]
                cursor += 1
                if code == 8:
                    value = (codes[cursor] << 8) | (codes[cursor + 1] << 4) | codes[cursor + 2]
                    cursor += 3
                else:
                    value = values[i] + (code if code < 8 else code - 16)
                if not 0 <= value <= self.adc_max:
                    raise PacketFormatError("delta ADC value outside range")
                values[i] = value
        except IndexError:
            raise PacketFormatError("truncated delta or escape") from None

        remaining = len(codes) - cursor
        if remaining not in (0, 1) or (remaining == 1 and codes[cursor] != 0):
            raise PacketFormatError("extra delta data or nonzero padding")
        return np.asarray(values, dtype=np.uint16)

    def _parse_buffer(self, max_frames: Optional[int] = None) -> Tuple[List[np.ndarray], List[int]]:
        """Decode complete packets, keeping a partial tail for the next read."""
        frames = []
        counters = []
        offset = 0
        last_valid_end = 0
        while max_frames is None or len(frames) < max_frames:
            sync_idx = self.rxbuf.find(SYNC, offset)

            if sync_idx < 0:
                # Preserve the last byte in case AA and 55 cross read boundaries.
                discarded = max(0, len(self.rxbuf) - offset - 1)
                self.sync_bytes_discarded += discarded
                offset += discarded
                break

            self.sync_bytes_discarded += sync_idx - offset
            offset = sync_idx

            mode = None
            payload_size = self.payload_size
            packet_size = self.packet_size
            if self.wire_format == "delta4":
                if len(self.rxbuf) - offset < self.header_size:
                    break
                mode, counter, payload_size = struct.unpack_from("<BIH", self.rxbuf, offset + 2)
                if not (
                    (mode == 0 and payload_size == self.payload_size)
                    or (mode == 1 and self.num_values // 2 <= payload_size < self.payload_size)
                ):
                    self.format_errors += 1
                    offset += 1
                    continue
                packet_size = self.header_size + payload_size + self.crc_size

            if len(self.rxbuf) - offset < packet_size:
                break

            packet = bytes(self.rxbuf[offset:offset + packet_size])
            counter_bytes = packet[2:6]
            payload_start = self.header_size
            payload_end = self.header_size + payload_size
            payload = packet[payload_start:payload_end]

            if self.crc_size == 2:
                crc_rx = struct.unpack("<H", packet[payload_end:payload_end + 2])[0]
                crc_body = packet[2:payload_end] if mode is not None else counter_bytes + payload
                crc_calc = self.crc16_ccitt_false(crc_body)
                if crc_rx != crc_calc:
                    self.crc_errors += 1
                    offset += 1
                    continue

            if mode == 1 and (
                self._reference_values is None
                or counter != ((self._reference_counter + 1) & 0xFFFFFFFF)
            ):
                self.reference_misses += 1
                self._reference_values = self._reference_counter = None
                offset += packet_size  # CRC-valid packet: do not search inside its payload.
                continue

            try:
                values = self._decode_delta_payload(payload) if mode == 1 else self._decode_payload(payload)
            except PacketFormatError:
                self.format_errors += 1
                if mode is not None:
                    self._reference_values = self._reference_counter = None
                    offset += packet_size
                else:
                    offset += 1
                continue

            offset += packet_size
            if mode is not None:
                self._reference_values = values.copy()
                self._reference_counter = counter
                self.full_frames += int(mode == 0)
                self.delta_frames += int(mode == 1)
                self.packet_bytes += packet_size
            else:
                counter = struct.unpack("<I", counter_bytes)[0]
            frames.append(self._values_to_matrix(values))
            counters.append(counter)
            last_valid_end = offset

        if frames:
            packet_end = self._rxbuf_start_offset + last_valid_end
            while self._read_receipts and self._read_receipts[0][0] < packet_end:
                self._read_receipts.popleft()
            self.last_frame_received_at = (
                self._read_receipts[0][1] if self._read_receipts else 0.0
            )
        # Compact once per batch, avoiding repeated shifts of a large RX queue.
        del self.rxbuf[:offset]
        self._rxbuf_start_offset += offset
        while self._read_receipts and self._read_receipts[0][0] <= self._rxbuf_start_offset:
            self._read_receipts.popleft()
        return frames, counters

    def read_frame(self) -> Tuple[np.ndarray, int]:
        """Read one frame for startup and warmup."""
        while True:
            frames, counters = self._parse_buffer(max_frames=1)
            if frames:
                return frames[0], counters[0]
            self._read_more()

    def read_available_frames(
        self, deadline: Optional[float] = None,
    ) -> Tuple[List[np.ndarray], List[int]]:
        """Drain serial once and return all complete valid frames in order."""
        # Parse buffered bytes after a timeout to retain complete valid packets.
        try:
            self._read_more(deadline)
        except FrameTimeoutError:
            if len(self.rxbuf) < self.min_packet_size:
                raise
        self.last_batch_rxbuf_bytes = len(self.rxbuf)
        return self._parse_buffer()

def stats_delta(after: Dict[str, int], before: Dict[str, int]) -> Dict[str, int]:
    return {k: int(after.get(k, 0) - before.get(k, 0)) for k in set(after) | set(before)}


class ContinuousReceiver:
    """Single serial owner with receiver-acknowledged DISCARD/RECORD boundaries.

    Pass a configured TactilePacketReader, or use from_serial() to select the
    protocol explicitly. Recording retains every valid frame or paired frame
    in order. Completed captures contain uint16 arrays shaped (N, rows, cols)
    for single acquisition or (N, 2, 12, 32) for dual acquisition, with LEFT at
    sensor index 0 and RIGHT at index 1. Counters remain uint32 in stats.
    Frame counts and rates refer to packets, or complete pairs in dual mode.

    get_latest_frame() is available during both DISCARD and RECORD. It retains
    one decoded frame and returns a copy on request, independently of captures.

    Mode changes happen between fully handled batches. Receipt is completion
    in a host read; a partial packet completed after RECORD starts is eligible.
    Both switches preserve RX bytes and lifetime diagnostics.
    """

    DISCARD = "DISCARD"
    RECORD = "RECORD"
    POLL_SECONDS = 0.02

    def __init__(self, reader: TactilePacketReader):
        self.reader = reader
        self._condition = threading.Condition()
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, name="tactile-receiver", daemon=True)
        self._started = False
        self._error = None
        self._mode = self.DISCARD
        self._pending_start = None
        self._manual_stop = False
        self._capture_requested = False
        self._completed_capture = None
        self._frames = []
        self._counters = []
        self._capture_start = 0.0
        self._capture_deadline = 0.0
        self._capture_before = {}
        self._capture_stats = {}
        self._valid_frames_discarded = 0
        self._last_counter = None
        self._lifetime_counter_skips = 0
        self._lifetime_counter_discontinuities = 0
        self._published_stats = reader.snapshot_stats()
        self._latest_frame = None
        self._latest_counter = 0
        self._latest_host_received_at = 0.0
        self._latest_sequence = 0

    @classmethod
    def from_serial(
        cls,
        ser: serial.Serial,
        *,
        protocol: str = "single",
        rows: int = DEFAULT_ROWS,
        cols: int = DEFAULT_COLS,
        **reader_options: Any,
    ) -> "ContinuousReceiver":
        """Configure acquisition on a caller-owned serial port without starting it.

        protocol is "single" by default, or "dual" for complete LEFT/RIGHT
        pairs. Remaining options, including wire_format="delta4" and flip_lr, are passed unchanged to
        TactilePacketReader. The caller starts/stops the receiver and closes
        the port after stopping it.
        """
        reader = TactilePacketReader(
            ser, rows=rows, cols=cols, protocol=protocol, **reader_options,
        )
        return cls(reader)

    @property
    def mode(self) -> str:
        with self._condition:
            return self._mode

    def start(self) -> None:
        if self._started:
            raise RuntimeError("Receiver already started")
        self._started = True
        self._thread.start()

    def _check_running_locked(self) -> None:
        if self._error is not None:
            raise RuntimeError("Serial receiver failed") from self._error
        if not self._started or self._stop_event.is_set():
            raise RuntimeError("Serial receiver is not running")

    def snapshot_stats(self) -> Dict[str, int]:
        with self._condition:
            self._check_running_locked()
            return {
                **self._published_stats,
                "valid_frames_discarded": self._valid_frames_discarded,
                "lifetime_counter_skips": self._lifetime_counter_skips,
                "lifetime_counter_discontinuities": self._lifetime_counter_discontinuities,
            }

    def get_latest_frame(self, *, after_sequence: Optional[int] = None) -> Optional[LatestFrame]:
        """Return a consistent copy of the newest valid frame without consuming it.

        Return None until a valid packet arrives, or if no sequence newer than
        after_sequence is available. Omit after_sequence to reread the current
        snapshot. Compare time.perf_counter() with host_received_at to measure
        host receipt age; sequence detects updates even across counter resets,
        duplicates and uint32 wraparound. Capture boundaries do not reset it.

        As with snapshot_stats(), the receiver must be running and worker
        errors propagate to the caller. A concurrent update may publish a newer
        frame while this snapshot is copied; its data and metadata still refer
        to the same packet. No internal frame storage is exposed to callers.
        """
        with self._condition:
            self._check_running_locked()
            frame = self._latest_frame
            if frame is None or (
                after_sequence is not None and self._latest_sequence <= after_sequence
            ):
                return None
            counter = self._latest_counter
            host_received_at = self._latest_host_received_at
            sequence = self._latest_sequence

        # Decoded arrays are replaced, never mutated by the worker. Holding a
        # local reference keeps this frame alive while copying outside the lock.
        return LatestFrame(frame.copy(), np.uint32(counter), host_received_at, sequence)

    def wait_for_discarded_frames(self, n: int, timeout_s: float = 10.0) -> Dict[str, int]:
        """Wait for valid startup packets within a finite timeout."""
        if not np.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("Warmup timeout must be finite and positive")
        before = self.snapshot_stats()
        deadline = time.perf_counter() + timeout_s
        with self._condition:
            target = before["valid_frames_discarded"] + max(0, int(n))
            while self._valid_frames_discarded < target:
                self._check_running_locked()
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    stats = self.snapshot_stats()
                    raise TimeoutError(
                        f"Only {self._valid_frames_discarded - before['valid_frames_discarded']} "
                        f"of {n} valid warmup frames received within {timeout_s:g} s. "
                        f"Check USB port, firmware packet format and CRC; "
                        f"receiver statistics: {stats}"
                    )
                self._condition.wait(timeout=remaining)
            return stats_delta(self.snapshot_stats(), before)

    def start_recording(self, duration_s: float, settling_frames_discarded: int = 0) -> float:
        if not np.isfinite(duration_s) or duration_s <= 0:
            raise ValueError("Capture duration must be finite and positive")
        with self._condition:
            self._check_running_locked()
            if self._capture_requested:
                raise RuntimeError("Consume the previous capture before starting another")
            self._capture_requested = True
            self._pending_start = (float(duration_s), int(settling_frames_discarded))
            self._condition.notify_all()
            while self._pending_start is not None:
                self._check_running_locked()
                self._condition.wait()
            return self._capture_start

    def wait_for_recording(self) -> Tuple[np.ndarray, float, Dict[str, Any]]:
        with self._condition:
            if not self._capture_requested:
                raise RuntimeError("No recording has been requested")
            while self._completed_capture is None:
                self._check_running_locked()
                self._condition.wait()
            frames, counters, stats = self._completed_capture
            self._completed_capture = None
            self._capture_requested = False
        # Stack frames and compute diagnostics while the receiver keeps draining.
        return summarize_capture(frames, counters, stats)

    def stop_recording(self) -> Tuple[np.ndarray, float, Dict[str, Any]]:
        with self._condition:
            self._check_running_locked()
            if not self._capture_requested:
                raise RuntimeError("No recording has been requested")
            self._manual_stop = True
            self._condition.notify_all()
        return self.wait_for_recording()

    def stop(self) -> None:
        self._stop_event.set()
        with self._condition:
            self._condition.notify_all()
        # Cancel only at final shutdown, then join before the port is closed.
        if self._started and self._thread.is_alive():
            cancel = getattr(self.reader.ser, "cancel_read", None)
            if cancel is not None:
                try:
                    cancel()
                except (OSError, serial.SerialException):
                    pass
            self._thread.join()

    def _start_capture_locked(self) -> None:
        duration_s, settling_discarded = self._pending_start
        self._frames = []
        self._counters = []
        self._capture_before = self.reader.snapshot_stats()
        self._capture_stats = {
            "requested_duration_s": duration_s,
            "pre_capture_frames_discarded": self._valid_frames_discarded,
            "settling_frames_discarded": settling_discarded,
            "acquisition_batches": 0,
            "maximum_frames_in_batch": 0,
            "maximum_rxbuf_bytes": 0,
            "host_discarded_valid_frames": 0,
        }
        self._capture_start = time.perf_counter()
        self._capture_deadline = self._capture_start + duration_s
        self._mode = self.RECORD
        self._manual_stop = False
        self._pending_start = None
        self._condition.notify_all()

    def _finish_capture_locked(self, cutoff: float, parser_after: Optional[Dict[str, int]] = None) -> None:
        self._mode = self.DISCARD
        finalized_at = time.perf_counter()
        stats = {
            **stats_delta(self.reader.snapshot_stats() if parser_after is None else parser_after, self._capture_before),
            **self._capture_stats,
            "capture_start_time": self._capture_start,
            "capture_stop_time": cutoff,
            "host_capture_start": self._capture_start,
            "host_capture_end": cutoff,
            "duration_s": cutoff - self._capture_start,
            "actual_duration_s": cutoff - self._capture_start,
            "receiver_finalized_at": finalized_at,
            "capture_stop_lag_s": max(0.0, finalized_at - cutoff),
            "capture_boundary_policy": "continuous DISCARD/RECORD receiver; start acknowledged between batches; packet receipt is completion in a host read; accept receipts before monotonic deadline; no capture buffer resets",
        }
        self._completed_capture = (self._frames, self._counters, stats)
        self._frames = []
        self._counters = []
        self._condition.notify_all()

    def _run(self) -> None:
        try:
            while not self._stop_event.is_set():
                with self._condition:
                    if self._pending_start is not None:
                        self._start_capture_locked()
                    now = time.perf_counter()
                    if self._mode == self.RECORD and (self._manual_stop or now >= self._capture_deadline):
                        self._finish_capture_locked(min(now, self._capture_deadline))
                    read_deadline = now + self.POLL_SECONDS
                    if self._mode == self.RECORD:
                        read_deadline = min(read_deadline, self._capture_deadline)

                parser_before_read = self.reader.snapshot_stats()
                try:
                    self.reader._read_more(read_deadline)
                except FrameTimeoutError:
                    pass

                with self._condition:
                    # Finish before parsing late packets so their frames and
                    # CRC/format errors belong to DISCARD, not this capture.
                    if self._mode == self.RECORD and self.reader.last_read_completed_at >= self._capture_deadline:
                        # A timeout caused solely by the deadline is a lifetime
                        # event, not an acquisition timeout within this interval.
                        self._finish_capture_locked(self._capture_deadline, parser_before_read)
                    record_batch = self._mode == self.RECORD

                rxbuf_bytes = len(self.reader.rxbuf)
                frames, counters = self.reader._parse_buffer()
                with self._condition:
                    if frames:
                        # Reuse the decoded array; readers copy only on demand.
                        self._latest_frame = frames[-1]
                        self._latest_counter = counters[-1]
                        self._latest_host_received_at = self.reader.last_frame_received_at
                        self._latest_sequence += len(frames)
                    for counter in counters:
                        if self._last_counter is not None:
                            missing = (counter - self._last_counter - 1) & 0xFFFFFFFF
                            if missing:
                                self._lifetime_counter_skips += missing
                                self._lifetime_counter_discontinuities += 1
                        self._last_counter = counter
                    if record_batch:
                        self._frames.extend(frames)
                        self._counters.extend(counters)
                        if frames:
                            self._capture_stats["acquisition_batches"] += 1
                        self._capture_stats["maximum_frames_in_batch"] = max(self._capture_stats["maximum_frames_in_batch"], len(frames))
                        self._capture_stats["maximum_rxbuf_bytes"] = max(self._capture_stats["maximum_rxbuf_bytes"], rxbuf_bytes)
                    else:
                        self._valid_frames_discarded += len(frames)
                    self._published_stats = self.reader.snapshot_stats()
                    if self._mode == self.RECORD and time.perf_counter() >= self._capture_deadline:
                        # Retain receipts before the deadline even if parsing
                        # finishes late; report finalization lag separately.
                        self._finish_capture_locked(self._capture_deadline)
                    self._condition.notify_all()
        except BaseException as exc:
            with self._condition:
                self._error = exc
                self._mode = self.DISCARD
                self._condition.notify_all()


def discard_fresh_frames(
    receiver: ContinuousReceiver, n: int, timeout_s: float = 10.0
) -> Dict[str, int]:
    """Wait for warmup discards, with a finite timeout."""
    return receiver.wait_for_discarded_frames(n, timeout_s)


def capture_frames(
    receiver: ContinuousReceiver, duration_s: float, settling_frames_discarded: int = 0,
) -> Tuple[np.ndarray, float, Dict[str, Any]]:
    receiver.start_recording(duration_s, settling_frames_discarded)
    return receiver.wait_for_recording()


def summarize_capture(
    frames: List[np.ndarray], counters: List[int], stats: Dict[str, Any],
) -> Tuple[np.ndarray, float, Dict[str, Any]]:
    """Compute capture diagnostics after recording ends."""
    if not frames:
        raise RuntimeError("No valid frames captured. Check port, packet format, CRC, and firmware.")

    frames_np = np.stack(frames, axis=0)
    counters_np = np.asarray(counters, dtype=np.uint32)
    counter_values = counters_np.astype(np.int64)
    steps = (counter_values[1:] - counter_values[:-1]) & 0xFFFFFFFF
    missing = (steps - 1) & 0xFFFFFFFF
    counter_skips = int(missing.sum())
    fps = len(frames_np) / max(stats["actual_duration_s"], 1e-9)
    # Inclusive uint32 span assumes no firmware reset and fewer than 2**32
    # USB-send attempts in the capture. Failed scans do not increment this counter.
    counter_span_frames = ((int(counters_np[-1]) - int(counters_np[0])) & 0xFFFFFFFF) + 1
    valid_frame_fraction = len(frames_np) / counter_span_frames

    stats = {
        **stats,
        "frames": int(len(frames_np)),
        "fps": float(fps),
        "counter_skips": counter_skips,
        "counter_discontinuities": int(np.count_nonzero(missing)),
        "largest_counter_jump": int(steps.max()) if len(steps) else 0,
        "largest_missing_counter_gap": int(missing.max()) if len(missing) else 0,
        "first_counter": int(counters_np[0]),
        "last_counter": int(counters_np[-1]),
        "counter_span_frames": counter_span_frames,
        "valid_frame_fraction": float(valid_frame_fraction),
        "valid_frame_percent": float(100.0 * valid_frame_fraction),
        "counters": counters_np,
    }
    return frames_np, fps, stats
