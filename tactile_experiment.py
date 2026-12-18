"""Configuration, provenance and diagnostics for the existing experiments.

Acquisition and compression state remain exclusively in tactile_reader.
"""

import subprocess
from pathlib import Path

import numpy as np

from tactile_reader import TactilePacketReader

SENSOR_NAMES = ("LEFT", "RIGHT")
DIAGNOSTIC_KEYS = (
    "frames", "fps", "crc_errors", "format_errors", "counter_skips",
    "counter_discontinuities", "timeouts", "sync_bytes_discarded",
    "host_discarded_valid_frames",
    "reference_misses", "full_frames", "delta_frames", "packet_bytes",
    "average_decoded_packet_bytes", "decoded_bytes_per_second",
    "fixed_reference_packet_bytes", "packet_size_reduction_fraction",
)


def add_acquisition_arguments(parser):
    parser.add_argument("--protocol", choices=("single", "dual"), default="single")
    parser.add_argument("--wire-format", choices=("fixed", "delta4"), default="fixed")
    parser.add_argument("--nominal-hz", type=float, default=None,
                        help="Document the configured MCU target rate; does not control acquisition")


def reader_options(args):
    return dict(
        rows=getattr(args, "rows", 12), cols=getattr(args, "cols", 32),
        header_size=getattr(args, "header_size", None),
        crc_size=getattr(args, "crc_size", 2),
        payload_format=getattr(args, "payload_format", "packed12"),
        order=getattr(args, "order", "col-major"),
        flip_lr=not getattr(args, "no_flip_lr", False),
        adc_max=getattr(args, "adc_max", 4095),
        protocol=args.protocol, wire_format=args.wire_format,
    )


def validate_acquisition_arguments(parser, args):
    if args.nominal_hz is not None and (not np.isfinite(args.nominal_hz) or args.nominal_hz <= 0):
        parser.error("--nominal-hz must be finite and positive")
    try:
        # Constructor validation performs no I/O. Keep protocol rules in one place.
        TactilePacketReader(ser=None, **reader_options(args))
    except ValueError as exc:
        parser.error(str(exc))
    return args


def phase_diagnostics(stats, reader):
    """Add application packet metrics; never describe them as USB bus traffic."""
    result = dict(stats)
    compressed = reader.wire_format == "delta4"
    for key in ("reference_misses", "full_frames", "delta_frames"):
        result[key] = stats.get(key, 0) if compressed else None
    count = (result["full_frames"] + result["delta_frames"]
             if compressed else stats["frames"])
    packet_bytes = stats.get("packet_bytes", 0) if compressed else count * reader.packet_size
    average = packet_bytes / count if count else None
    duration = stats["actual_duration_s"]
    reference = 1160 if reader.protocol == "dual" else reader.packet_size
    result.update(
        packet_bytes=int(packet_bytes), average_decoded_packet_bytes=average,
        decoded_bytes_per_second=packet_bytes / duration if duration > 0 else None,
        fixed_reference_packet_bytes=reference,
        packet_size_reduction_fraction=1 - average / reference if average is not None else None,
    )
    return result


def print_phase_diagnostics(stats):
    for key in DIAGNOSTIC_KEYS:
        value = stats[key]
        print(f"{key}: {'unavailable' if value is None else value}")


def experiment_metadata(args, reader):
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent,
            capture_output=True, text=True, check=True, timeout=2,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        commit = None
    try:
        dirty = bool(subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=normal"],
            cwd=Path(__file__).resolve().parent, capture_output=True, text=True,
            check=True, timeout=2,
        ).stdout)
    except (OSError, subprocess.SubprocessError):
        dirty = None
    return dict(
        protocol=reader.protocol, wire_format=reader.wire_format,
        sensor_names=list(SENSOR_NAMES) if reader.protocol == "dual" else ["SINGLE"],
        frame_shape=[2, reader.rows, reader.cols] if reader.protocol == "dual" else [reader.rows, reader.cols],
        raw_dtype="uint16", counter_dtype="uint32",
        frame_rate_unit="paired frames/s" if reader.protocol == "dual" else "frames/s",
        crc_size_bytes=reader.crc_size,
        crc_algorithm=("CRC16-CCITT-FALSE over mode+counter+length+payload" if reader.wire_format == "delta4"
                       else "CRC16-CCITT-FALSE over counter+payload") if reader.crc_size else "none",
        orientation=f"{reader.order} firmware scan mapped to rows x columns; flip_lr={reader.flip_lr}",
        nominal_acquisition_hz=args.nominal_hz,
        packet_size_range_bytes=[reader.min_packet_size, reader.max_packet_size],
        header_size_bytes=reader.header_size, software_git_commit=commit,
        software_worktree_dirty=dirty,
        software_worktree_note="Commit identifies HEAD; local uncommitted changes may be present.",
        timing="Host monotonic receipt windows, not MCU sampling timestamps.",
        counter_note="Delta4 counters advance after successful USB submission; gaps cannot detect all scheduled acquisition losses. Backward resets and duplicates inflate the existing unsigned gap diagnostic.",
        throughput_note="Decoded application packet bytes, excluding rejected packets; not physical USB bus traffic.",
    )
