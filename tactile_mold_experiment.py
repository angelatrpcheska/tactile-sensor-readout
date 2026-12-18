#!/usr/bin/env python3
"""Record repeatable tactile mold measurements at full USB frame rate.

Acquisition uses tactile_reader.py; check_tactile_noise.py supplies the JSON
metadata helper. The live viewer instead discards intermediate
frames to keep the display responsive.

For each independent placement, record in order:
    1. unloaded baseline (mold removed)
    2. steady contact (mold and known load applied)
    3. unloaded recovery (mold and load removed)

Press ENTER to confirm each stable state. The receiver drains and discards
packets during repositioning and settling. Each phase uses a separate host-timed
capture window and saves raw frames and counters. Load onset and removal are
not sample-aligned; this protocol measures steady states, not response time.

Examples:
    python tactile_mold_experiment.py --port /dev/cu.usbmodemXXXX \\
      --mold_id three_stripe --load_g 200 --repeats 1 --baseline_sec 2 \\
      --contact_sec 2 --recovery_sec 2 --trial_name mold_pilot --out_root thesis_experiments

    python tactile_mold_experiment.py --port /dev/cu.usbmodemXXXX \\
      --mold_id three_stripe --load_g 200 --repeats 10 --trial_name mold_200g \\
      --baseline_sec 3 --contact_sec 3 --recovery_sec 3 \\
      --reference_mask reference_12x32.npy --out_root thesis_experiments

The optional reference must be a correctly oriented 12x32 binary array.
Without it, predicted masks are saved but IoU and Dice are not calculated.
"""

import argparse
import csv
import json
import platform
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import serial

try:
    from tactile_reader import (
        TactilePacketReader,
        ContinuousReceiver,
        discard_fresh_frames,
        capture_frames,
    )
    from check_tactile_noise import json_safe
except ImportError as exc:
    raise SystemExit(
        "Could not import tactile helpers. Place this file in the same folder "
        "as tactile_reader.py and check_tactile_noise.py and run it there. "
        f"Underlying error: {exc}"
    )

from tactile_experiment import (
    DIAGNOSTIC_KEYS, add_acquisition_arguments, validate_acquisition_arguments,
    reader_options, phase_diagnostics, print_phase_diagnostics, experiment_metadata,
)

ROWS, COLS = 12, 32


def args_parser(argv=None):
    p = argparse.ArgumentParser(description="Repeatable three-phase tactile mold measurements")
    add_acquisition_arguments(p)
    p.add_argument('--header_size', type=int, default=None)
    p.add_argument('--sensor', choices=('left', 'right'), default=None,
                   help='Sensor under the mold; required for dual acquisition')
    p.add_argument('--port', required=True, help='Serial port, e.g. /dev/cu.usbmodem...')
    p.add_argument('--baud', type=int, default=115200, help='USB CDC setting (usually not throughput limiting)')
    p.add_argument('--serial_timeout', type=float, default=0.02)
    p.add_argument('--mold_id', required=True, help='Documented mold identifier')
    p.add_argument('--load_g', type=float, required=True, help='Mass added on mold in grams; not calibrated force')
    p.add_argument('--repeats', type=int, default=10, help='Number of independent mold placements')
    p.add_argument('--baseline_sec', type=float, default=3.0)
    p.add_argument('--contact_sec', type=float, default=3.0)
    p.add_argument('--recovery_sec', type=float, default=3.0)
    p.add_argument('--settle_sec', type=float, default=0.5, help='Additional settling after user confirms')
    p.add_argument('--warmup_frames', type=int, default=30)
    p.add_argument('--threshold', type=float, default=500.0,
                   help='Positive baseline-subtracted counts considered active')
    p.add_argument('--signal_vmax', type=float, default=2200.0,
                   help='Fixed upper display scale for signal heatmaps')
    p.add_argument('--reference_mask', default=None,
                   help='Optional aligned 12x32 binary .npy/.csv/.png mask')
    p.add_argument('--trial_name', default='mold_test')
    p.add_argument('--out_root', default='thesis_experiments')
    p.add_argument('--notes', default='', help='Rigid mount, orientation, mold details, etc.')
    a = p.parse_args(argv)
    validate_acquisition_arguments(p, a)
    if a.protocol == 'dual' and a.sensor is None:
        p.error('--sensor left|right is required for dual mold acquisition')
    if a.protocol == 'single' and a.sensor is not None:
        p.error('--sensor applies only to dual acquisition; single mode has no LEFT/RIGHT identity')
    if a.repeats < 1 or a.warmup_frames < 1:
        p.error('repeats and warmup_frames must be positive')
    if min(a.baseline_sec, a.contact_sec, a.recovery_sec) <= 0 or a.settle_sec < 0:
        p.error('durations must be positive; settle_sec cannot be negative')
    if a.load_g < 0 or a.threshold < 0 or a.signal_vmax <= 0:
        p.error('load_g, threshold must be nonnegative; signal_vmax must be positive')
    return a


def load_reference(path):
    if path is None:
        return None
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Reference mask does not exist: {path}')
    if path.suffix.lower() == '.npy':
        arr = np.load(path, allow_pickle=False)
    elif path.suffix.lower() == '.csv':
        arr = np.loadtxt(path, delimiter=',')
    elif path.suffix.lower() in ('.png', '.bmp', '.tif', '.tiff'):
        import cv2
        arr = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if arr is None:
            raise ValueError(f'Could not load reference image: {path}')
    else:
        raise ValueError('Reference mask must be a .npy, .csv or grayscale image')
    if arr.shape != (ROWS, COLS):
        raise ValueError(f'Reference shape {arr.shape}; expected ({ROWS}, {COLS}). '
                         'Convert and align the DXF-derived reference to the sensor grid first.')
    if not np.all(np.isfinite(arr)):
        raise ValueError('Reference mask includes NaN or infinite values')
    return np.asarray(arr > 0, dtype=bool)


def select_experiment_sensor(frames, protocol, sensor):
    """Return a view for evaluation; complete dual raw recordings remain intact."""
    if protocol == 'single':
        if frames.ndim != 3 or frames.shape[1:] != (ROWS, COLS):
            raise ValueError(f'Unexpected single recording shape: {frames.shape}')
        return frames
    if protocol != 'dual' or sensor not in ('left', 'right'):
        raise ValueError('Dual evaluation requires an explicit left/right sensor')
    if frames.ndim != 4 or frames.shape[1:] != (2, ROWS, COLS):
        raise ValueError(f'Unexpected dual recording shape: {frames.shape}')
    return frames[:, 0 if sensor == 'left' else 1]


def summary_matrix_stats(arr):
    return {
        'min': float(np.min(arr)), 'median': float(np.median(arr)),
        'mean': float(np.mean(arr)), 'max': float(np.max(arr)),
    }


def calculate_results(baseline_frames, contact_frames, recovery_frames, threshold, reference=None):
    """Compute steady-state mean maps and threshold the positive contact response."""
    for label, frames in [('baseline',baseline_frames),('contact',contact_frames),('recovery',recovery_frames)]:
        if frames.ndim != 3 or frames.shape[1:] != (ROWS, COLS) or frames.shape[0] == 0:
            raise ValueError(f'{label} frames have unexpected shape {frames.shape}')
    baseline_mean = baseline_frames.mean(axis=0, dtype=np.float64)
    contact_mean = contact_frames.mean(axis=0, dtype=np.float64)
    recovery_mean = recovery_frames.mean(axis=0, dtype=np.float64)
    baseline_std = baseline_frames.std(axis=0, dtype=np.float64)
    delta = contact_mean - baseline_mean  # Positive ADC changes indicate activation.
    recovery_delta = recovery_mean - baseline_mean
    active = delta >= threshold
    metrics = {
        'threshold_adc_counts': float(threshold),
        'active_taxels': int(active.sum()),
        'signal_positive_max_counts': float(max(delta.max(), 0.0)),
        'signal_signed_min_counts': float(delta.min()),
        'signal_signed_mean_counts': float(delta.mean()),
        'signal_mean_in_active_taxels_counts': float(delta[active].mean()) if active.any() else None,
        'baseline_median_temporal_std_counts': float(np.median(baseline_std)),
        'baseline_max_temporal_std_counts': float(np.max(baseline_std)),
        'recovery_median_absolute_change_counts': float(np.median(np.abs(recovery_delta))),
        'recovery_max_absolute_change_counts': float(np.max(np.abs(recovery_delta))),
        'recovery_mean_absolute_change_counts': float(np.mean(np.abs(recovery_delta))),
        'baseline_mean': summary_matrix_stats(baseline_mean),
        'contact_mean': summary_matrix_stats(contact_mean),
        'recovery_mean': summary_matrix_stats(recovery_mean),
        'near_high_saturation_contact_taxels': int(np.sum(contact_mean >= 4050)),
        'near_low_saturation_contact_taxels': int(np.sum(contact_mean <= 20)),
    }
    if reference is not None:
        intersection = int(np.logical_and(active, reference).sum())
        union = int(np.logical_or(active, reference).sum())
        total = int(active.sum() + reference.sum())
        metrics.update({
            'reference_taxels': int(reference.sum()),
            'intersection_taxels': intersection,
            'union_taxels': union,
            'iou': float(intersection / union) if union else None,
            'dice': float(2.0 * intersection / total) if total else None,
        })
    matrices = dict(baseline_mean=baseline_mean, contact_mean=contact_mean,
                    recovery_mean=recovery_mean, baseline_std=baseline_std,
                    delta=delta, recovery_delta=recovery_delta,
                    active_mask=active.astype(np.uint8))
    return matrices, metrics


def save_figure(path, arr, label, vmin, vmax):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 4))
        img = ax.imshow(arr, origin='upper', interpolation='nearest', aspect='auto',
                        vmin=vmin, vmax=vmax)
        fig.colorbar(img, ax=ax, label=label)
        ax.set_xlabel('Column (0–31)')
        ax.set_ylabel('Row (0–11)')
        ax.set_xticks(range(0, 32, 2))
        ax.set_yticks(range(0, 12, 1))
        fig.tight_layout()
        fig.savefig(path, dpi=180)
        plt.close(fig)
    except ImportError:
        print('[WARN] matplotlib not installed; numerical arrays saved, heatmap PNG omitted.')


def record_phase(receiver, name, seconds, settle):
    descriptions = {
        'baseline': 'REMOVE the mold and load; sensor completely unloaded and stable.',
        'contact': 'APPLY the mold and known load; hands off; load stable.',
        'recovery': 'REMOVE the mold and load completely; sensor unloaded and stable.',
    }
    input(f'  {name.upper()}: {descriptions[name]}\n  Press ENTER when ready...')
    # The receiver keeps draining during setup and settling.
    before = receiver.snapshot_stats()['valid_frames_discarded']
    if settle:
        time.sleep(settle)
    discarded = receiver.snapshot_stats()['valid_frames_discarded'] - before
    frames, fps, stats = capture_frames(receiver, seconds, discarded)
    stats = phase_diagnostics(stats, receiver.reader)
    print_phase_diagnostics(stats)
    print(f'    -> {len(frames)} frames / {stats["actual_duration_s"]:.3f} s '
          f'({fps:.2f} Hz), counter skips={stats["counter_skips"]}, '
          f'CRC errors={stats["crc_errors"]}')
    # uint16 stores the 12-bit ADC values exactly.
    if frames.min() < 0 or frames.max() > 4095:
        raise ValueError('Unexpected ADC values outside 0..4095')
    return frames.astype(np.uint16, copy=False), stats


def save_trial(directory, trial_number, measurements, stats, matrices, metrics, a, reference, acquisition_metadata):
    directory.mkdir(parents=True, exist_ok=False)
    saved = {}
    for phase in ('baseline', 'contact', 'recovery'):
        frames, meta = measurements[phase], stats[phase]
        saved[f'{phase}_frames'] = frames
        saved[f'{phase}_counters'] = meta['counters']
    saved.update(matrices)
    saved.update(selected_sensor=np.array(a.sensor.upper() if a.sensor else 'SINGLE'),
                 protocol=np.array(a.protocol), wire_format=np.array(a.wire_format))
    if reference is not None:
        saved['reference_mask'] = reference.astype(np.uint8)
    np.savez_compressed(directory/'measurements.npz', **saved)
    metadata = {
        'trial_index':trial_number, 'recorded_at':datetime.now().isoformat(timespec='seconds'),
        'mold_id':a.mold_id, 'load_g':a.load_g, 'notes':a.notes,
        'selected_sensor':a.sensor.upper() if a.sensor else 'SINGLE',
        'selected_sensor_index':(0 if a.sensor == 'left' else 1) if a.sensor else None,
        'acquisition':acquisition_metadata,
        'raw_array_shapes':{phase:list(frames.shape) for phase,frames in measurements.items()},
        'evaluation_shape':[ROWS,COLS],
        'sensor_shape':[ROWS,COLS], 'orientation':'rows x columns, left/right flipped to match viewer',
        'statistical_definitions':'Per-taxel float64 means; baseline population temporal STD ddof=0; signed contact/recovery minus baseline; IoU=intersection/union, Dice=2*intersection/(active+reference); empty denominators remain None.',
        'signal_definition':'mean ADC during stable contact minus mean unloaded ADC before contact',
        'threshold_rule':'signal >= threshold; signed positive response only',
        'timing_note':'Host-timed steady-state intervals, no per-frame MCU timestamps or actuation onset',
        'phases':{name:{k:v for k,v in json_safe(s).items() if k != 'counters'}
                  for name,s in stats.items()},
        'metrics': metrics,
    }
    (directory/'trial_summary.json').write_text(json.dumps(metadata,indent=2), encoding='utf-8')
    label = f' [{a.sensor.upper()}]' if a.sensor else ''
    save_figure(directory/'signal_delta_fixed.png', matrices['delta'], 'ADC counts (contact – baseline)' + label,
                -a.signal_vmax, a.signal_vmax)
    save_figure(directory/'positive_signal_fixed.png', np.maximum(matrices['delta'],0),
                'Positive ADC response' + label, 0, a.signal_vmax)
    save_figure(directory/'binary_contact_mask.png', matrices['active_mask'],
                'Activated taxels (0 / 1)' + label, 0, 1)
    print(f'  Saved: {directory}')


def write_session_csv(root, rows):
    if not rows:
        return
    cols = list(rows[0])
    with (root/'trial_results.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def main():
    a = args_parser()
    reference = load_reference(a.reference_mask)
    if reference is None:
        print('[INFO] No aligned 12x32 reference mask: IoU / Dice are deliberately not calculated.')
    if a.threshold != 500:
        print('[INFO] This run uses a different ADC threshold than the 500-count ERK value.')
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    safe_name = re.sub(r'[^A-Za-z0-9_-]', '_', a.trial_name)
    root = Path(a.out_root)/f'{safe_name}_{stamp}'
    root.mkdir(parents=True,exist_ok=False)
    acquisition_info = experiment_metadata(a, TactilePacketReader(None, **reader_options(a)))
    (root/'session_config.json').write_text(json.dumps({
        'started_at':datetime.now().isoformat(timespec='seconds'),
        'args':vars(a), 'python':sys.version.split()[0], 'platform':platform.platform(),
        'acquisition':acquisition_info,
        'packet':('AA55 + uint32 counter + 576-byte packed12 payload + CRC16 CCITT-FALSE, 584 bytes'
                  if a.protocol == 'single' else f'{a.protocol}/{a.wire_format}; packet size range {acquisition_info["packet_size_range_bytes"]} bytes'),
        'selected_sensor':a.sensor.upper() if a.sensor else 'SINGLE',
        'notes':'Complete raw packets retained; selected-sensor maps include all 384 taxels. Contact onset and removal are NOT sample-aligned.',
    },indent=2), encoding='utf-8')
    if reference is not None:
        np.save(root/'reference_mask_12x32.npy', reference.astype(np.uint8))
    print(f'\n[INFO] Output directory: {root}\n'
          f'[INFO] {a.repeats} independent placements, {a.load_g:g} g, mold={a.mold_id}, '
          f'threshold={a.threshold:g} ADC counts')
    print('[INFO] Use a flat rigid support; keep the mold alignment and load consistent.')
    print('[INFO] Enter is pressed AFTER each physical state is established, not during motion.')
    ser = None
    receiver = None
    csv_rows = []
    try:
        ser = serial.Serial(a.port,a.baud,timeout=a.serial_timeout)
        ser.reset_input_buffer()
        ser.reset_output_buffer()
        receiver = ContinuousReceiver(TactilePacketReader(ser=ser, **reader_options(a)))
        receiver.start()
        discard_fresh_frames(receiver,a.warmup_frames,timeout_s=10.0)
        print(f'[INFO] Valid {a.protocol}/{a.wire_format} packets received. Warmup complete. Evaluating {a.sensor or "single sensor"}.')
        for i in range(1,a.repeats+1):
            print(f'\n========== Placement {i}/{a.repeats} ==========')
            measurements = {}
            stats = {}
            for phase, seconds in (('baseline',a.baseline_sec),('contact',a.contact_sec),('recovery',a.recovery_sec)):
                measurements[phase],stats[phase] = record_phase(receiver,phase,seconds,a.settle_sec)
            matrices, metrics = calculate_results(
                *(select_experiment_sensor(measurements[phase], a.protocol, a.sensor)
                  for phase in ('baseline','contact','recovery')),
                threshold=a.threshold,reference=reference)
            save_trial(root/f'trial_{i:03d}', i, measurements,stats,matrices,metrics,a,reference,acquisition_info)
            row = {
                'trial':i,'selected_sensor':a.sensor.upper() if a.sensor else 'SINGLE',
                'protocol':a.protocol,'wire_format':a.wire_format,'mold_id':a.mold_id,'load_g':a.load_g,'threshold_adc':a.threshold,
                'baseline_frames':len(measurements['baseline']),
                'contact_frames':len(measurements['contact']),
                'recovery_frames':len(measurements['recovery']),
                'baseline_fps':stats['baseline']['fps'],
                'contact_fps':stats['contact']['fps'],
                'recovery_fps':stats['recovery']['fps'],
                'baseline_counter_skips':stats['baseline']['counter_skips'],
                'contact_counter_skips':stats['contact']['counter_skips'],
                'recovery_counter_skips':stats['recovery']['counter_skips'],
                'crc_errors_total':sum(stats[k]['crc_errors'] for k in ('baseline','contact','recovery')),
                'active_taxels':metrics['active_taxels'],
                'max_positive_signal_adc':metrics['signal_positive_max_counts'],
                'baseline_median_std_adc':metrics['baseline_median_temporal_std_counts'],
                'recovery_median_abs_delta_adc':metrics['recovery_median_absolute_change_counts'],
                'iou':metrics.get('iou',''), 'dice':metrics.get('dice',''),
            }
            for phase in ('baseline', 'contact', 'recovery'):
                for key in (*DIAGNOSTIC_KEYS, 'requested_duration_s', 'actual_duration_s'):
                    row[f'{phase}_{key}'] = stats[phase][key]
            csv_rows.append(row)
            write_session_csv(root,csv_rows)
            print(f'  Activated taxels: {metrics["active_taxels"]}; '
                  f'max positive response: {metrics["signal_positive_max_counts"]:.1f} ADC')
            if reference is not None:
                print(f'  IoU: {metrics["iou"]}; Dice: {metrics["dice"]}')
            print(f'  Unloaded recovery, median |Δ|: '
                  f'{metrics["recovery_median_absolute_change_counts"]:.2f} ADC')
    except KeyboardInterrupt:
        print('\n[INFO] Interrupted. Previously completed trials remain saved.')
    finally:
        if receiver is not None:
            receiver.stop()
        if ser is not None:
            ser.close()
    print(f'\n[INFO] Completed {len(csv_rows)} trials. Results: {root}')


if __name__=='__main__':
    main()
