
# Tactile sensor readout

Acquisition, visualization, and analysis software for a **12 × 32 flexible
piezoresistive tactile sensor** with 384 sensing elements (taxels), including
paired LEFT/RIGHT acquisition of two matrices. A custom
STM32 readout system streams tactile measurements over USB serial at
approximately **1 kHz**, using packed 12-bit ADC samples and CRC-16 validation.
The Python software provides real-time contact visualization, measurement
recording, and offline analysis.

This repository contains the host-side Python software. STM32 firmware is not
included.

## Current software features

- High-rate tactile acquisition at **1 kHz**, experimentally validated.
- Real-time heatmaps with baseline subtraction, snapshots, and frame diagnostics.
- Noise, drift, saturation, and contact-signal measurements in ADC counts.
- Repeated mold experiments with baseline, contact, and recovery recordings.
- Offline IoU/Dice evaluation, threshold sensitivity analysis, and thesis figures.
- Automated protocol and acquisition tests with simulated serial communication,
  including recovery from corrupted packets and timeout handling.

## Repository structure

```text
.
├── view_tactile.py                  # Unified single/dual fixed/delta4 viewer
├── tactile_reader.py                # Shared decoder and continuous receiver
├── tactile_experiment.py            # Experimental configuration and diagnostics
├── read_tactile_threaded.py          # Original fixed single-sensor viewer
├── check_tactile_noise.py            # Supported measurement receiver
├── tactile_mold_experiment.py        # Supported contact experiments
├── legacy/                           # Archived original 100 Hz software
│   ├── README.md
│   ├── read_tactile_threaded_100Hz.py
│   └── check_tactile_noise_100Hz.py
├── analysis/
│   ├── calculate_iou_dice.py         # Snapshot-based evaluation
│   ├── calculate_iou_dice_thesis.py  # Numerical trial evaluation
│   ├── analyze_threshold_sensitivity.py
│   ├── plot_tactile_results.py
│   └── plot_contact_thesis.py
├── tests/
│   ├── test_tactile_protocol.py
│   └── test_tactile_acquisition.py
├── requirements.txt                 # Runtime dependencies
├── requirements-dev.txt             # Runtime + testing dependencies
├── LICENSE                          # MIT license
└── .github/workflows/tests.yml
```

## Installation

Tested with Python 3.14.0. Compatibility with other Python versions has not
yet been verified. Run commands from the repository root:

```sh
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pip check
```

For runtime dependencies only, install `requirements.txt` instead. Dependencies
include NumPy, pyserial, OpenCV, Matplotlib, and Pillow.

## Communication protocol and acquisition frequency

The fixed-format protocols below begin with `AA 55` and a 32-bit frame counter.
The dual delta4 format adds mode and length fields, as documented below.

| Implementation | ADC payload | Integrity check | Frame size |
| --- | --- | --- | --- |
| Single fixed, supported | 384 packed 12-bit samples | CRC-16/CCITT-FALSE over counter and payload | 584 bytes |
| Original, archived | 384 little-endian uint16 samples | No CRC | 774 bytes |

The current protocol packs two 12-bit ADC samples into three bytes, reducing
the frame size from 774 to 584 bytes while adding CRC-16 error detection.
Together with optimized STM32 firmware, this supports acquisition at
approximately 1 kHz.

The root-level `read_tactile_threaded.py` retains the 584-byte single protocol.
`check_tactile_noise.py` and `tactile_mold_experiment.py` default to that protocol
and also support dual fixed and delta4 streams through explicit CLI options. [`legacy/`](legacy/README.md) preserves
earlier software for historical reference and reproducibility. Its original
774-byte uint16/no-CRC protocol requires the matching older STM32 firmware.

**Acquisition frequency is controlled by the STM32 firmware, not by the Python scripts.** The historical single firmware operated at approximately 1 kHz using the 584-byte packed-12-bit protocol; the current paired firmware targets 1 kHz using delta4. The archived 100 Hz scripts require the original STM32 firmware and are incompatible with the current implementation.

### Acquisition performance

A continuous 180-second no-contact measurement with the current firmware
produced the following results:

| Metric | Measured result |
| --- | ---: |
| Recording duration | 180 s |
| Valid frames captured | 179,995 |
| Valid frame rate | **999.97 Hz** |
| Frame-counter discontinuities | 0 |
| CRC and packet-format errors | 0 |
| Serial timeouts | 0 |
| Host valid frames dropped | 0 |

The receiver recorded all expected transmitted frames within the captured
counter range, with no detected communication errors or frame losses.
The STM32 frame counter tracks completed scans passed to the transmission
function and cannot independently detect failed sensor scans.

The measurement receiver records incoming frames for analysis, while the
real-time viewer prioritizes the newest available frame for responsive
visualization. GUI refresh rate is therefore lower than the sensor acquisition
rate.

These results were obtained from a physical sensor measurement and describe
performance under the tested conditions. The automated tests use simulated
serial communication and do not independently verify hardware performance.
These recorded results apply to the single-sensor, 584-byte stream. They do
not establish sustained dual-sensor/delta4 operation at 1 kHz or zero frame loss.

## Unified interactive viewer

The new `view_tactile.py` uses `ContinuousReceiver` for acquisition and
`tactile_visualization.py` for rendering. The original viewers remain unchanged
as references until the new application has been validated on hardware.

```sh
python view_tactile.py
python view_tactile.py --port PORT --protocol single
python view_tactile.py --port PORT --protocol dual --sensor both
python view_tactile.py --port PORT --protocol dual --sensor right
python view_tactile.py --port PORT --protocol dual --wire-format delta4
python view_tactile.py --port PORT --protocol dual --wire-format fixed
```

The viewer defaults to `/dev/cu.usbmodem2077388A45461`, `--protocol dual` and
`--wire-format delta4`, matching the final compressed firmware. Override
`--port` if the device path changes. Selecting `--protocol single` defaults to
`--wire-format fixed` for the original single-sensor firmware. For the original
fixed-size dual stream, specify `--protocol dual --wire-format fixed`.
`--sensor` applies only to dual mode. The shared reader API and existing
measurement scripts retain their single-sensor, fixed-format defaults.
Keys `1`, `2`, and `3` select LEFT, RIGHT, and BOTH without reopening USB.
Keys `b`, `r`, `s`, and `q` recalibrate, toggle raw/delta, save, and quit.
Single mode assigns no physical finger identity. Both dual sensors participate
in calibration and shared dynamic color scaling even when one panel is hidden.

The default baseline is a median of 180 fresh preview frames, as in the original
viewers. The GUI refresh cap is 60 Hz; `--display_hz 0` removes it. Neither this
option nor sensor selection changes firmware acquisition timing. `--show_adc`,
`--show_header`, `--dynamic`, `--no_baseline`, and `--no_display` remain available.

Coordinates are explicit: the receiver already maps firmware taxel `[column c,
row r]` to mirrored `[row r, column 31-c]`. Single rendering uses that matrix
directly; dual rendering rotates once counterclockwise, placing the taxel at
screen `[row c, column r]`. LEFT and RIGHT retain sensor indices 0 and 1.

Snapshots retain the three original fixed-scale PNG views and add numerical
`tactile_data.npz` in single mode too. Dual numerical arrays include both sensors
regardless of panel selection. For compatibility with the original dual viewer,
`raw`, `baseline`, and signed, unthresholded `delta` use firmware scan order:
`(32,12)` for single and `(2,32,12)` for dual. NPZ metadata records protocol,
selection, frame counter, local sequence and host receipt time. Receipt time is
not physical sampling time. PNGs show the selected panels.

Diagnostics distinguish valid received packet/pair rates, preview omissions,
counter gaps, CRC/format errors, synchronization discards, timeouts and receipt
age. Headless mode preserves the original protocol-specific calibration policy:
single mode can calibrate, while dual mode only receives and reports diagnostics.

### Compressed dual stream

The shared receiver supports the STM32 full/delta stream with no version byte
and one packet counter. The unified viewer selects this format by default;
direct shared-reader callers select `protocol="dual", wire_format="delta4"`.
The standalone `read_tactile_threaded.py` and
`read_tactile_dual_threaded.py` viewers retain their original fixed protocols.

| Offset | Field |
| --- | --- |
| 0–1 | Sync `AA 55` |
| 2 | Mode: 0 full, 1 delta |
| 3–6 | Current packet counter, uint32 little-endian |
| 7–8 | Payload length in bytes, uint16 little-endian |
| 9 onward | Payload, then little-endian CRC-16/CCITT-FALSE |

CRC covers mode, counter, length and payload, excluding sync and CRC itself.
Full packets contain 1,152 packed-12 payload bytes (1,163 bytes total), in
complete LEFT-then-RIGHT, column-then-row order. They retain the existing
two-values-in-three-bytes packing.

Delta packets use high-nibble-first codes: 0–7 represent changes 0 through +7,
9–15 represent −7 through −1, and 8 introduces three nibbles containing an
absolute 12-bit ADC value, most significant nibble first. Decode exactly 768
taxels; an unused final low nibble must be zero. The firmware falls back to a
full packet when compression is not smaller, so delta payloads are 384–1,151
bytes and complete packets span 395–1,163 bytes.

A delta references the immediately preceding transmitted packet. Its counter
must follow the last decoded counter modulo 2^32. On startup, a lost reference
or malformed delta, the receiver skips dependent deltas until a valid full
packet arrives. Full packets independently establish a reference, including
after MCU counter resets. The firmware currently sends recovery full packets
at least every 100 accepted transmissions.

Every packet is decoded even when the GUI omits its image or acquisition is
outside a recording interval. Recalibrating the displayed baseline does not
reset the decoder reference. Diagnostics add decoded full/delta counts,
reference misses and average decoded packet size; numerical snapshots include
`wire_format` metadata. Capture rates still need validation on the physical
device; automated tests use simulated serial input.

## Current sensor usage

Replace `PORT` with the device's serial port, such as `/dev/ttyACM0`,
`/dev/cu.usbmodem…`, or `COM3`.

```sh
python read_tactile_threaded.py --port PORT
python check_tactile_noise.py --port PORT --skip_touch --out_root thesis_noise

# Example contact experiment
python tactile_mold_experiment.py --port PORT \
  --mold_id three_stripe --load_g 200 --repeats 1
```

Keep the sensor unloaded while the viewer captures its baseline. Noise commands
above record a no-touch baseline; omit `--skip_touch` to include contact recording.
Mold experiments prompt for each baseline, contact, and recovery state. Supply
the actual mold identifier and applied mass; `--load_g` records grams, not
calibrated force. Capture windows describe steady states, not load-onset timing.

The viewer retains the newest frame for responsive display; the measurement
receiver retains frames for analysis and reports acquisition diagnostics.
Snapshots default to `tactile_snapshots_iou/`, and mold recordings to
`thesis_experiments/`.

## Offline analysis

Replace `SESSION`, `RUN`, and reference paths with existing local inputs.
Trial analysis accepts an extracted session directory or a ZIP archive.

`analysis/calculate_iou_dice.py` supports **single-sensor, landscape 12x32 PNG
snapshots only**. Dual-mode PNGs are unsupported, including images showing
only the selected LEFT or RIGHT sensor: they use rotated panels and different
headers. Changing `--heatmap-top` does not make them compatible with this
single-sensor extractor. Do not use dual-mode PNGs as input to this script.

```sh
python analysis/calculate_iou_dice.py --root tactile_snapshots_iou \
  --reference-mask /path/to/reference.npy --heatmap-top 0

python analysis/calculate_iou_dice_thesis.py \
  --data thesis_experiments/SESSION --reference /path/to/reference.npy \
  --out thesis_experiments/SESSION_reference_results

python analysis/analyze_threshold_sensitivity.py \
  --data thesis_experiments/SESSION --reference /path/to/reference.npy \
  --out thesis_experiments/SESSION_threshold_analysis

python analysis/plot_tactile_results.py thesis_noise/RUN/noise_results.npz \
  --all --timeseries

python analysis/plot_contact_thesis.py --results thesis_experiments/SESSION \
  --reference /path/to/reference.png --trial 1 \
  --output thesis_experiments/figures/contact_comparison
```

The single-sensor snapshot example uses `--heatmap-top 0` for the viewer's
default headerless single-sensor snapshots. Single-sensor snapshots saved with
`--show_header` have a 40-pixel header and require `--heatmap-top 40`. Check
historical snapshots for their actual format before analysis; do not assume
that a collection uses one format.

Choose a recorded trial for `--trial`. Relative input and output paths resolve
from the working directory; the snapshot evaluator's default root remains the
repository's `tactile_snapshots_iou/`. Run any script with `--help` for its options.

## Automated tests

```sh
python -m pytest -q tests/
```

The suite covers packet decoding, CRC,
orientation, corruption recovery, buffering, frame counters, capture boundaries,
deadlines, and receiver shutdown. Tests use simulated serial input and need no
STM32 hardware, serial port, private data, or graphical desktop. They do not
validate physical sensor performance.

[GitHub Actions](.github/workflows/tests.yml) runs on pushes, pull requests, and
manual dispatch using Ubuntu 24.04 and Python 3.14. It installs development
dependencies, runs `python -m pip check`, and executes the test command above,
with read-only repository permissions and a 10-minute timeout.

## Experimental data

Raw experimental recordings and generated figures are excluded.

## License

Licensed under the [MIT License](LICENSE).

## Experimental noise recordings with dual firmware

The existing noise recorder supports `--protocol single|dual` and
`--wire-format fixed|delta4`. Defaults remain **single/fixed** for historical
experiments. Headers resolve automatically (6 fixed, 9 delta4); explicit
`--header_size` remains supported where the selected protocol permits it.
Invalid combinations fail before opening serial. `--nominal-hz 1000` documents
an MCU setting supplied by the experimenter; it does not set the sampling rate.

```sh
# 60-second unloaded characterization of both sensors
.venv/bin/python check_tactile_noise.py \
  --port /dev/cu.usbmodem2077388A45461 --protocol dual --wire-format delta4 \
  --baseline_sec 60 --skip_touch --nominal-hz 1000 \
  --trial_name dual_unloaded_60s_1khz --out_root thesis_noise

# Baseline followed by stable touch/contact recording
.venv/bin/python check_tactile_noise.py \
  --port /dev/cu.usbmodem2077388A45461 --protocol dual --wire-format delta4 \
  --baseline_sec 60 --touch_sec 10 --nominal-hz 1000 \
  --trial_name dual_touch --out_root thesis_noise

# Replace RUN with the generated timestamped directory
.venv/bin/python analysis/plot_tactile_results.py \
  thesis_noise/RUN/noise_results.npz --sensor left --duration-sec 60 --all --timeseries
.venv/bin/python analysis/plot_tactile_results.py \
  thesis_noise/RUN/noise_results.npz --sensor right --duration-sec 60 --all --timeseries
.venv/bin/python analysis/plot_tactile_results.py \
  thesis_noise/RUN/noise_results.npz --sensor both --duration-sec 60 --all --timeseries
```

Dual noise output:

```text
thesis_noise/TRIAL_TIMESTAMP/
  noise_results.npz             # Complete paired raw data and statistical maps
  run_summary.json             # Acquisition metadata and per-sensor summaries
  LEFT/                        # Historical report filenames, evaluated on LEFT
    run_summary.json
    thesis_summary.txt
    thesis_summary.csv
    per_taxel_results.csv
    baseline_mean_raw_fixed.png # Plus existing noise, drift, saturation/touch PNGs
  RIGHT/                       # Same report files evaluated on RIGHT
```

NPZ `baseline_frames` and optional `touch_frames` are exact uint16 ADC arrays
`(N,2,12,32)`. Matching `baseline_counters` and optional `touch_counters` are
uint32 `(N,)`, one counter per pair. Maps `baseline_mean`, `baseline_median`,
`noise_std`, `noise_p2p`, `baseline_drift`, `baseline_abs_drift`, and optional
`touch_mean`, `delta`, `abs_delta`, `snr`, `reliable` have shape `(2,12,32)`.
Additional non-object metadata arrays are `protocol`, `wire_format`, and
`sensor_names`. Index 0 is LEFT, index 1 RIGHT. Raw data is stored once at the
root, without filtering, subtraction, thresholding or clipping.

Single recordings retain `(N,rows,cols)` raw arrays, 2-D maps, and the original
report filenames at the run root. Experimental coordinates are receiver
`[row, mirrored_column]`, with no viewer portrait rotation or snapshot scan-order
conversion. Noise maps and offline comparison plots use common scales across
LEFT/RIGHT. Offline plotting defaults to both sensors for dual files, with
separate subdirectories and an additional side-by-side standard-deviation figure.
Historical single-sensor NPZ files need no sensor option.

Statistics are unchanged: population temporal STD (`ddof=0`), max-minus-min
peak-to-peak, second-half minus first-half mean drift (zero below four samples),
touch-minus-baseline mean signal, and `abs(signal)/(baseline_std+1e-6)` SNR.
Existing saturation/reliability comparisons and fixed recorder scales are retained.

Phase JSON, CSV and text reports include effective received frame rate, CRC and
format errors, counter gaps/discontinuities, timeouts, synchronization discards,
host discards, and compression metrics. `packet_bytes` counts successfully decoded
application packets; average size is `packet_bytes/(full_frames+delta_frames)`
for delta4. `decoded_bytes_per_second` is application throughput, **not USB bus
traffic**. `packet_size_reduction_fraction` compares against 1,160 bytes for dual
fixed packets. For fixed streams, byte totals are derived from valid frame count
and known packet size; compression-only counters are unavailable (`null` in JSON,
empty CSV cells), not measured zero. Undefined averages/rates use `null`.

The receiver decodes continuously during prompts, settling and result processing,
preserving delta references across recording boundaries. Every valid packet in a
recording window is retained; preview omissions are unrelated to recording losses.
Timing is host receipt timing, not MCU sampling or physical load-onset timing.
Delta4 counters advance after successful USB submission: zero counter gaps cannot
prove every scheduled acquisition was transmitted. Firmware debugger diagnostics
are needed independently. The pre-existing unsigned counter-gap diagnostic still
misinterprets backward resets and duplicates; normal uint32 wrap works.

Initial unloaded dual/delta4 hardware observations reported about 1,000 pairs/s,
about 404 decoded bytes/packet, zero CRC errors, counter gaps and reference misses,
and no additional pending losses reported by MCU diagnostics during reception.
These observations do not establish sustained loss-free operation for all loads,
recording durations or host conditions.

All captures remain in memory. A 60-second dual phase at 1 kHz contains 92.16 MB
of raw ADC data, plus counters, frame objects, stacking and statistical temporaries.
Dual noise statistics are evaluated per sensor to limit temporary allocations.
Processing and saving run outside the receiver thread while decoding continues.
Long drift recordings can exhaust RAM (one hour raw dual data is 5.53 GB);
chunked/hour-scale storage is not implemented. Interrupted incomplete recordings
are not checkpointed. Timestamped run directories protect historical recordings;
choose separate output paths when regenerating analysis figures.

## Mold experiments: one evaluated sensor, both acquired

Mold acquisition uses the same protocol options and single/fixed defaults as
noise acquisition. Dual mode **requires** `--sensor left|right`; single mode
needs no sensor selection and assigns no physical LEFT/RIGHT identity.
The unselected sensor never participates in means, masks, thresholds, recovery
statistics, IoU or Dice. Both sensors are still completely decoded and recorded.

```sh
# LEFT under the mold; record both sensors, evaluate LEFT only
.venv/bin/python tactile_mold_experiment.py \
  --port /dev/cu.usbmodem2077388A45461 --protocol dual --wire-format delta4 \
  --sensor left --mold_id three_stripe --load_g 200 --repeats 10 \
  --baseline_sec 3 --contact_sec 3 --recovery_sec 3 --threshold 500 \
  --nominal-hz 1000 --trial_name mold_LEFT --out_root thesis_experiments

# RIGHT under the mold; record both sensors, evaluate RIGHT only
.venv/bin/python tactile_mold_experiment.py \
  --port /dev/cu.usbmodem2077388A45461 --protocol dual --wire-format delta4 \
  --sensor right --mold_id three_stripe --load_g 200 --repeats 10 \
  --baseline_sec 3 --contact_sec 3 --recovery_sec 3 --threshold 500 \
  --nominal-hz 1000 --trial_name mold_RIGHT --out_root thesis_experiments

# Numerical evaluation: replace SESSION and the independently aligned reference
.venv/bin/python analysis/calculate_iou_dice_thesis.py \
  --data thesis_experiments/SESSION --reference reference_12x32.npy \
  --threshold 500 --out thesis_experiments/SESSION_reference_results
.venv/bin/python analysis/analyze_threshold_sensitivity.py \
  --data thesis_experiments/SESSION --reference reference_12x32.npy \
  --primary-threshold 500 --out thesis_experiments/SESSION_threshold_analysis \
  --figures-dir thesis_experiments/SESSION_threshold_figures
.venv/bin/python analysis/plot_contact_thesis.py \
  --results thesis_experiments/SESSION --reference reference_12x32.png \
  --trial 1 --threshold 500 --output thesis_experiments/SESSION_figures/contact

# Historical single/fixed workflows remain valid
.venv/bin/python check_tactile_noise.py --port PORT \
  --baseline_sec 60 --skip_touch --out_root thesis_noise
.venv/bin/python tactile_mold_experiment.py --port PORT \
  --mold_id three_stripe --load_g 200 --repeats 1
```

Keep the original baseline → steady contact → unloaded recovery sequence. The
operator confirms each stable state, followed by the configured settling time.
Each placement is independent. Use an existing aligned 12×32 reference for the
selected sensor; the other sensor needs no reference. `--load_g` describes mass,
not calibrated force. Single/fixed commands require matching historical firmware.

Mold output retains the original directory layout:

```text
thesis_experiments/TRIAL_TIMESTAMP/
  session_config.json
  reference_mask_12x32.npy       # Only when supplied
  trial_results.csv
  trial_001/
    measurements.npz
    trial_summary.json
    signal_delta_fixed.png
    positive_signal_fixed.png
    binary_contact_mask.png
  trial_002/                     # Subsequent complete placements
```

For **dual** acquisition, `baseline_frames`, `contact_frames`, `recovery_frames`
in `measurements.npz` contain complete raw uint16 `(N,2,12,32)` recordings.
Corresponding `*_counters` are uint32 `(N,)`. These keys describe acquired data;
there are no duplicated selected-sensor raw arrays. Select `frames[:,0]` for LEFT
or `frames[:,1]` for RIGHT when reanalyzing raw data. Historical single acquisition
retains `(N,12,32)` arrays under the same keys.

Evaluation maps `baseline_mean`, `contact_mean`, `recovery_mean`, `baseline_std`,
`delta`, `recovery_delta`, and `active_mask` remain **12×32**, referring only to
the selected sensor. Mean/STD/signed-difference maps are float64; `active_mask`
and optional `reference_mask` are uint8. Additional scalar NPZ metadata includes
`selected_sensor` (`LEFT`, `RIGHT`, or `SINGLE`), `protocol`, and `wire_format`.
JSON records raw dimensions, evaluated sensor/index, acquisition provenance,
phase diagnostics, timing, load, threshold and run configuration. All archives
load with `allow_pickle=False`.

The numerical mold analysis commands consume the same 12×32 keys as before.
New dual trials are labeled, for example, `trial_001_LEFT` in evaluation tables
and overlays. Contact and threshold figures identify the selected sensor.
Historical archives without sensor metadata retain their previous trial labels.
The contact mask still uses signed `mean(contact)-mean(baseline) >= 500` by
default; recovery is `mean(recovery)-mean(baseline)`. No median replacement,
absolute-value thresholding, filtering or normalization has been introduced.

The existing empty-mask conventions are deliberately unchanged: mold calculation
returns `None` for undefined IoU/Dice, numerical thesis evaluation uses NaN,
snapshot/threshold-sweep evaluation uses 1, and contact plotting can divide by
zero when both masks are empty. This remains a separate known issue. Dual-viewer
PNGs remain unsupported by the PNG IoU/Dice extractor; use numerical mold data.

Mold saves after all three phases of each placement. Interrupted partial trials
are not checkpointed; previously completed trials remain saved. All three raw
phases are retained in RAM before saving; three 60-second dual phases require
276.48 MB of raw arrays alone, plus statistical and capture temporaries. Selected
sensor evaluation uses views and raw uint16 conversion avoids a redundant copy.
No hour-scale/chunked-storage architecture is included.

A local synthetic test used a simulated 60-second window, 60,000 paired packets,
production decoding/receiver, per-sensor noise statistics, and NPZ save/load.
It processed 92.16 MB of raw ADC data in about 2 seconds with approximately
644 MB peak process RSS including the Python/pytest harness. This used highly
compressible constant signals; it is not a real-time USB or loaded-sensor
performance measurement. Allow substantial memory beyond raw array size,
especially when keeping baseline plus touch or three mold phases.
