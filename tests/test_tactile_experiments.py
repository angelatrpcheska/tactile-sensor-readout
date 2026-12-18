"""Experimental CLI, numerical definitions, archives and real receiver integration."""

import binascii
import csv
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np
import pytest

import check_tactile_noise as noise
import tactile_reader as acquisition
from tactile_experiment import reader_options, phase_diagnostics
from test_tactile_acquisition import ControlledClock, ContinuousFakeSerial, make_packet as single_packet
from test_tactile_delta_protocol import full, delta
from test_tactile_dual_protocol import make_packet as dual_packet
from test_tactile_reader_dual import expected_dual_matrix


@pytest.mark.parametrize('protocol,wire,header', [
    ('single', 'fixed', 6), ('dual', 'fixed', 6), ('dual', 'delta4', 9),
])
@pytest.mark.parametrize('explicit', [False, True])
def test_noise_configuration(protocol, wire, header, explicit):
    options = ['--port', 'FAKE', '--protocol', protocol, '--wire-format', wire]
    if explicit:
        options += ['--header_size', str(header)]
    args = noise.parse_args(options)
    reader = acquisition.TactilePacketReader(None, **reader_options(args))
    assert (reader.protocol, reader.wire_format, reader.header_size) == (protocol, wire, header)


@pytest.mark.parametrize('options', [
    ['--wire-format', 'delta4'],
    ['--protocol', 'dual', '--wire-format', 'delta4', '--header_size', '6'],
    ['--protocol', 'dual', '--crc_size', '0'],
    ['--protocol', 'dual', '--rows', '24'],
    ['--protocol', 'dual', '--payload_format', 'uint16'],
    ['--protocol', 'dual', '--order', 'row-major'],
    ['--nominal-hz', 'nan'],
])
def test_noise_invalid_configuration(options):
    with pytest.raises(SystemExit):
        noise.parse_args(['--port', 'FAKE', *options])


def test_noise_legacy_explicit_header_and_defaults():
    args = noise.parse_args(['--port', 'FAKE'])
    reader = acquisition.TactilePacketReader(None, **reader_options(args))
    assert reader.packet_size == 584
    assert reader.protocol == 'single' and reader.wire_format == 'fixed'
    args = noise.parse_args(['--port', 'FAKE', '--header_size', '8'])
    assert acquisition.TactilePacketReader(None, **reader_options(args)).header_size == 8


@pytest.mark.parametrize('n', [1, 2, 3, 4, 9])
def test_noise_numerical_definitions(n):
    values = np.arange(n, dtype=np.uint16)[:, None, None]
    left = np.broadcast_to(2000 + values, (n, 12, 32)).copy()
    right = (3000 - 2 * values) * np.ones((n, 12, 32), dtype=np.uint16)
    frames = np.stack([left, right], axis=1)
    result = noise.compute_capture_matrices(frames)
    for i, samples in enumerate([left, right]):
        assert result['mean'].dtype == np.float64
        np.testing.assert_allclose(result['mean'][i], samples.mean(axis=0, dtype=np.float64))
        np.testing.assert_allclose(result['std'][i], samples.std(axis=0, dtype=np.float64, ddof=0))
        np.testing.assert_array_equal(result['p2p'][i], samples.max(0).astype(float)-samples.min(0))
        np.testing.assert_array_equal(result['median'][i], np.median(samples, axis=0))
        expected = samples[n//2:].mean(0)-samples[:n//2].mean(0) if n >= 4 else np.zeros((12,32))
        np.testing.assert_allclose(result['drift_second_half_minus_first_half'][i], expected)


@pytest.mark.parametrize('wire', ['fixed', 'delta4'])
@pytest.mark.parametrize('count,duration', [(0, 0), (2, 1)])
def test_phase_diagnostics(wire, count, duration):
    reader = acquisition.TactilePacketReader(None, 12, 32, protocol='dual', wire_format=wire)
    stats = dict(frames=count, actual_duration_s=duration)
    if wire == 'delta4':
        stats.update(full_frames=0, delta_frames=count, reference_misses=0, packet_bytes=395*count)
    result = phase_diagnostics(stats, reader)
    assert result['reference_misses'] == (0 if wire == 'delta4' else None)
    assert result['fixed_reference_packet_bytes'] == 1160
    assert result['average_decoded_packet_bytes'] == ((395 if wire == 'delta4' else 1160) if count else None)
    assert result['decoded_bytes_per_second'] == ((395 if wire == 'delta4' else 1160)*count if duration else None)
    assert result['packet_size_reduction_fraction'] == (pytest.approx(1-395/1160) if count and wire == 'delta4' else (0 if count else None))


class ExperimentStream:
    """Feed real packet bytes into the production receiver; only host time is simulated."""
    def __init__(self, monkeypatch, protocol='dual', wire='delta4'):
        self.clock = ControlledClock()
        monkeypatch.setattr(acquisition.time, 'perf_counter', self.clock)
        self.port = ContinuousFakeSerial()
        self.port.reset_output_buffer = lambda: None
        self.port.close = self.port.cancel_read
        self.protocol, self.wire = protocol, wire
        self.counter = 0
        self.previous = None
        self.recorded = []

    def encode(self, scan):
        counter = self.counter
        self.counter += 1
        if self.protocol == 'single':
            encoded = single_packet(counter, scan[0].ravel())
        elif self.wire == 'fixed':
            encoded = dual_packet(counter, scan)
        else:
            encoded = full(counter, scan) if self.previous is None or counter % 100 == 0 else delta(counter, self.previous, scan)
            if len(encoded) >= 1163:
                encoded = full(counter, scan)
        self.previous = scan.copy()
        return encoded

    def warmup(self, receiver, *args, **kwargs):
        receiver.reader.ser.wait_until_reading()
        before = receiver.snapshot_stats()
        scan = np.full((2,32,12), 2000, dtype=np.uint16)
        scan[1] = 3000
        self.port.feed_and_wait(self.encode(scan))
        return acquisition.stats_delta(receiver.snapshot_stats(), before)

    def capture(self, receiver, duration, settling=0):
        receiver.start_recording(duration, settling)
        samples = []
        for k in range(8):
            scan = np.full((2,32,12), 2000+k, dtype=np.uint16)
            scan[1] = 3000-2*k
            if len(self.recorded) % 3 == 1:
                scan[0] += 500
                scan[1] -= 40
            elif len(self.recorded) % 3 == 2:
                scan[0] += 10
                scan[1] -= 5
            samples.append(scan)
        self.port.feed_and_wait(b''.join(self.encode(scan) for scan in samples))
        self.clock.advance(duration)
        result = receiver.stop_recording()
        self.recorded.append(np.stack([expected_dual_matrix(scan) for scan in samples]))
        # DISCARD packets between phases must continue updating the reference.
        self.port.feed_and_wait(self.encode(samples[-1]))
        return result


def run_noise(monkeypatch, tmp_path, protocol='dual', wire='delta4', touch=True):
    args = noise.parse_args(['--port', 'FAKE', '--protocol', protocol, '--wire-format', wire,
                             '--out_root', str(tmp_path), '--settle_sec', '0',
                             *([] if touch else ['--skip_touch'])])
    stream = ExperimentStream(monkeypatch, protocol, wire)
    monkeypatch.setattr(noise, 'parse_args', lambda: args)
    monkeypatch.setattr(noise.serial, 'Serial', lambda *a, **k: stream.port)
    monkeypatch.setattr(noise, 'discard_fresh_frames', stream.warmup)
    monkeypatch.setattr(noise, 'capture_frames', stream.capture)
    monkeypatch.setattr('builtins.input', lambda *a: '')
    maps = []
    monkeypatch.setattr(noise, 'save_heatmap_png', lambda path, data, *a, **k: maps.append((path, data.copy(), k)))
    noise.main()
    return next(tmp_path.iterdir()), stream, maps


@pytest.mark.parametrize('protocol,wire', [('single', 'fixed'), ('dual', 'fixed'), ('dual', 'delta4')])
def test_noise_end_to_end(monkeypatch, tmp_path, protocol, wire):
    root, stream, maps = run_noise(monkeypatch, tmp_path, protocol, wire)
    dual = protocol == 'dual'
    with np.load(root/'noise_results.npz', allow_pickle=False) as archive:
        for phase in ('baseline', 'touch'):
            i = 0 if phase == 'baseline' else 1
            expected = stream.recorded[i] if dual else stream.recorded[i][:,0]
            np.testing.assert_array_equal(archive[f'{phase}_frames'], expected)
            assert archive[f'{phase}_frames'].dtype == np.uint16
            assert archive[f'{phase}_counters'].dtype == np.uint32
            assert np.all(np.diff(archive[f'{phase}_counters']) == 1)
        assert archive['noise_std'].shape == ((2,12,32) if dual else (12,32))
        np.testing.assert_allclose(archive['delta'], ([500,-40] if dual else 500) if not dual else np.broadcast_to(np.array([500,-40])[:,None,None], (2,12,32)))
        expected_snr = abs(archive['delta'])/(archive['noise_std']+1e-6)
        np.testing.assert_allclose(archive['snr'], expected_snr)
        np.testing.assert_array_equal(archive['reliable'], (abs(archive['delta'])>=20)&(expected_snr>=5))
    for name in (('LEFT','RIGHT') if dual else ('SINGLE',)):
        folder = root/name if dual else root
        summary = json.loads((folder/'run_summary.json').read_text())
        assert summary['evaluated_sensor'] == name
        assert summary['baseline']['parser_stats']['reference_misses'] == (0 if wire == 'delta4' else None)
        assert summary['acquisition']['header_size_bytes'] == (9 if wire == 'delta4' else 6)
        rows = list(csv.DictReader((folder/'per_taxel_results.csv').open()))
        assert len(rows) == 384
        assert float(rows[0]['baseline_mean_counts']) == (2993 if name == 'RIGHT' else 2003.5)
        assert len(list(csv.DictReader((folder/'thesis_summary.csv').open()))) == 1
    assert all(matrix.shape == (12,32) for _,matrix,_ in maps)
    assert stream.port.reset_calls == 1  # Startup only, not phase boundaries.
    if dual:
        for filename in {path.name for path,_,_ in maps}:
            options = [options for path,_,options in maps if path.name == filename]
            assert options[0] == options[1]


def test_noise_unloaded_archive_has_no_object_arrays(monkeypatch, tmp_path):
    root, _, _ = run_noise(monkeypatch, tmp_path, touch=False)
    with np.load(root/'noise_results.npz', allow_pickle=False) as archive:
        assert 'touch_frames' not in archive
        assert all(archive[key].dtype != object for key in archive.files)


@pytest.mark.parametrize('dual,selection', [(False,None),(True,'left'),(True,'right'),(True,'both')])
def test_noise_analysis_historical_and_dual(monkeypatch, tmp_path, dual, selection):
    from analysis import plot_tactile_results as plot
    shape = (2,12,32) if dual else (12,32)
    std = np.ones(shape)
    if dual:
        std[1] = 70
    path = tmp_path/'noise_results.npz'
    np.savez_compressed(path, noise_std=std, baseline_mean=std+2000,
                        noise_p2p=std*2, baseline_abs_drift=std,
                        baseline_frames=np.zeros((8, *shape), dtype=np.uint16))
    args = ['plot',str(path),'--all','--timeseries']
    if selection:
        args += ['--sensor',selection]
    monkeypatch.setattr(sys, 'argv', args)
    saved = []
    def save(fig, target):
        saved.append((target, [image.get_clim() for ax in fig.axes for image in ax.images]))
        plot.plt.close(fig)
    monkeypatch.setattr(plot, 'save_figure', save)
    plot.main()
    assert saved
    if dual:
        wanted = {'LEFT','RIGHT'} if selection == 'both' else {selection.upper()}
        assert {path.parent.name for path,_ in saved if path.name == 'standardni_odklon.png'} == wanted
        assert all(clims == [(0,70)] for path,clims in saved if path.name == 'standardni_odklon.png')
    else:
        assert (tmp_path/'thesis_figures'/'standardni_odklon.png') in [path for path,_ in saved]


def test_real_noise_heatmaps(tmp_path):
    for name in ('LEFT','RIGHT'):
        noise.save_heatmap_png(tmp_path/f'{name}.png', np.ones((12,32)), name, vmin=0,vmax=20)
        assert (tmp_path/f'{name}.png').stat().st_size > 100


def test_sixty_thousand_pair_capture_roundtrip(monkeypatch, tmp_path, record_property):
    clock = ControlledClock()
    monkeypatch.setattr(acquisition.time, 'perf_counter', clock)
    port = ContinuousFakeSerial()
    receiver = acquisition.ContinuousReceiver.from_serial(port, protocol='dual', wire_format='delta4')
    scan = np.full((2,32,12), 2000, dtype=np.uint16)
    scan[1] = 3000
    started = time.monotonic()
    try:
        receiver.start()
        port.wait_until_reading()
        port.feed_and_wait(full(0,scan))
        receiver.start_recording(60)
        for start in range(1,60001,1000):
            packets = []
            for counter in range(start,start+1000):
                if counter % 100 == 0:
                    packets.append(full(counter,scan))
                else:
                    body = struct.pack('<BIH',1,counter,384)+bytes(384)
                    packets.append(b'\xaa\x55'+body+struct.pack('<H',binascii.crc_hqx(body,0xffff)))
            port.feed_and_wait(b''.join(packets))
        clock.advance(60)
        frames, fps, stats = receiver.stop_recording()
        stats = phase_diagnostics(stats, receiver.reader)
        assert fps == 1000 and frames.shape == (60000,2,12,32)
        assert frames.nbytes == 92160000
        assert stats['reference_misses'] == stats['crc_errors'] == stats['counter_skips'] == 0
        assert stats['full_frames']+stats['delta_frames'] == 60000
        matrices = noise.compute_capture_matrices(frames)
        np.testing.assert_array_equal(matrices['std'], np.zeros((2,12,32)))
        np.testing.assert_array_equal(matrices['drift_second_half_minus_first_half'], np.zeros((2,12,32)))
        archive_path = tmp_path/'capture.npz'
        np.savez_compressed(archive_path, baseline_frames=frames, baseline_counters=stats['counters'])
        with np.load(archive_path, allow_pickle=False) as archive:
            assert np.array_equal(archive['baseline_frames'], frames)
            np.testing.assert_array_equal(archive['baseline_counters'], np.arange(1,60001,dtype=np.uint32))
        record_property('synthetic_capture_save_load_s', round(time.monotonic()-started,3))
        print(f'Synthetic 60000-pair capture/statistics/save/load: {time.monotonic()-started:.3f}s; raw={frames.nbytes} bytes')
    finally:
        receiver.stop()

# Stage 2: one evaluated sensor, complete paired raw acquisition.
import tactile_mold_experiment as mold


@pytest.mark.parametrize('protocol,wire,sensor', [
    ('single','fixed',None), ('dual','fixed','left'), ('dual','fixed','right'),
    ('dual','delta4','left'), ('dual','delta4','right'),
])
def test_mold_configuration(protocol, wire, sensor):
    options = ['--port','FAKE','--mold_id','test','--load_g','200',
               '--protocol',protocol,'--wire-format',wire]
    if sensor:
        options += ['--sensor',sensor]
    args = mold.args_parser(options)
    reader = acquisition.TactilePacketReader(None, **reader_options(args))
    assert reader.header_size == (9 if wire == 'delta4' else 6)
    assert args.sensor == sensor


@pytest.mark.parametrize('options', [
    ['--protocol','dual'], ['--sensor','left'], ['--wire-format','delta4'],
    ['--protocol','dual','--sensor','right','--wire-format','delta4','--header_size','6'],
    ['--protocol','dual','--sensor','both'],
])
def test_mold_rejects_ambiguous_or_invalid_selection(options):
    with pytest.raises(SystemExit):
        mold.args_parser(['--port','FAKE','--mold_id','test','--load_g','200',*options])


@pytest.mark.parametrize('sensor,index', [('left',0),('right',1)])
def test_selected_mold_statistics_ignore_other_sensor(sensor,index):
    rng = np.random.default_rng(42)
    raw = [rng.integers(1000,2000,(8,2,12,32),dtype=np.uint16) for _ in range(3)]
    raw[0][:,index] = 1000
    raw[1][:,index] = 1499
    raw[1][:,index,0,0] = 1500
    raw[1][:,index,0,1] = 1501
    raw[2][:,index] = 1010
    reference = np.zeros((12,32),dtype=bool)
    reference[0,0] = True
    def evaluate():
        return mold.calculate_results(*(mold.select_experiment_sensor(f,'dual',sensor) for f in raw),
                                      threshold=500,reference=reference)
    matrices, metrics = evaluate()
    assert np.shares_memory(mold.select_experiment_sensor(raw[0],'dual',sensor),raw[0])
    assert metrics['active_taxels'] == 2
    assert metrics['iou'] == 0.5 and metrics['dice'] == pytest.approx(2/3)
    np.testing.assert_array_equal(matrices['recovery_delta'], np.full((12,32),10))
    assert metrics['baseline_median_temporal_std_counts'] == 0
    assert matrices['delta'][0,2] == 499
    for frames in raw:
        frames[:,1-index] = 4095
    changed, changed_metrics = evaluate()
    assert changed_metrics == metrics
    for key in matrices:
        np.testing.assert_array_equal(matrices[key],changed[key])


def run_mold(monkeypatch, tmp_path, protocol='dual', wire='delta4', sensor='left', repeats=2):
    options = ['--port','FAKE','--mold_id','three_stripe','--load_g','200',
               '--protocol',protocol,'--wire-format',wire,
               '--out_root',str(tmp_path),'--settle_sec','0.01','--repeats',str(repeats)]
    if sensor:
        options += ['--sensor',sensor]
    args = mold.args_parser(options)
    stream = ExperimentStream(monkeypatch,protocol,wire)
    monkeypatch.setattr(mold,'args_parser',lambda:args)
    monkeypatch.setattr(mold.serial,'Serial',lambda *a,**k:stream.port)
    original_warmup = stream.warmup
    def warmup(receiver,*a,**k):
        stream.receiver = receiver
        return original_warmup(receiver,*a,**k)
    monkeypatch.setattr(mold,'discard_fresh_frames',warmup)
    monkeypatch.setattr(mold,'capture_frames',stream.capture)
    def idle(*args):
        stream.port.feed_and_wait(stream.encode(stream.previous))
        stream.clock.advance(0.01)
        return ''
    monkeypatch.setattr('builtins.input',idle)
    monkeypatch.setattr(mold.time,'sleep',idle)
    maps = []
    monkeypatch.setattr(mold,'save_figure',lambda path,arr,*a:maps.append((path,arr.copy(),a)))
    mold.main()
    return next(tmp_path.iterdir()),stream,maps


@pytest.mark.parametrize('protocol,wire,sensor', [
    ('single','fixed',None), ('dual','fixed','left'), ('dual','fixed','right'),
    ('dual','delta4','left'), ('dual','delta4','right'),
])
def test_mold_complete_recording_and_archives(monkeypatch,tmp_path,protocol,wire,sensor):
    root,stream,maps = run_mold(monkeypatch,tmp_path,protocol,wire,sensor)
    for trial in range(1,3):
        folder = root/f'trial_{trial:03d}'
        with np.load(folder/'measurements.npz',allow_pickle=False) as archive:
            for i,phase in enumerate(('baseline','contact','recovery')):
                expected = stream.recorded[(trial-1)*3+i]
                if protocol == 'single':
                    expected = expected[:,0]
                np.testing.assert_array_equal(archive[f'{phase}_frames'],expected)
                assert archive[f'{phase}_frames'].dtype == np.uint16
                counters = archive[f'{phase}_counters']
                assert counters.dtype == np.uint32
                np.testing.assert_array_equal(np.diff(counters),np.ones(7))
            selected = 1 if sensor == 'right' else 0
            baseline = stream.recorded[(trial-1)*3][:,selected]
            contact = stream.recorded[(trial-1)*3+1][:,selected]
            np.testing.assert_array_equal(archive['delta'],contact.mean(0)-baseline.mean(0))
            assert archive['active_mask'].shape == archive['delta'].shape == (12,32)
            assert str(archive['selected_sensor']) == (sensor.upper() if sensor else 'SINGLE')
            assert not any(key.endswith('_dual_frames') for key in archive.files)
            assert all(archive[key].dtype != object for key in archive.files)
        meta = json.loads((folder/'trial_summary.json').read_text())
        assert meta['selected_sensor'] == (sensor.upper() if sensor else 'SINGLE')
        assert meta['evaluation_shape'] == [12,32]
        for phase in ('baseline','contact','recovery'):
            stats = meta['phases'][phase]
            assert stats['settling_frames_discarded'] >= 1
            assert stats['reference_misses'] == (0 if wire == 'delta4' else None)
            assert stats['crc_errors'] == stats['counter_skips'] == 0
            assert stats['average_decoded_packet_bytes'] > 0
    assert stream.port.reset_calls == 1
    assert len(maps) == 6 and all(arr.shape == (12,32) for _,arr,_ in maps)
    if sensor:
        assert all(sensor.upper() in details[0] for _,_,details in maps)
    assert len(list(csv.DictReader((root/'trial_results.csv').open()))) == 2


@pytest.mark.parametrize('sensor',[None,'SINGLE','LEFT','RIGHT'])
@pytest.mark.parametrize('zipped',[False,True])
def test_mold_analysis_readers_preserve_selected_maps(tmp_path,sensor,zipped):
    import zipfile
    from analysis import calculate_iou_dice_thesis as iou
    from analysis import analyze_threshold_sensitivity as sensitivity
    from analysis import plot_contact_thesis as contact
    folder = tmp_path/'session'/'trial_001'
    folder.mkdir(parents=True)
    response = np.full((12,32),600,dtype=np.float64)
    values = dict(delta=response,active_mask=np.ones((12,32),dtype=np.uint8))
    if sensor:
        values['selected_sensor'] = np.array(sensor)
    np.savez_compressed(folder/'measurements.npz',**values)
    source = folder.parent
    if zipped:
        source = tmp_path/'session.zip'
        with zipfile.ZipFile(source,'w') as archive:
            archive.write(folder/'measurements.npz','session/trial_001/measurements.npz')
    label = 'trial_001'+('_'+sensor if sensor in ('LEFT','RIGHT') else '')
    trials = list(iou.read_trials(source))
    sweeps = list(sensitivity.iter_trials(source))
    assert trials[0][0] == sweeps[0][0] == label
    np.testing.assert_array_equal(trials[0][2],response)
    np.testing.assert_array_equal(sweeps[0][1],response)
    delta_map, selected = contact.load_delta(source,1,with_sensor=True)
    assert selected == sensor
    np.testing.assert_array_equal(delta_map,response)
    np.testing.assert_array_equal(contact.load_delta(source,1),response)


def test_reference_and_empty_mask_convention_preserved(tmp_path):
    from analysis import calculate_iou_dice_thesis as iou
    reference = np.zeros((12,32),dtype=np.uint8)
    reference[0,0] = 1
    path = tmp_path/'reference.npy'
    np.save(path,reference)
    np.testing.assert_array_equal(mold.load_reference(path),reference.astype(bool))
    np.testing.assert_array_equal(iou.load_ref(path),reference.astype(bool))
    frames = np.ones((4,12,32),dtype=np.uint16)
    _,metrics = mold.calculate_results(frames,frames,frames,500,np.zeros((12,32),dtype=bool))
    assert metrics['iou'] is None and metrics['dice'] is None


def test_noise_saturation_comparisons(tmp_path):
    values = np.array([[19,20,4049,4050,4075,4076]],dtype=np.uint16)
    stats = noise.compute_capture_matrices(np.stack([values,values]))
    path = tmp_path/'taxels.csv'
    noise.save_per_taxel_csv(path,1,6,stats,4095,20)
    rows = list(csv.DictReader(path.open()))
    assert [int(r['near_low_saturation']) for r in rows] == [1,0,0,0,0,0]
    assert [int(r['near_high_saturation']) for r in rows] == [0,0,0,0,0,1]
    assert [int(r['near_practical_high_saturation']) for r in rows] == [0,0,0,1,1,1]


def test_analysis_cli_evaluation_and_sensor_labels(monkeypatch,tmp_path):
    from analysis import calculate_iou_dice_thesis as iou
    from analysis import analyze_threshold_sensitivity as sensitivity
    from analysis import plot_contact_thesis as contact
    from PIL import Image
    import matplotlib.figure
    session = tmp_path/'session'
    folder = session/'trial_001'
    folder.mkdir(parents=True)
    reference = np.zeros((12,32),dtype=np.uint8)
    reference[0,0] = 1
    reference_path = tmp_path/'reference.npy'
    np.save(reference_path,reference)
    png = tmp_path/'reference.png'
    Image.fromarray(reference*255).save(png)
    response = np.zeros((12,32),dtype=np.float64)
    response[0,:2] = 600
    np.savez_compressed(folder/'measurements.npz', delta=response,
                        active_mask=(response>=500).astype(np.uint8),selected_sensor=np.array('RIGHT'))
    monkeypatch.setattr(sys,'argv',['iou','--data',str(session),'--reference',str(reference_path),
                                    '--out',str(tmp_path/'iou')])
    monkeypatch.setattr(iou,'save_images',lambda out,ref,masks: None)
    iou.main()
    result = list(csv.DictReader((tmp_path/'iou'/'reference_iou_dice_by_trial.csv').open()))[0]
    assert result['trial'] == 'trial_001_RIGHT'
    assert float(result['IoU']) == 0.5 and float(result['Dice']) == pytest.approx(2/3)
    metadata = json.loads((tmp_path/'iou'/'reference_iou_dice_summary.json').read_text())
    assert metadata['selected_sensor_note'] == 'Selected sensor: RIGHT'
    titles = []
    def save(fig,*a,**k):
        titles.append(fig._suptitle.get_text() if fig._suptitle else '')
    monkeypatch.setattr(matplotlib.figure.Figure,'savefig',save)
    monkeypatch.setattr(sys,'argv',['sweep','--data',str(session),'--reference',str(reference_path),
                                    '--out',str(tmp_path/'sweep'),'--figures-dir',str(tmp_path/'figures'),
                                    '--min-threshold','500','--max-threshold','500'])
    sensitivity.main()
    metadata = json.loads((tmp_path/'sweep'/'analysis_summary.json').read_text())
    assert metadata['selected_sensor_note'] == 'Selected sensor: RIGHT'
    assert metadata['primary_result']['mean_IoU'] == 0.5
    assert metadata['primary_result']['mean_Dice'] == pytest.approx(2/3)
    monkeypatch.setattr(sys,'argv',['contact','--results',str(session),'--reference',str(png),
                                    '--trial','1','--output',str(tmp_path/'contact')])
    contact.main()
    assert titles and all(title == 'Selected sensor: RIGHT' for title in titles)


def test_noise_analysis_missing_map_has_clear_error():
    from analysis.plot_tactile_results import read_matrix
    with pytest.raises(KeyError, match="Missing 'baseline_mean'.*noise_std"):
        read_matrix({'noise_std': np.zeros((12,32))}, 'baseline_mean')
