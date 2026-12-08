"""
Synthetic LiveRF recorded batteries for the self-test and demos.

  design_battery()          trials like LiveRF's battery (labels x repeats, shuffled, all targets at once)
  battery_json()            the <run>_LiveRF_battery.json content
  response_factor()         ground-truth response of a unit to a label (pref > opposite etc.)
  make_prepared_battery()   a Neuropixels Viewer prepared folder (Open Ephys path) holding one
                            battery recording, with Kilosort output, aux.bin photodiode and TTL
"""
import json
import os

import numpy as np
import pandas as pd

LABELS = ['pref_step', 'opp_step', 'pref_flicker', 'blue_step', 'green_step',
          'pref_move', 'null_move', 'pref_blobs', 'other_blobs']


def _cell(label, t, rng):
    pol = t['pref_contrast']
    if label in ('pref_step', 'opp_step', 'blue_step', 'green_step', 'pref_flicker'):
        c = {'kind': 'steady', 'contrast': pol if label != 'opp_step' else -pol,
             'tf': 2.0 if label == 'pref_flicker' else 0.0,
             'color': {'blue_step': 'blue', 'green_step': 'green'}.get(label, 'gray'), 'diam': t['diam']}
        return c, (2.0 if label == 'pref_flicker' else 1.0)
    if label in ('pref_move', 'null_move'):
        d = t['pref_dir'] if label == 'pref_move' else (t['pref_dir'] + 180) % 360
        travel = t['diam'] * 1.6
        return ({'kind': 'move', 'contrast': pol, 'color': 'gray', 'diam': t['diam'] / 2, 'speed': 40.0,
                 'travel': travel, 'dir': float(d)}, travel / 40.0)
    sig = t['pref_sigma'] if label == 'pref_blobs' else (0.5 if t['pref_sigma'] > 1 else 3.0)
    return ({'kind': 'blobs', 'contrast': 1.0, 'size': t['diam'] * 1.5, 'size_y': t['diam'] * 1.5,
             'px_deg': 0.5, 'hold': 12, 'sigma_deg': sig, 'seed': int(rng.integers(1000, 9999))}, 1.0)


def design_battery(targets, reps=4, labels=LABELS, seed=0):
    """targets: dicts with id, azi, ele, diam, pref_contrast, pref_dir, pref_sigma.
    Returns block.trials (cells / labels / dur_s), LiveRF style."""
    rng = np.random.default_rng(seed)
    queues = {}
    for t in targets:
        q = [l for l in labels for _ in range(reps)]
        rng.shuffle(q)
        queues[t['id']] = q
    trials = []
    while any(queues.values()):
        cells, labs, dur = {}, {}, 0.0
        for t in targets:
            if queues[t['id']]:
                lab = queues[t['id']].pop()
                c, d = _cell(lab, t, rng)
                cells[t['id']], labs[t['id']] = c, lab
                dur = max(dur, d)
        trials.append({'dur_s': round(dur, 3), 'cells': cells, 'labels': labs})
    return trials


def battery_json(run_name, targets, trials, iti=0.6, sources=None):
    return {
        'app': 'LiveRF', 'version': 'synthetic', 'run_name': run_name, 'fps': 60.0,
        'sources': sources or [{'name': 'ProbeA', 'port': 5556, 'channels': 384, 'fs': 30000.0, 'probe': 'np1'}],
        'geometry': {'width_px': 1600, 'height_px': 900, 'width_cm': 44.5, 'distance_cm': 15.0, 'mode': 'linear'},
        'cfg': {'iti_s': iti, 'battery_reps': 4, 'battery_opposite': True},
        'targets': [{'id': t['id'], 'channels': [int(c) for c in t.get('channels', [])],
                     'azi': t['azi'], 'ele': t['ele'], 'diam': t['diam'],
                     'rf_pol': 'ON' if t['pref_contrast'] > 0 else 'OFF',
                     'best': {'contrast': t['pref_contrast'], 'tf': 0.0, 'color': 'gray',
                              'dir': float(t['pref_dir']), 'speed': 40.0, 'blob_sigma': t['pref_sigma']},
                     'results': {'contrast': {'text': 'synthetic', 'best': t['pref_contrast']}}}
                    for t in targets],
        'block': {'block_id': 'SYN', 'name': 'battery', 'iti_s': iti, 'bg': 0.5, 'record': True,
                  'targets': [{'id': t['id'], 'azi': t['azi'], 'ele': t['ele'], 'diam': t['diam']} for t in targets],
                  'trials': trials},
    }


def response_factor(label, unit):
    """Ground truth: fraction of the unit's gain added during the stimulus."""
    ds = unit.get('ds', False)
    green = unit.get('col', 0.0) > 0
    return {'pref_step': 1.0, 'opp_step': 0.15, 'pref_flicker': 0.6,
            'blue_step': 0.3 if green else 0.75, 'green_step': 0.75 if green else 0.3,
            'pref_move': 1.0, 'null_move': 0.2 if ds else 0.85,
            'pref_blobs': 0.8, 'other_blobs': 0.3}.get(label, 0.5)


def onsets_for(trials, t0, iti):
    on, t = [], t0
    for tr in trials:
        on.append(t)
        t += tr['dur_s'] + iti
    return np.array(on), t


def ttl_edges(onsets, trials, iti):
    e = list(onsets)
    if len(e) % 2:
        e.append(onsets[-1] + trials[-1]['dur_s'] + iti)
    return np.array(e)


def battery_spikes(units, assign, trials, onsets, t_end, rng, dt=0.001):
    """Poisson spikes: baseline + gain * response_factor during each stimulus (from latency)."""
    nt = int(t_end / dt) + 1
    out_t, out_c = [], []
    for k, u in enumerate(units):
        rate = np.full(nt, u['base'])
        tid = assign.get(k)
        if tid:
            for tr, t in zip(trials, onsets):
                lab = tr['labels'].get(tid)
                if lab is None:
                    continue
                i0, i1 = int((t + u['lat']) / dt), int((t + tr['dur_s']) / dt)
                rate[i0:i1] += u['gain'] * response_factor(lab, u)
        n = rng.poisson(rate * dt)
        st = np.repeat(np.arange(nt) * dt, n) + rng.uniform(0, dt, n.sum())
        out_t.append(st); out_c.append(np.full(len(st), k))
    return out_t, out_c


def make_prepared_battery(ROOT, run_name='2026_01_03_DEMO_SC_C_PREF1', seed=3, reps=4, log=print):
    """Battery-only Open Ephys recording, as a Neuropixels Viewer prepared folder + Kilosort output.
    Returns (SessionConfig values, truth dict)."""
    ROOT = os.path.abspath(ROOT)
    rng = np.random.default_rng(seed)
    FS, FS_AUX, NCH, ITI = 30000.0, 2500.0, 96, 0.6
    prep = os.path.join(ROOT, run_name + '_prepared')
    ks = os.path.join(prep, 'kilosort4')
    os.makedirs(ks, exist_ok=True)
    # NP1-like layout: 2 columns, 20 µm rows; source channels 100..195 kept (others "excluded")
    src = np.arange(100, 100 + NCH)
    chpos = np.array([[(c % 2) * 32.0, (c // 2) * 20.0] for c in src])
    targets = [
        {'id': 'T1', 'azi': -20.0, 'ele': -10.0, 'diam': 13.0, 'pref_contrast': 1.0, 'pref_dir': 0, 'pref_sigma': 3.0},
        {'id': 'T2', 'azi': 5.0, 'ele': 0.0, 'diam': 12.0, 'pref_contrast': -1.0, 'pref_dir': 180, 'pref_sigma': 0.5},
        {'id': 'T3', 'azi': 30.0, 'ele': 8.0, 'diam': 14.0, 'pref_contrast': -0.5, 'pref_dir': 90, 'pref_sigma': 3.0},
    ]
    # units: 3 per target (near its channels), 2 elsewhere (no target)
    units, assign = [], {}
    tgt_rows = {'T1': 10, 'T2': 25, 'T3': 40}
    for tid, row in tgt_rows.items():
        targets[[t['id'] for t in targets].index(tid)]['channels'] = [int(src[2 * row]), int(src[2 * row + 1])]
        for j in range(3):
            units.append({'row': row + j - 1, 'base': rng.uniform(2, 6), 'gain': rng.uniform(25, 45),
                          'lat': 0.05, 'ds': j == 0, 'col': 1.0 if j == 1 else -1.0})
            assign[len(units) - 1] = tid
    for row in (2, 46):
        units.append({'row': row, 'base': rng.uniform(2, 6), 'gain': 30.0, 'lat': 0.05, 'ds': False, 'col': 0.0})
    trials = design_battery(targets, reps=reps, seed=seed)
    onsets, t_last = onsets_for(trials, 10.0, ITI)
    T = t_last + 10.0
    edges = ttl_edges(onsets, trials, ITI)
    st, sc = battery_spikes(units, assign, trials, onsets, T, rng)
    st_all = np.concatenate(st); sc_all = np.concatenate(sc)
    o = np.argsort(st_all); st_all, sc_all = st_all[o], sc_all[o]
    # Kilosort output
    best = [2 * u['row'] for u in units]
    templates = np.zeros((len(units), 61, NCH), np.float32)
    w = -np.exp(-((np.arange(61) - 20) / 3.0) ** 2)
    for k, b in enumerate(best):
        for c in range(NCH):
            templates[k, :, c] = w * np.exp(-np.hypot(*(chpos[c] - chpos[b])) / 40.0)
    np.save(os.path.join(ks, 'channel_positions.npy'), chpos)
    np.save(os.path.join(ks, 'channel_map.npy'), np.arange(NCH))
    np.save(os.path.join(ks, 'templates.npy'), templates)
    np.save(os.path.join(ks, 'spike_times.npy'), (st_all * FS).astype(np.int64))
    np.save(os.path.join(ks, 'spike_clusters.npy'), sc_all.astype(np.int32))
    np.save(os.path.join(ks, 'spike_templates.npy'), sc_all.astype(np.int32))
    np.save(os.path.join(ks, 'amplitudes.npy'), rng.uniform(10, 30, len(st_all)).astype(np.float32))
    pd.DataFrame({'cluster_id': np.arange(len(units)), 'group': 'good'}).to_csv(
        os.path.join(ks, 'cluster_group.tsv'), sep='\t', index=False)
    with open(os.path.join(ks, 'params.py'), 'w') as f:
        f.write("dat_path = '../continuous.bin'\nn_channels_dat = {}\ndtype = 'int16'\noffset = 0\n"
                "sample_rate = {}\nhp_filtered = True\n".format(NCH, FS))
    # 8 s of trace data is enough for the viewer
    rec = np.memmap(os.path.join(prep, 'continuous.bin'), dtype='<i2', mode='w+', shape=(int(8 * FS), NCH))
    rec[:] = rng.normal(0, 10, rec.shape).astype(np.int16)
    rec.flush(); del rec
    # aux: ch0 = unrelated analog input, ch1 = photodiode patch (steps 20 ms after each TTL edge)
    na = int(T * FS_AUX)
    ta = np.arange(na) / FS_AUX
    pdv = np.zeros(na)
    level = 0
    for e in edges:
        level = 1 - level
        pdv[ta >= e + rng.uniform(0.016, 0.024)] = level
    aux = np.zeros((na, 2), np.int16)
    aux[:, 0] = rng.normal(0, 50, na).astype(np.int16)
    aux[:, 1] = (500 + 6000 * pdv + rng.normal(0, 60, na)).astype(np.int16)
    aux.tofile(os.path.join(prep, 'aux.bin'))
    rise, fall = edges[0::2], edges[1::2]
    hb = np.arange(0.5, T, 1.0)
    info = {
        'npx_viewer_prepared': 1, 'name': os.path.basename(prep), 'data_file': 'continuous.bin', 'dtype': 'int16',
        'fs': FS, 'n_channels': NCH, 'units': 'uV', 'probe_gen': 1,
        'channels': [{'name': 'CH{}'.format(c + 1), 'source_index': int(c), 'shank': 0, 'x': float(chpos[i, 0]),
                      'y': float(chpos[i, 1]), 'eidx': int(c), 'readout': int(c), 'bit_volts': 0.195}
                     for i, c in enumerate(src)],
        'excluded': [], 'preprocessing': {}, 'kilosort': {},
        'segments': [{'label': run_name, 'source': os.path.join('D:/OpenEphys', run_name), 'format': 'openephys',
                      'stream': 'Record Node 101#Neuropix-PXI-100.ProbeA', 'start_sample': 0,
                      'n_samples': int(T * FS), 'start_s': 0.0, 'duration_s': float(T)}],
        'ttl': [{'stream': 'OneBox-ADC', 'name': 'OneBox TTL', 'line': 1,
                 'rise': (hb).round(6).tolist(), 'fall': (hb + 0.5).round(6).tolist()},
                {'stream': 'OneBox-ADC', 'name': 'OneBox TTL', 'line': 0,
                 'rise': rise.round(6).tolist(), 'fall': fall.round(6).tolist()}],
        'aux': {'file': 'aux.bin', 'name': 'OneBox-ADC', 'fs': FS_AUX, 'n_channels': 2, 'names': ['ADC1', 'ADC2'],
                'bit_volts': [0.00015, 0.00015], 'units': 'V',
                'segments': [{'start_sample': 0, 'n_samples': na}]},
    }
    with open(os.path.join(prep, 'recording.json'), 'w') as f:
        json.dump(info, f, indent=1)
    lrf = os.path.join(ROOT, 'LiveRF')
    os.makedirs(lrf, exist_ok=True)
    with open(os.path.join(lrf, run_name + '_LiveRF_battery.json'), 'w') as f:
        json.dump(battery_json(run_name, targets, trials, ITI), f, indent=1)
    log('synthetic prepared battery: {} trials, {} edges, {} units -> {}'.format(
        len(trials), len(edges), len(units), prep))
    tok = run_name.split('_')
    vals = {'recording_date': '.'.join(tok[:3]), 'mouse_line': '_'.join(tok[3:-3]) or 'DEMO',
            'recording_region': tok[-3], 'save_dir': os.path.join(prep, 'analysis'), 'sorter_dir': ks,
            'recording_bin': os.path.join(prep, 'continuous.bin'), 'npx_root': '', 'psychopy_root': '',
            'frames_path': '', 'recording_order': [], 'prepared_dir': ''}
    truth = {'assign': {int(k): v for k, v in assign.items()}, 'units': units, 'n_trials': len(trials),
             'n_edges': len(edges), 'targets': targets}
    return vals, truth
