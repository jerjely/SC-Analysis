"""
LiveRF recorded battery (run code PREF<n>, e.g. 2026_12_07_Thy1GCaMP3_WT_SC_C_PREF1).

LiveRF finds each target's preferred stimulus during the experiment, then has VisRig play a
recorded battery: the preferred stimuli and their opposites, repeated, in random order, all
targets stimulated at once at their own screen locations. It saves
<run name>_LiveRF_battery.json, which describes every trial (block.trials, in played order).

Timing: the TTL line toggles at the onset of every trial, so trial i = TTL edge i (rising and
falling edges both count); one extra edge closes an odd count (n + n % 2 edges). Onsets are
photodiode-corrected where the photodiode patch step can be found after the edge.

Two recording layouts are supported:
  * Neuropixels Viewer prepared folder (Open Ephys path): recording.json lists the joined
    recordings ("segments", with their names), the TTL edges on the joined time axis and the
    analog inputs in aux.bin (photodiode);
  * the SpikeGLX / OneBox concatenation used for the other stimuli: the battery is one more
    segment (<prefix>_PREF1_g0) with its OBX file (TTL + photodiode channels from Session settings).

Everything per label is generic, so labels added to LiveRF later get a response and a PSTH
without code changes; known preferred/opposite pairs also get an index and a paired test.
"""
import glob
import json
import os
import re

import numpy as np
import pandas as pd
from scipy import stats

from . import npx_io

BAT_RE = re.compile(r'PREF\d+$', re.IGNORECASE)
PREP_MARK = 'npx_viewer_prepared'
SUFFIX = '_LiveRF_battery.json'

# display order of known labels; unknown labels follow alphabetically
LABEL_ORDER = ['pref_step', 'opp_step', 'pref_flicker', 'blue_step', 'green_step',
               'pref_move', 'null_move', 'pref_blobs', 'other_blobs']
# preferred-vs-opposite pairs: (name, preferred label, opposite label)
PAIRS = [('polarity', 'pref_step', 'opp_step'),
         ('direction', 'pref_move', 'null_move'),
         ('scale', 'pref_blobs', 'other_blobs'),
         ('colour', 'blue_step', 'green_step')]
COLOUR_SET = ('blue_step', 'green_step', 'pref_step')
# groups shown together in the per-unit panel
GROUPS = [('Polarity', ['pref_step', 'opp_step']),
          ('Direction', ['pref_move', 'null_move']),
          ('Spatial scale', ['pref_blobs', 'other_blobs']),
          ('Colour', ['blue_step', 'green_step', 'pref_step']),
          ('Flicker', ['pref_flicker'])]
LABEL_COLORS = {'pref_step': '#d62728', 'opp_step': '#1f77b4', 'pref_flicker': '#9467bd',
                'blue_step': '#1f5fff', 'green_step': '#2ca02c', 'pref_move': '#d62728',
                'null_move': '#1f77b4', 'pref_blobs': '#d62728', 'other_blobs': '#1f77b4'}
TARGET_COLORS = ['#e6550d', '#3182bd', '#31a354', '#756bb1', '#d6616b', '#8c6d31', '#17becf', '#636363']


def label_sort(labels):
    known = [l for l in LABEL_ORDER if l in labels]
    return known + sorted(l for l in labels if l not in LABEL_ORDER)


def label_color(label, i=0):
    return LABEL_COLORS.get(label, 'C{}'.format(i % 10))


def target_color(tid, targets):
    ids = [t['id'] for t in targets]
    i = ids.index(tid) if tid in ids else len(ids)
    return TARGET_COLORS[i % len(TARGET_COLORS)]


def is_battery_segment(name):
    return bool(BAT_RE.search(str(name)))


# ---------------------------------------------------------------------------
# prepared folder (Neuropixels Viewer, Open Ephys path)
# ---------------------------------------------------------------------------
def find_prepared_dir(cfg):
    """Folder holding a Neuropixels Viewer recording.json, or None."""
    cands = []
    if cfg.get('prepared_dir'):
        cands.append(cfg.get('prepared_dir'))
    sd = npx_io.find_sorter_dir(cfg.sorter_dir) if cfg.sorter_dir else None
    for d in (sd, cfg.sorter_dir):
        if d:
            cands += [d, os.path.dirname(d), os.path.dirname(os.path.dirname(d))]
    if cfg.save_dir:
        cands.append(cfg.save_dir)
    for c in cands:
        p = os.path.join(c or '', 'recording.json')
        if c and os.path.isfile(p):
            try:
                with open(p) as f:
                    if PREP_MARK in json.load(f):
                        return os.path.abspath(c)
            except Exception:
                continue
    return None


def load_prepared(folder):
    with open(os.path.join(folder, 'recording.json')) as f:
        return json.load(f)


def seg_code(label, all_labels=()):
    """'2026_12_07_Thy1GCaMP3_WT_SC_C_PREF1' -> 'PREF1' ('C_PREF1' if the code repeats)."""
    base = os.path.basename(str(label).rstrip('/\\'))
    parts = base.split('_')
    code = parts[-1]
    others = [os.path.basename(str(l).rstrip('/\\')).split('_')[-1] for l in all_labels if l != label]
    if code in others and len(parts) > 1:
        code = '_'.join(parts[-2:])
    return code


# ---------------------------------------------------------------------------
# battery segments in the current session
# ---------------------------------------------------------------------------
def battery_segments(sess):
    """List of dicts: seg, run (recording name), start_s, end_s, layout ('prepared' | 'spikeglx')."""
    out = []
    pdir = find_prepared_dir(sess.cfg)
    if pdir:
        info = load_prepared(pdir)
        labels = [s['label'] for s in info.get('segments', [])]
        for s in info.get('segments', []):
            code = seg_code(s['label'], labels)
            if is_battery_segment(code):
                out.append({'seg': code, 'run': os.path.basename(str(s['label']).rstrip('/\\')),
                            'start_s': float(s['start_s']),
                            'end_s': float(s['start_s']) + float(s['duration_s']),
                            'layout': 'prepared', 'prepared_dir': pdir})
        return out
    b = sess.boundaries_or_none()
    if b:
        for seg in sorted(b, key=lambda k: b[k]['start_s']):
            if is_battery_segment(seg):
                out.append({'seg': seg, 'run': '{}_{}'.format(sess.cfg.prefix, seg),
                            'start_s': float(b[seg]['start_s']), 'end_s': float(b[seg]['end_s']),
                            'layout': 'spikeglx'})
    return out


def get_segment(sess, seg):
    for s in battery_segments(sess):
        if s['seg'] == seg:
            return s
    raise ValueError('No battery segment {!r} in this session (battery segments end in PREF<n>; '
                     'for SpikeGLX run step 0A first).'.format(seg))


# ---------------------------------------------------------------------------
# the _LiveRF_battery.json file
# ---------------------------------------------------------------------------
def search_dirs(cfg, segrec=None):
    d = []
    for k in ('battery_dir', 'save_dir', 'psychopy_root', 'npx_root'):
        if cfg.get(k):
            d.append(cfg.get(k))
    for k in ('save_dir', 'psychopy_root', 'npx_root'):
        if cfg.get(k):
            d.append(os.path.dirname(os.path.normpath(cfg.get(k))))
    if segrec and segrec.get('prepared_dir'):
        p = segrec['prepared_dir']
        d += [p, os.path.dirname(p)]
    sd = cfg.sorter_dir
    if sd:
        d += [os.path.dirname(sd), os.path.dirname(os.path.dirname(sd))]
    home = os.path.expanduser('~')
    d += [os.path.join(home, 'Documents', 'LiveRF'), os.path.join(home, 'LiveRF')]
    seen, out = set(), []
    for x in d:
        for y in (x, os.path.join(x, 'LiveRF')):
            r = os.path.normcase(os.path.abspath(y))
            if r not in seen and os.path.isdir(y):
                seen.add(r); out.append(y)
    return out


def find_battery_files(cfg, segrec):
    """Battery files whose name starts with the recording (run) name; else ones ending in _<SEG>."""
    run = segrec['run'].lower()
    seg = segrec['seg'].lower()
    exact, loose = [], []
    for d in search_dirs(cfg, segrec):
        for p in glob.glob(os.path.join(d, '*' + SUFFIX)):
            n = os.path.basename(p).lower()
            if n.startswith(run):
                exact.append(os.path.abspath(p))
            elif n.endswith('_{}{}'.format(seg, SUFFIX.lower())):
                loose.append(os.path.abspath(p))
    uniq = lambda xs: list(dict.fromkeys(xs))      # noqa: E731
    return uniq(exact) or uniq(loose)


def load_battery_file(path):
    with open(path, encoding='utf-8') as f:
        bj = json.load(f)
    for k in ('targets', 'block'):
        if k not in bj:
            raise ValueError('{} is not a LiveRF battery file (no "{}")'.format(os.path.basename(path), k))
    if not bj['block'].get('trials'):
        raise ValueError('{}: block has no trials'.format(os.path.basename(path)))
    return bj


def results_file(path):
    p = path[:-len('.json')] + '_results.json'
    return p if os.path.exists(p) else None


# ---------------------------------------------------------------------------
# TTL edges and photodiode signal for one battery segment
# ---------------------------------------------------------------------------
def _debounce(e, min_gap):
    e = np.sort(np.asarray(e, float))
    if len(e) < 2 or not min_gap:
        return e
    keep = np.r_[True, np.diff(e) > min_gap]
    return e[keep]


def segment_ttl_candidates(sess, segrec):
    """[(description, edges on the joined/concatenated time axis)] for every TTL line."""
    a, b = segrec['start_s'], segrec['end_s']
    cfg = sess.cfg
    out = []
    if segrec['layout'] == 'prepared':
        info = load_prepared(segrec['prepared_dir'])
        for e in info.get('ttl', []):
            ed = np.sort(np.r_[np.asarray(e.get('rise', []), float), np.asarray(e.get('fall', []), float)])
            ed = ed[(ed >= a - 1e-6) & (ed < b)]
            desc = '{}:{}'.format(e.get('name') or e.get('stream', 'TTL'), e.get('line'))
            out.append((desc, _debounce(ed, cfg.ttl_min_gap_s), e))
    else:
        from . import sync
        obx = npx_io.discover_obx_files(cfg, [segrec['seg']], log=lambda *x: None).get(segrec['seg'])
        if not obx:
            raise ValueError('No OBX file for {} under {}'.format(segrec['seg'], cfg.npx_root))
        kw = {'analog_ch': cfg.ttl_analog_ch, 'threshold_v': cfg.ttl_threshold_v,
              'min_gap_s': cfg.ttl_min_gap_s}
        kw.update((cfg.segment_ttl_overrides or {}).get(segrec['seg'], {}))
        if kw.get('threshold_v') == 'dynamic':
            kw['threshold_v'] = sync.get_dynamic_threshold(obx, kw['analog_ch'], cfg.obx_n_chans)
        ev = sync.extract_ttl_edges(obx, n_chans=cfg.obx_n_chans, fallback_fs=cfg.obx_fallback_fs,
                                    log=lambda *x: None, **kw)
        scale = (b - a) / ev['duration_s']
        ed = ev['all_edges_s'] * scale + a
        out.append(('OBX ch{}'.format(kw['analog_ch']), _debounce(ed, cfg.ttl_min_gap_s),
                    {'obx': obx, 'scale': scale, 'fs': ev['fs_obx']}))
    return out


def _spacing_error(edges, trials, iti):
    m = min(len(edges), len(trials))
    if m < 3:
        return np.inf
    want = np.array([float(t.get('dur_s', 1.0)) for t in trials[:m - 1]]) + iti
    return float(np.median(np.abs(np.diff(edges[:m]) - want)))


def choose_ttl(cands, trials, iti, want='auto'):
    """Pick the TTL line: as set, else the one whose edge spacing matches dur_s + iti_s best
    (ties: the one with n + n % 2 edges)."""
    if not cands:
        raise ValueError('No TTL lines in this segment')
    want = str(want or 'auto').strip()
    if want.lower() != 'auto':
        for c in cands:
            line = c[0].split(':')[-1]
            if want == c[0] or want == line:
                return c
        raise ValueError('TTL line {!r} not found (have: {})'.format(want, ', '.join(c[0] for c in cands)))
    n = len(trials)
    expect = n + n % 2
    return min(cands, key=lambda c: (round(_spacing_error(c[1], trials, iti), 3), abs(len(c[1]) - expect)))


class PDSignal(object):
    """Photodiode trace with a mapping to the joined/concatenated time axis."""

    def __init__(self, sig, fs, t0, scale=1.0, name=''):
        self.sig, self.fs, self.t0, self.scale, self.name = sig, float(fs), float(t0), float(scale), name

    def window(self, t_a, t_b):
        i0 = max(0, int((t_a - self.t0) / self.scale * self.fs))
        i1 = min(len(self.sig), int((t_b - self.t0) / self.scale * self.fs))
        if i1 <= i0:
            return np.array([]), np.array([])
        y = np.asarray(self.sig[i0:i1], np.float32)
        return self.t0 + np.arange(i0, i1) / self.fs * self.scale, y


def _aux(segrec):
    info = load_prepared(segrec['prepared_dir'])
    aux = info.get('aux')
    if not aux:
        return None, None
    path = os.path.join(segrec['prepared_dir'], aux.get('file', 'aux.bin'))
    if not os.path.exists(path):
        return None, None
    n = int(aux['n_channels'])
    mm = np.memmap(path, dtype='<i2', mode='r')
    mm = mm[:mm.size - mm.size % n].reshape(-1, n)
    labels = [s['label'] for s in info['segments']]
    k = [seg_code(l, labels) for l in labels].index(segrec['seg'])
    s = aux['segments'][k]
    return aux, mm[int(s['start_sample']):int(s['start_sample']) + int(s['n_samples'])]


def _step_strength(sig_fn, edges):
    """Median |level after - level before| at the edges / noise: how well a channel follows them."""
    v = []
    for t in edges[:60]:
        _, pre = sig_fn(t - 0.06, t - 0.005)
        _, post = sig_fn(t + 0.06, t + 0.15)
        if len(pre) > 3 and len(post) > 3:
            v.append((abs(np.median(post) - np.median(pre)), np.std(pre) + 1e-9))
    if not v:
        return 0.0
    v = np.array(v)
    return float(np.median(v[:, 0]) / np.median(v[:, 1]))


def photodiode(sess, segrec, edges, ttl_meta=None):
    """PDSignal for the segment, or None (no photodiode available)."""
    cfg = sess.cfg
    if segrec['layout'] == 'prepared':
        aux, data = _aux(segrec)
        if aux is None:
            return None
        names = list(aux.get('names', [])) or ['AUX{}'.format(i) for i in range(data.shape[1])]
        bv = aux.get('bit_volts') or [1.0] * data.shape[1]
        want = str(cfg.get('aux_pd_channel', 'auto')).strip()
        mk = lambda c: PDSignal(data[:, c], aux['fs'], segrec['start_s'], 1.0, names[c])  # noqa: E731
        if want.lower() not in ('auto', ''):
            c = names.index(want) if want in names else int(want)
            p = mk(c)
        else:
            best, p = 0.0, None
            for c in range(data.shape[1]):
                q = mk(c)
                s = _step_strength(q.window, edges)
                if s > best:
                    best, p = s, q
            if p is None or best < 4.0:
                return None
        p.volts = float(bv[names.index(p.name)] if p.name in names else 1.0)
        return p
    obx = (ttl_meta or {}).get('obx') or npx_io.discover_obx_files(cfg, [segrec['seg']],
                                                                    log=lambda *x: None).get(segrec['seg'])
    if not obx:
        return None
    fs = npx_io.get_obx_sample_rate(obx, cfg.obx_fallback_fs, lambda *x: None)
    raw = npx_io.obx_memmap(obx, cfg.obx_n_chans)
    scale = (segrec['end_s'] - segrec['start_s']) / (raw.shape[0] / fs)
    p = PDSignal(raw[:, cfg.pd_analog_ch], fs, segrec['start_s'], scale, 'OBX ch{}'.format(cfg.pd_analog_ch))
    p.volts = 5.0 / 32768
    return p


def pd_step_onsets(pd, edges, window_s=0.15, min_snr=4.0):
    """For each TTL edge, the time the photodiode crosses half-way to its new level (NaN if no step).
    The level before and after is read only up to the neighbouring edges (frames can be short)."""
    edges = np.asarray(edges, float)
    out = np.full(len(edges), np.nan)
    gaps = np.diff(edges)
    for i, t in enumerate(edges):
        before = min(0.06, 0.8 * gaps[i - 1]) if i > 0 else 0.06
        win = min(window_s, 0.85 * gaps[i]) if i < len(gaps) else window_s
        if before < 0.008 or win < 0.01:
            continue
        _, pre = pd.window(t - before, t - 0.002)
        tt, y = pd.window(t - 0.002, t + win)
        if len(pre) < 4 or len(y) < 8:
            continue
        lo = np.median(pre)
        noise = np.std(pre) + 1e-9
        post = np.median(y[-max(3, len(y) // 5):])
        step = post - lo
        if abs(step) < min_snr * noise:
            continue
        half = lo + step / 2
        cross = np.where((y - half) * np.sign(step) > 0)[0]
        if len(cross):
            out[i] = tt[cross[0]]
    return out


# ---------------------------------------------------------------------------
# alignment: battery file + TTL edges (+ photodiode) -> trial onsets
# ---------------------------------------------------------------------------
def align(sess, seg, path=None, log=print):
    """Match trials to TTL edges, photodiode-correct, assign units; saves battery_<SEG>.json."""
    segrec = get_segment(sess, seg)
    if not path:
        files = find_battery_files(sess.cfg, segrec)
        if not files:
            raise ValueError('No {}{} found. Searched:\n  {}\nSet the folder in Session settings > '
                             'LiveRF battery, or choose the file.'.format(
                                 segrec['run'], SUFFIX, '\n  '.join(search_dirs(sess.cfg, segrec))))
        if len(files) > 1:
            raise ValueError('Several battery files match {}:\n  {}\nChoose one.'.format(
                segrec['run'], '\n  '.join(files)))
        path = files[0]
    bj = load_battery_file(path)
    trials = bj['block']['trials']
    n_listed = len(trials)
    log('{}: {} ({} trials listed, {} targets)'.format(seg, os.path.basename(path), n_listed, len(bj['targets'])))
    warnings = []
    run_in_file = bj.get('run_name', '')
    if run_in_file and run_in_file.lower() != segrec['run'].lower() and segrec['layout'] == 'prepared':
        warnings.append('run_name in the file ({}) differs from the recording ({})'.format(run_in_file, segrec['run']))

    iti = float(bj['block'].get('iti_s', bj.get('cfg', {}).get('iti_s', 0.6)))
    vis = _visrig_trials(sess, segrec, bj, log) if segrec['layout'] == 'prepared' else None
    if vis is not None:
        desc, edges, meta, vis_on, vis_warn = vis
        warnings += vis_warn
    else:
        cands = segment_ttl_candidates(sess, segrec)
        desc, edges, meta = choose_ttl(cands, trials, iti, sess.cfg.get('battery_ttl', 'auto'))
        for d, e, _ in cands:
            log('  TTL {:20s} {:5d} edges{}'.format(d, len(e), '  <- used' if d == desc else ''))
    expect = n_listed + n_listed % 2
    n_used = min(len(edges), n_listed) if vis is None else len(vis_on)
    if vis is not None:
        pass
    elif len(edges) != expect:
        if len(edges) < n_listed:
            warnings.append('{} TTL edges for {} listed trials (expected {}): battery stopped early? '
                            'Using the first {} trials; if it was stopped, the last edge may be the '
                            'closing edge.'.format(len(edges), n_listed, expect, n_used))
        else:
            warnings.append('{} TTL edges, expected {} for {} trials: using the first {}.'.format(
                len(edges), expect, n_listed, n_used))
    if n_used == 0:
        raise ValueError('No TTL edges in {} (TTL line {})'.format(seg, desc))
    raw = edges[:n_used] if vis is None else vis_on
    trials = trials[:n_used]
    durs = np.array([float(t.get('dur_s', 1.0)) for t in trials])
    if n_used > 2:
        dev = np.diff(raw) - (durs[:-1] + iti)
        med = float(np.median(np.abs(dev)))
        log('  onset spacing vs dur_s + iti_s: median |deviation| {:.1f} ms'.format(med * 1000))
        if med > 0.1:
            warnings.append('Onset spacing differs from dur_s + iti_s by {:.0f} ms (median): check the TTL '
                            'line / battery file.'.format(med * 1000))

    pdn = None
    pd_on = np.full(n_used, np.nan)
    if sess.cfg.get('battery_pd_correct', True):
        pd = photodiode(sess, segrec, raw, meta)
        if pd is None:
            warnings.append('No photodiode step found: onsets are the TTL edges.')
        else:
            pdn = pd.name
            pd_on = pd_step_onsets(pd, raw, float(sess.cfg.get('battery_pd_window_s', 0.15)))
    delays = pd_on - raw
    ok = np.isfinite(delays)
    if ok.any():
        md = float(np.median(delays[ok]))
        onsets = np.where(ok, pd_on, raw + md)
        log('  photodiode ({}): {}/{} steps found, delay median {:.1f} ms (sd {:.1f}); missing ones '
            'use the median'.format(pdn, ok.sum(), n_used, md * 1000, np.std(delays[ok]) * 1000))
        if ok.sum() < 0.5 * n_used:
            warnings.append('Photodiode step found for only {}/{} trials.'.format(ok.sum(), n_used))
    else:
        onsets = raw.copy()
    for w in warnings:
        log('  WARNING: ' + w)

    assign = assign_units(sess, bj, segrec, log=log)
    res = {'seg': seg, 'run': segrec['run'], 'layout': segrec['layout'], 'file': os.path.abspath(path),
           'results_file': results_file(path), 'ttl_line': desc, 'n_listed': n_listed, 'n_used': int(n_used),
           'n_edges': int(len(edges)), 'iti_s': iti, 'raw_onsets': raw.tolist(),
           'pd_onsets': [None if not np.isfinite(x) else float(x) for x in pd_on],
           'onsets': onsets.tolist(), 'pd_channel': pdn, 'warnings': warnings,
           'segment': [segrec['start_s'], segrec['end_s']],
           'assign': {str(k): v for k, v in assign.items()}}
    with open(sess.p('battery_{}.json'.format(seg)), 'w') as f:
        json.dump(res, f, indent=1)
    sess.cache.pop(('battery', seg), None)
    log('  saved battery_{}.json'.format(seg))
    return load(sess, seg)


def _visrig_trials(sess, segrec, bj, log):
    """Trial onsets from VisRig's own log of the battery run (stimulus "pref": one event per trial
    played, its TTL edges and labels): exact clock match, and a stopped battery is unambiguous.
    None when the run's VisRig logs are not found."""
    from . import visrig
    base = visrig.find_run(sess.cfg, segrec['run'])
    if base is None:
        return None
    run = visrig.Run(base)
    ev = run.events
    if not len(ev) or 'trial' not in ev:
        return None
    fc, ed = visrig.sync_segment(sess, segrec, run, log)
    ev = ev.sort_values('trial')
    on = visrig.to_rec(fc, ev['onset_flip'].astype(float).values)
    n_listed = len(bj['block']['trials'])
    warn = []
    tr = ev['trial'].astype(int).values
    if not np.array_equal(tr, np.arange(len(tr))):
        warn.append('VisRig trial numbers are not 0..{}: {}'.format(len(tr) - 1, tr[:10]))
    if len(tr) < n_listed:
        warn.append('VisRig played {} of {} listed trials (battery stopped); using those {}.'.format(
            len(tr), n_listed, len(tr)))
    if 'labels' in ev:                    # cross-check "T1:pref_step;T2:..." with the battery file
        bad = 0
        for t_i, lab in zip(tr, ev['labels'].fillna('').astype(str)):
            if not lab or t_i >= n_listed:
                continue
            got = dict(x.split(':', 1) for x in lab.split(';') if ':' in x)
            want = {k: v for k, v in (bj['block']['trials'][t_i].get('labels') or {}).items()}
            bad += got != want
        if bad:
            warn.append('{} trials have different labels in the VisRig log and the battery file - '
                        'is it the right battery file?'.format(bad))
    log('  VisRig log {}: {} trials | TTL {} | clock residual sd {:.2f} ms'.format(
        os.path.basename(base), len(tr), fc['line'], fc['sd_ms']))
    return 'VisRig ' + fc['line'], ed, None, on[:n_listed], warn


# ---------------------------------------------------------------------------
# unit -> target assignment
# ---------------------------------------------------------------------------
def _target_channel_positions(sess, bj, segrec):
    """{global LiveRF channel: (x, y)} for the probe this session was sorted from."""
    sources = bj.get('sources') or [{'name': '', 'channels': 384}]
    want = (sess.cfg.get('battery_source') or '').strip()
    stream = ''
    info = None
    if segrec['layout'] == 'prepared':
        info = load_prepared(segrec['prepared_dir'])
        segs = info.get('segments', [])
        stream = str(segs[0].get('stream', '')) if segs else ''
    offs, k0 = 0, None
    for s in sources:
        nm = str(s.get('name', ''))
        if (want and nm == want) or (not want and nm and nm in stream):
            k0 = offs
            break
        offs += int(s.get('channels', 384))
    if k0 is None:
        k0 = 0
        if want:
            raise ValueError('LiveRF source {!r} not in the battery file ({})'.format(
                want, ', '.join(str(s.get('name')) for s in sources)))
    pos = {}
    if info is not None:
        for c in info.get('channels', []):
            pos[k0 + int(c['source_index'])] = (float(c['x']), float(c['y']))
    else:
        sp = sess.spikes
        sd = npx_io.find_sorter_dir(sess.cfg.sorter_dir)
        cmp_ = os.path.join(sd, 'channel_map.npy')
        cmap = np.load(cmp_).squeeze() if os.path.exists(cmp_) else np.arange(len(sp['channel_pos']))
        for i, ch in enumerate(cmap):
            pos[k0 + int(ch)] = tuple(map(float, sp['channel_pos'][i]))
    return pos


def assign_units(sess, bj, segrec, log=print):
    """{unit: {'target': id | None, 'method': 'RF' | 'channel' | ''}} for every good unit.

    RF (from this session's RFM): nearest target whose diam/2 circle contains the RF centre.
    Without an RF: nearest target with a listed channel within battery_ch_radius_um of the
    unit's peak channel."""
    targets = bj['targets']
    rfc = {}
    try:
        rfc = {int(k): v for k, v in sess.rf_clean.items() if v.get('fit_ok')}
    except Exception:
        pass
    sp = sess.spikes
    try:
        tpos = _target_channel_positions(sess, bj, segrec)
    except Exception as e:
        log('  channel positions unavailable: {}'.format(e)); tpos = {}
    radius = float(sess.cfg.get('battery_ch_radius_um', 50.0))
    out = {}
    n_rf = n_ch = 0
    for u in sess.good_ids:
        u = int(u)
        rf = rfc.get(u)
        if rf is not None:
            best, bd = None, np.inf
            for t in targets:
                d = np.hypot(rf['x_deg'] - t['azi'], rf['y_deg'] - t['ele'])
                if d <= t['diam'] / 2 and d < bd:
                    best, bd = t['id'], d
            out[u] = {'target': best, 'method': 'RF'}
            n_rf += best is not None
            continue
        b = sp['unit_best_ch'].get(u, -1)
        best, bd = None, np.inf
        if b >= 0 and tpos:
            up = sp['channel_pos'][b]
            for t in targets:
                for ch in t.get('channels', []):
                    if int(ch) in tpos:
                        d = np.hypot(up[0] - tpos[int(ch)][0], up[1] - tpos[int(ch)][1])
                        if d <= radius and d < bd:
                            best, bd = t['id'], d
        out[u] = {'target': best, 'method': 'channel' if best else ''}
        n_ch += best is not None
    log('  units: {} good | {} assigned by RF, {} by channel, {} no target'.format(
        len(out), n_rf, n_ch, len(out) - n_rf - n_ch))
    return out


# ---------------------------------------------------------------------------
# loaded battery
# ---------------------------------------------------------------------------
class Battery(object):
    def __init__(self, res, bj):
        self.res, self.bj = res, bj
        self.seg, self.run = res['seg'], res['run']
        self.targets = bj['targets']
        self.trials = bj['block']['trials'][:res['n_used']]
        self.onsets = np.asarray(res['onsets'], float)
        self.raw_onsets = np.asarray(res['raw_onsets'], float)
        self.pd_onsets = np.array([np.nan if x is None else x for x in res['pd_onsets']], float)
        self.durs = np.array([float(t.get('dur_s', 1.0)) for t in self.trials])
        self.iti = float(res['iti_s'])
        self.warnings = res.get('warnings', [])
        self.assign = {int(k): v for k, v in res['assign'].items()}
        self.target_ids = [t['id'] for t in self.targets]
        # {target: {label: [trial indices]}}
        self.by_label = {tid: {} for tid in self.target_ids}
        for i, tr in enumerate(self.trials):
            for tid, lab in (tr.get('labels') or {}).items():
                if tid in tr.get('cells', {}):
                    self.by_label.setdefault(tid, {}).setdefault(lab, []).append(i)

    def target(self, tid):
        for t in self.targets:
            if t['id'] == tid:
                return t
        return None

    def labels(self, tid=None):
        ls = set()
        for t, d in self.by_label.items():
            if tid is None or t == tid:
                ls |= set(d)
        return label_sort(ls)

    def unit_target(self, u):
        return (self.assign.get(int(u)) or {}).get('target')

    def units(self, tid=None):
        return [u for u, a in self.assign.items() if tid is None or a.get('target') == tid]


def load(sess, seg):
    key = ('battery', seg)
    if key in sess.cache:
        return sess.cache[key]
    p = sess.p('battery_{}.json'.format(seg))
    if not os.path.exists(p):
        from .session import MissingStep
        raise MissingStep('Align the battery {} first (Battery tab > Align battery).'.format(seg))
    with open(p) as f:
        res = json.load(f)
    bj = load_battery_file(res['file'])
    b = Battery(res, bj)
    sess.cache[key] = b
    return b


def aligned_segments(sess):
    return [s['seg'] for s in battery_segments(sess) if os.path.exists(sess.p('battery_{}.json'.format(s['seg'])))]


# ---------------------------------------------------------------------------
# responses and statistics
# ---------------------------------------------------------------------------
def _count(train, a, b):
    return np.searchsorted(train, b) - np.searchsorted(train, a)


def paired_p(x, y, test='ttest'):
    d = np.asarray(x, float) - np.asarray(y, float)
    d = d[np.isfinite(d)]
    if len(d) < 2 or np.allclose(d, 0):
        return np.nan
    try:
        if str(test).lower().startswith('wil'):
            return float(stats.wilcoxon(d).pvalue)
        return float(stats.ttest_1samp(d, 0.0).pvalue)
    except Exception:
        return np.nan


def trial_rates(train, onsets, durs, lat, base_s):
    stim = np.array([_count(train, t + lat, t + d) / max(d - lat, 1e-3) for t, d in zip(onsets, durs)])
    base = np.array([_count(train, t - base_s, t) / base_s for t in onsets])
    return stim, base


def unit_responses(sess, bat, u, tid=None, lat=None, base_s=None, test=None):
    """{label: dict(stim, base, resp (per trial), mean, sem, n, p, trials)} for unit u at target tid."""
    cfg = sess.cfg
    lat = cfg.get('battery_latency_s', 0.03) if lat is None else lat
    base_s = cfg.get('battery_baseline_s', 0.5) if base_s is None else base_s
    test = cfg.get('battery_test', 'ttest') if test is None else test
    tid = tid or bat.unit_target(u)
    if not tid:
        return {}
    train = sess.spike_trains.get(int(u), np.array([]))
    out = {}
    for lab, idx in bat.by_label.get(tid, {}).items():
        idx = np.asarray(idx, int)
        stim, base = trial_rates(train, bat.onsets[idx], bat.durs[idx], lat, base_s)
        r = stim - base
        n = len(r)
        out[lab] = {'stim': stim, 'base': base, 'resp': r, 'trials': idx, 'n': n,
                    'mean': float(np.mean(r)) if n else np.nan,
                    'sem': float(np.std(r, ddof=1) / np.sqrt(n)) if n > 1 else np.nan,
                    'p': paired_p(stim, base, test)}
    return out


def pair_stats(resp, test='ttest'):
    """{pair: dict(pref, opp, index, p, n)}; plus 'colour3' (Friedman over blue/green/pref)."""
    out = {}
    for name, a, b in PAIRS:
        if a in resp and b in resp:
            ma, mb = resp[a]['mean'], resp[b]['mean']
            den = abs(ma) + abs(mb)
            n = min(resp[a]['n'], resp[b]['n'])
            out[name] = {'pref': a, 'opp': b, 'pref_mean': ma, 'opp_mean': mb,
                         'index': (ma - mb) / den if den > 0 else np.nan,
                         'p': paired_p(resp[a]['resp'][:n], resp[b]['resp'][:n], test), 'n': n}
    if all(l in resp for l in COLOUR_SET):
        n = min(resp[l]['n'] for l in COLOUR_SET)
        p = np.nan
        if n >= 3:
            try:
                p = float(stats.friedmanchisquare(*[resp[l]['resp'][:n] for l in COLOUR_SET]).pvalue)
            except Exception:
                p = np.nan
        out['colour3'] = {'p': p, 'n': n,
                          'best': max(COLOUR_SET, key=lambda l: resp[l]['mean'])}
    return out


def psth(train, onsets, pre, post, bin_s=0.01, sigma_bins=2.0):
    from scipy.ndimage import gaussian_filter1d
    edges = np.arange(-pre, post + bin_s / 2, bin_s)
    m = np.zeros((len(onsets), len(edges) - 1))
    for i, t in enumerate(onsets):
        a, b = np.searchsorted(train, [t - pre, t + post])
        m[i] = np.histogram(train[a:b] - t, edges)[0] / bin_s
    if sigma_bins > 0 and m.shape[1] > 3:
        m = gaussian_filter1d(m, sigma_bins, axis=1)
    return (edges[:-1] + edges[1:]) / 2, m


def unit_table(sess, bat):
    """One row per good unit: target, per-label responses, pair indices and significance."""
    cfg = sess.cfg
    test = cfg.get('battery_test', 'ttest')
    alpha = float(cfg.get('battery_alpha', 0.05))
    labels = bat.labels()
    rows = []
    for u in sess.good_ids_by_depth:
        u = int(u)
        a = bat.assign.get(u, {})
        tid = a.get('target')
        row = {'unit': u, 'depth': sess.unit_depths.get(u, np.nan), 'target': tid or 'no target',
               'assigned_by': a.get('method', '')}
        resp = unit_responses(sess, bat, u, tid, test=test) if tid else {}
        for lab in labels:
            r = resp.get(lab)
            row[lab + '_resp'] = r['mean'] if r else np.nan
            row[lab + '_sem'] = r['sem'] if r else np.nan
            row[lab + '_p'] = r['p'] if r else np.nan
            row[lab + '_n'] = r['n'] if r else 0
        ps = pair_stats(resp, test)
        for name, _, _ in PAIRS:
            s = ps.get(name, {})
            row['pref_{}_index'.format(name)] = s.get('index', np.nan)
            row['pref_{}_p'.format(name)] = s.get('p', np.nan)
        row['pref_colour3_p'] = ps.get('colour3', {}).get('p', np.nan)
        row['pref_colour_best'] = ps.get('colour3', {}).get('best', '')
        sig = [l for l in labels if np.isfinite(row[l + '_p']) and row[l + '_p'] < alpha]
        row['responsive'] = bool(sig)
        row['sig_labels'] = ' '.join(sig)
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# export (per unit, joins the clustering export and the pooled table)
# ---------------------------------------------------------------------------
EXPORT_FILE = 'battery_units.csv'


def export(sess, log=print):
    segs = aligned_segments(sess)
    if not segs:
        raise ValueError('No aligned battery to export')
    out_dir = sess.p('clustering_export')
    os.makedirs(out_dir, exist_ok=True)
    merged = None
    for i, seg in enumerate(segs):
        df = unit_table(sess, load(sess, seg)).drop(columns=['depth'])
        df = df.rename(columns={'target': 'pref_target', 'assigned_by': 'pref_assigned_by',
                                'responsive': 'pref_responsive', 'sig_labels': 'pref_sig_labels'})
        if i > 0:      # second / later batteries keep their segment as prefix
            df = df.rename(columns={c: '{}_{}'.format(seg, c) for c in df.columns if c != 'unit'})
        merged = df if merged is None else merged.merge(df, on='unit', how='outer')
    merged.insert(1, 'battery', ','.join(segs))
    p = os.path.join(out_dir, EXPORT_FILE)
    merged.to_csv(p, index=False)
    log('Exported battery columns for {} units ({}) to {}'.format(len(merged), ', '.join(segs), p))
    return p


def read_export(export_dir):
    p = os.path.join(export_dir, EXPORT_FILE)
    return pd.read_csv(p) if os.path.exists(p) else None
