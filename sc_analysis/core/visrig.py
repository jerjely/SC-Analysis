"""
VisRig / Open Ephys recordings.

The recording is a Neuropixels Viewer prepared folder (recording.json + continuous.bin +
aux.bin + kilosort4/): Open Ephys runs joined in order, each run named by VisRig's convention
(<date>_<genotype>_<area>[_<treatment>]_<code><n>, e.g. 2026_12_07_Thy1GCaMP3_WT_SC_C_B1).
For each run VisRig wrote <run>_run.json (stimulus + parameters), <run>_events.csv (one row per
presentation, flip time of its first frame on the PC clock) and <run>_ttl.csv (every TTL edge
with the flip it followed).

This module matches each run's VisRig TTL edges to the Open Ephys TTL edges of that run, fits
PC clock -> recording time, and writes the same files the PsychoPy / SpikeGLX steps write
(segment_boundaries.json, stim_onsets_concat_s.npy, B1_photodiode_events_labeled.csv,
all_condition_onsets.npy, rfm_data.npy, <P>_pd_corrected_onsets_s.npy), so every analysis
works on VisRig recordings unchanged. Old SpikeGLX / PsychoPy sessions never come here.

Stimulus codes: B (baden), G (grating), RFM (rfm), S (spontaneous), P (sc_battery),
PREF (LiveRF recorded battery, VisRig stimulus "pref" - see battery.py), SRCH (LiveRF search, skipped).
"""
import glob
import json
import os

import numpy as np
import pandas as pd

from . import battery as B

KIND_OF = {'baden': 'B', 'grating': 'G', 'rfm': 'RFM', 'spontaneous': 'S', 'sc_battery': 'P'}
# LiveRF runs: 'pref' = recorded battery (Battery tab), 'probe' = live stimulus search (not analysed)
LIVERF = {'pref': 'LiveRF recorded battery - Battery tab', 'probe': 'LiveRF stimulus search - not analysed'}


def is_visrig(cfg):
    """A session is read the VisRig way when it comes from a Neuropixels Viewer prepared folder."""
    return B.find_prepared_dir(cfg) is not None


# ---------------------------------------------------------------------------
# segments of the prepared folder
# ---------------------------------------------------------------------------
def segments(cfg):
    pdir = B.find_prepared_dir(cfg)
    if not pdir:
        raise ValueError('No Neuropixels Viewer prepared folder (recording.json) for this session')
    info = B.load_prepared(pdir)
    labels = [s['label'] for s in info.get('segments', [])]
    out = []
    for s in info.get('segments', []):
        run = os.path.basename(str(s['label']).rstrip('/\\'))
        out.append({'seg': B.seg_code(s['label'], labels), 'run': run, 'start_s': float(s['start_s']),
                    'end_s': float(s['start_s']) + float(s['duration_s']), 'layout': 'prepared',
                    'prepared_dir': pdir})
    return out, info


def compute_boundaries(sess, log=print):
    segs, info = segments(sess.cfg)
    b = {s['seg']: {'start_s': s['start_s'], 'end_s': s['end_s'], 'run': s['run']} for s in segs}
    for s in segs:
        log('  {:8s} {:9.1f} -> {:9.1f} s   {}'.format(s['seg'], s['start_s'], s['end_s'], s['run']))
    b['fs'] = float(info['fs'])
    with open(sess.p('segment_boundaries.json'), 'w') as f:
        json.dump(b, f, indent=2)
    sess.cfg['recording_order'] = [s['seg'] for s in segs]
    if sess.cfg.save_dir:
        sess.cfg.save()
    log('Saved segment_boundaries.json ({} runs)'.format(len(segs)))
    return b


# ---------------------------------------------------------------------------
# VisRig run logs
# ---------------------------------------------------------------------------
def search_dirs(cfg):
    pdir = B.find_prepared_dir(cfg)
    d = []
    for x in (cfg.get('visrig_dir'), pdir, os.path.dirname(pdir) if pdir else '', cfg.get('psychopy_root'),
              os.path.dirname(os.path.normpath(cfg.save_dir)) if cfg.save_dir else ''):
        if x and os.path.isdir(x):
            d.append(x)
    home = os.path.expanduser('~')
    for x in (os.path.join(home, 'Documents', 'VisRig'), os.path.join(home, 'VisRig')):
        if os.path.isdir(x):
            d.append(x)
    return list(dict.fromkeys(os.path.abspath(x) for x in d))


def find_run(cfg, run):
    """Base path (without _run.json) of the VisRig logs of a run, or None. Looks in each search
    folder, its VisRig/ subfolder and one level of animal folders below them."""
    hits = []
    for d in search_dirs(cfg):
        for pat in ('{}_run.json', os.path.join('*', '{}_run.json'), os.path.join('VisRig', '{}_run.json'),
                    os.path.join('VisRig', '*', '{}_run.json')):
            hits += glob.glob(os.path.join(d, pat.format(glob.escape(run))))
    hits = list(dict.fromkeys(os.path.abspath(h) for h in hits))
    return hits[0][:-len('_run.json')] if hits else None


class Run(object):
    def __init__(self, base):
        self.base = base
        with open(base + '_run.json', encoding='utf-8') as f:
            self.info = json.load(f)
        self.stimulus = self.info.get('stimulus', '')
        self.params = self.info.get('params', {})
        ev = base + '_events.csv'
        self.events = pd.read_csv(ev, low_memory=False) if os.path.exists(ev) else pd.DataFrame()
        tt = base + '_ttl.csv'
        self.ttl = pd.read_csv(tt) if os.path.exists(tt) else pd.DataFrame()

    @property
    def ttl_flips(self):
        return np.asarray(self.ttl['t_flip'], float) if len(self.ttl) else np.array([])


# ---------------------------------------------------------------------------
# clock: VisRig PC time -> recording time, from matched TTL edges
# ---------------------------------------------------------------------------
def _match(vis, oe, max_shift=8, tol=0.0005):
    """Index shift between two edge lists (vis[i] <-> oe[i + shift]) from inter-edge intervals.
    Shifts whose interval error is within tol of the best count as equal; then the smallest
    shift wins, so evenly spaced edges (RFM frames, gratings) pair one-to-one."""
    dv, do = np.diff(vis), np.diff(oe)
    errs = []
    for sh in range(-max_shift, max_shift + 1):
        a0, b0 = max(0, -sh), max(0, sh)
        n = min(len(dv) - a0, len(do) - b0)
        if n < 2:
            continue
        errs.append((float(np.median(np.abs(dv[a0:a0 + n] - do[b0:b0 + n]))), sh))
    if not errs:
        return 0, np.inf
    emin = min(e for e, _ in errs)
    sh = min((abs(s_), s_) for e, s_ in errs if e <= emin + tol)[1]
    return sh, dict((s_, e) for e, s_ in errs)[sh]


def fit_clock(vis, oe):
    """Linear fit vis (PC s) -> oe (recording s) over the matched edges."""
    vis, oe = np.asarray(vis, float), np.asarray(oe, float)
    if len(vis) == 0 or len(oe) == 0:
        raise ValueError('no TTL edges to match')
    if len(vis) == 1 or len(oe) == 1:
        return {'a': 1.0, 'b': float(oe[0] - vis[0]), 'n': 1, 'shift': 0, 'sd_ms': np.nan, 'max_ms': np.nan}
    sh, err = _match(vis, oe)
    a0, b0 = max(0, -sh), max(0, sh)
    n = min(len(vis) - a0, len(oe) - b0)
    x, y = vis[a0:a0 + n], oe[b0:b0 + n]
    a, b = np.polyfit(x, y, 1) if n > 1 else (1.0, y[0] - x[0])
    res = (a * x + b - y) * 1000
    return {'a': float(a), 'b': float(b), 'n': int(n), 'shift': int(sh), 'interval_err_ms': err * 1000,
            'sd_ms': float(np.std(res)), 'max_ms': float(np.max(np.abs(res)))}


def sync_segment(sess, segrec, run, log=print):
    """Choose the Open Ephys TTL line for a run and fit its clock."""
    cands = B.segment_ttl_candidates(sess, segrec)
    vis = run.ttl_flips
    want = str(sess.cfg.get('oe_ttl_line', 'auto') or 'auto')
    if want.lower() != 'auto':
        cands = [c for c in cands if want in (c[0], c[0].split(':')[-1])] or cands
    best = None
    for desc, ed, _ in cands:
        if len(ed) == 0:
            continue
        try:
            fc = fit_clock(vis, ed)
        except Exception:
            continue
        score = (abs(len(ed) - len(vis)) > 2, fc.get('sd_ms', 1e9) if np.isfinite(fc.get('sd_ms', np.nan)) else 1e9)
        if best is None or score < best[0]:
            best = (score, desc, ed, fc)
    if best is None:
        raise ValueError('{}: no Open Ephys TTL edges match the VisRig TTL log'.format(segrec['seg']))
    _, desc, ed, fc = best
    fc.update({'line': desc, 'n_oe': int(len(ed)), 'n_visrig': int(len(vis))})
    return fc, ed


def to_rec(fc, t_pc):
    return fc['a'] * np.asarray(t_pc, float) + fc['b']


# ---------------------------------------------------------------------------
# 0B equivalent: TTL edges + clock fits for every run
# ---------------------------------------------------------------------------
def sync_all(sess, log=print):
    segs, _ = segments(sess.cfg)
    cfg = sess.cfg
    on_c, off_c, out = {}, {}, {}
    for s in segs:
        base = find_run(cfg, s['run'])
        cands = B.segment_ttl_candidates(sess, s)
        if base is None:
            if B.is_battery_segment(s['seg']):
                log('  {:8s} LiveRF battery (Battery tab)'.format(s['seg']))
            else:
                log('  {:8s} WARNING: no VisRig logs for {} (searched {})'.format(
                    s['seg'], s['run'], ', '.join(search_dirs(cfg))))
            ed = max(cands, key=lambda c: len(c[1]))[1] if cands else np.array([])
            on_c[s['seg']], off_c[s['seg']] = ed[0::2], ed[1::2]
            continue
        run = Run(base)
        try:
            fc, ed = sync_segment(sess, s, run, log)
        except Exception as e:
            log('  {:8s} WARNING: {}'.format(s['seg'], e))
            continue
        lev = np.asarray(run.ttl['level'], int) if len(run.ttl) else np.array([])
        # rising edges = VisRig level-1 edges, on the recording clock
        rising = to_rec(fc, run.ttl_flips[lev == 1]) if len(lev) else ed[0::2]
        falling = to_rec(fc, run.ttl_flips[lev == 0]) if len(lev) else ed[1::2]
        on_c[s['seg']], off_c[s['seg']] = rising, falling
        out[s['seg']] = dict(fc, run=s['run'], base=base, stimulus=run.stimulus,
                             aborted=bool((run.info.get('summary') or {}).get('aborted', False)))
        warn = ''
        if fc['n_oe'] != fc['n_visrig']:
            warn = '  <- {} Open Ephys vs {} VisRig edges'.format(fc['n_oe'], fc['n_visrig'])
        log('  {:8s} {:12s} TTL {:16s} {:5d} edges | clock drift {:+.1f} ppm | residual sd {:.2f} ms max {:.2f} ms{}'.format(
            s['seg'], run.stimulus, fc['line'], fc['n'], (fc['a'] - 1) * 1e6, fc['sd_ms'], fc['max_ms'], warn))
        if np.isfinite(fc['max_ms']) and fc['max_ms'] > 5:
            log('  {:8s} WARNING: TTL match residual up to {:.1f} ms - check the TTL line'.format(s['seg'], fc['max_ms']))
    order = [s['seg'] for s in segs]
    flat_on = np.sort(np.concatenate([on_c[k] for k in order if k in on_c and len(on_c[k])] or [np.array([])]))
    flat_off = np.sort(np.concatenate([off_c[k] for k in order if k in off_c and len(off_c[k])] or [np.array([])]))
    np.save(sess.p('stim_onsets_concat_s.npy'), flat_on)
    np.save(sess.p('stim_offsets_concat_s.npy'), flat_off)
    np.save(sess.p('onsets_by_segment.npy'), {'onsets': on_c, 'offsets': off_c, 'obx_files': {}}, allow_pickle=True)
    with open(sess.p('visrig_sync.json'), 'w') as f:
        json.dump(out, f, indent=1)
    log('Saved stim_onsets_concat_s.npy ({} onsets) and visrig_sync.json ({} VisRig runs)'.format(
        len(flat_on), len(out)))
    return out


def load_sync(sess):
    p = sess.p('visrig_sync.json')
    if not os.path.exists(p):
        from .session import MissingStep
        raise MissingStep('Run pipeline step "TTL / photodiode edges" first.')
    with open(p) as f:
        return json.load(f)


def event_times(fc, ev):
    on = to_rec(fc, ev['onset_flip'].astype(float).values)
    if 'offset_flip' in ev:
        off = to_rec(fc, pd.to_numeric(ev['offset_flip'], errors='coerce').values)
    else:
        off = on + pd.to_numeric(ev.get('duration_s', 0), errors='coerce').values
    return on, off


def _runs(sess, kind=None):
    for seg, r in load_sync(sess).items():
        if kind is None or KIND_OF.get(r['stimulus']) == kind:
            yield seg, r, Run(r['base'])


# ---------------------------------------------------------------------------
# B1 labelled events (Baden)
# ---------------------------------------------------------------------------
def b1_events(sess, log=print):
    cfg = sess.cfg
    sy = load_sync(sess)
    seg = cfg.b1_segment
    if seg not in sy:
        bad = [s for s, r in sy.items() if r['stimulus'] == 'baden']
        raise ValueError('No VisRig Baden run for segment {}{}'.format(
            seg, '' if not bad else ' (Baden runs: {} - set "B1 segment name" in Session settings)'.format(bad)))
    r = sy[seg]
    run = Run(r['base'])
    ev = run.events
    p = run.params
    _set(cfg, 'b1_n_repeats', int(p.get('n_repeats', cfg.b1_n_repeats)), log)
    _set(cfg, 'b1_inner_reps', int(p.get('inner_reps', cfg.b1_inner_reps)), log)
    if p.get('bar_dirs'):
        _set(cfg, 'b1_bar_directions', [int(round(float(d))) for d in p['bar_dirs']], log)
    if p.get('bar_speed') and p.get('screen_diag'):
        _set(cfg, 'b1_bar_dur', round((float(p['screen_diag']) + 20.0) / float(p['bar_speed']), 4), log)
    on, _ = event_times(r, ev)
    pdc = _pd_correct_times(sess, seg, on, log)
    colors = list(cfg.b1_color_names)
    rows = []
    for i, e in ev.reset_index(drop=True).iterrows():
        st = str(e['stimType'])
        rep = int(e.get('repeat', 0))
        inner = int(e['inner']) if 'inner' in e and pd.notna(e['inner']) else 0
        if st == 'STEP':
            routine, cond, lab = 'step', str(e['polarity']), 'rep{}_step{}_{}'.format(rep, inner, e['polarity'])
        elif st == 'FREQ_CHIRP':
            routine, cond, inner, lab = 'freq_chirp', '', 0, 'rep{}_freq_chirp'.format(rep)
        elif st == 'CONTRAST_CHIRP':
            routine, cond, inner, lab = 'contr_chirp', '', 0, 'rep{}_contr_chirp'.format(rep)
        elif st == 'BAR':
            d = int(round(float(e['direction'])))
            routine, cond, lab = 'bar', '{}deg'.format(d), 'rep{}_bar{}_dir{}'.format(rep, inner, d)
        elif st == 'COLOR':
            ci = int(e['color_index'])
            routine, cond = 'colour', colors[ci] if ci < len(colors) else str(e.get('color', ci))
            lab = 'rep{}_colour{}_c{}'.format(rep, inner, ci)
        else:
            continue
        rows.append({'onset_s': pdc[i], 'repeat': rep, 'routine': routine, 'trial_in_repeat': inner,
                     'condition': cond, 'label_raw': lab})
    df = pd.DataFrame(rows).sort_values('onset_s').reset_index(drop=True)
    df.to_csv(sess.p('B1_photodiode_events_labeled.csv'), index=False)
    if cfg.save_dir:
        cfg.save()
    log('{} labelled B1 events from {} | {}'.format(len(df), os.path.basename(r['base']),
                                                    df['routine'].value_counts().to_dict()))
    return df


def _set(cfg, key, val, log):
    if cfg.get(key) != val:
        log('  setting {} = {} (from the VisRig run; was {})'.format(key, val, cfg.get(key)))
        cfg[key] = val


# ---------------------------------------------------------------------------
# photodiode correction (aux.bin)
# ---------------------------------------------------------------------------
def _pd_correct_times(sess, seg, t, log=print, quiet=False):
    """Photodiode step times for onsets t (NaN -> t + median delay). Returns t unchanged if no PD."""
    segrec = [s for s in segments(sess.cfg)[0] if s['seg'] == seg][0]
    p = B.photodiode(sess, segrec, np.asarray(t))
    if p is None:
        if not quiet:
            log('  {}: no photodiode channel found - TTL times kept'.format(seg))
        return np.asarray(t, float)
    pd_t = B.pd_step_onsets(p, np.asarray(t), float(sess.cfg.get('battery_pd_window_s', 0.15)))
    d = pd_t - t
    ok = np.isfinite(d)
    if not ok.any():
        log('  {}: no photodiode steps found - TTL times kept'.format(seg))
        return np.asarray(t, float)
    md = float(np.median(d[ok]))
    if not quiet:
        log('  {}: photodiode ({}) {}/{} steps, delay median {:.1f} ms sd {:.1f} ms'.format(
            seg, p.name, ok.sum(), len(t), md * 1000, np.std(d[ok]) * 1000))
    return np.where(ok, pd_t, t + md)


def run_pd_correction(sess, log=print):
    """Photodiode step (aux.bin) for every TTL edge of every VisRig run: <SEG>_pd_corrected_onsets_s.npy
    per segment (NaN where not found) and pd_corrections.json. Baden is photodiode-timed by step B1."""
    from . import sync
    summary = {}
    segs, _ = segments(sess.cfg)
    for sr in segs:
        seg = sr['seg']
        if seg.startswith('S') or B.is_battery_segment(seg):
            continue
        edges = sync.pd_edges_for(sess.cfg, seg, sess.seg_onsets)
        if not len(edges):
            continue
        p = B.photodiode(sess, sr, edges)
        if p is None:
            log('{:8s} no photodiode channel found in aux.bin'.format(seg)); continue
        pd_t = B.pd_step_onsets(p, edges, float(sess.cfg.get('battery_pd_window_s', 0.15)))
        d = (pd_t - edges) * 1000
        ok = np.isfinite(d)
        np.save(sess.p('{}_pd_corrected_onsets_s.npy'.format(seg)), pd_t)
        summary[seg] = {'n': int(len(d)), 'found': int(ok.sum()),
                        'median_ms': float(np.median(d[ok])) if ok.any() else None,
                        'sd_ms': float(np.std(d[ok])) if ok.any() else None, 'channel': p.name}
        log('{:8s} photodiode ({}) {:5d}/{:5d} edges | delay median {} ms sd {} ms'.format(
            seg, p.name, ok.sum(), len(d), '{:.1f}'.format(np.median(d[ok])) if ok.any() else '-',
            '{:.1f}'.format(np.std(d[ok])) if ok.any() else '-'))
    with open(sess.p('pd_corrections.json'), 'w') as f:
        json.dump(summary, f, indent=1)
    log('Saved pd_corrections.json ({} segments)'.format(len(summary)))
    return summary


# ---------------------------------------------------------------------------
# 0C equivalent: conditions + RFM frames
# ---------------------------------------------------------------------------
def _sc_battery(cfg, ev, on, off, log):
    co, cf = {}, {}

    def add(k, m):
        if m.any():
            co[k] = np.r_[co.get(k, []), on[m]]
            cf[k] = np.r_[cf.get(k, []), off[m]]
    st = ev['stimType'].astype(str).values
    for stype, name in [('LARGE_MOVE', 'large_sweep'), ('BLINK_WHITE', 'white_blink'), ('BLINK_BLACK', 'black_blink')]:
        add(name, st == stype)
    sm = (st == 'SMALL_MOVE') | (st == 'SMALL_MOVE_SPEED')
    if sm.any():
        spd = pd.to_numeric(ev['speed'], errors='coerce').values
        for s in np.unique(spd[sm & np.isfinite(spd)]):
            add('small_sweep_{:g}dps'.format(s), sm & (np.abs(spd - s) < 1e-6))
    azi = pd.to_numeric(ev['azi'], errors='coerce').values if 'azi' in ev else np.zeros(len(ev))
    for base, tag in (('black_loom', 'LOOM_BLACK'), ('white_loom', 'LOOM_WHITE')):
        m = (st == tag) | (st == tag + '_OFFSET')
        add(base, m)
        for a in np.unique(np.round(azi[m], 1)):
            add('{}_azi{:+d}'.format(base, int(round(a))), m & (np.abs(azi - a) < 0.5))
    for k in co:
        o = np.argsort(co[k]); co[k], cf[k] = co[k][o], cf[k][o]
    return co, cf


def _sweep_geometry(cfg, ev, run, log):
    """Sweep azimuth / elevation / travel / disc sizes from the VisRig SC battery run."""
    st = ev['stimType'].astype(str)
    sm = ev[st.isin(['SMALL_MOVE', 'SMALL_MOVE_SPEED'])]
    lg = ev[st == 'LARGE_MOVE']
    if not len(sm):
        return
    num = lambda df, c: pd.to_numeric(df[c], errors='coerce').dropna() if c in df else pd.Series(dtype=float)  # noqa: E731
    azi, ele = num(sm, 'azi'), num(sm, 'ele')
    if azi.nunique() > 1:
        log('  NOTE: sweeps at {} locations (azi {}); RF entry uses the first'.format(
            azi.nunique(), sorted(azi.unique())))
    if len(azi):
        _set(cfg, 'sweep_azi_deg', float(azi.iloc[0]), log)
    if len(ele):
        _set(cfg, 'sweep_ele_deg', float(ele.iloc[0]), log)
    if len(num(sm, 'diameter')):
        _set(cfg, 'circle_diam_deg', float(num(sm, 'diameter').iloc[0]), log)
    rows = run.params.get('locations') or []
    trav = None
    if rows and rows[0].get('moveTravelWidthDeg') not in (None, ''):
        trav = float(rows[0]['moveTravelWidthDeg'])
    elif len(num(sm, 'speed')) and len(num(sm, 'duration')):
        trav = round(float(num(sm, 'speed').iloc[0] * num(sm, 'duration').iloc[0]), 1)
    if trav:
        _set(cfg, 'travel_width_deg', trav, log)
    if len(lg):
        if len(num(lg, 'diameter')):
            _set(cfg, 'large_sweep_diam_deg', float(num(lg, 'diameter').iloc[0]), log)
        if len(num(lg, 'speed')):
            _set(cfg, 'large_sweep_speed_dps', float(num(lg, 'speed').iloc[0]), log)


def _grating(ev, on, off):
    co, cf = {}, {}
    deg = pd.to_numeric(ev['degrees'], errors='coerce').values
    for d in sorted(np.unique(deg[np.isfinite(deg)])):
        m = deg == d
        co['grating_{:.1f}deg'.format(d)], cf['grating_{:.1f}deg'.format(d)] = on[m], off[m]
    sgn = np.sign(pd.to_numeric(ev['direction'], errors='coerce').values)
    for s, lab in ((1, 'drift_pos'), (-1, 'drift_neg')):
        co[lab], cf[lab] = on[sgn == s], off[sgn == s]
    co['all_gratings'], cf['all_gratings'] = on, off
    return co, cf


def parse_all(sess, log=print):
    cfg = sess.cfg
    sy = load_sync(sess)
    all_on, all_off, rfm_data = {}, {}, {}
    for seg in sess.order:
        r = sy.get(seg)
        if r is None:
            log('\n{}: {}'.format(seg, 'LiveRF battery - Battery tab' if B.is_battery_segment(seg) else 'no VisRig run - skipped'))
            continue
        run = Run(r['base'])
        ev = run.events
        kind = KIND_OF.get(run.stimulus)
        log('\n{} ({}, {} events{})'.format(seg, run.stimulus, len(ev), ', ABORTED' if r.get('aborted') else ''))
        if kind is None:
            log('  ' + LIVERF.get(run.stimulus, 'not an analysed stimulus - skipped')); continue
        if kind == 'S' or not len(ev):
            all_on[seg], all_off[seg] = {}, {}
            log('  spontaneous - no stimuli' if kind == 'S' else '  no events'); continue
        on, off = event_times(r, ev)
        if kind == 'P':
            co, cf = _sc_battery(cfg, ev, on, off, log)
            off_deg = float(run.params.get('loom_offset', cfg.loom_azi_offset_deg))
            _set(cfg, 'loom_azi_offset_deg', off_deg, log)
            _sweep_geometry(cfg, ev, run, log)
        elif kind == 'G':
            co, cf = _grating(ev, on, off)
        elif kind == 'B':
            log('  Baden: labelled by step B1 (B1_photodiode_events_labeled.csv)'); continue
        elif kind == 'RFM':
            fi = pd.to_numeric(ev['frame_index'], errors='coerce').values.astype(int)
            ri = pd.to_numeric(ev['repeat'], errors='coerce').values.astype(int)
            rfm_data[seg] = {'frame_times': on, 'ttl_imec': on, 'frame_idx': fi, 'repeat_idx': ri}
            np.save(sess.p('{}_all_edges_concat_s.npy'.format(seg)), on)
            co, cf = {'rfm_frames': on}, {'rfm_frames': off}
            n_fr = int(fi.max()) + 1
            _set(cfg, 'n_frames_rfm', n_fr, log)
            fp = run.params.get('frames_path')
            if fp and (not cfg.frames_path or not os.path.exists(cfg.frames_path)) and os.path.exists(fp):
                _set(cfg, 'frames_path', fp, log)
            g = run.info.get('geometry') or {}
            for k, gk in (('screen_px_w', 'width_px'), ('screen_px_h', 'height_px'),
                          ('screen_width_cm', 'width_cm'), ('screen_dist_cm', 'distance_cm')):
                if gk in g:
                    _set(cfg, k, type(cfg.get(k))(g[gk]), log)
            if g.get('mode', 'linear') != 'linear':
                log('  NOTE: VisRig geometry mode {!r}: RF degrees use the flat-screen (linear) conversion'.format(g['mode']))
            log('  {} frames ({} repeats of {}) | median interval {:.1f} ms'.format(
                len(on), ri.max() + 1, n_fr, np.median(np.diff(on)) * 1000 if len(on) > 1 else 0))
        all_on[seg], all_off[seg] = co, cf
        for k in sorted(co):
            if kind != 'RFM':
                log('  {:28s} {:4d} trials | dur {:.3f}s'.format(k, len(co[k]), float(np.mean(cf[k] - co[k]))))
    np.save(sess.p('all_condition_onsets.npy'), all_on, allow_pickle=True)
    np.save(sess.p('all_condition_offsets.npy'), all_off, allow_pickle=True)
    np.save(sess.p('rfm_data.npy'), rfm_data, allow_pickle=True)
    if cfg.save_dir:
        cfg.save()
    log('\nSaved all_condition_onsets.npy, all_condition_offsets.npy, rfm_data.npy | rfm: {}'.format(list(rfm_data)))
    return all_on, all_off, rfm_data
