"""
Anticipation: does a unit respond before a moving stimulus reaches its receptive field?

Moving stimuli (old and VisRig recordings alike):
  * Baden moving bars (B1), 4 directions - a long bar, so only the position along the motion axis counts;
  * P1 sweeps: small sweeps at every speed and the large sweep - a disc moving along azimuth;
  * LiveRF battery pref_move / null_move - a disc that starts outside the target and is centred on it
    at mid-travel.

For every trial the stimulus path gives
  entry   the time the stimulus edge first touches the RF edge (the antic_rf_sigma contour of the
          Gaussian RF fit, default 2 sigma, + bar half-width or disc radius), and
  centre  the time the stimulus centre passes closest to the RF centre.
Spike times are aligned to entry. Only time after the stimulus appeared on screen counts (each trial
is masked before its own onset), and the baseline is the grey before stimulus onset, so drive that
starts before entry is not hidden in the baseline.

  onset     first time the trial-averaged, smoothed rate stays above baseline mean + k x SD
            (SD floored at the Poisson error) for >= min_ms, searched from the stimulus onset;
  pre-entry rate in [entry - pre_window, entry + allowance] (after onset + 30 ms) vs the grey baseline
            of the same trials, paired test;
  anticipatory = onset < allowance (ms after entry) and the pre-entry rate is significantly above
            baseline. allowance = 0 is the strict definition (response before the edge arrives).
"""
import os

import numpy as np
import pandas as pd
from scipy import stats
from scipy.ndimage import gaussian_filter1d

FAMILIES = ('Baden bars', 'Sweeps', 'LiveRF move')


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------
def disc_path_times(p0, v, c, r_total):
    """Disc moving p0 + v t (deg, deg/s). Returns (t_entry, t_closest, min_dist) for an RF circle at c,
    contact when the centre distance = r_total (t_entry NaN when it never touches)."""
    p0, v, c = np.asarray(p0, float), np.asarray(v, float), np.asarray(c, float)
    d = p0 - c
    vv = float(v @ v)
    if vv <= 0:
        return np.nan, np.nan, float(np.hypot(*d))
    t_c = -float(d @ v) / vv
    dmin = float(np.hypot(*(d + v * t_c)))
    if dmin > r_total:
        return np.nan, t_c, dmin
    dt = np.sqrt(max(r_total ** 2 - dmin ** 2, 0.0) / vv)
    return t_c - dt, t_c, dmin


def unit_rf(sess, u):
    """(x, y, diameter of the RF edge used for entry) of the unit's fitted RF, or None.
    The fits give diameter = 2 sigma (a 1-sigma radius); the RF edge for anticipation is the
    antic_rf_sigma contour (default 2 sigma), so responses to a stimulus already inside the RF's
    tail are not counted as anticipation."""
    try:
        r = sess.rf_clean.get(int(u))
    except Exception:
        r = None
    if r and r.get('fit_ok'):
        k = float(sess.cfg.get('antic_rf_sigma', 2.0))
        return float(r['x_deg']), float(r['y_deg']), float(r['diameter']) * k
    return None


# ---------------------------------------------------------------------------
# moving-stimulus conditions and per-trial entry times
# ---------------------------------------------------------------------------
def conditions(sess):
    """Available conditions: list of (family, key, label, sort value)."""
    out = []
    try:
        from .baden import B1Timing
        T = B1Timing(sess)
        for d in T.dirs:
            out.append(('Baden bars', 'bar_{}'.format(d), 'bar {}°'.format(d), float(d)))
    except Exception:
        pass
    try:
        conds = set(sess.conditions('P1'))
        for name, spd in sorted(sess.cfg.speed_dps.items(), key=lambda kv: kv[1]):
            if name in conds:
                out.append(('Sweeps', name, 'sweep {:g}°/s'.format(spd), float(spd)))
        if 'large_sweep' in conds:
            out.append(('Sweeps', 'large_sweep', 'large sweep {:g}°/s'.format(
                float(sess.cfg.get('large_sweep_speed_dps', 25.0))), 1000.0))
    except Exception:
        pass
    try:
        from . import battery as B
        for seg in B.aligned_segments(sess):
            bat = B.load(sess, seg)
            for lab in ('pref_move', 'null_move'):
                if lab in bat.labels():
                    out.append(('LiveRF move', '{}:{}'.format(seg, lab), '{} {}'.format(seg, lab), 0.0))
    except Exception:
        pass
    return out


def _p1_onsets(sess, cond):
    """P1 onsets, photodiode-corrected when that step was run. Returns (onsets, pd_corrected)."""
    if sess.pd_applied_to('P1'):
        on, _ = sess.onsets('P1', cond)
        return np.asarray(on, float), True
    use_pd = bool(sess.cfg.pd_segment == 'P1' and sess.pd_onsets is not None)
    on, _ = sess.onsets('P1', cond, pd_corrected=use_pd)
    return np.asarray(on, float), use_pd


# ---------------------------------------------------------------------------
# corrections: eye position and screen scan-out
# ---------------------------------------------------------------------------
def _eye_trace(sess, seg):
    """(t, azimuth deg, elevation deg) of the eye in a segment, or None. Camera px x cam_deg_per_px,
    signs from Session settings (eye_x_sign / eye_y_sign)."""
    from . import pupil
    try:
        d = pupil.get_pupil(sess, seg)
    except Exception:
        d = None
    if not d or d.get('pupil_imec_t') is None or not len(d['pupil_imec_t']):
        return None
    k = float(sess.cfg.get('cam_deg_per_px', 0.4454))
    x = d.get('pupil_x_sm', d['pupil_x']) * k * float(sess.cfg.get('eye_x_sign', 1.0))
    y = d.get('pupil_y_sm', d['pupil_y']) * k * float(sess.cfg.get('eye_y_sign', -1.0))
    return np.asarray(d['pupil_imec_t'], float), np.asarray(x, float), np.asarray(y, float)


def _eye_source(sess, seg):
    """'DeepLabCut', 'pupil detection', 'VisRig' ... - positions from different sources are in different
    pixel frames and must not be subtracted from each other."""
    from . import pupil
    try:
        d = pupil.get_pupil(sess, seg) or {}
    except Exception:
        d = {}
    return str(d.get('source', ''))


def eye_reference(sess):
    """Eye position the RFs were mapped at: median over the RFM segments that have pupil data.
    Returns ((x, y), description) or (None, reason)."""
    cache = sess.cache.get('antic_eye_ref')
    if cache is not None:
        return cache
    xs, ys, used, src = [], [], [], []
    for seg in [s for s in sess.order if s.startswith('RFM')]:
        e = _eye_trace(sess, seg)
        if e is not None and (not src or _eye_source(sess, seg) == src[0]):
            xs.append(e[1]); ys.append(e[2]); used.append(seg); src.append(_eye_source(sess, seg))
    out = ((float(np.nanmedian(np.concatenate(xs))), float(np.nanmedian(np.concatenate(ys)))),
           'eye during ' + '+'.join(used)) if used else (None, 'no pupil data during RF mapping')
    sess.cache['antic_eye_src'] = src[0] if src else ''
    sess.cache['antic_eye_ref'] = out
    return out


def eye_offsets(sess, seg, times, win=0.1):
    """Eye position relative to the RF-mapping reference (deg) in [t - win, t] for each time.
    Falls back to the median of the same segment when RF mapping had no pupil data."""
    e = _eye_trace(sess, seg)
    if e is None:
        return None, 'no pupil data in {}'.format(seg)
    t, x, y = e
    ref, how = eye_reference(sess)
    ref_src, seg_src = sess.cache.get('antic_eye_src', ''), _eye_source(sess, seg)
    if ref is not None and ref_src != seg_src:
        ref, how = (float(np.nanmedian(x)), float(np.nanmedian(y))), (
            'median eye in {} (RF-mapping pupil from {}, {} from {}: not comparable)'.format(
                seg, ref_src or '?', seg, seg_src or '?'))
    elif ref is None:
        ref, how = (float(np.nanmedian(x)), float(np.nanmedian(y))), 'median eye in {} (no RFM pupil)'.format(seg)
    out = np.full((len(times), 2), np.nan)
    for i, tt in enumerate(times):
        if not np.isfinite(tt):
            continue
        m = (t >= tt - win) & (t <= tt)
        if not m.any():
            j = int(np.argmin(np.abs(t - tt)))
            if abs(t[j] - tt) > 0.2:
                continue
            m = np.zeros(len(t), bool); m[j] = True
        out[i] = (np.nanmean(x[m]) - ref[0], np.nanmean(y[m]) - ref[1])
    return np.nan_to_num(out), how


def scanout_shift(sess, y_deg):
    """Time (s) the screen row at elevation y_deg is lit relative to the photodiode patch row
    (top-to-bottom scan-out; negative = earlier). 0 when switched off."""
    cfg = sess.cfg
    if not cfg.get('scanout_correction', True):
        return 0.0
    from .rf import ScreenGeom
    g = ScreenGeom(cfg)
    h_deg = g.height_deg
    fps = float(cfg.get('screen_fps', 60.0))
    row = lambda y: (h_deg / 2 - float(y)) / h_deg               # noqa: E731  0 = top, 1 = bottom
    return float(np.clip(row(y_deg), 0, 1) - np.clip(row(cfg.get('pd_y_deg', -42.0)), 0, 1)) / fps


def trials(sess, u, key, eye=True):
    """Per trial: onset, entry, centre (absolute s), with the photodiode / scan-out and eye-position
    corrections applied where available. None when the unit has no RF (or target)."""
    cfg = sess.cfg
    notes = []
    if key.startswith('bar_'):
        rf = unit_rf(sess, u)
        if rf is None:
            return None
        from .baden import B1Timing
        T = B1Timing(sess)
        d = int(key[4:])
        on = np.asarray(T.bar_by_dir[d], float)
        seg, pd_ref, speed = cfg.b1_segment, True, T.bar_speed
        half_w = float(cfg.get('bar_width_deg', 5.0)) / 2

        def geom(dx, dy):                      # long bar: only the position along the motion axis counts
            t_c = T.bar_cross(rf[0] + dx, rf[1] + dy, d) * T.scale
            return t_c - (rf[2] / 2 + half_w) / T.bar_speed * T.scale, t_c
        stim_dur, info = T.bar_dur, 'RF ({:.1f}, {:.1f}) edge Ø {:.1f}°, bar {}°'.format(*rf, d)
        rf_y = rf[1]
    elif key.startswith('small_sweep') or key == 'large_sweep':
        rf = unit_rf(sess, u)
        if rf is None:
            return None
        g = sess.sweep_geometry
        if key == 'large_sweep':
            speed, diam = float(cfg.get('large_sweep_speed_dps', 25.0)), float(cfg.get('large_sweep_diam_deg', 50.0))
        else:
            speed, diam = float(cfg.speed_dps[key]), float(g['circle_diam_deg'])
        sgn = np.sign(g['sweep_end_deg'] - g['sweep_start_deg']) or 1.0
        ele = cfg.get('sweep_ele_deg', None)
        one_d = ele in (None, '')

        def geom(dx, dy):
            if one_d:                          # elevation unknown: along azimuth only (as the sweep picker)
                te, tc, _ = disc_path_times((g['sweep_start_deg'], 0.0), (sgn * speed, 0.0), (rf[0] + dx, 0.0),
                                            rf[2] / 2 + diam / 2)
            else:
                te, tc, _ = disc_path_times((g['sweep_start_deg'], float(ele)), (sgn * speed, 0.0),
                                            (rf[0] + dx, rf[1] + dy), rf[2] / 2 + diam / 2)
            return te, tc
        on, pd_ref = _p1_onsets(sess, key)
        seg = 'P1'
        stim_dur = abs(g['sweep_end_deg'] - g['sweep_start_deg']) / speed
        info = 'RF ({:.1f}, {:.1f}) edge Ø {:.1f}°, disc {:.0f}° at {:g}°/s{}'.format(
            rf[0], rf[1], rf[2], diam, speed, ' (elevation unknown: azimuth only)' if one_d else '')
        rf_y = rf[1] if one_d else float(ele)
    elif ':' in key:                           # LiveRF battery move
        from . import battery as B
        seg, lab = key.split(':', 1)
        bat = B.load(sess, seg)
        tid = bat.unit_target(u)
        if not tid or lab not in bat.by_label.get(tid, {}):
            return None
        t = bat.target(tid)
        rf = unit_rf(sess, u) or (t['azi'], t['ele'], t['diam'])   # no RF fit: LiveRF's target circle
        idx = bat.by_label[tid][lab]
        cells = [bat.trials[i]['cells'][tid] for i in idx]
        on = bat.onsets[idx]
        pd_ref = bat.res.get('pd_channel') is not None
        speed = float(cells[0]['speed'])
        _k = {'i': 0}

        def geom(dx, dy):
            c = cells[_k['i']]
            a = np.radians(float(c['dir']))
            uv = np.array([np.cos(a), np.sin(a)])
            p0 = np.array([t['azi'], t['ele']]) - uv * float(c['travel']) / 2
            te, tc, _ = disc_path_times(p0, uv * float(c['speed']), (rf[0] + dx, rf[1] + dy),
                                        rf[2] / 2 + float(c['diam']) / 2)
            return te, tc
        stim_dur = float(np.median(bat.durs[idx]))
        info = 'target {} | RF ({:.1f}, {:.1f}) edge Ø {:.1f}°'.format(tid, *rf)
        rf_y = rf[1]
    else:
        raise ValueError(key)

    def per_trial(off):
        te, tc = [], []
        for i in range(len(on)):
            if ':' in key:
                _k['i'] = i
            a, b = geom(off[i, 0], off[i, 1])
            te.append(a); tc.append(b)
        return np.array(te, float), np.array(tc, float)

    zero = np.zeros((len(on), 2))
    te0, tc0 = per_trial(zero)
    # eye position at (uncorrected) RF entry, relative to the eye during RF mapping
    eye_off = zero
    if eye and cfg.get('eye_correction', True):
        off, how = eye_offsets(sess, seg, on + te0)
        if off is not None:
            eye_off = off
            notes.append('eye-corrected ({}; median |shift| {:.1f}°)'.format(how, float(np.median(np.hypot(*off.T)))))
        else:
            notes.append('no eye correction ({})'.format(how))
    te, tc = per_trial(eye_off) if np.any(eye_off) else (te0, tc0)
    # screen scan-out: the RF row is lit before / after the photodiode patch row
    sc = scanout_shift(sess, rf_y) if pd_ref else 0.0
    if pd_ref:
        notes.append('photodiode-timed' + (', scan-out {:+.1f} ms'.format(sc * 1000) if sc else ''))
    else:
        notes.append('TTL-timed (no photodiode correction)')
    on_c = on + sc
    return {'onset': on_c, 'entry': on_c + te, 'centre': on_c + tc, 'entry_uncorrected': on + te0,
            'eye_shift_deg': eye_off, 'stim_dur': stim_dur, 'speed': speed, 'segment': seg,
            'info': info + ' | ' + '; '.join(notes)}


# ---------------------------------------------------------------------------
# response onset relative to RF entry
# ---------------------------------------------------------------------------
def params(cfg):
    return {'k': float(cfg.get('antic_k_sd', 3.0)), 'min_ms': float(cfg.get('antic_min_ms', 30.0)),
            'pre_window_s': float(cfg.get('antic_pre_window_s', 0.2)),
            'allow_ms': float(cfg.get('antic_allow_ms', 0.0)), 'bin_s': float(cfg.get('antic_bin_s', 0.01)),
            'sigma': float(cfg.get('antic_sigma_bins', 2.0)), 'base_s': float(cfg.get('battery_baseline_s', 0.5)),
            'alpha': float(cfg.get('battery_alpha', 0.05)), 'test': cfg.get('battery_test', 'ttest')}


def analyse(sess, u, key, p=None, post_s=0.5):
    """Entry-aligned masked PSTH, onset and pre-entry test for one unit and condition."""
    p = p or params(sess.cfg)
    tr = trials(sess, u, key)
    if tr is None:
        return None
    hit = np.isfinite(tr['entry'])
    ok = hit & (tr['entry'] - tr['onset'] > 0.05)       # stimulus must appear before it reaches the RF
    out = {'unit': int(u), 'key': key, 'info': tr['info'], 'n': int(ok.sum()), 'speed': tr['speed']}
    if ok.sum() < 2:
        why = 'stimulus path misses the RF' if hit.sum() < 2 else \
            'stimulus starts at / inside the RF edge (no time before entry)'
        out.update(onset_ms=np.nan, p_pre=np.nan, anticipatory=False, reason=why)
        return out
    on, ent, cen = tr['onset'][ok], tr['entry'][ok], tr['centre'][ok]
    train = sess.spike_trains.get(int(u), np.array([]))
    lead = ent - on                                   # time from stimulus onset to RF entry
    pre = float(min(np.max(lead), 3.0)) + 0.1
    b = p['bin_s']
    edges = np.arange(-pre, post_s + b / 2, b)
    x = (edges[:-1] + edges[1:]) / 2
    cnt = np.zeros((len(ent), len(x)))
    valid = np.zeros_like(cnt, bool)
    for i, t in enumerate(ent):
        a0, a1 = np.searchsorted(train, [t - pre, t + post_s])
        cnt[i] = np.histogram(train[a0:a1] - t, edges)[0]
        valid[i] = edges[:-1] >= (on[i] - t)          # only after this trial's stimulus onset
    nv = valid.sum(0)
    with np.errstate(invalid='ignore', divide='ignore'):
        rate = np.where(nv > 0, (cnt * valid).sum(0) / (np.maximum(nv, 1) * b), np.nan)
    use = nv >= max(2, 0.5 * len(ent))
    sm = np.full_like(rate, np.nan)
    if use.any():
        r = np.where(use, rate, np.nanmean(rate[use]))
        sm = gaussian_filter1d(r, p['sigma']) if p['sigma'] > 0 else r
        sm[~use] = np.nan
    # grey baseline before stimulus onset
    bs = p['base_s']
    base_tr = np.array([(np.searchsorted(train, t) - np.searchsorted(train, t - bs)) / bs for t in on])
    bedges = np.arange(-bs, 0 + b / 2, b)
    bc = np.zeros(len(bedges) - 1)
    for t in on:
        a0, a1 = np.searchsorted(train, [t - bs, t])
        bc += np.histogram(train[a0:a1] - t, bedges)[0]
    brate = bc / (len(on) * b)
    if p['sigma'] > 0 and len(brate) > 3:
        brate = gaussian_filter1d(brate, p['sigma'])
    mu = float(np.mean(base_tr))
    sd = max(float(np.std(brate)), np.sqrt(max(mu, 0.5) / (len(on) * b)))
    thr = mu + p['k'] * sd
    nrun = max(1, int(round(p['min_ms'] / 1000 / b)))
    onset = np.nan
    above = np.where(np.isfinite(sm), sm > thr, False)
    lim = np.searchsorted(x, 0.3)
    for i in range(0, max(0, min(lim, len(x) - nrun + 1))):
        if above[i:i + nrun].all():
            onset = float(edges[i]); break
    # pre-entry window vs baseline (paired)
    w_end = p['allow_ms'] / 1000.0
    pre_r, base_r = [], []
    for i, t in enumerate(ent):
        a = max(t - p['pre_window_s'], on[i] + 0.03)
        e = t + w_end
        if e - a >= 0.03:
            pre_r.append((np.searchsorted(train, e) - np.searchsorted(train, a)) / (e - a))
            base_r.append(base_tr[i])
    pre_r, base_r = np.array(pre_r), np.array(base_r)
    pp = np.nan
    if len(pre_r) >= 2:
        dd = pre_r - base_r
        if not np.allclose(dd, 0):
            try:
                pp = float(stats.wilcoxon(dd).pvalue if str(p['test']).lower().startswith('wil')
                           else stats.ttest_1samp(dd, 0.0).pvalue)
            except Exception:
                pp = np.nan
    ant = bool(np.isfinite(onset) and onset * 1000 < p['allow_ms'] and np.isfinite(pp) and pp < p['alpha']
               and pre_r.mean() > base_r.mean())
    pk = np.nan
    if np.isfinite(sm).any():
        j = int(np.nanargmax(np.where(x > -0.5, sm, np.nan))) if np.isfinite(np.where(x > -0.5, sm, np.nan)).any() else None
        pk = float(x[j] - np.median(cen - ent)) * 1000 if j is not None else np.nan
    out.update({'x': x, 'rate': rate, 'smooth': sm, 'n_valid': nv, 'cnt': cnt, 'valid': valid,
                'onset_rel': on - ent, 'centre_rel': cen - ent, 'base': mu, 'thr': thr,
                'onset_ms': onset * 1000 if np.isfinite(onset) else np.nan, 'lead_ms': float(np.median(lead)) * 1000,
                'pre_rate': float(pre_r.mean()) if len(pre_r) else np.nan,
                'base_rate': float(base_r.mean()) if len(base_r) else np.nan, 'n_pre': int(len(pre_r)),
                'p_pre': pp, 'anticipatory': ant, 'peak_re_centre_ms': pk,
                'reason': '' if len(pre_r) >= 2 else 'too little time between stimulus onset and RF entry'})
    return out


def table(sess, keys=None, p=None):
    """One row per unit x condition."""
    p = p or params(sess.cfg)
    conds = conditions(sess)
    if keys:
        conds = [c for c in conds if c[1] in keys]
    rows = []
    for u in sess.good_ids_by_depth:
        for fam, key, lab, sv in conds:
            try:
                r = analyse(sess, u, key, p)
            except Exception as e:
                r = {'unit': int(u), 'key': key, 'reason': str(e), 'n': 0}
            if r is None:
                continue
            rows.append({'unit': int(u), 'depth': sess.unit_depths.get(int(u), np.nan), 'family': fam,
                         'condition': lab, 'key': key, 'sort': sv, 'speed_dps': r.get('speed', np.nan),
                         'n_trials': r.get('n', 0), 'lead_ms': r.get('lead_ms', np.nan),
                         'onset_ms': r.get('onset_ms', np.nan), 'peak_re_centre_ms': r.get('peak_re_centre_ms', np.nan),
                         'pre_rate': r.get('pre_rate', np.nan), 'base_rate': r.get('base_rate', np.nan),
                         'p_pre': r.get('p_pre', np.nan), 'anticipatory': bool(r.get('anticipatory', False)),
                         'note': r.get('reason', '')})
    return pd.DataFrame(rows)


EXPORT_FILE = 'anticipation_units.csv'


def export(sess, log=print):
    df = table(sess)
    if df.empty:
        raise ValueError('No units with an RF (or battery target) and a moving stimulus')
    w = []
    for key, g in df.groupby('key', sort=False):
        k = key.replace(':', '_')
        w.append(g.set_index('unit')[['onset_ms', 'p_pre', 'anticipatory']].rename(
            columns=lambda c: 'antic_{}_{}'.format(k, c)))
    wide = pd.concat(w, axis=1)
    summ = df.groupby('unit').agg(antic_n_conditions=('key', 'size'), antic_n_anticipatory=('anticipatory', 'sum'),
                                  antic_median_onset_ms=('onset_ms', 'median'))
    out = summ.join(wide).reset_index()
    d = sess.p('clustering_export')
    os.makedirs(d, exist_ok=True)
    pth = os.path.join(d, EXPORT_FILE)
    out.to_csv(pth, index=False)
    log('Exported anticipation for {} units ({} conditions) to {}'.format(len(out), df['key'].nunique(), pth))
    return pth


def read_export(export_dir):
    p = os.path.join(export_dir, EXPORT_FILE)
    return pd.read_csv(p) if os.path.exists(p) else None
