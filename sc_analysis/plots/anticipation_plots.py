"""Figures for the anticipation analysis (Anticipation tab)."""
import numpy as np

from ..core import anticipation as A


def _fmt_p(p):
    return 'n/a' if not np.isfinite(p) else ('<0.001' if p < 0.001 else '{:.3f}'.format(p))


def families(sess):
    fams = []
    for f, *_ in A.conditions(sess):
        if f not in fams:
            fams.append(f)
    return fams or list(A.FAMILIES)


def unit_panel(fig, sess, unit=None, family='Sweeps', eye=True, sigma=2.0):
    """Entry-aligned rasters and PSTHs, one row per condition of the family."""
    if unit is None:
        raise ValueError('No unit')
    u = int(unit)
    p = A.params(sess.cfg)
    p['sigma'] = float(sigma)
    conds = [c for c in A.conditions(sess) if c[0] == family]
    if not conds:
        raise ValueError('No {} in this session'.format(family))
    res = []
    for fam, key, lab, sv in conds:
        if not eye:
            sess.cfg['eye_correction'], keep = False, sess.cfg.get('eye_correction', True)
        try:
            r = A.analyse(sess, u, key, p)
        finally:
            if not eye:
                sess.cfg['eye_correction'] = keep
        if r is not None:
            res.append((lab, r))
    if not res:
        raise ValueError('Unit {} has no RF (or battery target) for {}'.format(u, family))
    n = len(res)
    gs = fig.add_gridspec(n, 2, hspace=0.8, wspace=0.2, width_ratios=[1, 1.2])
    lines = []
    for i, (lab, r) in enumerate(res):
        axr, axp = fig.add_subplot(gs[i, 0]), fig.add_subplot(gs[i, 1])
        if 'x' not in r:
            axr.text(0.5, 0.5, r.get('reason', ''), ha='center', va='center', transform=axr.transAxes)
            axr.axis('off'); axp.axis('off')
            lines.append('{:22s} {}'.format(lab, r.get('reason', '')))
            continue
        x, edges_b = r['x'], np.r_[r['x'] - (r['x'][1] - r['x'][0]) / 2, r['x'][-1] + (r['x'][1] - r['x'][0]) / 2]
        order = np.argsort(r['onset_rel'])
        tr = A.trials(sess, u, r['key'], eye=eye)
        ok = np.isfinite(tr['entry']) & (tr['entry'] - tr['onset'] > 0.05)
        ent = tr['entry'][ok]
        train = sess.spike_trains.get(u, np.array([]))
        for row, j in enumerate(order):
            t = ent[j]
            a0, a1 = np.searchsorted(train, [t + edges_b[0], t + edges_b[-1]])
            st = train[a0:a1] - t
            st = st[st >= r['onset_rel'][j]]                 # only after this trial's stimulus onset
            axr.vlines(st * 1000, row, row + 0.8, color='k', lw=0.5)
            axr.plot(r['onset_rel'][j] * 1000, row + 0.4, '>', color='0.5', ms=3)
            axr.plot(r['centre_rel'][j] * 1000, row + 0.4, '|', color='C2', ms=6, mew=1.5)
        axr.axvline(0, color='C3', lw=1)
        if p['allow_ms']:
            axr.axvline(p['allow_ms'], color='C3', lw=0.8, ls=':')
        axr.set_yticks([]); axr.set_ylabel(lab, fontsize=8)
        axp.plot(x * 1000, r['smooth'], color='k', lw=1.2)
        axp.axhline(r['base'], color='0.5', lw=0.8)
        axp.axhline(r['thr'], color='0.5', lw=0.8, ls='--')
        axp.axvline(0, color='C3', lw=1)
        axp.axvspan(-p['pre_window_s'] * 1000, p['allow_ms'], color='C3', alpha=0.08)
        axp.axvline(np.median(r['centre_rel']) * 1000, color='C2', lw=0.8)
        if np.isfinite(r['onset_ms']):
            axp.plot(r['onset_ms'], r['thr'], 'v', color='C3' if r['anticipatory'] else 'C0', ms=8)
        axp.set_ylabel('Hz')
        axp.set_title('onset {} ms re entry | pre-entry p={}{}'.format(
            '–' if not np.isfinite(r['onset_ms']) else '{:+.0f}'.format(r['onset_ms']), _fmt_p(r['p_pre']),
            '  ANTICIPATORY' if r['anticipatory'] else ''), fontsize=8,
            color='C3' if r['anticipatory'] else 'k')
        if i == n - 1:
            axr.set_xlabel('time from RF entry (ms)'); axp.set_xlabel('time from RF entry (ms)')
        lines.append('{:22s} n={:2d}  onset {:>6s} ms  pre {:5.1f} vs base {:5.1f} Hz  p={}  {}'.format(
            lab, r['n'], '–' if not np.isfinite(r['onset_ms']) else '{:+.0f}'.format(r['onset_ms']),
            r['pre_rate'], r['base_rate'], _fmt_p(r['p_pre']), 'ANTICIPATORY' if r['anticipatory'] else ''))
        lines.append('    ' + r['info'])
    fig.suptitle('Unit {} | {:.0f} µm | {}: aligned to RF entry (red), centre crossing (green)'.format(
        u, sess.unit_depths.get(u, np.nan), family), fontsize=10)
    head = ['Onset: rate > baseline + {:.1f} SD for {:.0f} ms (baseline = grey before stimulus onset; time '
            'before each trial\'s stimulus onset is masked). Pre-entry window: {:.0f} ms before entry{}.'.format(
                p['k'], p['min_ms'], p['pre_window_s'] * 1000,
                ' + {:.0f} ms allowance'.format(p['allow_ms']) if p['allow_ms'] else ''), '']
    return {'text': '\n'.join(head + lines), 'filename': 'anticipation_unit{}_{}.png'.format(u, family.replace(' ', '_')),
            'height': max(3.5, 1.7 * n + 0.8)}


def population(fig, sess, family='Sweeps', only_responsive=True):
    """Onset relative to RF entry for every unit and condition; red = anticipatory."""
    df = sess.cache.get('antic_table')
    if df is None:
        df = A.table(sess)
        sess.cache['antic_table'] = df
    d = df[df['family'] == family]
    if d.empty:
        raise ValueError('No {} results (units need an RF, or a battery target)'.format(family))
    if only_responsive:
        d = d[np.isfinite(d['onset_ms'])]
    conds = list(dict.fromkeys(d.sort_values('sort')['condition']))
    ax = fig.add_subplot(121)
    rng = np.random.default_rng(0)
    for i, c in enumerate(conds):
        g = d[d['condition'] == c]
        xx = i + rng.uniform(-0.15, 0.15, len(g))
        a = g['anticipatory'].values
        ax.scatter(xx[~a], g['onset_ms'].values[~a], s=16, color='0.5')
        ax.scatter(xx[a], g['onset_ms'].values[a], s=22, color='C3')
        if len(g):
            ax.plot([i - 0.3, i + 0.3], [np.nanmedian(g['onset_ms'])] * 2, color='k', lw=1.5)
    ax.axhline(0, color='C3', lw=1)
    ax.set_xticks(range(len(conds))); ax.set_xticklabels(conds, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel('response onset re RF entry (ms)')
    ax.set_title('{}: onset per unit (red = anticipatory)'.format(family), fontsize=10)
    ax2 = fig.add_subplot(122)
    v = d['onset_ms'].values
    v = v[np.isfinite(v)]
    if len(v):
        bins = np.arange(np.floor(v.min() / 25) * 25, np.ceil(v.max() / 25) * 25 + 25, 25)
        ax2.hist(v, bins=bins, color='0.6')
        ax2.hist(d.loc[d['anticipatory'], 'onset_ms'].dropna(), bins=bins, color='C3')
    ax2.axvline(0, color='C3', lw=1)
    ax2.set_xlabel('onset re RF entry (ms)'); ax2.set_ylabel('unit x condition')
    n_u = d['unit'].nunique()
    n_a = d.loc[d['anticipatory'], 'unit'].nunique()
    txt = ['{}: {} units, {} unit x condition pairs with an onset'.format(family, n_u, int(np.isfinite(d['onset_ms']).sum())),
           'anticipatory in at least one condition: {} units'.format(n_a), '']
    for c in conds:
        g = d[d['condition'] == c]
        txt.append('{:22s} n={:3d}  median onset {:+6.0f} ms  anticipatory {}'.format(
            c, len(g), np.nanmedian(g['onset_ms']) if len(g) else np.nan, int(g['anticipatory'].sum())))
    return {'text': '\n'.join(txt), 'filename': 'anticipation_population_{}.png'.format(family.replace(' ', '_'))}
