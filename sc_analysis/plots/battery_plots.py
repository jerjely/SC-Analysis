"""Figures for the LiveRF recorded battery (Battery tab)."""
import numpy as np
from matplotlib.patches import Circle

from ..core import battery as B


def _fmt_p(p):
    return 'n/a' if not np.isfinite(p) else ('<0.001' if p < 0.001 else '{:.3f}'.format(p))


# ---------------------------------------------------------------------------
def alignment(fig, sess, seg):
    """Trial timeline per target, TTL -> photodiode delay, onset spacing check."""
    bat = B.load(sess, seg)
    gs = fig.add_gridspec(3, 2, height_ratios=[2.2, 1, 1], hspace=0.55, wspace=0.25)
    ax = fig.add_subplot(gs[0, :])
    t0 = bat.onsets[0]
    labs = bat.labels()
    for r, tid in enumerate(bat.target_ids):
        for i, tr in enumerate(bat.trials):
            lab = (tr.get('labels') or {}).get(tid)
            if lab is None or tid not in tr.get('cells', {}):
                continue
            ax.barh(r, bat.durs[i], left=bat.onsets[i] - t0, height=0.7,
                    color=B.label_color(lab, labs.index(lab)), edgecolor='none')
    ax.set_yticks(range(len(bat.target_ids)))
    ax.set_yticklabels(bat.target_ids)
    ax.invert_yaxis()
    ax.set_xlabel('time from first onset (s)')
    ax.set_title('{} | {} trials used of {} listed | TTL {}'.format(
        bat.run, bat.res['n_used'], bat.res['n_listed'], bat.res['ttl_line']), fontsize=10)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=B.label_color(l, i), label=l) for i, l in enumerate(labs)],
              ncol=min(5, len(labs)), fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.28), frameon=False)
    d = (bat.pd_onsets - bat.raw_onsets) * 1000
    ok = np.isfinite(d)
    ax2 = fig.add_subplot(gs[1:, 0])
    if ok.any():
        ax2.plot(np.where(ok)[0], d[ok], '.', color='k', ms=4)
        ax2.axhline(np.median(d[ok]), color='r', lw=1, label='median {:.1f} ms'.format(np.median(d[ok])))
        ax2.legend(fontsize=8)
    else:
        ax2.text(0.5, 0.5, 'no photodiode steps\n(onsets = TTL edges)', ha='center', va='center',
                 transform=ax2.transAxes)
    ax2.set_xlabel('trial'); ax2.set_ylabel('TTL → photodiode (ms)')
    ax3 = fig.add_subplot(gs[1:, 1])
    if len(bat.raw_onsets) > 2:
        dev = (np.diff(bat.raw_onsets) - (bat.durs[:-1] + bat.iti)) * 1000
        ax3.plot(dev, '.', color='C0', ms=4)
        ax3.axhline(0, color='0.5', lw=0.8)
    ax3.set_xlabel('trial'); ax3.set_ylabel('onset spacing − (dur + ITI) (ms)')
    txt = ['File: ' + bat.res['file'],
           'Layout: {} | photodiode: {}'.format(bat.res['layout'], bat.res.get('pd_channel') or 'none'),
           'TTL edges: {} | trials listed: {} | used: {}'.format(bat.res['n_edges'], bat.res['n_listed'],
                                                                 bat.res['n_used']),
           'ITI {:.2f} s | durations {}'.format(bat.iti, sorted(set(np.round(bat.durs, 3)))), '']
    if bat.res.get('results_file'):
        txt.append('Live results file next to it: ' + bat.res['results_file'])
    txt += ['WARNING: ' + w for w in bat.warnings] or ['No warnings.']
    return {'text': '\n'.join(txt), 'filename': 'battery_{}_alignment.png'.format(seg), 'height': 6.5}


# ---------------------------------------------------------------------------
def targets_map(fig, sess, seg):
    """Target circles on the screen with unit RF centres, and units on the probe by target."""
    bat = B.load(sess, seg)
    ax = fig.add_subplot(121)
    try:
        rfc = sess.rf_clean
    except Exception:
        rfc = {}
    for t in bat.targets:
        c = B.target_color(t['id'], bat.targets)
        ax.add_patch(Circle((t['azi'], t['ele']), t['diam'] / 2, fill=False, lw=2, color=c))
        ax.text(t['azi'], t['ele'] + t['diam'] / 2 + 1, t['id'], color=c, ha='center', fontweight='bold')
    n_rf = 0
    for u, a in bat.assign.items():
        rf = rfc.get(u)
        if rf and rf.get('fit_ok'):
            n_rf += 1
            tid = a.get('target')
            ax.plot(rf['x_deg'], rf['y_deg'], 'o', ms=5,
                    color=B.target_color(tid, bat.targets) if tid else '0.7',
                    mec='k' if tid else 'none', mew=0.5)
    ax.set_aspect('equal'); ax.autoscale_view()
    ax.set_xlabel('azimuth (deg)'); ax.set_ylabel('elevation (deg)')
    ax.set_title('Targets and unit RF centres ({} with RF)'.format(n_rf), fontsize=10)
    ax2 = fig.add_subplot(122)
    sp = sess.spikes
    for u, a in bat.assign.items():
        b = sp['unit_best_ch'].get(u, -1)
        if b < 0:
            continue
        x, y = sp['channel_pos'][b]
        tid = a.get('target')
        ax2.plot(x + np.random.default_rng(u).uniform(-6, 6), y, 'o' if a.get('method') != 'channel' else 's',
                 color=B.target_color(tid, bat.targets) if tid else '0.75', ms=6, mec='k' if tid else 'none', mew=0.5)
    try:
        segrec = B.get_segment(sess, seg)
        tpos = B._target_channel_positions(sess, bat.bj, segrec)
        for t in bat.targets:
            c = B.target_color(t['id'], bat.targets)
            for ch in t.get('channels', []):
                if int(ch) in tpos:
                    ax2.plot(*tpos[int(ch)], 'x', color=c, ms=10, mew=2)
    except Exception:
        pass
    ax2.set_xlabel('x (µm)'); ax2.set_ylabel('depth (µm)')
    ax2.set_title('Units on the probe (● RF, ■ channel; × target channels)', fontsize=10)
    lines = []
    for t in bat.targets:
        us = bat.units(t['id'])
        by = {m: sum(bat.assign[u].get('method') == m for u in us) for m in ('RF', 'channel')}
        lines.append('{}  azi {:+.1f}  ele {:+.1f}  diam {:.1f}  {}  | {} units ({} RF, {} channel)'.format(
            t['id'], t['azi'], t['ele'], t['diam'], t.get('rf_pol', ''), len(us), by['RF'], by['channel']))
        lines.append('   preferred: ' + ', '.join('{}={}'.format(k, v) for k, v in (t.get('best') or {}).items()))
        for dim, r in (t.get('results') or {}).items():
            if isinstance(r, dict) and r.get('text'):
                lines.append('   live {}: {}'.format(dim, r['text']))
    lines.append('no target: {} units'.format(len(bat.units(None)) - sum(len(bat.units(t)) for t in bat.target_ids)))
    lines.append('\nLive results are LiveRF\'s unsorted per-channel search; the analysis uses sorted units.')
    return {'text': '\n'.join(lines), 'filename': 'battery_{}_targets.png'.format(seg)}


# ---------------------------------------------------------------------------
def unit_panel(fig, sess, seg, unit=None, target='assigned', sigma=2.0, bin_ms=10.0):
    """Rasters + PSTHs per label, grouped in pref / opposite pairs."""
    bat = B.load(sess, seg)
    if unit is None:
        raise ValueError('No unit')
    u = int(unit)
    tid = bat.unit_target(u) if target in ('assigned', '', None) else target
    if not tid:
        raise ValueError('Unit {} has no target. Choose a target to see its responses anyway.'.format(u))
    resp = B.unit_responses(sess, bat, u, tid)
    labels = bat.labels(tid)
    groups, used = [], set()
    for name, ls in B.GROUPS:
        g = [l for l in ls if l in labels]
        if g and any(l not in used for l in g):
            groups.append((name, g)); used |= set(g)
    rest = [l for l in labels if l not in used]
    for l in rest:
        groups.append((l, [l]))
    train = sess.spike_trains.get(u, np.array([]))
    pre = 0.5
    post = float(np.max(bat.durs)) + bat.iti
    lat = float(sess.cfg.get('battery_latency_s', 0.03))
    n = len(groups)
    gs = fig.add_gridspec(n, 2, hspace=0.75, wspace=0.22, width_ratios=[1, 1.15])
    for gi, (name, ls) in enumerate(groups):
        axr = fig.add_subplot(gs[gi, 0])
        axp = fig.add_subplot(gs[gi, 1], sharex=axr)
        row = 0
        for li, lab in enumerate(ls):
            idx = bat.by_label[tid][lab]
            col = B.label_color(lab, labels.index(lab))
            for i in idx:
                t = bat.onsets[i]
                a, b = np.searchsorted(train, [t - pre, t + post])
                axr.vlines(train[a:b] - t, row, row + 0.8, color=col, lw=0.6)
                axr.plot([bat.durs[i], bat.durs[i]], [row, row + 0.8], color='0.3', lw=0.6)
                row += 1
            row += 0.6
            x, m = B.psth(train, bat.onsets[idx], pre, post, bin_ms / 1000, sigma)
            mu = m.mean(0)
            se = m.std(0, ddof=1) / np.sqrt(len(m)) if len(m) > 1 else np.zeros_like(mu)
            r = resp.get(lab, {})
            axp.plot(x, mu, color=col, lw=1.3, label='{} {:+.1f} Hz (p {})'.format(
                lab, r.get('mean', np.nan), _fmt_p(r.get('p', np.nan))))
            axp.fill_between(x, mu - se, mu + se, color=col, alpha=0.2, lw=0)
        for ax in (axr, axp):
            ax.axvline(0, color='k', lw=0.6)
            ax.axvspan(lat, float(np.median(bat.durs[np.concatenate([bat.by_label[tid][l] for l in ls])])),
                       color='0.9', zorder=-1)
        axr.set_yticks([]); axr.set_ylabel(name, fontsize=9)
        axp.set_ylabel('Hz'); axp.legend(fontsize=7, loc='upper right', frameon=False)
        if gi == n - 1:
            axr.set_xlabel('time from onset (s)'); axp.set_xlabel('time from onset (s)')
    a = bat.assign.get(u, {})
    fig.suptitle('Unit {} | {:.0f} µm | target {}{}'.format(
        u, sess.unit_depths.get(u, np.nan), tid,
        '' if tid == a.get('target') else ' (chosen; assigned: {})'.format(a.get('target') or 'none')),
        fontsize=11)
    ps = B.pair_stats(resp, sess.cfg.get('battery_test', 'ttest'))
    lines = ['Response = rate {:.0f} ms..dur minus {:.1f} s grey before onset; mean ± SEM, paired {} vs baseline'.format(
        lat * 1000, sess.cfg.get('battery_baseline_s', 0.5), sess.cfg.get('battery_test', 'ttest')), '']
    for lab in labels:
        r = resp[lab]
        lines.append('{:14s} {:+7.1f} ± {:5.1f} Hz  n={:2d}  p={}'.format(lab, r['mean'], r['sem'], r['n'], _fmt_p(r['p'])))
    lines.append('')
    for name, a_, b_ in B.PAIRS:
        if name in ps:
            s = ps[name]
            lines.append('{:10s} {} vs {}: index {:+.2f}  p={}'.format(name, a_, b_, s['index'], _fmt_p(s['p'])))
    if 'colour3' in ps:
        lines.append('colour (blue/green/pref): best {}  Friedman p={}'.format(ps['colour3']['best'],
                                                                                _fmt_p(ps['colour3']['p'])))
    return {'text': '\n'.join(lines), 'filename': 'battery_{}_unit{}.png'.format(seg, u),
            'height': max(4.0, 1.9 * n + 0.8)}


# ---------------------------------------------------------------------------
def pairs_scatter(fig, sess, seg, only_responsive=False):
    """Preferred vs opposite response per unit for every pair; colour = target."""
    bat = B.load(sess, seg)
    df = B.unit_table(sess, bat)
    df = df[df['target'] != 'no target']
    if only_responsive:
        df = df[df['responsive']]
    alpha = float(sess.cfg.get('battery_alpha', 0.05))
    pairs = [p for p in B.PAIRS if p[1] + '_resp' in df and p[2] + '_resp' in df]
    if not pairs:
        raise ValueError('No preferred/opposite label pairs in this battery')
    n = len(pairs)
    lines = []
    for i, (name, a, b) in enumerate(pairs):
        ax = fig.add_subplot(2, n, i + 1)
        x, y = df[a + '_resp'].values, df[b + '_resp'].values
        p = df['pref_{}_p'.format(name)].values
        for tid in bat.target_ids:
            m = (df['target'] == tid).values
            c = B.target_color(tid, bat.targets)
            sig = m & (p < alpha)
            ax.scatter(x[m & ~sig], y[m & ~sig], s=22, facecolors='none', edgecolors=c, lw=1)
            ax.scatter(x[sig], y[sig], s=22, color=c, label=tid)
        lim = np.nanmax(np.abs(np.r_[x, y, 1.0])) * 1.1
        ax.plot([-lim, lim], [-lim, lim], color='0.6', lw=0.8, ls='--')
        ax.axhline(0, color='0.85', lw=0.6); ax.axvline(0, color='0.85', lw=0.6)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect('equal')
        ax.set_xlabel(a + ' (Hz)'); ax.set_ylabel(b + ' (Hz)'); ax.set_title(name, fontsize=10)
        axh = fig.add_subplot(2, n, n + i + 1)
        idx = df['pref_{}_index'.format(name)].values
        f = np.isfinite(idx)
        axh.hist(idx[f], bins=np.linspace(-1, 1, 21), color='0.6')
        axh.hist(idx[f & (p < alpha)], bins=np.linspace(-1, 1, 21), color='C3')
        axh.set_xlabel('index ({} − {}) / (|·|+|·|)'.format(a.split('_')[0], b.split('_')[0]), fontsize=8)
        axh.set_ylabel('units')
        lines.append('{:10s} n={:3d}  median index {:+.2f}  significant (p<{}) {}'.format(
            name, int(f.sum()), np.nanmedian(idx) if f.any() else np.nan, alpha, int((f & (p < alpha)).sum())))
    fig.axes[0].legend(fontsize=7, frameon=False)
    lines.append('\nFilled = paired test across repeats p < {} ; diagonal = no preference.'.format(alpha))
    return {'text': '\n'.join(lines), 'filename': 'battery_{}_pairs.png'.format(seg), 'height': 6.0}
