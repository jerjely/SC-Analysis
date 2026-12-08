"""
Score the analysis pipeline against the ground truth of the synthetic recordings.

    python tests/validate_pipeline.py [work_dir]

Builds both synthetic layouts (SpikeGLX/PsychoPy and VisRig/Open Ephys), runs every step,
then compares what the app measured with what the generator put in (truth.json):
B1 time scale, RF centres, direction selectivity, colour opponency, ON/OFF polarity,
anticipation and the LiveRF battery. Exit code 1 if any score is below its limit.
"""
import json
import os
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
os.environ.setdefault('MPLBACKEND', 'Agg')

from sc_analysis.synthetic import make_synthetic            # noqa: E402
from sc_analysis.core.config import SessionConfig           # noqa: E402
from sc_analysis.core.session import Session, STEPS         # noqa: E402
from sc_analysis.core.pipeline import run_step              # noqa: E402
from sc_analysis.core import baden, anticipation, battery   # noqa: E402

quiet = lambda *a, **k: None  # noqa: E731
FAILS = []


def check(name, value, ok, fmt='{}'):
    print('  {:4s} {:46s} {}'.format('ok' if ok else 'FAIL', name, fmt.format(value)))
    if not ok:
        FAILS.append(name)


def angdiff(a, b):
    return abs((a - b + 180) % 360 - 180)


def validate(root, prefix, seed, layout):
    print('\n=== {} ({})'.format(prefix, layout))
    vals = make_synthetic(root, prefix, seed=seed, n_units=36, n_frames=1000, rec_seconds=12.0,
                          battery=True, layout=layout, log=quiet)
    vals['n_permutations'] = 500
    cfg = SessionConfig(vals)
    cfg.save()
    sess = Session(cfg)
    for key, _label, _ in STEPS:
        run_step(sess, key, overwrite=True, log=quiet)
    truth = json.load(open(os.path.join(root, 'truth.json')))
    U = truth['units']
    good = [int(c) for c in sess.good_ids]

    # ---- B1 time scale (photodiode-derived) -------------------------------------------
    T = baden.get_timing(sess)
    check('B1 scale error', abs(T.scale - truth['b1_scale']) / truth['b1_scale'] * 100,
          abs(T.scale - truth['b1_scale']) / truth['b1_scale'] < 0.002, '{:.3f} %')

    # ---- RF centres ---------------------------------------------------------------------
    rfc = sess.rf_clean
    err = [np.hypot(rfc[c]['x_deg'] - U[c]['rfx'], rfc[c]['y_deg'] - U[c]['rfy'])
           for c in good if c in rfc and rfc[c].get('fit_ok')]
    check('RF fits (n)', len(err), len(err) >= 0.6 * len(good))
    check('RF centre error, median', np.median(err), np.median(err) < 2.0, '{:.2f} deg')

    # ---- ON/OFF polarity from the full-field step (alignment of B1 labels) -------------
    agree = []
    on_t, off_t = T.get('step', 'ON'), T.get('step', 'OFF')
    for c in good:
        st = sess.spike_trains[c]
        on, off = baden._spike_count(st, on_t, 0.5).mean(), baden._spike_count(st, off_t, 0.5).mean()
        idx = (on - off) / max(on + off, 1e-9)
        if abs(idx) > 0.2:
            agree.append(np.sign(idx) == U[c]['pol'])
    check('step ON/OFF polarity agreement', '{}/{}'.format(sum(agree), len(agree)),
          len(agree) and np.mean(agree) > 0.9)

    # ---- direction selectivity ----------------------------------------------------------
    res, _filt = baden.run_dsos(sess, log=quiet)
    tp = fp = fn = tn = 0
    perr = []
    for c in good:
        if U[c]['pol'] != -1:          # bars are dark: only OFF units are driven
            continue
        sig = res[c]['p_dsi'] < 0.05 and res[c]['dsi'] > 0.15
        if U[c]['ds']:
            tp += sig; fn += not sig
            if sig:
                perr.append(angdiff(res[c]['pref_dir'], U[c]['pref_dir']))
        else:
            fp += sig; tn += not sig
    check('DS sensitivity (OFF units)', '{}/{}'.format(tp, tp + fn), tp >= 0.8 * (tp + fn))
    check('DS false positives', '{}/{}'.format(fp, fp + tn), fp <= max(1, 0.1 * (fp + tn)))
    if perr:
        check('DS preferred direction error, max', max(perr), max(perr) < 30, '{:.0f} deg')

    # ---- colour opponency ---------------------------------------------------------------
    col = baden.run_colour(sess, log=quiet)
    sgn = [np.sign(col[c]['opponency']) == np.sign(U[c]['col'])
           for c in good if col[c]['reliable'] and col[c]['p_opponency'] < 0.05 and abs(U[c]['col']) > 0.3]
    if sgn:
        check('colour opponency sign (significant units)', '{}/{}'.format(sum(sgn), len(sgn)),
              np.mean(sgn) >= 0.9)

    # ---- QI / features / clustering run -------------------------------------------------
    baden.run_qi(sess, log=quiet)
    F = baden.run_features(sess, log=quiet)
    check('units with feature vectors', len(F['valid_units']), len(F['valid_units']) >= 0.6 * len(good))
    try:
        cl = baden.run_clustering(sess, log=quiet)
        from sklearn.metrics import adjusted_rand_score
        lab_true = [U[c]['pol'] for c in F['valid_units']]
        ari = adjusted_rand_score(lab_true, cl['labels'])
        check('clustering separates ON vs OFF (ARI)', ari, ari > 0.3, '{:.2f}')
    except ValueError as e:
        check('clustering', str(e), False)

    # ---- anticipation -------------------------------------------------------------------
    df = anticipation.table(sess)
    flag = df.groupby('unit')['anticipatory'].sum()
    # moving bars / dots are dark: only OFF units (pol -1) are driven by them in the generator
    pos = [c for c in flag.index if U[c]['antic'] and U[c]['pol'] == -1]
    neg = [c for c in flag.index if not U[c]['antic']]
    hits, fa = sum(flag[c] > 0 for c in pos), sum(flag[c] > 0 for c in neg)
    check('anticipation hits (OFF units with an RF)', '{}/{}'.format(hits, len(pos)), len(pos) > 0 and hits >= 0.7 * len(pos))
    check('anticipation false positives', '{}/{}'.format(fa, len(neg)), fa <= max(1, 0.1 * len(neg)))
    lead = df[df['anticipatory'] & df['unit'].isin(pos)]['onset_ms']
    if len(lead):
        print('       anticipatory onsets re RF entry: median {:.0f} ms'.format(lead.median()))

    # ---- LiveRF battery -----------------------------------------------------------------
    for s_ in battery.battery_segments(sess):
        battery.align(sess, s_['seg'], log=quiet)
        B = battery.load(sess, s_['seg'])
        asg = {int(k): v for k, v in truth['battery_assign'].items()}
        both = [c for c in good if B.unit_target(c) or c in asg]
        acc = np.mean([B.unit_target(c) == asg.get(c) for c in both]) if both else 0
        check('battery unit->target assignment', '{:.0f} % of {}'.format(acc * 100, len(both)), acc > 0.8)
        on_err = np.nanmedian(np.abs(B.onsets - B.raw_onsets)) * 1000
        print('       battery: {} trials aligned, median PD correction {:.1f} ms'.format(len(B.onsets), on_err))
    return sess


def calibration():
    """The DS/OS permutation test must give ~5 % false positives on non-selective cells."""
    print('\n=== statistics calibration (simulated non-selective cells)')
    rng = np.random.default_rng(0)
    dirs, dur, bs = [0, 90, 180, 270], 3.85, 0.5
    for base, resp in [(10, 1), (10, 3), (3, 3)]:
        fp = 0
        for _ in range(200):
            tr = {d: rng.poisson((base + resp) * dur, 10) / dur for d in dirs}
            pb = rng.poisson(base * bs, 40).sum() / (40 * bs)
            mr = np.array([tr[d].mean() for d in dirs]) - pb
            dsi = baden.vector_selectivity(mr, dirs)[0]
            fp += baden.permutation_pvalues(tr, dirs, dsi, 0, 500, baseline=pb)[0] < 0.05
        check('DS false-positive rate, base {} Hz +{} Hz'.format(base, resp), fp / 2.0, fp / 200 < 0.10,
              '{:.1f} %')


def main():
    work = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix='sc_validate_')
    t = time.time()
    calibration()
    for i, (prefix, seed, layout) in enumerate([('2026.01.01_DEMO_SC', 1, 'spikeglx'),
                                                ('2026.01.02_DEMO_SC', 2, 'visrig')]):
        validate(os.path.join(work, 'rec{}'.format(i + 1)), prefix, seed, layout)
    print('\n{} in {:.0f}s{}'.format('VALIDATION PASSED' if not FAILS else 'VALIDATION FAILED', time.time() - t,
                                    '' if not FAILS else ': ' + ', '.join(FAILS)))
    return 1 if FAILS else 0


if __name__ == '__main__':
    sys.exit(main())
