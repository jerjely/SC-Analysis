"""
Pupil detection in IR eye videos (no DeepLabCut needed).

Dark-pupil method, per frame inside the eye region:
  1. grey, light blur; corneal glints (brightest pixels) are filled in;
  2. black-hat transform (closing - image) with a disc larger than the biggest pupil: dark blobs
     smaller than the disc light up, the iris / lids / fur do not;
  3. candidate blobs above a contrast threshold are scored by contrast x roundness, and kept close to
     the previous frame's pupil;
  4. centre = contrast-weighted centroid, diameter = equivalent-circle diameter (ellipse fit when the
     outline allows).
The eye region is found automatically (largest dark, roundish region in a median frame) unless
eye_roi = [x0, x1, y0, y1] is set in Session settings. Results are cached as
<analysis folder>/pupil_detect_<SEG>.csv (frame, cx, cy, diameter, contrast, roundness, valid) in
full-frame pixel coordinates; raw data folders are never written to.
"""
import os

import numpy as np
import pandas as pd


def _cv2():
    import cv2
    return cv2


def _gray(fr):
    cv2 = _cv2()
    return cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY) if fr.ndim == 3 else fr


def median_frame(path, n=40):
    cv2 = _cv2()
    cap = cv2.VideoCapture(path)
    tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    frames = []
    for i in np.linspace(0, tot - 1, n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if ok:
            frames.append(_gray(fr))
    cap.release()
    if not frames:
        raise ValueError('Cannot read video {}'.format(path))
    return np.median(np.array(frames), axis=0).astype(np.uint8)


def _candidates(gray, kernel, min_px, max_px):
    """Round dark blobs in one frame: [(cx, cy, diameter, contrast, roundness)]."""
    cv2 = _cv2()
    g = cv2.GaussianBlur(gray, (0, 0), 1.2)
    bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, kernel).astype(np.float32)
    noise = float(np.median(np.abs(bh - np.median(bh)))) * 1.4826 + 1e-3
    thr = np.median(bh) + 5 * noise
    n, lab, st, cen = cv2.connectedComponentsWithStats((bh > thr).astype(np.uint8))
    out = []
    for i in range(1, n):
        x, y, ww, hh, a = st[i]
        if a < np.pi * (min_px / 2) ** 2 or a > np.pi * (max_px / 2) ** 2:
            continue
        cnts, _ = cv2.findContours((lab[y:y + hh, x:x + ww] == i).astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
        per = cv2.arcLength(max(cnts, key=cv2.contourArea), True) if cnts else 0
        rnd = 4 * np.pi * a / (per * per) if per > 0 else 0
        if rnd > 0.6 and min(ww, hh) / float(max(ww, hh)) > 0.6:
            out.append((cen[i][0], cen[i][1], 2 * np.sqrt(a / np.pi), float(bh[lab == i].mean()), rnd))
    return out


def find_eye_roi(path, n_frames=40, max_pupil_px=45, min_pupil_px=4):
    """Eye region (x0, x1, y0, y1): where a round dark blob (the pupil) shows up in the same place in
    the most sampled frames; the box is a few pupil diameters around it."""
    cv2 = _cv2()
    cap = cv2.VideoCapture(path)
    tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    k = int(max_pupil_px * 1.4) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    pts = []
    h = w = None
    for j, fi in enumerate(np.linspace(0, tot - 1, n_frames).astype(int)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
        ok, fr = cap.read()
        if not ok:
            continue
        g = _gray(fr)
        h, w = g.shape
        for c in _candidates(g, kernel, min_pupil_px, max_pupil_px):
            pts.append((j,) + c)
    cap.release()
    if not pts or h is None:
        return 0, w or 640, 0, h or 480
    P = np.array(pts)
    # vote: for each candidate, how many different frames have a candidate within 1.5 eye-widths
    radius = max_pupil_px * 1.2
    votes = []
    for c in P:
        near = np.hypot(P[:, 1] - c[1], P[:, 2] - c[2]) < radius
        votes.append(len(set(P[near, 0].astype(int))) + 0.01 * c[4])
    c = P[int(np.argmax(votes))]
    near = np.hypot(P[:, 1] - c[1], P[:, 2] - c[2]) < radius
    cx, cy = np.median(P[near, 1]), np.median(P[near, 2])
    half = int(max_pupil_px * 2.2)
    return (int(max(0, cx - half)), int(min(w, cx + half)), int(max(0, cy - half)), int(min(h, cy + half)))


def eye_mask(med_roi):
    """Mask of the eye (iris + pupil) in a median crop: grown from the darkest point near the
    centre over pixels clearly darker than the surrounding fur; glint holes filled, convex hull."""
    cv2 = _cv2()
    m = med_roi.astype(np.float32)
    h, w = m.shape
    sc = max(2.0, min(h, w) / 40.0)
    dark = cv2.GaussianBlur(m, (0, 0), sc)
    cy0, cy1, cx0, cx1 = int(h * 0.2), int(h * 0.8), int(w * 0.2), int(w * 0.8)
    sub = dark[cy0:cy1, cx0:cx1]
    sy, sx = np.unravel_index(int(np.argmin(sub)), sub.shape)
    seed = (sx + cx0, sy + cy0)
    lo = float(dark[seed[1], seed[0]])
    fur = float(np.percentile(dark, 75))
    best = None
    for f in (0.35, 0.45, 0.55, 0.65):
        th = (dark < lo + f * (fur - lo)).astype(np.uint8)
        n, lab = cv2.connectedComponents(th)
        k = lab[seed[1], seed[0]]
        if k == 0:
            continue
        reg = lab == k
        frac = reg.mean()
        touches = reg[0].any() + reg[-1].any() + reg[:, 0].any() + reg[:, -1].any()
        if frac > 0.6 or touches >= 2:
            break                                   # leaked into the background / fur
        best = reg
    if best is None:
        return np.ones_like(med_roi, bool)
    mk = best.astype(np.uint8)
    cnts, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(max(cnts, key=cv2.contourArea))
    out = np.zeros_like(mk)
    cv2.fillPoly(out, [hull], 1)
    out = cv2.erode(out, np.ones((3, 3), np.uint8))   # keep off the lid edge
    return out.astype(bool)


class Detector(object):
    """Per frame, inside the eye region (rectangle):
      1. the eye (iris + pupil) is grown from the previous pupil position (or the darkest central
         point) over pixels clearly darker than the fur, so the mask follows face movements;
      2. glints are filled; darkness = local iris level (median filter) - image, thin vessels removed;
      3. pupil = compact blob above iris noise, scored by integrated darkness x roundness and kept
         near the previous pupil."""

    def __init__(self, roi, mask=None, max_pupil_px=45, min_pupil_px=3, min_contrast=6.0):
        self.roi = [int(v) for v in roi]
        self.max_px, self.min_px, self.min_contrast = int(max_pupil_px), float(min_pupil_px), float(min_contrast)
        cv2 = _cv2()
        self.open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.bg_k = int(min(45, max(21, self.max_px * 0.8))) | 1
        self.prev = None
        self.miss = 0

    def _eye(self, g):
        cv2 = _cv2()
        h, w = g.shape
        dark = cv2.GaussianBlur(g.astype(np.float32), (0, 0), max(2.0, min(h, w) / 50.0))
        if self.prev is not None and self.miss < 15:
            sx = int(np.clip(self.prev[0] - self.roi[0], 0, w - 1))
            sy = int(np.clip(self.prev[1] - self.roi[2], 0, h - 1))
        else:
            y0, y1, x0, x1 = int(h * .15), int(h * .85), int(w * .15), int(w * .85)
            sub = dark[y0:y1, x0:x1]
            sy, sx = np.unravel_index(int(np.argmin(sub)), sub.shape)
            sy, sx = sy + y0, sx + x0
        lo = float(np.percentile(dark[max(0, sy - 8):sy + 9, max(0, sx - 8):sx + 9], 50))
        fur = float(np.percentile(dark, 75))
        best = None
        for f in (0.3, 0.4, 0.5, 0.6):
            th = (dark < lo + f * (fur - lo)).astype(np.uint8)
            n, lab = cv2.connectedComponents(th)
            k = lab[sy, sx]
            if k == 0:
                continue
            reg = lab == k
            touches = int(reg[0].any()) + int(reg[-1].any()) + int(reg[:, 0].any()) + int(reg[:, -1].any())
            if reg.mean() > 0.55 or touches >= 2:
                break
            best = reg
        if best is None:
            return None
        mk = best.astype(np.uint8)
        cnts, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out = np.zeros_like(mk)
        cv2.fillPoly(out, [cv2.convexHull(max(cnts, key=cv2.contourArea))], 1)
        e = max(3, int(np.sqrt(out.sum()) * 0.08)) | 1          # stay off the darker limbus
        out = cv2.erode(out, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (e, e)))
        return out.astype(bool) if out.sum() > 30 else None

    def __call__(self, frame):
        """(cx, cy, diameter, contrast, roundness, valid) in full-frame pixels."""
        cv2 = _cv2()
        x0, x1, y0, y1 = self.roi
        g = cv2.GaussianBlur(_gray(frame)[y0:y1, x0:x1], (0, 0), 1.0)
        inside = self._eye(g)
        if inside is None:
            self.miss += 1
            return np.nan, np.nan, np.nan, 0.0, 0.0, False
        vals = g[inside]
        gl = ((g > np.percentile(vals, 98) + 10) & inside).astype(np.uint8)
        if gl.any():
            g = cv2.inpaint(g, cv2.dilate(gl, np.ones((5, 5), np.uint8)), 3, cv2.INPAINT_TELEA)
        bg = cv2.medianBlur(g, self.bg_k).astype(np.float32)
        d = bg - g.astype(np.float32)
        d[~inside] = 0
        d = cv2.morphologyEx(d, cv2.MORPH_OPEN, self.open_k)
        v = d[inside]
        noise = float(np.median(np.abs(v - np.median(v)))) * 1.4826 + 1e-3
        peak = float(np.percentile(v, 99.9))
        thr = max(self.min_contrast, 0.5 * peak, float(np.median(v)) + 1.5 * noise)   # half of the darkest
        n, lab, st, _ = cv2.connectedComponentsWithStats((d > thr).astype(np.uint8))
        edge = cv2.distanceTransform(inside.astype(np.uint8), cv2.DIST_L2, 3)   # distance to the eye's edge
        best = None
        a_min = max(4.0, np.pi * (self.min_px / 2) ** 2 * 0.6)
        a_max = np.pi * (self.max_px / 2) ** 2 * 1.3
        for i in range(1, n):
            x, y, ww, hh, a = st[i]
            if a < a_min or a > a_max:
                continue
            m = lab[y:y + hh, x:x + ww] == i
            w_ = d[y:y + hh, x:x + ww][m]
            aspect = min(ww, hh) / float(max(ww, hh))
            fill = a / float(ww * hh)
            rnd = float(min(1.0, aspect * min(1.0, fill / 0.7)))
            yy, xx = np.nonzero(m)
            cx = float((xx * w_).sum() / w_.sum()) + x
            cy = float((yy * w_).sum() / w_.sum()) + y
            score = float(w_.sum()) * rnd ** 2
            r_eq = np.sqrt(a / np.pi)
            de = float(edge[int(round(min(cy, edge.shape[0] - 1))), int(round(min(cx, edge.shape[1] - 1)))])
            if de < r_eq + 1.5:            # shadows in the eye corner / along the lid touch the edge
                score *= 0.05
            if self.prev is not None and self.miss < 15:
                dd = np.hypot(cx + x0 - self.prev[0], cy + y0 - self.prev[1])
                score /= 1.0 + (dd / max(8.0, 2 * self.prev[2])) ** 2
            if best is None or score > best[0]:
                diam = 2 * np.sqrt(a / np.pi)
                if a >= 30:
                    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                    c = max(cnts, key=cv2.contourArea)
                    if len(c) >= 5:
                        (_, _), (ma, mi), _ = cv2.fitEllipse(c)
                        if 0.6 * diam < (ma + mi) / 2 < 1.6 * diam:
                            diam = (ma + mi) / 2
                best = (score, cx + x0, cy + y0, diam, float(w_.mean()), rnd)
        if best is None:
            self.miss += 1
            return np.nan, np.nan, np.nan, 0.0, 0.0, False
        _, cx, cy, diam, con, rnd = best
        valid = bool(rnd > 0.45 and con > 2.0 * noise and con > self.min_contrast)
        if valid:
            self.prev, self.miss = (cx, cy, diam), 0
        else:
            self.miss += 1
        return cx, cy, diam, con, rnd, valid


def cache_path(cfg, seg):
    return os.path.join(cfg.save_dir, 'pupil_detect_{}.csv'.format(seg))


def detect_video(cfg, seg, path, force=False, log=print, progress=None, cancel=None):
    """Run the detector on every frame of an eye video; cached per segment."""
    cp = cache_path(cfg, seg)
    if os.path.exists(cp) and not force:
        return pd.read_csv(cp)
    cv2 = _cv2()
    roi = cfg.get('eye_roi') or None
    roi = [int(v) for v in roi] if roi else list(find_eye_roi(path))
    det = Detector(roi, None, cfg.get('pupil_max_px', 45), cfg.get('pupil_min_px', 3),
                   cfg.get('pupil_min_contrast', 6.0))
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = np.full((n, 6), np.nan)
    log('  Detecting pupil in {} ({} frames, eye region x {}-{} y {}-{})'.format(
        os.path.basename(path), n, *roi))
    i = 0
    while True:
        ok, fr = cap.read()
        if not ok or i >= n:
            break
        out[i] = det(fr)
        i += 1
        if progress and i % 300 == 0:
            progress(i, n)
        if cancel is not None and i % 500 == 0 and cancel():
            cap.release()
            raise RuntimeError('Cancelled')
    cap.release()
    out = out[:i]
    df = pd.DataFrame({'frame': np.arange(i), 'cx': out[:, 0], 'cy': out[:, 1], 'diameter': out[:, 2],
                       'contrast': out[:, 3], 'roundness': out[:, 4], 'valid': out[:, 5].astype(bool)})
    # isolated jumps (> 4 pupil diameters from both neighbours' median) are not trusted
    if len(df) > 5:
        mx = df['cx'].rolling(9, center=True, min_periods=3).median()
        my = df['cy'].rolling(9, center=True, min_periods=3).median()
        jump = np.hypot(df['cx'] - mx, df['cy'] - my) > 4 * df['diameter'].rolling(31, center=True, min_periods=3).median()
        df.loc[jump.fillna(False), 'valid'] = False
    df.attrs['roi'] = roi
    df.to_csv(cp, index=False)
    with open(cp + '.roi', 'w') as f:
        f.write(','.join(str(v) for v in roi))
    log('  pupil found in {:.1f}% of frames | diameter median {:.1f} px | saved {}'.format(
        100 * df['valid'].mean(), df.loc[df['valid'], 'diameter'].median(), os.path.basename(cp)))
    return df


def to_traces(df, fps):
    """Arrays like the DeepLabCut loader returns (invalid frames interpolated)."""
    from scipy.ndimage import gaussian_filter1d

    def fill(a):
        a = np.asarray(a, float).copy()
        nm = ~np.isfinite(a)
        if nm.any() and (~nm).any():
            idx = np.arange(len(a))
            a[nm] = np.interp(idx[nm], idx[~nm], a[~nm])
        return a
    v = df['valid'].values.astype(bool)
    px = fill(np.where(v, df['cx'].values, np.nan))
    py = fill(np.where(v, df['cy'].values, np.nan))
    dm = fill(np.where(v, df['diameter'].values, np.nan))
    return {'pupil_x': px, 'pupil_y': py, 'pupil_x_sm': gaussian_filter1d(px, sigma=fps * 0.1),
            'pupil_y_sm': gaussian_filter1d(py, sigma=fps * 0.1), 'diam': dm,
            'diam_sm': gaussian_filter1d(dm, sigma=fps * 0.05), 'nan_frac': float(1 - v.mean()) if len(v) else 1.0,
            'source': 'pupil detection'}


def qc_frames(path, roi, det_df, n=6):
    """n (frame index, grey crop, (cx, cy, d) or None) for a quick visual check."""
    cv2 = _cv2()
    cap = cv2.VideoCapture(path)
    tot = len(det_df)
    out = []
    x0, x1, y0, y1 = roi
    for i in np.linspace(0, tot - 1, n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if not ok:
            continue
        r = det_df.iloc[i]
        c = (r['cx'] - x0, r['cy'] - y0, r['diameter']) if bool(r['valid']) else None
        out.append((int(i), _gray(fr)[y0:y1, x0:x1], c))
    cap.release()
    return out
