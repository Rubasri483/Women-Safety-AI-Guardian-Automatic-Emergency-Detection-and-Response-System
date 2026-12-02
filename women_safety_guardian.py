#!/usr/bin/env python3
"""
Women Safety AI Guardian - experiment pipeline
================================================
Implements the system described in the paper:
  * Voice agent     : Random Forest on MFCC/pitch/energy features (binary-GWO pruned)
  * Heartbeat agent : Random Forest on personal-baseline HR features (binary-GWO pruned)
  * Location agent  : familiarity value L_t in [0,1] (shifts thresholds, never scores danger)
  * Fusion          : R_t = (wv*V + wh*H)/(wv+wh);  T'_i = T_i - delta*(1-L_t)
  * Actions         : monitor / verify / escalate (with user-confirmation step and cooldown)
  * Thresholds      : chosen on a validation stream by minimising
                      E[C] = C_FN*FNR + C_FP*FP/hour + C_V*prompts/hour       (Eq. 7)
  * Experiments     : (i) single agents, (ii) RF on all features, (iii) fusion without
                      location, (iv) full system, plus the additive-L ablation (Sec. IX-B),
                      one-signal-missing behaviour (Table II), several C_FN/C_FP ratios.

USAGE
-----
  # 1) Smoke test / demo on SYNTHETIC data (no downloads needed):
  python women_safety_guardian.py --demo

  # 2) Real experiment on the public datasets (what the paper proposes):
  python women_safety_guardian.py --ravdess /data/RAVDESS --cremad /data/CREMA-D \
                                  --wesad /data/WESAD --runs 3

  Folder layouts expected:
    RAVDESS : any folder tree containing  *.wav  named  03-01-06-01-02-01-12.wav
    CREMA-D : folder containing           *.wav  named  1001_DFA_ANG_XX.wav  (AudioWAV)
    WESAD   : folder containing           S2/S2.pkl ... S17/S17.pkl

IMPORTANT: numbers produced with --demo come from SYNTHETIC data. They verify that the
pipeline works; they are NOT results for RAVDESS / CREMA-D / WESAD and must not be
reported as such in the paper. The simulated parts that remain simulated even in the
real run (location traces, the paired multi-signal stream, user-reply behaviour) are
listed in the paper's limitations and should be described as simulation.

Requires: numpy scipy scikit-learn matplotlib  (+ librosa soundfile for real audio)
"""
import argparse
import glob
import json
import os
import pickle
import time
import warnings

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")

STATE = {0: "calm", 1: "exertion", 2: "argument", 3: "emergency"}


# ============================================================================
# 1. DATA
# ============================================================================
# Every loader returns dict(X, y, subj, state)
#   voice : y=1 for fear/anger/negative (distress), 0 for neutral/positive
#   heart : y=1 for stress; state 0=calm, 1=hard negative (exertion/amusement), 2=stress
# ---------------------------------------------------------------------------

def synth_voice(rng, n_subj=24, per=120, d=170):
    """Synthetic stand-in for RAVDESS/CREMA-D features (correlated, subject-shifted)."""
    latent_dim = 12
    W = rng.normal(0, 1, (d, latent_dim)) / np.sqrt(latent_dim)
    informative = rng.choice(d, 45, replace=False)
    shift = np.zeros(d)
    shift[informative] = rng.uniform(0.15, 0.55, 45) * rng.choice([-1, 1], 45)
    X, y, s = [], [], []
    for k in range(n_subj):
        off = rng.normal(0, 0.45, d)
        yy = rng.integers(0, 2, per)
        z = rng.normal(0, 1, (per, latent_dim))
        xx = z @ W.T * 0.9 + rng.normal(0, 0.9, (per, d)) + off + yy[:, None] * shift
        X.append(xx); y.append(yy); s.append(np.full(per, k))
    X = np.vstack(X); y = np.concatenate(y); s = np.concatenate(s)
    return dict(X=X, y=y, subj=s, state=y.copy())


def synth_heart(rng, n_subj=18, per=160):
    """Synthetic stand-in for WESAD-style features (12 columns, see Table I)."""
    X, y, s, st = [], [], [], []
    for k in range(n_subj):
        rest = rng.normal(70, 9)
        for _ in range(per):
            state = rng.choice([0, 1, 2], p=[0.45, 0.25, 0.30])
            if state == 0:
                ratio, act, sdnn = rng.normal(1.0, 0.07), abs(rng.normal(0.3, 0.2)), rng.normal(60, 12)
            elif state == 1:   # exertion: high HR AND high activity
                ratio, act, sdnn = rng.normal(1.40, 0.14), abs(rng.normal(1.8, 0.6)), rng.normal(32, 10)
            else:              # stress: raised HR, low activity
                ratio, act, sdnn = rng.normal(1.24, 0.13), abs(rng.normal(0.45, 0.3)), rng.normal(42, 11)
            hr = rest * ratio + rng.normal(0, 2)
            slope = rng.normal(0.02 if state else 0.0, 0.08) + (0.05 if state == 2 else 0)
            rmssd = max(5, sdnn * rng.normal(0.8, 0.12))
            pnn50 = float(np.clip(rng.normal(0.25 if state == 0 else 0.10, 0.07), 0, 1))
            hmin, hmax = hr - abs(rng.normal(4, 1.5)), hr + abs(rng.normal(4, 1.5))
            z = (hr - rest) / 5.0 + rng.normal(0, 0.3)
            acc_std = act * 0.6 + abs(rng.normal(0, 0.15))
            X.append([hr, ratio, slope, sdnn, rmssd, pnn50, hmin, hmax, hmax - hmin, z, act, acc_std])
            y.append(1 if state == 2 else 0); s.append(k); st.append(state)
    return dict(X=np.array(X), y=np.array(y), subj=np.array(s), state=np.array(st))


def _voice_window_features(sig, sr):
    import librosa
    mf = librosa.feature.mfcc(y=sig, sr=sr, n_mfcc=13)
    M = np.vstack([mf, librosa.feature.delta(mf), librosa.feature.delta(mf, order=2)])
    stats = np.concatenate([M.mean(1), M.std(1), M.min(1), M.max(1)])
    f0 = librosa.yin(sig, fmin=70, fmax=400, sr=sr)
    rms = librosa.feature.rms(y=sig)[0]
    zcr = librosa.feature.zero_crossing_rate(sig)[0]
    onsets = librosa.onset.onset_detect(y=sig, sr=sr, units="time")
    rate = len(onsets) / (len(sig) / sr)
    # last value = keyword flag (acted corpora contain no emergency keywords -> 0)
    return np.concatenate([stats, [f0.mean(), f0.std(), rms.mean(), rms.std(),
                                   zcr.mean(), zcr.std(), rate, 0.0]])


_RAV_POS = {"04", "05", "06", "07"}   # sad, angry, fearful, disgust  -> distress / negative
_RAV_NEG = {"01", "02", "03"}         # neutral, calm, happy
_CREMA_POS = {"ANG", "FEA", "SAD", "DIS"}
_CREMA_NEG = {"NEU", "HAP"}


def load_voice_real(ravdess=None, cremad=None, sr=16000, win=2.0, hop=1.0, max_clips=None):
    import librosa
    items = []
    if ravdess:
        for f in sorted(glob.glob(os.path.join(ravdess, "**", "*.wav"), recursive=True)):
            p = os.path.basename(f)[:-4].split("-")
            if len(p) == 7 and p[1] == "01":                     # speech only
                lab = 1 if p[2] in _RAV_POS else 0 if p[2] in _RAV_NEG else None
                if lab is not None:
                    items.append((f, lab, "R" + p[6]))
    if cremad:
        for f in sorted(glob.glob(os.path.join(cremad, "**", "*.wav"), recursive=True)):
            p = os.path.basename(f)[:-4].split("_")
            if len(p) >= 3:
                lab = 1 if p[2] in _CREMA_POS else 0 if p[2] in _CREMA_NEG else None
                if lab is not None:
                    items.append((f, lab, "C" + p[0]))
    if max_clips:
        items = items[:max_clips]
    X, y, s = [], [], []
    for i, (f, lab, subj) in enumerate(items):
        sig, _ = librosa.load(f, sr=sr)
        n, h = int(win * sr), int(hop * sr)
        if len(sig) < n:
            sig = np.pad(sig, (0, n - len(sig)))
        for a in range(0, len(sig) - n + 1, h):
            X.append(_voice_window_features(sig[a:a + n], sr)); y.append(lab); s.append(subj)
        if (i + 1) % 200 == 0:
            print(f"   voice clips processed: {i + 1}/{len(items)}")
    ids = {k: j for j, k in enumerate(sorted(set(s)))}
    y = np.array(y)
    return dict(X=np.array(X), y=y, subj=np.array([ids[k] for k in s]), state=y.copy())


def _hr_features_from_bvp(bvp, fs):
    from scipy.signal import butter, filtfilt, find_peaks
    b, a = butter(3, [0.7 / (fs / 2), 3.5 / (fs / 2)], btype="band")
    f = filtfilt(b, a, bvp)
    pk, _ = find_peaks(f, distance=int(fs * 0.35), prominence=0.3 * np.std(f))
    ibi = np.diff(pk) / fs
    ibi = ibi[(ibi > 0.33) & (ibi < 1.5)]
    if len(ibi) < 8:
        return None
    hr = 60.0 / ibi
    t = np.cumsum(ibi)
    slope = np.polyfit(t, hr, 1)[0]
    d = np.diff(ibi) * 1000
    return dict(hr=hr.mean(), slope=slope, sdnn=ibi.std() * 1000,
                rmssd=np.sqrt(np.mean(d ** 2)), pnn50=np.mean(np.abs(d) > 50),
                hmin=hr.min(), hmax=hr.max())


def load_heart_real(wesad, win=30, hop=10):
    X, y, s, st = [], [], [], []
    for k, pkl in enumerate(sorted(glob.glob(os.path.join(wesad, "S*", "S*.pkl")))):
        d = pickle.load(open(pkl, "rb"), encoding="latin1")
        bvp = d["signal"]["wrist"]["BVP"].ravel(); acc = d["signal"]["wrist"]["ACC"]
        lab = np.asarray(d["label"]).ravel()
        fb, fa, fl = 64, 32, 700
        rows = []
        for a0 in range(0, int(len(bvp) / fb) - win, hop):
            seg_l = lab[a0 * fl:(a0 + win) * fl]
            if len(seg_l) == 0:
                continue
            vals, cnt = np.unique(seg_l, return_counts=True)
            m = vals[cnt.argmax()]
            if m not in (1, 2, 3, 4) or cnt.max() < 0.9 * len(seg_l):
                continue
            f = _hr_features_from_bvp(bvp[a0 * fb:(a0 + win) * fb], fb)
            if f is None:
                continue
            a_seg = acc[a0 * fa:(a0 + win) * fa]
            mag = np.linalg.norm(a_seg, axis=1)
            f["act"], f["acc_std"] = float(np.std(mag)), float(np.std(a_seg))
            state = 2 if m == 2 else 1 if m == 3 else 0          # stress / amusement(hard neg) / baseline+meditation
            rows.append((f, state, m))
        base = [r[0]["hr"] for r in rows if r[2] == 1][:12]        # calibration: first calm windows
        if len(base) < 3:
            continue
        mu, sd = np.mean(base), max(np.std(base), 1.0)
        for f, state, _ in rows:
            X.append([f["hr"], f["hr"] / mu, f["slope"], f["sdnn"], f["rmssd"], f["pnn50"],
                      f["hmin"], f["hmax"], f["hmax"] - f["hmin"], (f["hr"] - mu) / sd,
                      f["act"], f["acc_std"]])
            y.append(1 if state == 2 else 0); s.append(k); st.append(state)
    return dict(X=np.array(X), y=np.array(y), subj=np.array(s), state=np.array(st))


# ============================================================================
# 2. BINARY GREY WOLF OPTIMISER  (Eqs. 2-5)
# ============================================================================

def _rf(n, seed, depth=None):
    return RandomForestClassifier(n_estimators=n, max_depth=depth, random_state=seed, n_jobs=-1)


def cv_f1(X, y, groups, mask, trees, seed, k=3):
    """Subject-wise cross-validated F1 of an RF on the selected columns."""
    scores = []
    for tr, te in GroupKFold(n_splits=k).split(X, y, groups):
        m = _rf(trees, seed, depth=10).fit(X[tr][:, mask], y[tr])
        scores.append(f1_score(y[te], m.predict(X[te][:, mask]), zero_division=0))
    return float(np.mean(scores))


def binary_gwo(X, y, groups, P=20, iters=30, lam=0.9, trees=25, seed=0, verbose=True, tag=""):
    rng = np.random.default_rng(seed)
    N = X.shape[1]
    pos = rng.uniform(-2, 2, (P, N))
    cache = {}

    def fitness(position):
        b = (1 / (1 + np.exp(-position)) > rng.random(N))          # Eq. 4
        if not b.any():
            b[rng.integers(N)] = True
        key = b.tobytes()
        if key not in cache:                                        # Eq. 5
            cache[key] = (lam * (1 - cv_f1(X, y, groups, b, trees, seed))
                          + (1 - lam) * b.sum() / N, b.copy())
        return cache[key]

    hist, best = [], (np.inf, None)
    for t in range(iters):
        fits = [fitness(p) for p in pos]
        order = np.argsort([f[0] for f in fits])
        leaders = [pos[order[i]].copy() for i in range(3)]          # alpha, beta, delta
        if fits[order[0]][0] < best[0]:
            best = fits[order[0]]
        hist.append(best[0])
        a = 2 * (1 - t / iters)                                     # 2 -> 0 linearly
        for i in range(P):
            new = np.zeros(N)
            for Xl in leaders:                                      # Eq. 2 for alpha, beta, delta
                A = 2 * a * rng.random(N) - a
                C = 2 * rng.random(N)
                new += Xl - A * np.abs(C * Xl - pos[i])
            pos[i] = new / 3                                        # Eq. 3
        if verbose and (t % 5 == 0 or t == iters - 1):
            print(f"   [{tag}] GWO iter {t + 1:>2}/{iters}  best f={best[0]:.4f}  features={int(best[1].sum())}/{N}")
    return best[1], hist


# ============================================================================
# 3. AGENTS
# ============================================================================

def split_subjects(subj, rng, frac=(0.6, 0.2, 0.2)):
    u = np.unique(subj); rng.shuffle(u)
    n = len(u); a = int(round(frac[0] * n)); b = a + int(round(frac[1] * n))
    return (np.isin(subj, u[:a]), np.isin(subj, u[a:b]), np.isin(subj, u[b:]))


def _infer_ms(model, Xs, reps=150):
    t0 = time.perf_counter()
    for i in range(reps):
        model.predict_proba(Xs[i % len(Xs)][None, :])
    return (time.perf_counter() - t0) / reps * 1000


def train_agent(name, D, args, rng, seed):
    tr, va, te = split_subjects(D["subj"], rng)
    X, y, g, st = D["X"], D["y"], D["subj"], D["state"]
    print(f" > {name} agent: {X.shape[0]} windows, {X.shape[1]} features, "
          f"{len(np.unique(g))} subjects (train/val/test split by subject)")
    mask, hist = binary_gwo(X[tr], y[tr], g[tr], P=args.wolves, iters=args.iters,
                            lam=args.lam, trees=args.gwo_trees, seed=seed, tag=name)
    rf_all = _rf(args.trees, seed).fit(X[tr], y[tr])
    rf_sel = _rf(args.trees, seed).fit(X[tr][:, mask], y[tr])
    out = {}
    for label, model, cols in (("all_features", rf_all, slice(None)), ("gwo_selected", rf_sel, mask)):
        pred = model.predict(X[te][:, cols])
        out[label] = dict(
            precision=precision_score(y[te], pred, zero_division=0),
            recall=recall_score(y[te], pred, zero_division=0),
            f1=f1_score(y[te], pred, zero_division=0),
            n_features=int(X.shape[1] if label == "all_features" else mask.sum()),
            model_kb=len(pickle.dumps(model)) / 1024,
            infer_ms=_infer_ms(model, X[te][:, cols]))
    scores = rf_sel.predict_proba(X[:, mask])[:, 1]                 # distress probability per window
    return dict(report=out, hist=hist, mask=mask, scores=scores, tr=tr, va=va, te=te, state=st, y=y)


# ---- location agent --------------------------------------------------------

def familiarity_score(dist_m, visits, tod_usual):
    """L_t in [0,1]: 1 = familiar (home/college/work), 0 = never-seen place."""
    return float(np.clip(0.5 * np.exp(-dist_m / 500.0) + 0.3 * min(visits / 20.0, 1.0) + 0.2 * tod_usual, 0, 1))


# ============================================================================
# 4. SIMULATED PAIRED STREAM (the only multi-signal data; no public set has all three)
# ============================================================================

def pools(agent, which):
    m = agent["va"] if which == "val" else agent["te"]
    sc, st, y = agent["scores"][m], agent["state"][m], agent["y"][m]
    return sc, st, y


def make_stream(V, H, hours, seed, args):
    """
    Second-by-second stream. Segment types: calm, exertion, argument, emergency.
      calm      : voice neg , heart calm
      exertion  : voice neg , heart hard-negative (high HR + movement)
      argument  : voice POS , heart calm            (loud but harmless)
      emergency : voice POS , heart stress
    Location: each segment is at a familiar or unfamiliar place; emergencies are more
    often in unfamiliar places (assumption set by --p-unfam-emerg); a fraction of GPS
    fixes is corrupted (--bad-gps) to test robustness.
    """
    rng = np.random.default_rng(seed)
    vs, vst, vy = V; hs, hst, hy = H
    v_pos, v_neg = vs[vy == 1], vs[vy == 0]
    h_pool = {0: hs[hst == 0], 1: hs[hst == 1], 2: hs[hst == 2]}
    T = int(hours * 3600)
    state = np.zeros(T, int); L = np.zeros(T)
    t = 0
    while t < T:
        emerg_prob = 0.05 if args.emerg_weight is None else args.emerg_weight
        probabilities = [
            0.65 - emerg_prob,
            0.20,
            0.15,
            emerg_prob
        ]

        s = rng.choice(4, p=probabilities)
        dur = {0: int(max(30, rng.exponential(300))), 1: int(rng.integers(60, 181)),
               2: int(rng.integers(20, 91)), 3: int(rng.integers(45, 121))}[s]
        unfam = rng.random() < (args.p_unfam_emerg if s == 3 else args.p_unfam_normal)
        if unfam:
            dist, visits, tod = abs(rng.normal(3000, 1000)), rng.poisson(1), rng.uniform(0, 0.4)
        else:
            dist, visits, tod = abs(rng.normal(150, 100)), rng.poisson(40), rng.uniform(0.6, 1)
        state[t:t + dur] = s
        L[t:t + dur] = familiarity_score(dist, visits, tod)
        t += dur
    L = np.clip(L + rng.normal(0, 0.02, T), 0, 1)
    bad = rng.random(T) < args.bad_gps
    L[bad] = rng.random(bad.sum())                                   # corrupted GPS fix
    Vt = np.where(np.isin(state, (2, 3)), rng.choice(v_pos, T), rng.choice(v_neg, T))
    Ht = np.empty(T)
    for s_, key in ((0, 0), (1, 1), (2, 0), (3, 2)):
        m = state == s_
        Ht[m] = rng.choice(h_pool[key], m.sum())
    return dict(state=state, L=L, V=Vt, H=Ht, u=rng.random(T), T=T, hours=hours)


def smooth(x, w=3):
    c = np.cumsum(np.insert(x, 0, 0.0))
    out = np.empty_like(x)
    out[:w - 1] = [c[i + 1] / (i + 1) for i in range(w - 1)]
    out[w - 1:] = (c[w:] - c[:-w]) / w
    return out


def episodes(state):
    e = (state == 3).astype(int)
    d = np.diff(np.concatenate([[0], e, [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1))


# ============================================================================
# 5. DECISION POLICY + METRICS
# ============================================================================

def run_policy(R, L, state, u, hours, T1, T2, delta, shift, args, force_verify=False):
    """Apply monitor/verify/escalate with confirmation step and cooldown; return metrics."""
    T1p = T1 - delta * (1 - L) if shift else np.full_like(R, T1)
    T2p = T2 - delta * (1 - L) if shift else np.full_like(R, T2)
    idx = np.flatnonzero(R >= T1p)
    ev = []                                                          # (trigger, alert_time, kind, via_verify)
    k = 0
    while k < len(idx):
        t = idx[k]
        if R[t] >= T2p[t] and not force_verify:
            ev.append((t, t, "E", False)); last = t
        else:                                                        # verify: ask the user
            p_esc = args.p_noreply if state[t] == 3 else args.p_false_esc
            if u[t] < p_esc:
                ev.append((t, t + args.verify_s, "E", True))
            else:
                ev.append((t, t, "V", True))
            last = t + args.verify_s
        k = np.searchsorted(idx, last + args.cooldown_s)
    eps = episodes(state)
    starts = np.array([e[0] for e in eps]); ends = np.array([e[1] for e in eps])
    detected = np.zeros(len(eps), bool); delay = np.full(len(eps), np.nan)
    false_esc = 0; prompts = 0
    for trig, alert, kind, via in ev:
        j = np.searchsorted(starts, trig, side="right") - 1
        inside = j >= 0 and trig <= ends[j] + 5
        if inside and kind == "E":
            if not detected[j]:
                detected[j] = True; delay[j] = alert - starts[j]
        elif not inside:
            if kind == "E":
                false_esc += 1
            if via:
                prompts += 1
    n_ep = len(eps)
    tp = int(detected.sum())
    recall = tp / n_ep if n_ep else 0.0
    precision = tp / (tp + false_esc) if (tp + false_esc) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return dict(episodes=n_ep, detected=tp, recall=recall, precision=precision, f1=f1,
               false_alarms_per_hour=false_esc / hours, prompts_per_hour=prompts / hours,
               mean_delay_s=float(np.nanmean(delay)) if tp else float("nan"))


def build_R(method, S, args):
    V, H, L = S["V"], S["H"], S["L"]
    if method == "voice_only":
        R, shift = V, False
    elif method == "heart_only":
        R, shift = H, False
    elif method == "fusion_no_location":
        R, shift = (args.wv * V + args.wh * H) / (args.wv + args.wh), False
    elif method == "full_threshold_shift":
        R, shift = (args.wv * V + args.wh * H) / (args.wv + args.wh), True
    elif method == "additive_L_ablation":
        R, shift = 0.75 * (args.wv * V + args.wh * H) / (args.wv + args.wh) + 0.25 * (1 - L), False
    else:
        raise ValueError(method)
    return smooth(R, args.smooth_w), shift


def cost(m, ratio, args):
    return ratio * (1 - m["recall"]) + 1.0 * m["false_alarms_per_hour"] + args.c_v * m["prompts_per_hour"]   # Eq. 7


def tune(method, S, ratio, args):
    R, shift = build_R(method, S, args)
    grid = np.round(np.arange(0.10, 0.96, 0.05), 2)
    best = (np.inf, None, None)
    for t1 in grid:
        for t2 in grid:
            if t2 <= t1:
                continue
            m = run_policy(R, S["L"], S["state"], S["u"], S["hours"], t1, t2, args.delta, shift, args)
            c = cost(m, ratio, args)
            if c < best[0]:
                best = (c, t1, t2)
    return best[1], best[2]


METHODS = ["voice_only", "heart_only", "fusion_no_location", "full_threshold_shift", "additive_L_ablation"]


def run_once(seed, args):
    rng = np.random.default_rng(seed)
    print(f"\n===== run seed={seed} =====")
    if args.demo:
        Dv, Dh = synth_voice(rng), synth_heart(rng)
    else:
        print(" > loading real datasets (feature extraction can take a while) ...")
        Dv = load_voice_real(args.ravdess, args.cremad, max_clips=args.max_clips)
        Dh = load_heart_real(args.wesad)
    av = train_agent("voice", Dv, args, rng, seed)
    ah = train_agent("heart", Dh, args, rng, seed + 1)
    res = dict(agents={"voice": av["report"], "heart": ah["report"]},
               gwo_history={"voice": av["hist"], "heart": ah["hist"]})
    Sv = make_stream(pools(av, "val"), pools(ah, "val"), args.val_hours, seed + 10, args)
    St = make_stream(pools(av, "test"), pools(ah, "test"), args.test_hours, seed + 20, args)
    print(f" > streams: validation {args.val_hours} h ({len(episodes(Sv['state']))} emergencies), "
          f"test {args.test_hours} h ({len(episodes(St['state']))} emergencies)")
    res["fusion"] = {}
    for ratio in args.ratios:
        res["fusion"][str(ratio)] = {}
        for meth in METHODS:
            t1, t2 = tune(meth, Sv, ratio, args)
            R, shift = build_R(meth, St, args)
            m = run_policy(R, St["L"], St["state"], St["u"], St["hours"], t1, t2, args.delta, shift, args)
            m.update(T1=t1, T2=t2)
            res["fusion"][str(ratio)][meth] = m
    # missing-input behaviour (Table II) using the tuned full system at ratio 10 (or first ratio)
    r0 = str(10 if 10 in args.ratios else args.ratios[0])
    full = res["fusion"][r0]["full_threshold_shift"]; T1, T2 = full["T1"], full["T2"]
    Rfull, _ = build_R("full_threshold_shift", St, args)
    miss = {}
    miss["none_missing"] = full
    miss["heart_missing"] = run_policy(smooth(St["V"], args.smooth_w), St["L"], St["state"], St["u"], St["hours"],
                                       T1 + 0.10, T2, args.delta, True, args)
    miss["voice_missing"] = run_policy(smooth(St["H"], args.smooth_w), St["L"], St["state"], St["u"], St["hours"],
                                       T1, T2, args.delta, True, args, force_verify=True)
    miss["location_missing"] = run_policy(Rfull, np.full_like(St["L"], 0.5), St["state"], St["u"], St["hours"],
                                          T1, T2, args.delta, True, args)
    res["missing_input"] = miss
    res["streams"] = dict(val_episodes=len(episodes(Sv["state"])), test_episodes=len(episodes(St["state"])))
    return res


# ============================================================================
# 6. REPORTING
# ============================================================================

def _flat(d, p=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat(v, f"{p}{k}|"))
        elif isinstance(v, (int, float, np.floating, np.integer)):
            out[f"{p}{k}"] = float(v)
    return out


def aggregate(runs):
    flat = [_flat({k: v for k, v in r.items() if k not in ("gwo_history",)}) for r in runs]
    keys = flat[0].keys()
    return {k: (float(np.nanmean([f[k] for f in flat])), float(np.nanstd([f[k] for f in flat]))) for k in keys}


def fmt(agg, key, pct=False, d=3):
    m, s = agg[key]
    if pct:
        return f"{100 * m:5.1f}%"
    return f"{m:.{d}f}" + (f"±{s:.{d}f}" if s > 0 else "")


def report(agg, runs, args, out_dir):
    L = []
    mode = "SYNTHETIC DEMO DATA - pipeline check only, NOT dataset results" if args.demo else "REAL DATASETS (+ simulated location/stream)"
    L.append("=" * 78)
    L.append(f"WOMEN SAFETY AI GUARDIAN - EXPERIMENT OUTPUT   [{mode}]")
    L.append(f"runs={args.runs}  wolves={args.wolves}  iters={args.iters}  lambda={args.lam}  delta={args.delta}")
    L.append("=" * 78)
    L.append("\nTABLE A. Agent-level results (subject-independent test set)")
    L.append(f"{'Agent / setting':<26}{'Prec':>7}{'Rec':>7}{'F1':>7}{'#feat':>7}{'size KB':>9}{'ms/win':>8}")
    for ag in ("voice", "heart"):
        for st in ("all_features", "gwo_selected"):
            p = f"agents|{ag}|{st}|"
            L.append(f"{ag + ' RF ' + st.replace('_', ' '):<26}{agg[p + 'precision'][0]:>7.3f}{agg[p + 'recall'][0]:>7.3f}"
                     f"{agg[p + 'f1'][0]:>7.3f}{agg[p + 'n_features'][0]:>7.0f}{agg[p + 'model_kb'][0]:>9.0f}"
                     f"{agg[p + 'infer_ms'][0]:>8.1f}")
    names = {"voice_only": "(i-a) Voice agent alone", "heart_only": "(i-b) Heartbeat agent alone",
             "fusion_no_location": "(iii) Fusion, no location", "full_threshold_shift": "(iv) FULL (threshold shift)",
             "additive_L_ablation": "Ablation: additive L_t"}
    for ratio in args.ratios:
        L.append(f"\nTABLE B. System-level results on test stream, C_FN/C_FP = {ratio} "
                 f"(thresholds tuned on validation stream with Eq. 7)")
        L.append(f"{'Setting':<30}{'Recall':>8}{'Prec':>7}{'F1':>7}{'FalseAlarm/h':>14}{'Prompts/h':>11}{'Delay(s)':>10}{'T1':>6}{'T2':>6}")
        for m in METHODS:
            p = f"fusion|{ratio}|{m}|"
            L.append(f"{names[m]:<30}{agg[p + 'recall'][0]:>8.2f}{agg[p + 'precision'][0]:>7.2f}{agg[p + 'f1'][0]:>7.2f}"
                     f"{agg[p + 'false_alarms_per_hour'][0]:>14.2f}{agg[p + 'prompts_per_hour'][0]:>11.2f}"
                     f"{agg[p + 'mean_delay_s'][0]:>10.1f}{agg[p + 'T1'][0]:>6.2f}{agg[p + 'T2'][0]:>6.2f}")
    L.append("\nTABLE C. Behaviour when an input is missing (full system, tuned thresholds)")
    L.append(f"{'Condition':<28}{'Recall':>8}{'Prec':>7}{'FalseAlarm/h':>14}{'Prompts/h':>11}{'Delay(s)':>10}")
    for k, nm in (("none_missing", "all inputs available"), ("heart_missing", "heart rate missing (R=V,T1+0.1)"),
                  ("voice_missing", "voice missing (R=H,verify only)"), ("location_missing", "location missing (L=0.5)")):
        p = f"missing_input|{k}|"
        L.append(f"{nm:<28}{agg[p + 'recall'][0]:>8.2f}{agg[p + 'precision'][0]:>7.2f}"
                 f"{agg[p + 'false_alarms_per_hour'][0]:>14.2f}{agg[p + 'prompts_per_hour'][0]:>11.2f}{agg[p + 'mean_delay_s'][0]:>10.1f}")
    L.append(f"\nTest stream: {args.test_hours} h per run, {agg['streams|test_episodes'][0]:.0f} emergencies on average. "
             f"Delay includes {args.verify_s}s confirmation wait when escalation goes through 'verify'.")
    L.append("Assumptions: user ignores prompt in real emergency with p=%.2f, replies 'fine' falsely with p=%.2f; "
             "emergencies occur in unfamiliar places with p=%.2f; GPS corrupted in %.0f%% of fixes."
             % (args.p_noreply, args.p_false_esc, args.p_unfam_emerg, 100 * args.bad_gps))
    text = "\n".join(L)
    print("\n" + text)
    os.makedirs(out_dir, exist_ok=True)
    open(os.path.join(out_dir, "results_summary.txt"), "w").write(text + "\n")
    json.dump({"args": vars(args), "aggregate": {k: list(v) for k, v in agg.items()}},
              open(os.path.join(out_dir, "results.json"), "w"), indent=1, default=str)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(15, 4))
        for ag, c in (("voice", "tab:blue"), ("heart", "tab:red")):
            h = np.mean([r["gwo_history"][ag] for r in runs], axis=0)
            ax[0].plot(np.arange(1, len(h) + 1), h, color=c, label=f"{ag} agent")
        ax[0].set_title("GWO convergence (lower fitness = better)"); ax[0].set_xlabel("iteration"); ax[0].legend()
        r0 = str(10 if 10 in args.ratios else args.ratios[0])
        x = np.arange(len(METHODS))
        ax[1].bar(x - 0.2, [agg[f"fusion|{r0}|{m}|recall"][0] for m in METHODS], 0.4, label="recall")
        ax[1].bar(x + 0.2, [agg[f"fusion|{r0}|{m}|precision"][0] for m in METHODS], 0.4, label="precision")
        ax[1].set_xticks(x); ax[1].set_xticklabels(["voice", "heart", "fusion\nno loc", "FULL", "additive\nL"], fontsize=8)
        ax[1].set_title(f"Event-level recall / precision (C_FN/C_FP={r0})"); ax[1].legend(); ax[1].set_ylim(0, 1.05)
        ax[2].bar(x - 0.2, [agg[f"fusion|{r0}|{m}|false_alarms_per_hour"][0] for m in METHODS], 0.4, label="false alarms / h")
        ax[2].bar(x + 0.2, [agg[f"fusion|{r0}|{m}|prompts_per_hour"][0] for m in METHODS], 0.4, label="prompts / h")
        ax[2].set_xticks(x); ax[2].set_xticklabels(["voice", "heart", "fusion\nno loc", "FULL", "additive\nL"], fontsize=8)
        ax[2].set_title("Nuisance per hour"); ax[2].legend()
        plt.tight_layout(); plt.savefig(os.path.join(out_dir, "results_figures.png"), dpi=150)
    except Exception as e:                                           # plotting is optional
        print("plot skipped:", e)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo", action="store_true", help="synthetic data (pipeline check only)")
    ap.add_argument("--ravdess"); ap.add_argument("--cremad"); ap.add_argument("--wesad")
    ap.add_argument("--max-clips", type=int, default=None, help="limit audio clips (testing)")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results")
    # GWO / RF  (Table III starting values)
    ap.add_argument("--wolves", type=int, default=20); ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--lam", type=float, default=0.9)
    ap.add_argument("--trees", type=int, default=100); ap.add_argument("--gwo-trees", type=int, default=25)
    # fusion
    ap.add_argument("--wv", type=float, default=1.0); ap.add_argument("--wh", type=float, default=1.0)
    ap.add_argument("--delta", type=float, default=0.1); ap.add_argument("--smooth-w", type=int, default=3)
    ap.add_argument("--ratios", type=float, nargs="+", default=[5, 10, 20])
    ap.add_argument("--c-v", type=float, default=0.05)
    # stream / user behaviour assumptions
    ap.add_argument("--val-hours", type=float, default=24); ap.add_argument("--test-hours", type=float, default=48)
    ap.add_argument("--emerg-weight", type=float, default=0.05)
    ap.add_argument("--p-unfam-emerg", type=float, default=0.6); ap.add_argument("--p-unfam-normal", type=float, default=0.1)
    ap.add_argument("--bad-gps", type=float, default=0.03)
    ap.add_argument("--p-noreply", type=float, default=0.7); ap.add_argument("--p-false-esc", type=float, default=0.05)
    ap.add_argument("--verify-s", type=int, default=12); ap.add_argument("--cooldown-s", type=int, default=60)
    args = ap.parse_args()
    args.ratios = [int(r) if float(r).is_integer() else r for r in args.ratios]
    if not args.demo and not (args.wesad and (args.ravdess or args.cremad)):
        ap.error("give --demo, or --wesad together with --ravdess and/or --cremad")
    t0 = time.time()
    runs = [run_once(args.seed + i * 100, args) for i in range(args.runs)]
    report(aggregate(runs), runs, args, args.out)
    print(f"\nTotal time {time.time() - t0:.0f}s  | files written to ./{args.out}/")


if __name__ == "__main__":
    main()