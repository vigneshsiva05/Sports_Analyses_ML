from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import pandas as pd
from scipy.signal import find_peaks, savgol_filter

from preprocessing.biomechanical_features import aggregate_video_features, compute_frame_features


def _norm01(x: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(x, 10), np.percentile(x, 90)
    if hi - lo < 1e-6:
        return np.zeros_like(x)
    return np.clip((x - lo) / (hi - lo), -0.3, 1.3)


def segment_reps(framed: pd.DataFrame) -> list[dict]:
    """Segment push-up repetitions from a single video's computed frame features."""
    g = framed.sort_values("frame_number").reset_index(drop=True)
    n = len(g)
    if n < 6:
        return []

    t = g["timestamp_ms"].to_numpy(dtype=float) / 1000.0
    diffs = np.diff(t)
    dt = float(np.median(diffs[diffs > 0])) if np.any(diffs > 0) else 0.2
    min_dist = max(2, int(round(0.75 / max(dt, 0.05))))

    sh_dy = g["w_sh_wrist_dy"].interpolate(limit_direction="both").to_numpy(dtype=float)
    w_el = g["w_elbow"].interpolate(limit_direction="both").to_numpy(dtype=float)
    el_2d = g["elbow_2d"].interpolate(limit_direction="both").to_numpy(dtype=float)

    # Check overall physical motion so static videos do not hallucinate reps
    sh_span = float(np.percentile(sh_dy, 95) - np.percentile(sh_dy, 5))
    el_span = float(max(np.percentile(w_el, 95) - np.percentile(w_el, 5), np.percentile(el_2d, 95) - np.percentile(el_2d, 5)))
    if sh_span < 0.07 and el_span < 18.0:
        return []

    sig = 0.45 * _norm01(sh_dy) + 0.30 * _norm01(w_el) + 0.25 * _norm01(el_2d)
    win = min(7, n if n % 2 == 1 else n - 1)
    sig_s = savgol_filter(sig, win, 2) if win >= 5 else sig

    valleys, _ = find_peaks(-sig_s, prominence=0.38, distance=min_dist)
    if len(valleys) == 0:
        return []

    # Find local top-of-rep peaks before/after each valley to bound each rep cleanly
    peaks, _ = find_peaks(sig_s, prominence=0.20, distance=max(1, min_dist // 2))
    boundary_peaks = sorted(set([0, n - 1] + peaks.tolist()))

    reps = []
    for idx, v in enumerate(valleys):
        left_cands = [p for p in boundary_peaks if p < v]
        right_cands = [p for p in boundary_peaks if p > v]
        start = left_cands[-1] if left_cands else 0
        end = right_cands[0] if right_cands else (n - 1)

        # Ensure neighboring reps do not swallow each other
        if idx > 0 and start < valleys[idx - 1]:
            start = int((valleys[idx - 1] + v) // 2)
        if idx + 1 < len(valleys) and end > valleys[idx + 1]:
            end = int((v + valleys[idx + 1]) // 2)

        seg = g.iloc[start : end + 1]
        if len(seg) < 3:
            continue

        sh_drop = float(max(sh_dy[start], sh_dy[end]) - sh_dy[v])
        w_el_drop = float(max(w_el[start], w_el[end]) - w_el[v])
        el2d_drop = float(max(el_2d[start], el_2d[end]) - el_2d[v])
        if sh_drop < 0.05 and max(w_el_drop, el2d_drop) < 15.0:
            continue

        reps.append({
            "rep_index": len(reps) + 1,
            "start_idx": int(start),
            "valley_idx": int(v),
            "end_idx": int(end),
            "start_s": round(float(t[start]), 2),
            "bottom_s": round(float(t[v]), 2),
            "end_s": round(float(t[end]), 2),
            "duration_s": round(float(max(t[end] - t[start], dt)), 2),
            "bottom_elbow_deg": round(float(w_el[v]), 1),
            "elbow_drop_deg": round(float(max(w_el_drop, el2d_drop)), 1),
            "shoulder_drop_cm": round(float(sh_drop * 100.0), 1),
            "segment_df": seg,
        })

    return reps


def main():
    df_lm = pd.read_csv("dataset/pushup_world_landmarks.csv")
    framed = compute_frame_features(df_lm[df_lm["pose_detected"] == 1])
    bundle = joblib.load("models/pushup_world_ensemble.pkl")
    model = bundle["model"]
    feat_cols = bundle["feature_columns"]

    summary = []
    for vname, grp in framed.groupby("video_name"):
        label = grp["label"].iloc[0]
        angle = grp["camera_angle"].iloc[0]
        reps = segment_reps(grp)
        valid = 0
        for r in reps:
            if len(r["segment_df"]) >= 4:
                rf = aggregate_video_features(r["segment_df"])
                X_r = pd.DataFrame([{c: rf.get(c) for c in feat_cols}])
                prob_good = float(model.predict_proba(X_r)[0][1])
            else:
                prob_good = 0.5
            if prob_good >= 0.5:
                valid += 1
        dur = float(grp["timestamp_ms"].max() - grp["timestamp_ms"].min()) / 1000.0
        summary.append({
            "video": vname,
            "label": label,
            "angle": angle,
            "dur_s": round(dur, 1),
            "total_reps": len(reps),
            "valid_reps": valid,
            "invalid_reps": len(reps) - valid,
            "valid_ratio": valid / len(reps) if reps else 0.0,
        })

    sdf = pd.DataFrame(summary)
    print(f"Processed {len(sdf)} videos:")
    print(sdf.groupby(["label", "angle"])[["total_reps", "valid_reps", "invalid_reps", "valid_ratio"]].mean().round(2))
    print("\nVideos with 0 reps detected:", (sdf["total_reps"] == 0).sum())
    print("\nSample 12 videos:")
    print(sdf.head(12).to_string(index=False))


if __name__ == "__main__":
    main()
