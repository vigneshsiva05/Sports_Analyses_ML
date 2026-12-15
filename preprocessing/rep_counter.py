import numpy as np
import pandas as pd
from scipy.signal import find_peaks, savgol_filter

from preprocessing.biomechanical_features import aggregate_video_features
from preprocessing.squat_features import aggregate_squat_features


def _norm01(x: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(x, 10), np.percentile(x, 90)
    if hi - lo < 1e-6:
        return np.zeros_like(x)
    return np.clip((x - lo) / (hi - lo), -0.3, 1.3)


def _segment_cycles(
    framed: pd.DataFrame,
    height_col: str,
    angle_w_col: str,
    angle_2d_col: str,
) -> list[dict]:
    """Shared cycle segmenter for push-ups (shoulder drop + elbow) and squats (hip drop + knee)."""
    g = framed.sort_values("frame_number").reset_index(drop=True)
    n = len(g)
    if n < 6:
        return []

    t = g["timestamp_ms"].to_numpy(dtype=float) / 1000.0
    diffs = np.diff(t)
    dt = float(np.median(diffs[diffs > 0])) if np.any(diffs > 0) else 0.2
    min_dist = max(2, int(round(0.75 / max(dt, 0.05))))

    h_dy = g[height_col].interpolate(limit_direction="both").to_numpy(dtype=float)
    w_ang = g[angle_w_col].interpolate(limit_direction="both").to_numpy(dtype=float)
    ang_2d = g[angle_2d_col].interpolate(limit_direction="both").to_numpy(dtype=float)

    h_span = float(np.percentile(h_dy, 95) - np.percentile(h_dy, 5))
    ang_span = float(max(np.percentile(w_ang, 95) - np.percentile(w_ang, 5), np.percentile(ang_2d, 95) - np.percentile(ang_2d, 5)))
    if h_span < 0.07 and ang_span < 18.0:
        return []

    sig = 0.45 * _norm01(h_dy) + 0.30 * _norm01(w_ang) + 0.25 * _norm01(ang_2d)
    win = min(7, n if n % 2 == 1 else n - 1)
    sig_s = savgol_filter(sig, win, 2) if win >= 5 else sig

    valleys, _ = find_peaks(-sig_s, prominence=0.38, distance=min_dist)
    if len(valleys) == 0:
        return []

    peaks, _ = find_peaks(sig_s, prominence=0.20, distance=max(1, min_dist // 2))
    boundary_peaks = sorted(set([0, n - 1] + peaks.tolist()))

    reps = []
    for idx, v in enumerate(valleys):
        left_cands = [p for p in boundary_peaks if p < v]
        right_cands = [p for p in boundary_peaks if p > v]
        start = left_cands[-1] if left_cands else 0
        end = right_cands[0] if right_cands else (n - 1)

        if idx > 0 and start < valleys[idx - 1]:
            start = int((valleys[idx - 1] + v) // 2)
        if idx + 1 < len(valleys) and end > valleys[idx + 1]:
            end = int((v + valleys[idx + 1]) // 2)

        seg = g.iloc[start : end + 1]
        if len(seg) < 3:
            continue

        h_drop = float(max(h_dy[start], h_dy[end]) - h_dy[v])
        w_drop = float(max(w_ang[start], w_ang[end]) - w_ang[v])
        d2_drop = float(max(ang_2d[start], ang_2d[end]) - ang_2d[v])
        if h_drop < 0.05 and max(w_drop, d2_drop) < 15.0:
            continue

        reps.append({
            "rep_number": len(reps) + 1,
            "start_s": round(float(t[start]), 2),
            "bottom_s": round(float(t[v]), 2),
            "end_s": round(float(t[end]), 2),
            "duration_s": round(float(max(t[end] - t[start], dt)), 2),
            "bottom_angle_deg": round(float(w_ang[v]), 1),
            "angle_drop_deg": round(float(max(w_drop, d2_drop)), 1),
            "vertical_drop_cm": round(float(h_drop * 100.0), 1),
            "segment_df": seg,
        })

    return reps


def _empty_counts() -> dict:
    return {
        "total_reps": 0,
        "valid_reps": 0,
        "invalid_reps": 0,
        "valid_rate_pct": 0.0,
        "reps_per_minute": 0.0,
    }


def evaluate_reps(framed: pd.DataFrame, model, feature_columns: list[str], duration_s: float) -> tuple[dict, list[dict]]:
    """Segment push-up reps and classify each rep in a single batched model call."""
    raw_reps = _segment_cycles(framed, "w_sh_wrist_dy", "w_elbow", "elbow_2d")
    if not raw_reps:
        return _empty_counts(), []

    X_reps = pd.DataFrame([{col: aggregate_video_features(r["segment_df"]).get(col) for col in feature_columns} for r in raw_reps])
    probs = model.predict_proba(X_reps)[:, 1]

    evaluated = []
    valid_count = 0
    for r, p_good in zip(raw_reps, probs):
        is_valid = bool(p_good >= 0.5)
        if is_valid:
            valid_count += 1
            note = "Good form"
        else:
            seg = r["segment_df"]
            issues = []
            if r["bottom_angle_deg"] > 105.0:
                issues.append("shallow depth")
            if float(seg["w_shoulder"].median()) > 65.0:
                issues.append("flared elbows")
            if float(seg["w_align_err"].median()) > 18.0:
                issues.append("alignment drift")
            note = ", ".join(issues).capitalize() if issues else "Form deviation"

        evaluated.append({
            "rep_number": r["rep_number"],
            "start_s": r["start_s"],
            "bottom_s": r["bottom_s"],
            "end_s": r["end_s"],
            "duration_s": r["duration_s"],
            "valid": is_valid,
            "status": "Valid" if is_valid else "Invalid",
            "good_prob_pct": round(float(p_good) * 100.0, 1),
            "bottom_angle_deg": r["bottom_angle_deg"],
            "vertical_drop_cm": r["vertical_drop_cm"],
            "note": note,
        })

    total = len(evaluated)
    return {
        "total_reps": total,
        "valid_reps": valid_count,
        "invalid_reps": total - valid_count,
        "valid_rate_pct": round(100.0 * valid_count / total, 1),
        "reps_per_minute": round(total / (duration_s / 60.0), 1) if duration_s > 0 else 0.0,
    }, evaluated


def evaluate_squat_reps(framed: pd.DataFrame, model, feature_columns: list[str], duration_s: float) -> tuple[dict, list[dict]]:
    """Segment squat reps and classify each rep in a single batched model call."""
    raw_reps = _segment_cycles(framed, "w_hip_ankle_dy", "w_knee", "knee_2d")
    if not raw_reps:
        return _empty_counts(), []

    X_reps = pd.DataFrame([{col: aggregate_squat_features(r["segment_df"]).get(col) for col in feature_columns} for r in raw_reps])
    probs = model.predict_proba(X_reps)[:, 1]

    evaluated = []
    valid_count = 0
    for r, p_good in zip(raw_reps, probs):
        is_valid = bool(p_good >= 0.5)
        if is_valid:
            valid_count += 1
            note = "Good form"
        else:
            seg = r["segment_df"]
            issues = []
            if r["bottom_angle_deg"] > 110.0:
                issues.append("shallow depth")
            if float(seg["w_knee_hip_ratio"].median()) < 1.30:
                issues.append("knee cave-in")
            if float(seg["w_torso_lean"].max()) > 45.0:
                issues.append("excessive forward lean")
            note = ", ".join(issues).capitalize() if issues else "Form deviation"

        evaluated.append({
            "rep_number": r["rep_number"],
            "start_s": r["start_s"],
            "bottom_s": r["bottom_s"],
            "end_s": r["end_s"],
            "duration_s": r["duration_s"],
            "valid": is_valid,
            "status": "Valid" if is_valid else "Invalid",
            "good_prob_pct": round(float(p_good) * 100.0, 1),
            "bottom_angle_deg": r["bottom_angle_deg"],
            "vertical_drop_cm": r["vertical_drop_cm"],
            "note": note,
        })

    total = len(evaluated)
    return {
        "total_reps": total,
        "valid_reps": valid_count,
        "invalid_reps": total - valid_count,
        "valid_rate_pct": round(100.0 * valid_count / total, 1),
        "reps_per_minute": round(total / (duration_s / 60.0), 1) if duration_s > 0 else 0.0,
    }, evaluated
