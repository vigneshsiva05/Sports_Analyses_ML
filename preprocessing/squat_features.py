import numpy as np
import pandas as pd

from preprocessing.biomechanical_features import _angle_vec, _pt_2d, _pt_world


def _vertical_angle(top: np.ndarray, bottom: np.ndarray) -> np.ndarray:
    """Angle in degrees between vector (top - bottom) and vertical axis."""
    v = top - bottom
    norm = np.linalg.norm(v, axis=1)
    norm_safe = np.where(norm > 1e-6, norm, np.nan)
    # In MediaPipe world/image coords, y points down so |top_y - bottom_y| is vertical component
    cos = np.clip(np.abs(v[:, 1]) / norm_safe, 0.0, 1.0)
    return np.degrees(np.arccos(cos))


def compute_squat_frame_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute aspect-corrected 2D and 3D world-landmark frame features for squats."""
    d = df.copy()

    w_ls, w_rs = _pt_world(d, 11), _pt_world(d, 12)
    w_lh, w_rh = _pt_world(d, 23), _pt_world(d, 24)
    w_lk, w_rk = _pt_world(d, 25), _pt_world(d, 26)
    w_la, w_ra = _pt_world(d, 27), _pt_world(d, 28)
    w_nose = _pt_world(d, 0)

    w_sh = (w_ls + w_rs) / 2
    w_hp = (w_lh + w_rh) / 2
    w_kn = (w_lk + w_rk) / 2
    w_ak = (w_la + w_ra) / 2

    w_knee_l = _angle_vec(w_lh, w_lk, w_la)
    w_knee_r = _angle_vec(w_rh, w_rk, w_ra)
    w_hip_l = _angle_vec(w_ls, w_lh, w_lk)
    w_hip_r = _angle_vec(w_rs, w_rh, w_rk)

    d["w_knee"] = (w_knee_l + w_knee_r) / 2
    d["w_knee_sym"] = np.abs(w_knee_l - w_knee_r)
    d["w_hip"] = (w_hip_l + w_hip_r) / 2
    d["w_hip_sym"] = np.abs(w_hip_l - w_hip_r)

    # Squat depth & height in meters (y points down: larger y = lower toward floor)
    d["w_hip_ankle_dy"] = w_ak[:, 1] - w_hp[:, 1]
    d["w_hip_knee_dy"] = w_kn[:, 1] - w_hp[:, 1]
    d["w_sh_ankle_dy"] = w_ak[:, 1] - w_sh[:, 1]
    d["w_nose_hip_dy"] = w_hp[:, 1] - w_nose[:, 1]

    # Knee valgus / stance width ratios
    w_ankle_w = np.linalg.norm(w_la - w_ra, axis=1)
    w_hip_w = np.linalg.norm(w_lh - w_rh, axis=1)
    w_knee_w = np.linalg.norm(w_lk - w_rk, axis=1)
    d["w_knee_ankle_ratio"] = w_knee_w / np.where(w_ankle_w > 1e-4, w_ankle_w, np.nan)
    d["w_knee_hip_ratio"] = w_knee_w / np.where(w_hip_w > 1e-4, w_hip_w, np.nan)

    # Torso lean and shin angle from vertical
    torso_lean = _vertical_angle(w_sh, w_hp)
    shin_angle = _vertical_angle(w_kn, w_ak)
    d["w_torso_lean"] = torso_lean
    d["w_shin_angle"] = shin_angle
    d["w_torso_shin_diff"] = np.abs(torso_lean - shin_angle)
    d["w_align_err"] = 180.0 - _angle_vec(w_sh, w_hp, w_ak)

    # Aspect-corrected 2D features
    ls2, rs2 = _pt_2d(d, 11), _pt_2d(d, 12)
    lh2, rh2 = _pt_2d(d, 23), _pt_2d(d, 24)
    lk2, rk2 = _pt_2d(d, 25), _pt_2d(d, 26)
    la2, ra2 = _pt_2d(d, 27), _pt_2d(d, 28)

    sh2 = (ls2 + rs2) / 2
    hp2 = (lh2 + rh2) / 2
    ak2 = (la2 + ra2) / 2
    body_scale2 = np.linalg.norm(sh2 - ak2, axis=1)
    body_scale2_safe = np.where(body_scale2 > 1e-6, body_scale2, np.nan)

    d["knee_2d"] = (_angle_vec(lh2, lk2, la2) + _angle_vec(rh2, rk2, ra2)) / 2
    d["hip_2d"] = (_angle_vec(ls2, lh2, lk2) + _angle_vec(rs2, rh2, rk2)) / 2
    d["hip_ankle_dy_2d"] = (ak2[:, 1] - hp2[:, 1]) / body_scale2_safe
    d["view_sh_body_ratio2d"] = np.linalg.norm(ls2 - rs2, axis=1) / body_scale2_safe

    return d


def aggregate_squat_features(frame_df: pd.DataFrame) -> dict:
    """Aggregate a single squat video's frame features into a fixed-length summary."""
    grp = frame_df.sort_values("frame_number")
    fps = float(grp["fps"].iloc[0]) if "fps" in grp.columns and pd.notna(grp["fps"].iloc[0]) else 15.0

    if "timestamp_ms" in grp.columns and grp["timestamp_ms"].notna().sum() >= 2:
        dt = grp["timestamp_ms"].diff().dropna() / 1000.0
        dt = dt.where(dt > 1e-4, 3.0 / max(fps, 1.0))
        vel_wk = (grp["w_knee"].diff().abs().iloc[1:] / dt.values).dropna()
        vel_2d = (grp["knee_2d"].diff().abs().iloc[1:] / dt.values).dropna()
        hip_vel = (grp["w_hip_ankle_dy"].diff().abs().iloc[1:] / dt.values).dropna()
    else:
        dt_const = 3.0 / max(fps, 1.0)
        vel_wk = grp["w_knee"].diff().abs().dropna() / dt_const
        vel_2d = grp["knee_2d"].diff().abs().dropna() / dt_const
        hip_vel = grp["w_hip_ankle_dy"].diff().abs().dropna() / dt_const

    rec = {}
    summary_cols = [
        "w_knee", "w_knee_sym", "w_hip", "w_hip_sym",
        "w_hip_ankle_dy", "w_hip_knee_dy", "w_sh_ankle_dy", "w_nose_hip_dy",
        "w_knee_ankle_ratio", "w_knee_hip_ratio",
        "w_torso_lean", "w_shin_angle", "w_torso_shin_diff", "w_align_err",
        "knee_2d", "hip_2d", "hip_ankle_dy_2d",
    ]
    for col in summary_cols:
        vals = grp[col].dropna()
        if len(vals) == 0:
            for stat in ("mean", "std", "p10", "p50", "p90", "iqr"):
                rec[f"{col}_{stat}"] = np.nan
        else:
            p10, p50, p90 = np.percentile(vals, [10, 50, 90])
            rec[f"{col}_mean"] = float(vals.mean())
            rec[f"{col}_std"] = float(vals.std(ddof=0))
            rec[f"{col}_p10"] = float(p10)
            rec[f"{col}_p50"] = float(p50)
            rec[f"{col}_p90"] = float(p90)
            rec[f"{col}_iqr"] = float(p90 - p10)

    rec["view_sh_body_ratio2d"] = float(grp["view_sh_body_ratio2d"].median())
    rec["w_knee_vel_mean"] = float(vel_wk.mean()) if len(vel_wk) else 0.0
    rec["w_knee_vel_std"] = float(vel_wk.std(ddof=0)) if len(vel_wk) else 0.0
    rec["knee_2d_vel_mean"] = float(vel_2d.mean()) if len(vel_2d) else 0.0
    rec["w_hip_vert_vel_mean"] = float(hip_vel.mean()) if len(hip_vel) else 0.0
    rec["w_hip_vert_vel_p90"] = float(np.percentile(hip_vel, 90)) if len(hip_vel) else 0.0

    if grp["knee_2d"].notna().sum() >= 2 and grp["w_knee"].notna().sum() >= 2:
        bot2 = grp[grp["knee_2d"] <= np.nanpercentile(grp["knee_2d"], 25)]
        top2 = grp[grp["knee_2d"] >= np.nanpercentile(grp["knee_2d"], 75)]
        bot_w = grp[grp["w_knee"] <= np.nanpercentile(grp["w_knee"], 25)]
        top_w = grp[grp["w_knee"] >= np.nanpercentile(grp["w_knee"], 75)]

        rec["bot_w_knee"] = float(bot_w["w_knee"].mean())
        rec["top_w_knee"] = float(top_w["w_knee"].mean())
        rec["rep_depth_w_knee"] = rec["top_w_knee"] - rec["bot_w_knee"]
        rec["bot_w_hip"] = float(bot_w["w_hip"].mean())
        rec["bot_w_torso_lean"] = float(bot_w["w_torso_lean"].mean())
        rec["bot_w_hip_knee_dy"] = float(bot_w["w_hip_knee_dy"].mean())
        rec["bot_w_knee_ankle_ratio"] = float(bot_w["w_knee_ankle_ratio"].mean())
        rec["hip_drop_range_m"] = float(top_w["w_hip_ankle_dy"].mean() - bot_w["w_hip_ankle_dy"].mean())

        rec["bot_knee_2d"] = float(bot2["knee_2d"].mean())
        rec["top_knee_2d"] = float(top2["knee_2d"].mean())
        rec["rep_depth_2d"] = rec["top_knee_2d"] - rec["bot_knee_2d"]
    else:
        for k in [
            "bot_w_knee", "top_w_knee", "rep_depth_w_knee",
            "bot_w_hip", "bot_w_torso_lean", "bot_w_hip_knee_dy",
            "bot_w_knee_ankle_ratio", "hip_drop_range_m",
            "bot_knee_2d", "top_knee_2d", "rep_depth_2d",
        ]:
            rec[k] = np.nan

    return rec


def build_squat_feature_table(landmarks_df: pd.DataFrame) -> pd.DataFrame:
    """Build full video-level dataset from a squat landmarks DataFrame."""
    framed = compute_squat_frame_features(landmarks_df[landmarks_df["pose_detected"] == 1])
    rows = []
    for video_name, grp in framed.groupby("video_name"):
        feats = aggregate_squat_features(grp)
        rows.append({
            "video_name": video_name,
            "label": grp["label"].iloc[0] if "label" in grp.columns else "unknown",
            "camera_angle": grp["camera_angle"].iloc[0] if "camera_angle" in grp.columns else "unknown",
            **feats,
        })
    return pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan)
