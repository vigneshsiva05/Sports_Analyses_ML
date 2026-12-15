import numpy as np
import pandas as pd


def _angle_vec(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Compute angle ABC in degrees for arrays of shape (N, D)."""
    ba = a - b
    bc = c - b
    denom = np.linalg.norm(ba, axis=1) * np.linalg.norm(bc, axis=1)
    denom = np.where(denom < 1e-8, np.nan, denom)
    cos = np.clip(np.sum(ba * bc, axis=1) / denom, -1.0, 1.0)
    return np.degrees(np.arccos(cos))


def _pt_world(df: pd.DataFrame, idx: int) -> np.ndarray:
    return np.column_stack([
        df[f"wx_{idx}"].to_numpy(dtype=float),
        df[f"wy_{idx}"].to_numpy(dtype=float),
        df[f"wz_{idx}"].to_numpy(dtype=float),
    ])


def _pt_2d(df: pd.DataFrame, idx: int) -> np.ndarray:
    w = df["width"].to_numpy(dtype=float)
    h = df["height"].to_numpy(dtype=float)
    return np.column_stack([
        df[f"x_{idx}"].to_numpy(dtype=float) * w,
        df[f"y_{idx}"].to_numpy(dtype=float) * h,
    ])


def compute_frame_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute aspect-corrected 2D and true 3D world-landmark frame features."""
    d = df.copy()

    # World 3D coordinates (meters, hip-centered)
    w_ls, w_rs = _pt_world(d, 11), _pt_world(d, 12)
    w_le, w_re = _pt_world(d, 13), _pt_world(d, 14)
    w_lw, w_rw = _pt_world(d, 15), _pt_world(d, 16)
    w_lh, w_rh = _pt_world(d, 23), _pt_world(d, 24)
    w_lk, w_rk = _pt_world(d, 25), _pt_world(d, 26)
    w_la, w_ra = _pt_world(d, 27), _pt_world(d, 28)
    w_nose = _pt_world(d, 0)

    w_sh = (w_ls + w_rs) / 2
    w_hp = (w_lh + w_rh) / 2
    w_kn = (w_lk + w_rk) / 2
    w_ak = (w_la + w_ra) / 2
    w_wr = (w_lw + w_rw) / 2

    w_sh_width = np.linalg.norm(w_ls - w_rs, axis=1)
    w_sh_width_safe = np.where(w_sh_width > 1e-6, w_sh_width, np.nan)

    w_elbow_l = _angle_vec(w_ls, w_le, w_lw)
    w_elbow_r = _angle_vec(w_rs, w_re, w_rw)
    w_sh_l = _angle_vec(w_le, w_ls, w_lh)
    w_sh_r = _angle_vec(w_re, w_rs, w_rh)
    w_hip_l = _angle_vec(w_ls, w_lh, w_lk)
    w_hip_r = _angle_vec(w_rs, w_rh, w_rk)
    w_knee_l = _angle_vec(w_lh, w_lk, w_la)
    w_knee_r = _angle_vec(w_rh, w_rk, w_ra)

    d["w_elbow"] = (w_elbow_l + w_elbow_r) / 2
    d["w_elbow_sym"] = np.abs(w_elbow_l - w_elbow_r)
    d["w_shoulder"] = (w_sh_l + w_sh_r) / 2
    d["w_shoulder_sym"] = np.abs(w_sh_l - w_sh_r)
    d["w_hip"] = (w_hip_l + w_hip_r) / 2
    d["w_hip_sym"] = np.abs(w_hip_l - w_hip_r)
    d["w_knee"] = (w_knee_l + w_knee_r) / 2
    d["w_align_err"] = 180.0 - _angle_vec(w_sh, w_hp, w_ak)
    d["w_elbow_flare"] = np.linalg.norm(w_le - w_re, axis=1) / w_sh_width_safe
    d["w_wrist_width"] = np.linalg.norm(w_lw - w_rw, axis=1) / w_sh_width_safe
    d["w_sh_wrist_dy"] = w_wr[:, 1] - w_sh[:, 1]
    d["w_nose_drop"] = w_nose[:, 1] - w_sh[:, 1]

    # Signed hip sag along world y-axis relative to shoulder->ankle line (+ = sag down, - = pike up)
    w_vec = w_ak - w_sh
    w_len2 = np.sum(w_vec * w_vec, axis=1)
    t_w = np.where(w_len2 > 1e-8, np.sum((w_hp - w_sh) * w_vec, axis=1) / w_len2, 0.5)
    proj_w = w_sh + t_w[:, None] * w_vec
    d["w_hip_sag_y"] = w_hp[:, 1] - proj_w[:, 1]

    # Knee sag relative to hip->ankle line, knee-to-wrist height, and torso incline
    ha_vec = w_ak - w_hp
    ha_len2 = np.sum(ha_vec * ha_vec, axis=1)
    t_kn = np.where(ha_len2 > 1e-8, np.sum((w_kn - w_hp) * ha_vec, axis=1) / ha_len2, 0.5)
    proj_kn = w_hp + t_kn[:, None] * ha_vec
    d["w_knee_sag_y"] = w_kn[:, 1] - proj_kn[:, 1]
    d["w_knee_wrist_dy"] = w_wr[:, 1] - w_kn[:, 1]
    torso_vec = w_sh - w_hp
    torso_len = np.linalg.norm(torso_vec, axis=1)
    d["w_torso_incline"] = np.degrees(
        np.arcsin(np.clip(np.abs(torso_vec[:, 1]) / np.where(torso_len > 1e-6, torso_len, np.nan), 0.0, 1.0))
    )

    # Aspect-corrected 2D features
    ls2, rs2 = _pt_2d(d, 11), _pt_2d(d, 12)
    le2, re2 = _pt_2d(d, 13), _pt_2d(d, 14)
    lw2, rw2 = _pt_2d(d, 15), _pt_2d(d, 16)
    lh2, rh2 = _pt_2d(d, 23), _pt_2d(d, 24)
    la2, ra2 = _pt_2d(d, 27), _pt_2d(d, 28)

    sh2 = (ls2 + rs2) / 2
    hp2 = (lh2 + rh2) / 2
    ak2 = (la2 + ra2) / 2
    body_scale2 = np.linalg.norm(sh2 - ak2, axis=1)
    body_scale2_safe = np.where(body_scale2 > 1e-6, body_scale2, np.nan)

    d["elbow_2d"] = (_angle_vec(ls2, le2, lw2) + _angle_vec(rs2, re2, rw2)) / 2
    d["align_err_2d"] = 180.0 - _angle_vec(sh2, hp2, ak2)
    d["view_sh_body_ratio2d"] = np.linalg.norm(ls2 - rs2, axis=1) / body_scale2_safe

    vec2 = ak2 - sh2
    len2 = np.sum(vec2 * vec2, axis=1)
    t2 = np.where(len2 > 1e-8, np.sum((hp2 - sh2) * vec2, axis=1) / len2, 0.5)
    proj2 = sh2 + t2[:, None] * vec2
    d["hip_sag_2d"] = (hp2[:, 1] - proj2[:, 1]) / body_scale2_safe

    return d


def aggregate_video_features(frame_df: pd.DataFrame) -> dict:
    """Aggregate a single video's frame features into a fixed-length biomechanical summary."""
    grp = frame_df.sort_values("frame_number")
    fps = float(grp["fps"].iloc[0]) if "fps" in grp.columns and pd.notna(grp["fps"].iloc[0]) else 15.0

    # Time delta between consecutive sampled frames
    if "timestamp_ms" in grp.columns and grp["timestamp_ms"].notna().sum() >= 2:
        dt = grp["timestamp_ms"].diff().dropna() / 1000.0
        dt = dt.where(dt > 1e-4, 3.0 / max(fps, 1.0))
        vel_w = (grp["w_elbow"].diff().abs().iloc[1:] / dt.values).dropna()
        vel_2d = (grp["elbow_2d"].diff().abs().iloc[1:] / dt.values).dropna()
        sh_vel = (grp["w_sh_wrist_dy"].diff().abs().iloc[1:] / dt.values).dropna()
    else:
        dt_const = 3.0 / max(fps, 1.0)
        vel_w = grp["w_elbow"].diff().abs().dropna() / dt_const
        vel_2d = grp["elbow_2d"].diff().abs().dropna() / dt_const
        sh_vel = grp["w_sh_wrist_dy"].diff().abs().dropna() / dt_const

    rec = {}
    summary_cols = [
        "w_elbow", "w_shoulder", "w_hip", "w_knee", "w_align_err",
        "w_hip_sag_y", "w_knee_sag_y", "w_knee_wrist_dy", "w_torso_incline",
        "w_sh_wrist_dy", "w_nose_drop",
        "w_elbow_flare", "w_wrist_width",
        "w_elbow_sym", "w_shoulder_sym", "w_hip_sym",
        "elbow_2d", "align_err_2d", "hip_sag_2d",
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
    rec["w_elbow_vel_mean"] = float(vel_w.mean()) if len(vel_w) else 0.0
    rec["w_elbow_vel_std"] = float(vel_w.std(ddof=0)) if len(vel_w) else 0.0
    rec["elbow_2d_vel_mean"] = float(vel_2d.mean()) if len(vel_2d) else 0.0
    rec["w_sh_vert_vel_mean"] = float(sh_vel.mean()) if len(sh_vel) else 0.0
    rec["w_sh_vert_vel_p90"] = float(np.percentile(sh_vel, 90)) if len(sh_vel) else 0.0

    # Bottom-of-rep and top-of-rep features conditioned on elbow flexion
    if grp["elbow_2d"].notna().sum() >= 2 and grp["w_elbow"].notna().sum() >= 2:
        bot2 = grp[grp["elbow_2d"] <= np.nanpercentile(grp["elbow_2d"], 25)]
        top2 = grp[grp["elbow_2d"] >= np.nanpercentile(grp["elbow_2d"], 75)]
        bot_w = grp[grp["w_elbow"] <= np.nanpercentile(grp["w_elbow"], 25)]
        top_w = grp[grp["w_elbow"] >= np.nanpercentile(grp["w_elbow"], 75)]

        rec["bot_w_elbow"] = float(bot_w["w_elbow"].mean())
        rec["top_w_elbow"] = float(top_w["w_elbow"].mean())
        rec["rep_depth_w_elbow"] = rec["top_w_elbow"] - rec["bot_w_elbow"]
        rec["bot_w_shoulder"] = float(bot_w["w_shoulder"].mean())
        rec["bot_w_align_err"] = float(bot_w["w_align_err"].mean())
        rec["bot_w_hip"] = float(bot_w["w_hip"].mean())
        rec["bot_w_hip_sag_y"] = float(bot_w["w_hip_sag_y"].mean())
        rec["bot_w_nose_drop"] = float(bot_w["w_nose_drop"].mean())
        rec["sh_drop_range_m"] = float(top_w["w_sh_wrist_dy"].mean() - bot_w["w_sh_wrist_dy"].mean())

        rec["bot_elbow_2d"] = float(bot2["elbow_2d"].mean())
        rec["top_elbow_2d"] = float(top2["elbow_2d"].mean())
        rec["rep_depth_2d"] = rec["top_elbow_2d"] - rec["bot_elbow_2d"]
        rec["bot_hip_sag_2d"] = float(bot2["hip_sag_2d"].mean())
    else:
        for k in [
            "bot_w_elbow", "top_w_elbow", "rep_depth_w_elbow",
            "bot_w_shoulder", "bot_w_align_err", "bot_w_hip",
            "bot_w_hip_sag_y", "bot_w_nose_drop", "sh_drop_range_m",
            "bot_elbow_2d", "top_elbow_2d", "rep_depth_2d", "bot_hip_sag_2d",
        ]:
            rec[k] = np.nan

    return rec


def build_video_feature_table(landmarks_df: pd.DataFrame) -> pd.DataFrame:
    """Build full video-level dataset from a landmarks DataFrame."""
    framed = compute_frame_features(landmarks_df[landmarks_df["pose_detected"] == 1])
    rows = []
    for video_name, grp in framed.groupby("video_name"):
        feats = aggregate_video_features(grp)
        row = {
            "video_name": video_name,
            "label": grp["label"].iloc[0] if "label" in grp.columns else "unknown",
            "camera_angle": grp["camera_angle"].iloc[0] if "camera_angle" in grp.columns else "unknown",
            **feats,
        }
        rows.append(row)
    return pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan)
