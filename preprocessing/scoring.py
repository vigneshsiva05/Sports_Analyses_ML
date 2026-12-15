import numpy as np


def compute_performance_scores(
    good_prob_pct: float,
    counts: dict,
    reps: list[dict],
) -> dict:
    """Compute Correctness, Speed, Stamina, and Overall scores (0-100) from rep metrics."""
    total_reps = counts.get("total_reps", 0)
    rpm = float(counts.get("reps_per_minute", 0.0))

    if total_reps == 0:
        correctness = round(float(good_prob_pct))
        return {
            "correctness": correctness,
            "speed": 0,
            "stamina": 0,
            "overall": round(0.45 * correctness),
            "details": {
                "pace_consistency_pct": 0.0,
                "form_retention_pct": 0.0,
                "avg_rep_duration_s": 0.0,
            },
        }

    # 1. Correctness (0-100): valid rep ratio + mean per-rep form probability
    valid_ratio_pct = float(counts.get("valid_rate_pct", 0.0))
    mean_rep_prob = float(np.mean([r["good_prob_pct"] for r in reps]))
    correctness = float(np.clip(0.70 * valid_ratio_pct + 0.30 * mean_rep_prob, 0.0, 100.0))

    # 2. Speed (0-100): cadence (reps/min), peaking in 20-35 rpm athletic range
    if rpm <= 24.0:
        cadence_score = (rpm / 24.0) * 95.0
    elif rpm <= 40.0:
        cadence_score = 95.0 + ((rpm - 24.0) / 16.0) * 5.0
    else:
        # Slight penalty for rushing uncontrollably above 40 rpm
        cadence_score = max(65.0, 100.0 - (rpm - 40.0) * 1.2)
    speed = float(np.clip(cadence_score, 0.0, 100.0))

    # 3. Stamina (0-100): pace & form retention from first half to second half + set volume
    durations = [float(r["duration_s"]) for r in reps]
    probs = [float(r["good_prob_pct"]) for r in reps]
    avg_dur = float(np.mean(durations))

    if total_reps >= 2:
        mid = total_reps // 2
        dur_first = float(np.mean(durations[:mid]))
        dur_second = float(np.mean(durations[mid:]))
        pace_drop = abs(dur_second - dur_first) / max(dur_first, 0.5)
        pace_consistency = float(np.clip((1.0 - pace_drop) * 100.0, 0.0, 100.0))

        prob_first = float(np.mean(probs[:mid]))
        prob_second = float(np.mean(probs[mid:]))
        # Penalize if form degrades significantly in the second half
        form_drop = max(0.0, prob_first - prob_second)
        form_retention = float(np.clip(100.0 - form_drop * 1.5, 0.0, 100.0))

        volume_factor = float(np.clip((total_reps / 10.0) * 100.0, 35.0, 100.0))
        stamina = float(np.clip(0.40 * pace_consistency + 0.40 * form_retention + 0.20 * volume_factor, 0.0, 100.0))
    else:
        pace_consistency = 100.0
        form_retention = 100.0
        stamina = float(np.clip(0.6 * correctness + 20.0, 0.0, 100.0))

    # 4. Overall Performance (0-100)
    overall = float(np.clip(0.45 * correctness + 0.25 * speed + 0.30 * stamina, 0.0, 100.0))

    return {
        "correctness": round(correctness),
        "speed": round(speed),
        "stamina": round(stamina),
        "overall": round(overall),
        "details": {
            "pace_consistency_pct": round(pace_consistency, 1),
            "form_retention_pct": round(form_retention, 1),
            "avg_rep_duration_s": round(avg_dur, 2),
        },
    }
