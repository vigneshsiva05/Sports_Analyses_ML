import { useState } from "react";
import "./SportsTalentAnalyzer.css";

const DEFAULT_API_BASE = "http://127.0.0.1:8000";

export default function SportsTalentAnalyzer({ apiBaseUrl = DEFAULT_API_BASE }) {
  const [exercise, setExercise] = useState("pushup");
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [dragOver, setDragOver] = useState(false);

  const label = exercise === "pushup" ? "Push-up" : "Squat";

  const handleSelectFile = (selected) => {
    if (!selected) return;
    setFile(selected);
    setPreviewUrl(URL.createObjectURL(selected));
    setResult(null);
    setError("");
  };

  const handleExerciseChange = (next) => {
    setExercise(next);
    setResult(null);
    setError("");
  };

  const handleAnalyze = async () => {
    if (!file) return;
    setLoading(true);
    setError("");
    setResult(null);

    try {
      const res = await fetch(`${apiBaseUrl.replace(/\/$/, "")}/api/analyze`, {
        method: "POST",
        headers: {
          "X-Filename": encodeURIComponent(file.name),
          "X-Exercise": exercise,
        },
        body: file,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Analysis failed.");
      setResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const scores = result?.scores || { correctness: 0, speed: 0, stamina: 0, overall: 0 };
  const counts = result?.counts || { valid_reps: 0, invalid_reps: 0, total_reps: 0, reps_per_minute: 0 };

  return (
    <div className="st-container">
      <h1>SportsTalent AI — Exercise Form Analyzer</h1>
      <p className="st-subtitle">
        Select an exercise and upload a video to analyze form quality, valid repetitions, speed, stamina, and overall score.
      </p>

      <div className="st-tabs">
        <button
          type="button"
          className={`st-tab ${exercise === "pushup" ? "active" : ""}`}
          onClick={() => handleExerciseChange("pushup")}
        >
          1. Push-ups
          <small>Model ready</small>
        </button>
        <button
          type="button"
          className={`st-tab ${exercise === "squat" ? "active" : ""}`}
          onClick={() => handleExerciseChange("squat")}
        >
          2. Squats
          <small>Model ready</small>
        </button>
      </div>

      <div className="st-card">
        <label
          className={`st-dropzone ${dragOver ? "dragover" : ""}`}
          onDragOver={(e) => {
            e.preventDefault();
            setDragOver(true);
          }}
          onDragLeave={() => setDragOver(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragOver(false);
            handleSelectFile(e.dataTransfer.files?.[0]);
          }}
        >
          <input
            type="file"
            accept="video/mp4,video/quicktime,video/x-msvideo,video/webm,.mp4,.mov,.avi,.webm"
            onChange={(e) => handleSelectFile(e.target.files?.[0])}
          />
          <div>
            {file
              ? `Selected: ${file.name} (${(file.size / 1024 / 1024).toFixed(2)} MB)`
              : `Click or drag & drop a ${label.toLowerCase()} video (.mp4, .mov, .avi)`}
          </div>
        </label>

        {previewUrl && <video className="st-video" src={previewUrl} controls />}

        <button className="st-btn" onClick={handleAnalyze} disabled={!file || loading}>
          {loading ? "Running MediaPipe 3D pose detection..." : `Analyze ${label} Form`}
        </button>

        {error && <div className="st-error">{error}</div>}
      </div>

      {result && (
        <div className="st-card">
          <div className="st-header-row">
            <span className={`st-badge ${result.prediction}`}>
              {result.prediction === "good" ? `Good ${label}` : `Bad ${label}`}
            </span>
            <span className="st-confidence">Confidence: {result.confidence_pct}%</span>
          </div>

          <div className="st-prob-bar">
            <div className="st-prob-fill" style={{ width: `${result.probabilities.good}%` }} />
          </div>
          <div className="st-prob-labels">
            <span>Good: {result.probabilities.good}%</span>
            <span>Bad: {result.probabilities.bad}%</span>
          </div>

          <div className="st-count-grid">
            <div className="st-count-box">
              <div className="st-count-num valid">{counts.valid_reps}</div>
              <div className="st-label">Valid {label}s</div>
            </div>
            <div className="st-count-box">
              <div className="st-count-num invalid">{counts.invalid_reps}</div>
              <div className="st-label">Invalid {label}s</div>
            </div>
            <div className="st-count-box">
              <div className="st-count-num">{counts.total_reps}</div>
              <div className="st-label">Total Repetitions</div>
            </div>
            <div className="st-count-box">
              <div className="st-count-num">{counts.reps_per_minute}</div>
              <div className="st-label">Reps / Minute</div>
            </div>
          </div>

          <h3>Individual Assessment Scores</h3>
          <div className="st-score-grid">
            {[
              ["Correctness", scores.correctness, "#10b981", false],
              ["Speed", scores.speed, "#3b82f6", false],
              ["Stamina", scores.stamina, "#f59e0b", false],
              ["Overall Performance", scores.overall, "#3b82f6", true],
            ].map(([title, val, color, isOverall]) => (
              <div key={title} className={`st-score-card ${isOverall ? "overall" : ""}`}>
                <div className="st-label">{title}</div>
                <div className="st-score-val">{val}/100</div>
                <div className="st-score-bar">
                  <div className="st-score-bar-fill" style={{ width: `${val}%`, background: color }} />
                </div>
              </div>
            ))}
          </div>

          <div className="st-metrics-grid">
            {(result.display_metrics || []).map(([k, v]) => (
              <div key={k} className="st-metric">
                <div className="st-label">{k}</div>
                <div className="st-metric-val">{v}</div>
              </div>
            ))}
          </div>

          <h3>Per-Repetition Breakdown</h3>
          <div className="st-table-wrap">
            <table>
              <thead>
                <tr>
                  <th>#</th>
                  <th>Time</th>
                  <th>Status</th>
                  <th>Form Score</th>
                  <th>Angle</th>
                  <th>Drop</th>
                  <th>Notes</th>
                </tr>
              </thead>
              <tbody>
                {result.reps?.length > 0 ? (
                  result.reps.map((r) => (
                    <tr key={r.rep_number}>
                      <td>{r.rep_number}</td>
                      <td>{r.start_s}s–{r.end_s}s</td>
                      <td>
                        <span className={`st-pill ${r.valid ? "valid" : "invalid"}`}>{r.status}</span>
                      </td>
                      <td>{r.good_prob_pct}%</td>
                      <td>{r.bottom_angle_deg}°</td>
                      <td>{r.vertical_drop_cm} cm</td>
                      <td>{r.note}</td>
                    </tr>
                  ))
                ) : (
                  <tr>
                    <td colSpan="7" className="st-muted">
                      No complete repetitions detected.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>

          <h3>Biomechanical Feedback</h3>
          <ul className="st-feedback">
            {(result.feedback || []).map((item, idx) => (
              <li key={idx}>{item}</li>
            ))}
          </ul>

          <div className="st-video-meta">
            Video: {result.video_info.width}x{result.video_info.height} @ {result.video_info.fps} fps | Duration:{" "}
            {result.video_info.duration_s}s | Pose detected in {result.video_info.pose_frames}/
            {result.video_info.sampled_frames} sampled frames
          </div>
        </div>
      )}
    </div>
  );
}
