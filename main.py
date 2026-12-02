# ==============================================================================
# Soldier Health Risk Prediction System
# Hybrid PhysioNet BIDMC + Synthetic Field Stress Pipeline
# ==============================================================================

# --- 7.1 Setup and Imports ---
import os
import warnings
import urllib.request
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

warnings.filterwarnings("ignore")
rng = np.random.default_rng(42)
plt.rcParams["figure.dpi"] = 150

# ----------------- CONFIG -----------------
CLASSES = ["Normal", "Moderate_Risk", "High_Risk"]
USE_REAL_DATA = True          # download real patient vitals from PhysioNet BIDMC
N_SYNTH = 400                 # synthetic samples per class (1200 total)
N_BIDMC_PER_FILE = 30         # clean real readings sampled per BIDMC patient file
SMOOTH_WIN = 3                # moving-average window (30 s at 10 s step)
ALERT_THR = 0.5               # P(High_Risk) threshold for alert detection
MERGE_GAP_S = 60.0            # merge alert detections closer than 60 seconds
MISSION_DUR_S = 3600          # 60-minute mission (3600 s)
STEP_S = 10                   # 1 reading every 10 seconds (360 steps)
# ------------------------------------------

RAW_FEATURES = [
    "heart_rate",
    "spo2",
    "resp_rate",
    "core_temp",
    "ambient_temp",
    "humidity",
    "altitude_m",
]
ALL_FEATURES = RAW_FEATURES + ["psi", "heat_stress"]

print("Setup OK | Classes:", CLASSES)


# --- 7.2 Synthetic Soldier Data Generator and Sensor Smoothing ---
def smooth_sensor_series(series, window=SMOOTH_WIN):
    """Apply a centered moving-average filter to reduce wearable sensor jitter."""
    return pd.Series(series).rolling(window=window, center=True, min_periods=1).mean().to_numpy()


def generate_synthetic_samples(n_per_class=N_SYNTH, seed=42):
    """Generate seeded synthetic soldier readings with realistic noise and overlap."""
    local_rng = np.random.default_rng(seed)
    rows = []

    for label in CLASSES:
        for _ in range(n_per_class):
            if label == "Normal":
                hr = local_rng.normal(84.0, 14.0)
                spo2 = local_rng.normal(97.0, 1.7)
                resp = local_rng.normal(17.5, 3.2)
                core_t = local_rng.normal(37.15, 0.42)
                amb_t = local_rng.uniform(18.0, 36.0)
                hum = local_rng.uniform(25.0, 72.0)
                alt = local_rng.uniform(0.0, 2400.0)
            elif label == "Moderate_Risk":
                hr = local_rng.normal(116.0, 17.0)
                spo2 = local_rng.normal(93.5, 2.2)
                resp = local_rng.normal(23.5, 3.8)
                core_t = local_rng.normal(38.05, 0.48)
                amb_t = local_rng.uniform(24.0, 43.0)
                hum = local_rng.uniform(30.0, 85.0)
                alt = local_rng.uniform(800.0, 3600.0)
            else:  # High_Risk
                hr = local_rng.normal(148.0, 19.0)
                spo2 = local_rng.normal(88.2, 3.0)
                resp = local_rng.normal(30.5, 4.8)
                core_t = local_rng.normal(39.15, 0.52)
                amb_t = local_rng.uniform(30.0, 48.0)
                hum = local_rng.uniform(40.0, 92.0)
                alt = local_rng.uniform(1800.0, 4800.0)

            # Add realistic wearable sensor measurement noise
            hr += local_rng.normal(0.0, 4.5)
            spo2 += local_rng.normal(0.0, 1.0)
            resp += local_rng.normal(0.0, 1.6)
            core_t += local_rng.normal(0.0, 0.16)

            rows.append({
                "heart_rate": float(np.clip(hr, 45.0, 205.0)),
                "spo2": float(np.clip(spo2, 75.0, 100.0)),
                "resp_rate": float(np.clip(resp, 8.0, 48.0)),
                "core_temp": float(np.clip(core_t, 35.8, 41.2)),
                "ambient_temp": float(np.clip(amb_t, 10.0, 52.0)),
                "humidity": float(np.clip(hum, 15.0, 98.0)),
                "altitude_m": float(np.clip(alt, 0.0, 5200.0)),
                "label": label,
                "source": "synthetic",
            })

    return pd.DataFrame(rows)


# --- 7.3 Feature Engineering (PSI and Heat Stress) ---
def add_engineered_features(df):
    """Compute Physiological Strain Index (Moran et al., 1998) and Heat Stress."""
    out = df.copy()
    psi_raw = (
        5.0 * ((out["core_temp"] - 37.0) / (39.5 - 37.0))
        + 5.0 * ((out["heart_rate"] - 70.0) / (180.0 - 70.0))
    )
    out["psi"] = np.clip(psi_raw, 0.0, 10.0)
    out["heat_stress"] = out["ambient_temp"] + 0.1 * out["humidity"]
    return out


# --- 7.4 Building the Hybrid Training Dataset (Synthetic + PhysioNet BIDMC) ---
def load_bidmc_data(n_per_file=N_BIDMC_PER_FILE, seed=42):
    """Download 10 PhysioNet BIDMC numerics CSVs and sample clean vital readings."""
    base_url = "https://physionet.org/files/bidmc/1.0.0/bidmc_csv/"
    local_rng = np.random.default_rng(seed + 100)
    os.makedirs("bidmc_data", exist_ok=True)
    real_rows = []

    for i in range(1, 11):
        fname = f"bidmc_{i:02d}_Numerics.csv"
        local_path = os.path.join("bidmc_data", fname)
        if not os.path.exists(local_path):
            urllib.request.urlretrieve(base_url + fname, local_path)

        raw_df = pd.read_csv(local_path)
        raw_df.columns = raw_df.columns.str.strip()
        clean_df = raw_df[["HR", "RESP", "SpO2"]].apply(pd.to_numeric, errors="coerce").dropna()
        clean_df = clean_df[
            (clean_df["HR"].between(40, 200))
            & (clean_df["RESP"].between(5, 45))
            & (clean_df["SpO2"].between(75, 100))
        ]

        sample_n = min(n_per_file, len(clean_df))
        sampled = clean_df.sample(n=sample_n, random_state=seed + i)

        for _, row in sampled.iterrows():
            hr = float(row["HR"])
            resp = float(row["RESP"])
            spo2 = float(row["SpO2"])

            # Pair real vitals with realistic baseline operational context
            amb_t = float(local_rng.uniform(22.0, 35.0))
            hum = float(local_rng.uniform(35.0, 72.0))
            alt = float(local_rng.uniform(200.0, 2000.0))
            core_t = float(np.clip(36.9 + 0.015 * max(hr - 75.0, 0.0) + local_rng.normal(0.0, 0.35), 36.2, 38.6))

            # Assign physiological risk class from real patient vital thresholds
            if spo2 >= 95.0 and hr <= 94.0 and 10.0 <= resp <= 21.0 and core_t < 37.7:
                label = "Normal"
            else:
                label = "Moderate_Risk"

            real_rows.append({
                "heart_rate": hr,
                "spo2": spo2,
                "resp_rate": resp,
                "core_temp": core_t,
                "ambient_temp": amb_t,
                "humidity": hum,
                "altitude_m": alt,
                "label": label,
                "source": "bidmc",
            })

    return pd.DataFrame(real_rows)


synth_df = generate_synthetic_samples(N_SYNTH, seed=42)
print("Synthetic samples:", len(synth_df), synth_df["label"].value_counts().to_dict())

if USE_REAL_DATA:
    try:
        bidmc_df = load_bidmc_data(N_BIDMC_PER_FILE, seed=42)
        print("Real BIDMC samples added:", len(bidmc_df), bidmc_df["label"].value_counts().to_dict())
        data_df = pd.concat([synth_df, bidmc_df], ignore_index=True)
    except Exception as e:
        print("Could not load BIDMC data (offline?). Continuing with synthetic only.\n", e)
        data_df = synth_df.copy()
else:
    data_df = synth_df.copy()

data_df = add_engineered_features(data_df)
print("Total dataset shape:", data_df.shape, "| Class counts:", data_df["label"].value_counts().to_dict())

# Plot 1: Feature distributions across the 3 classes
fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8))
plot_feats = [
    ("heart_rate", "Heart Rate (bpm)"),
    ("core_temp", "Core Temperature (°C)"),
    ("spo2", "Blood Oxygen SpO2 (%)"),
    ("psi", "Physiological Strain Index (PSI)"),
]
palette = {"Normal": "#2ca02c", "Moderate_Risk": "#ff7f0e", "High_Risk": "#d62728"}
for ax, (col, title) in zip(axes.ravel(), plot_feats):
    for cls in CLASSES:
        sub = data_df[data_df["label"] == cls][col]
        sns.kdeplot(sub, ax=ax, label=cls, color=palette[cls], fill=True, alpha=0.22, lw=1.8)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_xlabel(title)
    ax.set_ylabel("Density")
    ax.legend(fontsize=8)
plt.suptitle("Feature Distributions Across Soldier Risk Classes (Hybrid Dataset)", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig("plot1_feature_distributions.png", dpi=200, bbox_inches="tight")
plt.close()


# --- 7.5 Training, Evaluating the Classifier, and Live Demo Helper ---
X = data_df[ALL_FEATURES].to_numpy()
y = data_df["label"].to_numpy()
src = data_df["source"].to_numpy()

X_train, X_test, y_train, y_test, src_train, src_test = train_test_split(
    X, y, src, test_size=0.25, stratify=y, random_state=42
)

clf = make_pipeline(
    StandardScaler(),
    RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42),
)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

print("\nClassification Report (Test Set, n=%d):" % len(y_test))
print(classification_report(y_test, y_pred, labels=CLASSES, digits=3))

overall_acc = float((y_pred == y_test).mean())
print(f"Overall Test Accuracy: {overall_acc:.3f} (n={len(y_test)})")

if (src_test == "bidmc").any():
    mask_real = src_test == "bidmc"
    bidmc_acc = float((y_pred[mask_real] == y_test[mask_real]).mean())
    print(f"Accuracy on REAL BIDMC test rows only: {bidmc_acc:.3f} (n={mask_real.sum()})")

# Plot 2: Confusion Matrix Heatmap
cm = confusion_matrix(y_test, y_pred, labels=CLASSES)
plt.figure(figsize=(5.2, 4.2))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES)
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix on Test Set (75/25 Stratified Split)")
plt.tight_layout()
plt.savefig("plot2_confusion_matrix.png", dpi=200, bbox_inches="tight")
plt.close()

# Plot 3: Feature Importance Bar Chart
rf = clf.named_steps["randomforestclassifier"]
imp = pd.Series(rf.feature_importances_, index=ALL_FEATURES).sort_values(ascending=False)
plt.figure(figsize=(6.8, 4.2))
imp.plot.barh(color="#2b6cb0")
plt.gca().invert_yaxis()
plt.xlabel("Gini Importance")
plt.title("Random Forest Feature Importances (All 9 Features)")
plt.tight_layout()
plt.savefig("plot3_feature_importance.png", dpi=200, bbox_inches="tight")
plt.close()


def predict_soldier_risk(input_dict):
    """Predict risk class and probabilities from one soldier's 7 raw readings."""
    row_df = pd.DataFrame([input_dict])
    row_df = add_engineered_features(row_df)
    probs = clf.predict_proba(row_df[ALL_FEATURES].to_numpy())[0]
    classes = list(clf.classes_)
    pred_class = classes[int(np.argmax(probs))]
    prob_map = {c: round(float(p), 3) for c, p in zip(classes, probs)}
    print(f"Input: {input_dict}")
    print(f"Predicted Risk: {pred_class} | Probabilities: {prob_map}")
    return pred_class, prob_map


print("\n--- Live Demo Predictions ---")
predict_soldier_risk({
    "heart_rate": 76, "spo2": 98, "resp_rate": 15,
    "core_temp": 36.9, "ambient_temp": 25, "humidity": 45, "altitude_m": 400,
})
predict_soldier_risk({
    "heart_rate": 122, "spo2": 93, "resp_rate": 24,
    "core_temp": 38.1, "ambient_temp": 36, "humidity": 62, "altitude_m": 2100,
})
predict_soldier_risk({
    "heart_rate": 162, "spo2": 86, "resp_rate": 34,
    "core_temp": 39.5, "ambient_temp": 43, "humidity": 72, "altitude_m": 3600,
})


# --- 7.6 Simulating the 60-Minute Desert/High-Altitude Mission ---
def simulate_mission(duration_s=MISSION_DUR_S, step_s=STEP_S, seed=99):
    """Simulate a 60-min desert/high-altitude patrol with 3 ground-truth High_Risk episodes."""
    m_rng = np.random.default_rng(seed)
    t_s = np.arange(0, duration_s, step_s, dtype=float)
    n = len(t_s)

    # 3 ground-truth High_Risk episodes (start_s, end_s)
    truth_episodes = [
        (720.0, 960.0),    # Episode 1: min 12 to 16 (steep desert climb)
        (1800.0, 2100.0),  # Episode 2: min 30 to 35 (midday heat exhaustion spike)
        (2820.0, 3120.0),  # Episode 3: min 47 to 52 (high-altitude hypoxia + strain)
    ]

    # Baseline desert/high-altitude progression
    amb_temp = 33.0 + 7.0 * np.sin(np.pi * t_s / duration_s) + m_rng.normal(0, 0.3, n)
    humidity = 48.0 + 8.0 * np.sin(2 * np.pi * t_s / duration_s) + m_rng.normal(0, 1.0, n)
    altitude_m = 1200.0 + 1900.0 * (t_s / duration_s) + m_rng.normal(0, 15.0, n)

    hr = 82.0 + 18.0 * (t_s / duration_s) + m_rng.normal(0, 3.0, n)
    spo2 = 97.2 - 2.2 * (t_s / duration_s) + m_rng.normal(0, 0.4, n)
    resp = 17.0 + 4.0 * (t_s / duration_s) + m_rng.normal(0, 1.0, n)
    core_temp = 37.05 + 0.55 * (t_s / duration_s) + m_rng.normal(0, 0.06, n)

    # Inject 3 High_Risk physiological strain episodes (smooth Gaussian-shaped ramp)
    for a, b in truth_episodes:
        mid = 0.5 * (a + b)
        half_w = 0.5 * (b - a)
        shape = np.exp(-0.5 * ((t_s - mid) / (0.65 * half_w)) ** 2)
        mask = (t_s >= a - 60) & (t_s <= b + 60)
        hr[mask] += 62.0 * shape[mask]
        core_temp[mask] += 1.95 * shape[mask]
        spo2[mask] -= 7.8 * shape[mask]
        resp[mask] += 12.5 * shape[mask]
        amb_temp[mask] += 4.5 * shape[mask]

    raw_df = pd.DataFrame({
        "time_s": t_s,
        "time_min": t_s / 60.0,
        "heart_rate": np.clip(hr, 50, 200),
        "spo2": np.clip(spo2, 75, 100),
        "resp_rate": np.clip(resp, 8, 46),
        "core_temp": np.clip(core_temp, 36.0, 41.0),
        "ambient_temp": np.clip(amb_temp, 15, 50),
        "humidity": np.clip(humidity, 15, 95),
        "altitude_m": np.clip(altitude_m, 0, 5000),
    })

    # Smooth continuous wearable logs before feature engineering
    smooth_df = raw_df.copy()
    for col in ["heart_rate", "spo2", "resp_rate", "core_temp"]:
        smooth_df[col] = smooth_sensor_series(raw_df[col], window=SMOOTH_WIN)

    smooth_df = add_engineered_features(smooth_df)
    return raw_df, smooth_df, truth_episodes


mission_raw, mission_df, truth_episodes = simulate_mission()
print(f"\nSimulated mission steps: {len(mission_df)} (duration {MISSION_DUR_S/60:.0f} min, step {STEP_S} s)")
print("Ground-truth High_Risk episodes (min):", [(round(a/60, 1), round(b/60, 1)) for a, b in truth_episodes])


# --- 7.7 Sliding-Timeline Inference Over the 60-Minute Mission ---
proba = clf.predict_proba(mission_df[ALL_FEATURES].to_numpy())
model_classes = list(clf.classes_)
P = pd.DataFrame(proba, columns=model_classes)
P["time_s"] = mission_df["time_s"]
P["time_min"] = mission_df["time_min"]

# Plot 4: 60-Minute Mission Timeline
fig, ax = plt.subplots(2, 1, figsize=(12, 6.2), sharex=True)

# Top panel: Heart Rate & Core Temp with shaded ground-truth High-Risk zones
l1, = ax[0].plot(mission_df["time_min"], mission_df["heart_rate"], color="#1f77b4", lw=1.6, label="Heart Rate (bpm)")
ax[0].set_ylabel("Heart Rate (bpm)", color="#1f77b4")
ax0_r = ax[0].twinx()
l2, = ax0_r.plot(mission_df["time_min"], mission_df["core_temp"], color="#d62728", lw=1.6, linestyle="--", label="Core Temp (°C)")
ax0_r.set_ylabel("Core Temp (°C)", color="#d62728")

for i, (a, b) in enumerate(truth_episodes):
    patch = ax[0].axvspan(a / 60.0, b / 60.0, color="red", alpha=0.18, label="Ground-Truth High Risk" if i == 0 else None)
    if i == 0:
        gt_patch = patch

lines = [l1, l2, gt_patch]
labels = [l.get_label() for l in lines]
ax[0].legend(lines, labels, loc="upper left", fontsize=8.5)
ax[0].set_title("60-Minute Desert/High-Altitude Mission: Vitals & Ground-Truth High-Risk Zones", fontweight="bold")

# Bottom panel: Predicted class probabilities over time
prob_colors = {"Normal": "#2ca02c", "Moderate_Risk": "#ff7f0e", "High_Risk": "#d62728"}
for cls in CLASSES:
    ax[1].plot(P["time_min"], P[cls], label=f"P({cls})", color=prob_colors[cls], lw=1.6)
ax[1].axhline(ALERT_THR, color="black", linestyle=":", lw=1.1, label=f"Alert Threshold ({ALERT_THR})")
ax[1].set_ylabel("Predicted Probability")
ax[1].set_xlabel("Mission Time (minutes)")
ax[1].set_ylim(-0.04, 1.18)
ax[1].legend(ncol=4, loc="upper right", fontsize=8.5)
ax[1].set_title("Predicted Risk Probabilities Over Mission Timeline", fontweight="bold")

plt.tight_layout()
plt.savefig("plot4_mission_timeline.png", dpi=200, bbox_inches="tight")
plt.close()


# --- 7.8 High-Risk Alert Event Detection ---
def detect_high_risk_events(P_df, thr=ALERT_THR, merge_gap_s=MERGE_GAP_S, step_s=STEP_S):
    """Detect High-Risk intervals where P(High_Risk) > thr and merge gaps < merge_gap_s."""
    active = P_df["High_Risk"].to_numpy() > thr
    t_s = P_df["time_s"].to_numpy()
    regions, i = [], 0
    while i < len(active):
        if active[i]:
            j = i
            while j + 1 < len(active) and active[j + 1]:
                j += 1
            regions.append((float(t_s[i]), float(t_s[j] + step_s)))
            i = j + 1
        else:
            i += 1

    merged = []
    for a, b in regions:
        if merged and (a - merged[-1][1]) < merge_gap_s:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    return merged


events = detect_high_risk_events(P)
print(f"\nDetected {len(events)} High-Risk alert event(s):")
for idx, (a, b) in enumerate(events, 1):
    print(f"  Event {idx}: {a/60:.2f} min to {b/60:.2f} min (duration {(b-a)/60:.2f} min)")

# Event-level matching (overlap or center within 120 s)
def intervals_match(ev_a, ev_b):
    return max(ev_a[0], ev_b[0]) <= min(ev_a[1], ev_b[1])

tp = sum(any(intervals_match(tr, det) for det in events) for tr in truth_episodes)
fp = sum(not any(intervals_match(tr, det) for tr in truth_episodes) for det in events)
fn = len(truth_episodes) - tp
prec = tp / max(tp + fp, 1)
rec = tp / max(tp + fn, 1)
f1 = 2 * prec * rec / max(prec + rec, 1e-9)
print(f"Event-level TP={tp} FP={fp} FN={fn} | precision={prec:.2f} recall={rec:.2f} F1={f1:.2f}")


# --- 7.9 Mission Health Biomarkers ---
total_hr_minutes = sum((b - a) / 60.0 for a, b in events)
summary_dict = {
    "high_risk_alerts_detected": int(len(events)),
    "total_high_risk_minutes": round(float(total_hr_minutes), 2),
    "peak_heart_rate_bpm": round(float(mission_df["heart_rate"].max()), 2),
    "max_core_temp_c": round(float(mission_df["core_temp"].max()), 2),
    "min_spo2_pct": round(float(mission_df["spo2"].min()), 2),
    "peak_psi": round(float(mission_df["psi"].max()), 2),
}
summary_df = pd.DataFrame(summary_dict, index=["value"]).T
print("\nMission Health Biomarker Summary:")
print(summary_df)


# --- 7.10 Visual Report: Zoomed-In First High-Risk Alert Episode ---
if events:
    ev_start, ev_end = events[0]
    pad_s = 120.0
    z_mask = (mission_df["time_s"] >= ev_start - pad_s) & (mission_df["time_s"] <= ev_end + pad_s)
    z_df = mission_df[z_mask]

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.2), sharex=True)
    panels = [
        ("heart_rate", "Heart Rate (bpm)", "#1f77b4", 140.0, "High HR Zone (>140)"),
        ("core_temp", "Core Temperature (°C)", "#d62728", 38.5, "Heat Strain (>38.5 °C)"),
        ("spo2", "Blood Oxygen SpO2 (%)", "#2ca02c", 92.0, "Hypoxia (<92%)"),
        ("psi", "Physiological Strain Index (PSI)", "#9467bd", 7.0, "High Strain (PSI > 7.0)"),
    ]
    for ax, (col, title, col_hex, thresh, thr_lbl) in zip(axes.ravel(), panels):
        ax.plot(z_df["time_min"], z_df[col], color=col_hex, lw=2.0)
        ax.axhline(thresh, color="black", linestyle="--", lw=1.1, label=thr_lbl)
        ax.axvspan(ev_start / 60.0, ev_end / 60.0, color="red", alpha=0.18, label="Detected Alert")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_ylabel(title)
        ax.legend(fontsize=7.5, loc="best")
    axes[1, 0].set_xlabel("Mission Time (minutes)")
    axes[1, 1].set_xlabel("Mission Time (minutes)")
    plt.suptitle("Zoomed-In View: First Detected High-Risk Alert Episode", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig("plot5_first_alert_zoom.png", dpi=200, bbox_inches="tight")
    plt.close()


# --- 7.11 Exporting the Results ---
events_df = pd.DataFrame([
    {
        "event": i + 1,
        "start_s": round(a, 2),
        "end_s": round(b, 2),
        "start_min": round(a / 60.0, 2),
        "end_min": round(b / 60.0, 2),
        "duration_s": round(b - a, 2),
        "duration_min": round((b - a) / 60.0, 2),
    }
    for i, (a, b) in enumerate(events)
])
events_df.to_csv("soldier_risk_events.csv", index=False)
summary_df.to_csv("soldier_health_summary.csv")
joblib.dump(clf, "soldier_health_model.joblib")

print("\nDetected Events Table:")
print(events_df.to_string(index=False))
print("\nSaved: soldier_risk_events.csv, soldier_health_summary.csv, soldier_health_model.joblib")
