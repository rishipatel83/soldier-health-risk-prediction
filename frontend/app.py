"""Minimal Flask frontend for the Soldier Health Risk Prediction System."""

from pathlib import Path
import os
import joblib
import numpy as np
import pandas as pd
from flask import Flask, abort, jsonify, render_template, request, send_from_directory

BASE_DIR = Path(__file__).resolve().parent.parent
TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"
MODEL_PATH = BASE_DIR / "soldier_health_model.joblib"
SUMMARY_PATH = BASE_DIR / "soldier_health_summary.csv"
EVENTS_PATH = BASE_DIR / "soldier_risk_events.csv"

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Trained model not found at {MODEL_PATH}. Run 'python main.py' from the project root first."
    )

clf = joblib.load(MODEL_PATH)

app = Flask(__name__, template_folder=str(TEMPLATE_DIR))

# Curated reference scenarios across all 3 risk levels (for quick testing & viva demo)
REFERENCE_SAMPLES = [
    {
        "name": "Steady Patrol",
        "tag": "Normal",
        "source": "Baseline Reference",
        "note": "Healthy resting/steady patrol vitals in mild weather.",
        "readings": {
            "heart_rate": 76, "spo2": 98, "resp_rate": 15,
            "core_temp": 36.9, "ambient_temp": 25, "humidity": 45, "altitude_m": 400,
        },
    },
    {
        "name": "BIDMC Patient Sample",
        "tag": "Normal",
        "source": "Real BIDMC Vitals",
        "note": "Real hospital vital pattern paired with mild patrol context.",
        "readings": {
            "heart_rate": 86, "spo2": 97, "resp_rate": 18,
            "core_temp": 37.1, "ambient_temp": 27, "humidity": 50, "altitude_m": 650,
        },
    },
    {
        "name": "Early Heat Fatigue",
        "tag": "Moderate_Risk",
        "source": "Field Stress Reference",
        "note": "Elevated heart rate and core temp during afternoon march.",
        "readings": {
            "heart_rate": 122, "spo2": 93, "resp_rate": 24,
            "core_temp": 38.1, "ambient_temp": 36, "humidity": 62, "altitude_m": 2100,
        },
    },
    {
        "name": "Moderate Altitude Strain",
        "tag": "Moderate_Risk",
        "source": "Field Stress Reference",
        "note": "Mild oxygen drop and faster breathing at 2,900 m elevation.",
        "readings": {
            "heart_rate": 115, "spo2": 91, "resp_rate": 25,
            "core_temp": 37.8, "ambient_temp": 29, "humidity": 40, "altitude_m": 2900,
        },
    },
    {
        "name": "Desert Heat Exhaustion",
        "tag": "High_Risk",
        "source": "Emergency Reference",
        "note": "Severe hyperthermia (39.5 °C), tachycardia, and oxygen drop in desert heat.",
        "readings": {
            "heart_rate": 164, "spo2": 88, "resp_rate": 33,
            "core_temp": 39.5, "ambient_temp": 45, "humidity": 70, "altitude_m": 2200,
        },
    },
    {
        "name": "High-Altitude Hypoxia",
        "tag": "High_Risk",
        "source": "Emergency Reference",
        "note": "Critical SpO2 drop (<88%) paired with high cardiovascular strain.",
        "readings": {
            "heart_rate": 155, "spo2": 85, "resp_rate": 34,
            "core_temp": 38.9, "ambient_temp": 38, "humidity": 55, "altitude_m": 4100,
        },
    },
]


def compute_derived(values):
    """Compute PSI (Moran et al., 1998) and heat_stress matching main.py."""
    hr = float(values["heart_rate"])
    core = float(values["core_temp"])
    amb = float(values["ambient_temp"])
    hum = float(values["humidity"])

    psi = float(np.clip(5.0 * ((core - 37.0) / (39.5 - 37.0)) + 5.0 * ((hr - 70.0) / (180.0 - 70.0)), 0.0, 10.0))
    heat_stress = float(amb + 0.1 * hum)
    return round(psi, 2), round(heat_stress, 2)


def summarize_readings(values, psi):
    """Return short factual vital-sign flags so users understand what drives the prediction."""
    notes = []
    hr = float(values["heart_rate"])
    spo2 = float(values["spo2"])
    core = float(values["core_temp"])
    resp = float(values["resp_rate"])
    alt = float(values["altitude_m"])

    if core >= 38.8:
        notes.append(f"Core temperature elevated ({core:.1f} °C, hyperthermia zone)")
    elif core >= 37.8:
        notes.append(f"Core temperature mildly elevated ({core:.1f} °C)")

    if spo2 < 90.0:
        notes.append(f"Blood oxygen critically low ({spo2:.1f}%, hypoxia risk)")
    elif spo2 < 95.0:
        notes.append(f"Blood oxygen slightly reduced ({spo2:.1f}%)")

    if hr >= 145:
        notes.append(f"Heart rate in high strain range ({hr:.0f} bpm)")
    elif hr >= 105:
        notes.append(f"Heart rate elevated for exertion ({hr:.0f} bpm)")

    if resp >= 28:
        notes.append(f"Respiratory rate rapid ({resp:.0f} breaths/min)")

    if psi >= 7.0:
        notes.append(f"PSI at {psi:.2f}/10 (high physiological strain)")
    elif psi >= 3.5:
        notes.append(f"PSI at {psi:.2f}/10 (moderate physiological strain)")

    if alt >= 3000:
        notes.append(f"High-altitude exposure ({alt:.0f} m)")

    if not notes:
        notes.append("All vital signs and strain index are within baseline patrol limits.")
    return notes


def load_mission_overview():
    """Read exported mission biomarkers and detected alert events if available."""
    summary = {}
    events = []
    if SUMMARY_PATH.exists():
        s_df = pd.read_csv(SUMMARY_PATH, index_col=0)
        summary = {str(k): round(float(v), 2) for k, v in s_df["value"].items()}
    if EVENTS_PATH.exists():
        e_df = pd.read_csv(EVENTS_PATH)
        events = e_df.to_dict(orient="records")
    return summary, events


@app.route("/")
def index():
    summary, events = load_mission_overview()
    return render_template(
        "index.html",
        samples=REFERENCE_SAMPLES,
        summary=summary,
        events=events,
    )


ALLOWED_PLOTS = {
    "plot1_feature_distributions.png",
    "plot2_confusion_matrix.png",
    "plot3_feature_importance.png",
    "plot4_mission_timeline.png",
    "plot5_first_alert_zoom.png",
}


@app.route("/plots/<path:filename>")
def serve_plot(filename):
    if filename not in ALLOWED_PLOTS or not (BASE_DIR / filename).exists():
        abort(404)
    return send_from_directory(str(BASE_DIR), filename)


@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True) or {}
    required = ["heart_rate", "spo2", "resp_rate", "core_temp", "ambient_temp", "humidity", "altitude_m"]
    try:
        vals = {k: float(data[k]) for k in required}
    except (KeyError, TypeError, ValueError) as exc:
        return jsonify({"error": f"Invalid input: {exc}"}), 400

    psi, heat_stress = compute_derived(vals)
    X = np.array([[
        vals["heart_rate"],
        vals["spo2"],
        vals["resp_rate"],
        vals["core_temp"],
        vals["ambient_temp"],
        vals["humidity"],
        vals["altitude_m"],
        psi,
        heat_stress,
    ]])

    probs = clf.predict_proba(X)[0]
    classes = list(clf.classes_)
    pred_class = classes[int(np.argmax(probs))]
    prob_map = {c: round(float(p), 3) for c, p in zip(classes, probs)}

    return jsonify({
        "prediction": pred_class,
        "probabilities": prob_map,
        "psi": psi,
        "heat_stress": heat_stress,
        "notes": summarize_readings(vals, psi),
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"Starting Soldier Health Risk Frontend at http://127.0.0.1:{port}")
    app.run(host="127.0.0.1", port=port, debug=False)
