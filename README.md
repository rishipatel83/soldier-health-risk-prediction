# 🪖 Soldier Health Risk Prediction System

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Random%20Forest-orange?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Dataset](https://img.shields.io/badge/Dataset-PhysioNet%20BIDMC%20%2B%20Synthetic-green)](https://physionet.org/content/bidmc/1.0.0/)
[![Report](https://img.shields.io/badge/Lab%20Report-18%20Pages%20PDF-red)](ML_Lab_Report_Soldier_Health_Risk_Prediction.pdf)

> **An end-to-end, beginner-friendly Machine Learning pipeline that monitors soldier physiological & environmental telemetry, predicts health risk (`Normal`, `Moderate_Risk`, `High_Risk`), detects emergency episodes over a 60-minute mission, and extracts mission health biomarkers.**

---

## 📌 Table of Contents
- [1. Problem Overview](#-1-problem-overview)
- [2. System Architecture](#-2-system-architecture)
- [3. Hybrid Dataset Strategy](#-3-hybrid-dataset-strategy)
- [4. Features & Preprocessing](#-4-features--preprocessing)
- [5. Model & Verified Results](#-5-model--verified-results)
- [6. Visual Outputs](#-6-visual-outputs)
- [7. Quick Start & Live Demo Commands](#-7-quick-start--live-demo-commands)
- [8. Project Structure](#-8-project-structure)
- [9. Limitations & Disclaimer](#-9-limitations--disclaimer)
- [10. References](#-10-references)

---

## 🎯 1. Problem Overview

Soldiers deployed in **extreme desert heat** or **high-altitude mountain terrain** face life-threatening physiological strain such as **heat exhaustion, heatstroke, severe dehydration, and hypoxia (low blood oxygen)**.

Relying on fixed single-threshold rules (for example, checking heart rate alone) often triggers false alarms or misses dangerous combinations—such as elevated heart rate paired with rising core temperature (`> 38.5 °C`) or falling `SpO2` (`< 90%`).

This system solves that by:
1. Combining **real human vital signs** with **field-stress simulations**.
2. Computing clinically meaningful features (**Physiological Strain Index** and **Heat Stress**).
3. Training an interpretable **Random Forest Classifier** to classify every reading into `Normal`, `Moderate_Risk`, or `High_Risk`.
4. Running continuous **60-minute mission monitoring** to trigger High-Risk alert intervals and summarize mission biomarkers.

---

## 🧭 2. System Architecture

```mermaid
flowchart LR
    A["Real Data: PhysioNet BIDMC (10 Patients, 300 rows)"] --> C["Hybrid Dataset (1500 rows)"]
    B["Synthetic Field Stress Data (1200 rows)"] --> C
    C --> D["Feature Engineering: PSI + Heat Stress (9 features)"]
    D --> E["75/25 Stratified Split"]
    E --> F["Pipeline: StandardScaler + RandomForest (200 trees)"]
    F --> G["Test Evaluation (93.9% Overall | 94.9% BIDMC)"]
    F --> H["Live Single-Reading Demo (predict_soldier_risk)"]
    F --> I["60-Min Mission Log (360 steps) + Moving-Avg Filter"]
    I --> J["High-Risk Alert Detection (P > 0.5, Gap < 60s)"]
    J --> K["Exports: CSVs, .joblib, 5 Plots, 18-Page PDF"]
```

---

## 📊 3. Hybrid Dataset Strategy

Public hospital datasets do not contain soldiers marching in 45 °C desert heat or 4,000 m altitude, while purely synthetic data lacks real human vital variability. Therefore, this project uses a **hybrid dataset (`1500` total rows)**:

| Source | Rows | Classes Covered | Purpose |
| :--- | :---: | :--- | :--- |
| **PhysioNet BIDMC** (`bidmc_01`–`bidmc_10_Numerics.csv`) | `300` (`30` per file) | `Normal` (`164`), `Moderate_Risk` (`136`) | Real human `HR`, `RESP`, and `SpO2` telemetry downloaded automatically via URL (with offline fallback) |
| **Seeded Synthetic Field Data** (`seed=42`) | `1200` (`400` per class) | `Normal` (`400`), `Moderate_Risk` (`400`), `High_Risk` (`400`) | Models extreme desert heat exhaustion, high-altitude hypoxia, sensor noise, and realistic class overlap |
| **Combined Hybrid Dataset** | **`1500`** | `Normal` (`564`), `Moderate_Risk` (`536`), `High_Risk` (`400`) | Tracks `source` (`synthetic` vs `bidmc`) to report real-data accuracy separately |

---

## 🧪 4. Features & Preprocessing

### Input Features (`7 Raw + 2 Engineered = 9 Total`)

| # | Feature | Type | Description |
| :---: | :--- | :--- | :--- |
| 1 | `heart_rate` | Raw | Heart rate in beats per minute (`bpm`) |
| 2 | `spo2` | Raw | Blood oxygen saturation (`%`) |
| 3 | `resp_rate` | Raw | Respiratory rate (`breaths/min`) |
| 4 | `core_temp` | Raw | Body core temperature (`°C`) |
| 5 | `ambient_temp` | Raw | Ambient environmental temperature (`°C`) |
| 6 | `humidity` | Raw | Relative humidity (`%`) |
| 7 | `altitude_m` | Raw | Elevation above sea level (`meters`) |
| 8 | `psi` | **Engineered** | **Physiological Strain Index** (Moran et al., 1998), clipped to `[0, 10]` |
| 9 | `heat_stress` | **Engineered** | Combined thermal load: `ambient_temp + 0.1 * humidity` |

**PSI Formula:**
```text
PSI = 5 * ((core_temp - 37.0) / (39.5 - 37.0)) + 5 * ((heart_rate - 70.0) / (180.0 - 70.0))   [clipped to 0..10]
```

### Signal & Feature Preprocessing
- **Moving-Average Smoothing (`SMOOTH_WIN = 3`)**: A centered 3-step (`30 s`) rolling mean filter removes sudden wearable sensor spikes on continuous mission logs.
- **Standardization (`StandardScaler`)**: Applied inside the `scikit-learn` pipeline so all 9 features are zero-mean, unit-variance scaled without data leakage.

---

## 🏆 5. Model & Verified Results

**Pipeline:** `make_pipeline(StandardScaler(), RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42))`  
**Split:** 75% Train (`1125` rows) / 25% Stratified Test (`375` rows)

### Classification Performance

| Class / Subset | Precision | Recall | F1-score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `Normal` | `0.949` | `0.915` | `0.931` | `141` |
| `Moderate_Risk` | `0.905` | `0.925` | `0.915` | `134` |
| `High_Risk` | `0.971` | `0.990` | `0.980` | `100` |
| **Overall Test Accuracy** | — | — | **`0.939` (93.9%)** | **`375`** |
| **Real BIDMC Test Rows Only** | — | — | **`0.949` (94.9%)** | **`79`** |

### 60-Minute Mission Simulation & Alert Detection (`360` steps, `10 s` interval)
- **Injected Ground-Truth `High_Risk` Episodes:** `12.0–16.0 min`, `30.0–35.0 min`, `47.0–52.0 min`
- **Detected Alert Events (`P(High_Risk) > 0.5`, gaps `< 60 s` merged):**
  - **Event 1:** `13.33 – 15.00 min` (`1.67 min`)
  - **Event 2:** `30.83 – 34.17 min` (`3.33 min`)
  - **Event 3:** `47.83 – 51.50 min` (`3.67 min`)
- **Event-Level Score:** `TP = 3`, `FP = 0`, `FN = 0` → **`Precision = 1.00`, `Recall = 1.00`, `F1 = 1.00`**

### Mission Health Biomarkers (`soldier_health_summary.csv`)

| Biomarker | Measured Value | Meaning |
| :--- | :---: | :--- |
| `high_risk_alerts_detected` | `3` | All 3 injected emergency episodes caught |
| `total_high_risk_minutes` | `8.67 min` | Cumulative duration spent in High-Risk alert state |
| `peak_heart_rate_bpm` | `158.84 bpm` | Peak cardiovascular strain |
| `max_core_temp_c` | `39.47 °C` | Peak core body temperature |
| `min_spo2_pct` | `87.44 %` | Lowest blood oxygen saturation (altitude hypoxia) |
| `peak_psi` | `8.98 / 10` | Peak Physiological Strain Index |

---

## 📈 6. Visual Outputs

<details>
<summary><b>Click to view all 5 generated plots</b></summary>

1. **Feature Distributions Across Classes** (`plot1_feature_distributions.png`)  
   ![Feature Distributions](plot1_feature_distributions.png)

2. **Confusion Matrix on Test Set** (`plot2_confusion_matrix.png`)  
   ![Confusion Matrix](plot2_confusion_matrix.png)

3. **Random Forest Feature Importances** (`plot3_feature_importance.png`)  
   ![Feature Importance](plot3_feature_importance.png)

4. **60-Minute Mission Timeline & Class Probabilities** (`plot4_mission_timeline.png`)  
   ![Mission Timeline](plot4_mission_timeline.png)

5. **Zoomed-In View: First Detected High-Risk Episode** (`plot5_first_alert_zoom.png`)  
   ![First Alert Zoom](plot5_first_alert_zoom.png)

</details>

---

## 🚀 7. Quick Start & Live Demo Commands

### Step 1: Clone & Install Dependencies
```bash
git clone <your-repo-url>
cd "Main Model"
pip install numpy pandas scikit-learn matplotlib seaborn joblib reportlab nbformat nbclient ipykernel
```

### Step 2: Run the Complete ML Pipeline
```bash
python main.py
```
This downloads/caches the 10 PhysioNet BIDMC CSVs in `bidmc_data/`, builds the hybrid dataset, trains & evaluates the Random Forest, runs the 60-minute mission simulation, saves all 5 PNG plots, and exports `soldier_risk_events.csv`, `soldier_health_summary.csv`, and `soldier_health_model.joblib`.

### Step 3: Run the Jupyter Notebook Interactively
- Open `soldier_health_risk.ipynb` in **VS Code**, **Jupyter**, or **Google Colab** and click **Run All**.

### Step 4: Run the Minimal Web Frontend (Interactive Viva & Testing UI)
```bash
pip install flask
python frontend/app.py
```
Then open `http://127.0.0.1:5000` in your browser to tweak any of the 7 sensor readings, load sample rows across `Normal`, `Moderate_Risk`, and `High_Risk`, and inspect live `PSI`, `Heat Stress`, and class probabilities.

### Step 5: Live Single-Soldier Risk Prediction (CLI Demo)
Test any soldier's 7 raw readings directly from the terminal using the saved model:

```bash
python -c "import joblib, numpy as np; clf = joblib.load('soldier_health_model.joblib'); hr, spo2, resp, core, amb, hum, alt = 155, 87, 31, 39.2, 42, 70, 3400; psi = np.clip(5*((core-37)/2.5)+5*((hr-70)/110), 0, 10); hs = amb + 0.1*hum; X = [[hr, spo2, resp, core, amb, hum, alt, psi, hs]]; print('Predicted Risk:', clf.predict(X)[0], '| Probabilities:', dict(zip(clf.classes_, clf.predict_proba(X)[0].round(3))))"
```

Try changing the 7 numbers (`hr, spo2, resp, core, amb, hum, alt`) to test different scenarios:
- **Healthy Patrol:** `76, 98, 15, 36.9, 25, 45, 400` → `Normal`
- **Moderate Strain:** `122, 93, 24, 38.1, 36, 62, 2100` → `Moderate_Risk`
- **Emergency Heatstroke/Hypoxia:** `162, 86, 34, 39.5, 43, 72, 3600` → `High_Risk`

### Step 6: Rebuild Executed Notebook & 18-Page PDF Lab Report
```bash
python build_notebook_and_report.py
```

---

## 📁 8. Project Structure

```text
Main Model/
├── frontend/
│   ├── app.py                                        # Minimal Flask API & web server
│   └── templates/index.html                          # Minimal interactive prediction & reference UI
├── main.py                                           # Complete end-to-end ML & mission simulation script
├── soldier_health_risk.ipynb                         # Executed Jupyter notebook (sections 7.1–7.11)
├── build_notebook_and_report.py                      # Generates executed .ipynb + 2-pass ReportLab PDF
├── ML_Lab_Report_Soldier_Health_Risk_Prediction.pdf  # Final 18-page lab report with INDEX & real outputs
├── soldier_health_model.joblib                       # Saved StandardScaler + RandomForest pipeline
├── soldier_risk_events.csv                           # Detected High-Risk alert timestamps & durations
├── soldier_health_summary.csv                        # 6-biomarker mission health summary
├── bidmc_data/                                       # Cached PhysioNet BIDMC patient Numerics CSVs (01–10)
├── plot1_feature_distributions.png                   # KDE plots across Normal, Moderate_Risk, High_Risk
├── plot2_confusion_matrix.png                        # 3x3 test confusion matrix heatmap
├── plot3_feature_importance.png                      # Gini importance across all 9 features
├── plot4_mission_timeline.png                        # 60-minute vitals & predicted risk probabilities
├── plot5_first_alert_zoom.png                        # Zoomed-in view of first detected High-Risk episode
└── README.md                                         # Project documentation
```

---

## ⚠️ 9. Limitations & Disclaimer

- The `High_Risk` training samples and the 60-minute mission timeline are **synthetically generated**; real field wearables experience motion artifacts and packet dropouts not modeled here.
- PhysioNet BIDMC telemetry comes from ICU patients (not soldiers in deserts/mountains), so baseline environmental context was paired synthetically and only `300` real rows (`10` patients) were sampled.
- The random stratified split can place readings from the same patient in both training and test sets; subject-wise cross-validation is planned as future work.
- **Academic Disclaimer:** This project is strictly for undergraduate Machine Learning education and demonstration—it is **not** a medical or tactical diagnostic device.

---

## 📚 10. References

1. M. A. F. Pimentel et al., *"Toward a Robust Estimation of Respiratory Rate From Pulse Oximeters (BIDMC Dataset),"* IEEE Trans. Biomed. Eng., 2017. [PhysioNet BIDMC](https://physionet.org/content/bidmc/1.0.0/)
2. D. S. Moran, A. Shitzer, & K. B. Pandolf, *"A physiological strain index to evaluate heat stress,"* Am. J. Physiol., 1998.
3. L. Breiman, *"Random Forests,"* Machine Learning, vol. 45, no. 1, pp. 5–32, 2001.
4. F. Pedregosa et al., *"Scikit-learn: Machine Learning in Python,"* JMLR, 2011.
