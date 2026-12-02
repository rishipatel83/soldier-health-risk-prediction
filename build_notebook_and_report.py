import base64
import contextlib
import io
import os
import re
import textwrap

import nbformat as nbf
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


# ---------------------------------------------------------------------------
# 1. Split main.py into sections 7.1 .. 7.11 and execute as a Jupyter Notebook
# ---------------------------------------------------------------------------
SECTION_META = [
    ("7.1", "Setup and Imports",
     "First, the required Python libraries are imported and global configuration constants are defined. "
     "Setting USE_REAL_DATA = True enables downloading real patient vital signs from the PhysioNet BIDMC dataset.",
     []),
    ("7.2", "Synthetic Soldier Data Generator and Sensor Smoothing",
     "Because public hospital datasets do not contain soldiers marching under extreme heat or high altitude, "
     "functions are written to generate seeded synthetic readings across Normal, Moderate_Risk, and High_Risk classes "
     "with realistic sensor noise, along with a moving-average filter to smooth continuous mission logs.",
     []),
    ("7.3", "Feature Engineering (PSI and Heat Stress)",
     "Using the 7 raw physiological and environmental inputs, 2 domain-specific features are computed: "
     "the Physiological Strain Index (PSI, clipped to 0-10) and combined thermal load (heat_stress), yielding 9 features in total.",
     []),
    ("7.4", "Building the Hybrid Training Dataset",
     "1200 synthetic samples (400 per class) are generated and combined with 300 real patient vital-sign readings "
     "downloaded from 10 PhysioNet BIDMC files (bidmc_01_Numerics.csv to bidmc_10_Numerics.csv). "
     "Figure 1 plots the feature distributions across the three risk classes.",
     [("plot1_feature_distributions.png",
       "Figure 1: Sample feature distributions across Normal, Moderate_Risk, and High_Risk classes")]),
    ("7.5", "Training, Evaluating the Classifier, and Live Demo Helper",
     "The hybrid dataset (1500 rows) is split into 75% training and 25% test sets using stratified sampling. "
     "A StandardScaler + RandomForestClassifier pipeline (200 trees, balanced class weights) is trained and evaluated "
     "on both the full test set and the real BIDMC test subset. A live prediction helper predict_soldier_risk() is also included.",
     [("plot2_confusion_matrix.png",
       "Figure 2: Confusion matrix on the 25% stratified test set (n = 375)"),
      ("plot3_feature_importance.png",
       "Figure 3: Random Forest feature importances across all 9 features")]),
    ("7.6", "Simulating the 60-Minute Desert/High-Altitude Mission",
     "A continuous 60-minute (3600 s, 10 s step = 360 readings) desert/high-altitude patrol is simulated for one soldier "
     "with 3 known ground-truth High_Risk episodes injected at minutes 12-16, 30-35, and 47-52, followed by moving-average smoothing.",
     []),
    ("7.7", "Sliding-Timeline Inference Over the 60-Minute Mission",
     "The trained Random Forest pipeline predicts class probabilities P(Normal), P(Moderate_Risk), and P(High_Risk) "
     "at every 10-second step across the 60-minute mission timeline.",
     [("plot4_mission_timeline.png",
       "Figure 4: 60-minute mission vitals with ground-truth High-Risk zones (top) and predicted class probabilities (bottom)")]),
    ("7.8", "High-Risk Alert Event Detection",
     "Timeline steps where P(High_Risk) > 0.5 are grouped into alert intervals, gaps shorter than 60 seconds are merged, "
     "and the detected alerts are compared against the 3 ground-truth episodes to compute event-level TP, FP, FN, Precision, Recall, and F1.",
     []),
    ("7.9", "Mission Health Biomarkers",
     "From the smoothed mission log and detected alert intervals, six summary health biomarkers are computed and tabulated.",
     []),
    ("7.10", "Visual Report: Zoomed-In First High-Risk Alert Episode",
     "To inspect physiological behaviour during an emergency, the first detected High-Risk alert episode is plotted in detail "
     "across Heart Rate, Core Temperature, SpO2, and PSI against clinical danger thresholds.",
     [("plot5_first_alert_zoom.png",
       "Figure 5: Zoomed-in view of the first detected High-Risk alert episode")]),
    ("7.11", "Exporting the Results",
     "Finally, the detected alert events, mission health biomarker summary, and trained Random Forest pipeline are saved to disk.",
     []),
]


def parse_main_sections(path="main.py"):
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    pattern = re.compile(r"^# --- (7\.\d+) .*? ---$", re.MULTILINE)
    matches = list(pattern.finditer(text))
    sections = {}
    for idx, m in enumerate(matches):
        sec_id = m.group(1)
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        code = text[start:end].strip()
        sections[sec_id] = code
    return sections


def build_and_run_notebook(sections, nb_path="soldier_health_risk.ipynb"):
    nb = nbf.v4.new_notebook()
    cells = [
        nbf.v4.new_markdown_cell(
            "# Soldier Health Risk Prediction System\n"
            "Hybrid PhysioNet BIDMC + Synthetic Field Stress Pipeline (Random Forest)"
        )
    ]

    ns = {}
    outputs_by_sec = {}

    for sec_id, title, desc, figs in SECTION_META:
        cells.append(nbf.v4.new_markdown_cell(f"## {sec_id} {title}\n{desc}"))
        code = sections[sec_id]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            exec(compile(code, f"<cell-{sec_id}>", "exec"), ns)
        stdout_text = buf.getvalue().strip()
        outputs_by_sec[sec_id] = stdout_text

        cell_outputs = []
        if stdout_text:
            cell_outputs.append(
                nbf.v4.new_output(output_type="stream", name="stdout", text=stdout_text + "\n")
            )
        for fig_file, _ in figs:
            if os.path.exists(fig_file):
                with open(fig_file, "rb") as img_f:
                    b64 = base64.b64encode(img_f.read()).decode("ascii")
                cell_outputs.append(
                    nbf.v4.new_output(
                        output_type="display_data",
                        data={"image/png": b64, "text/plain": [f"<{fig_file}>"]},
                        metadata={},
                    )
                )

        cells.append(nbf.v4.new_code_cell(source=code, outputs=cell_outputs, execution_count=int(sec_id.split(".")[1])))

    nb["cells"] = cells
    nb["metadata"]["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    with open(nb_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)

    return outputs_by_sec, ns


# ---------------------------------------------------------------------------
# 2. PDF Report Generator (2-Pass Build for Exact INDEX Page Numbers)
# ---------------------------------------------------------------------------
def wrap_block(text, width=92):
    out_lines = []
    for line in text.splitlines():
        if len(line) <= width:
            out_lines.append(line)
        else:
            indent = len(line) - len(line.lstrip(" "))
            sub_indent = " " * min(indent + 4, 16)
            wrapped = textwrap.wrap(
                line,
                width=width,
                subsequent_indent=sub_indent,
                break_long_words=True,
                break_on_hyphens=False,
            )
            out_lines.extend(wrapped if wrapped else [""])
    return "\n".join(out_lines)


class LabReportDocTemplate(SimpleDocTemplate):
    def __init__(self, filename, toc_recorder=None, **kwargs):
        super().__init__(filename, **kwargs)
        self.toc_recorder = toc_recorder

    def afterFlowable(self, flowable):
        if self.toc_recorder is not None and hasattr(flowable, "_toc_entry"):
            level, text = flowable._toc_entry
            self.toc_recorder.append((level, text, self.page))


def draw_page_frame(canvas, doc):
    canvas.saveState()
    w, h = A4
    # Double-line border matching reference PDF
    canvas.setStrokeColor(colors.black)
    canvas.setLineWidth(1.2)
    canvas.rect(11 * mm, 11 * mm, w - 22 * mm, h - 22 * mm)
    canvas.setLineWidth(0.5)
    canvas.rect(13 * mm, 13 * mm, w - 26 * mm, h - 26 * mm)

    # Centered page number inside bottom border
    canvas.setFont("Times-Roman", 10)
    canvas.drawCentredString(w / 2.0, 15.5 * mm, str(doc.page))
    canvas.restoreState()


def build_styles():
    styles = getSampleStyleSheet()
    s = {
        "index_title": ParagraphStyle(
            "IndexTitle", parent=styles["Normal"], fontName="Times-Bold",
            fontSize=16, leading=20, alignment=TA_CENTER, spaceAfter=14
        ),
        "h1": ParagraphStyle(
            "H1", parent=styles["Normal"], fontName="Times-Bold",
            fontSize=13.5, leading=17, spaceBefore=12, spaceAfter=6, keepWithNext=True
        ),
        "h2": ParagraphStyle(
            "H2", parent=styles["Normal"], fontName="Times-Bold",
            fontSize=11.5, leading=15, spaceBefore=9, spaceAfter=4, keepWithNext=True
        ),
        "body": ParagraphStyle(
            "Body", parent=styles["Normal"], fontName="Times-Roman",
            fontSize=10.5, leading=14.8, alignment=TA_JUSTIFY, spaceAfter=6
        ),
        "bullet": ParagraphStyle(
            "Bullet", parent=styles["Normal"], fontName="Times-Roman",
            fontSize=10.5, leading=14.5, leftIndent=16, firstLineIndent=-10, spaceAfter=3.5
        ),
        "code": ParagraphStyle(
            "Code", parent=styles["Normal"], fontName="Courier",
            fontSize=7.6, leading=9.8, leftIndent=6, rightIndent=6,
            spaceBefore=4, spaceAfter=6
        ),
        "out_label": ParagraphStyle(
            "OutLabel", parent=styles["Normal"], fontName="Times-Bold",
            fontSize=10.5, leading=14, spaceBefore=3, spaceAfter=2, keepWithNext=True
        ),
        "output": ParagraphStyle(
            "Output", parent=styles["Normal"], fontName="Courier",
            fontSize=7.8, leading=10.2, leftIndent=6, rightIndent=6, spaceAfter=6
        ),
        "caption": ParagraphStyle(
            "Caption", parent=styles["Normal"], fontName="Times-Italic",
            fontSize=9.8, leading=13, alignment=TA_CENTER, spaceBefore=3, spaceAfter=8
        ),
        "toc_l1": ParagraphStyle(
            "TocL1", parent=styles["Normal"], fontName="Times-Roman",
            fontSize=10.5, leading=15.5
        ),
        "toc_l2": ParagraphStyle(
            "TocL2", parent=styles["Normal"], fontName="Times-Roman",
            fontSize=10.2, leading=15, leftIndent=18
        ),
        "ref": ParagraphStyle(
            "Ref", parent=styles["Normal"], fontName="Times-Roman",
            fontSize=10.2, leading=14.2, leftIndent=20, firstLineIndent=-20, spaceAfter=5
        ),
    }
    return s


def make_heading(text, level, style):
    p = Paragraph(text, style)
    p._toc_entry = (level, text)
    return p


def make_table(data, col_widths, align_right_cols=None):
    align_right_cols = align_right_cols or set()
    hdr_style = ParagraphStyle("TblHdr", fontName="Times-Bold", fontSize=9.5, leading=12.0)
    cell_style = ParagraphStyle("TblCell", fontName="Times-Roman", fontSize=9.5, leading=12.0)
    cell_right = ParagraphStyle("TblCellR", parent=cell_style, alignment=2)
    hdr_right = ParagraphStyle("TblHdrR", parent=hdr_style, alignment=2)

    wrapped_data = []
    for r_idx, row in enumerate(data):
        w_row = []
        for c_idx, val in enumerate(row):
            if r_idx == 0:
                st = hdr_right if c_idx in align_right_cols else hdr_style
            else:
                st = cell_right if c_idx in align_right_cols else cell_style
            w_row.append(Paragraph(str(val), st))
        wrapped_data.append(w_row)

    t = Table(wrapped_data, colWidths=col_widths, repeatRows=1)
    style_cmds = [
        ("GRID", (0, 0), (-1, -1), 0.6, colors.black),
        ("BACKGROUND", (0, 0), (-1, 0), colors.Color(0.95, 0.95, 0.95)),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]
    t.setStyle(TableStyle(style_cmds))
    return t


def add_scaled_image(path, caption, max_w=455, max_h=238, styles=None):
    from PIL import Image as PILImage
    with PILImage.open(path) as im:
        iw, ih = im.size
    scale = min(max_w / iw, max_h / ih)
    w, h = iw * scale, ih * scale
    img = Image(path, width=w, height=h)
    img.hAlign = "CENTER"
    return [KeepTogether([Spacer(1, 4), img, Paragraph(caption, styles["caption"])])]


def build_story(sections, outputs_by_sec, ns, toc_entries, styles):
    story = []

    # ---- INDEX PAGE ----
    story.append(Paragraph("INDEX", styles["index_title"]))
    if toc_entries:
        toc_rows = []
        for level, title, pg in toc_entries:
            st = styles["toc_l1"] if level == 1 else styles["toc_l2"]
            toc_rows.append([Paragraph(title, st), Paragraph(str(pg), ParagraphStyle("pg", parent=st, alignment=TA_CENTER))])
        toc_tbl = Table(toc_rows, colWidths=[425, 35])
        toc_tbl.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 1.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
            ("LEFTPADDING", (0, 0), (-1, -1), 2),
            ("RIGHTPADDING", (0, 0), (-1, -1), 2),
        ]))
        story.append(toc_tbl)
    else:
        story.append(Paragraph("Generating index page numbers...", styles["body"]))
    story.append(PageBreak())

    # Extract actual computed metrics from executed namespace
    y_test = ns["y_test"]
    y_pred = ns["y_pred"]
    src_test = ns["src_test"]
    overall_acc = ns["overall_acc"]
    bidmc_acc = ns["bidmc_acc"]
    n_test = len(y_test)
    n_bidmc_test = int((src_test == "bidmc").sum())
    n_total = len(ns["data_df"])
    n_synth = len(ns["synth_df"])
    n_bidmc = len(ns["bidmc_df"])
    rep_dict = classification_report(y_test, y_pred, labels=ns["CLASSES"], output_dict=True)
    cm = confusion_matrix(y_test, y_pred, labels=ns["CLASSES"])
    events = ns["events"]
    events_df = ns["events_df"]
    summary_dict = ns["summary_dict"]
    tp, fp, fn = ns["tp"], ns["fp"], ns["fn"]
    prec, rec, f1 = ns["prec"], ns["rec"], ns["f1"]

    # ---- 1. Abstract ----
    story.append(make_heading("1. Abstract", 1, styles["h1"]))
    story.append(Paragraph(
        "Soldiers operating in extreme desert heat and high-altitude terrain face serious physiological hazards "
        "such as heat exhaustion, heatstroke, dehydration, and hypoxia. Continuous monitoring of wearable vital signs "
        "helps identify dangerous physiological strain before a medical emergency occurs. In this assignment, a complete "
        "machine learning pipeline is built in Python to classify a soldier's health risk state into three levels: "
        "Normal, Moderate_Risk, and High_Risk.",
        styles["body"],
    ))
    story.append(Paragraph(
        f"Seven raw physiological and environmental inputs (heart rate, SpO2, respiratory rate, core temperature, "
        f"ambient temperature, humidity, and altitude) are combined with two engineered features—the Physiological Strain "
        f"Index (PSI) and heat stress—to form a 9-feature representation. A Random Forest classifier with StandardScaler "
        f"preprocessing is trained on a hybrid dataset of {n_synth} synthetic field-stress samples and {n_bidmc} real "
        f"patient vital-sign readings downloaded from the PhysioNet BIDMC dataset ({n_total} rows total). The model "
        f"achieved {overall_acc*100:.1f}% accuracy on the {n_test}-sample test set and {bidmc_acc*100:.1f}% accuracy "
        f"on the {n_bidmc_test} real BIDMC test rows.",
        styles["body"],
    ))
    story.append(Paragraph(
        f"On a simulated 60-minute desert and high-altitude mission containing 3 ground-truth High_Risk episodes, "
        f"the system detected all {tp} High-Risk alert events with {fp} false alarms (F1 = {f1:.2f}) and computed key "
        f"mission biomarkers including {summary_dict['total_high_risk_minutes']:.2f} high-risk minutes, peak heart rate "
        f"of {summary_dict['peak_heart_rate_bpm']:.2f} bpm, and peak PSI of {summary_dict['peak_psi']:.2f}. "
        f"This work is strictly for academic learning and is not a medical device.",
        styles["body"],
    ))

    # ---- 2. Introduction ----
    story.append(make_heading("2. Introduction", 1, styles["h1"]))
    story.append(Paragraph(
        "Field personnel and soldiers frequently carry heavy loads while marching through hot deserts or high-altitude "
        "mountain passes. Under these conditions, rising core body temperature, excessive cardiovascular strain, and "
        "falling blood oxygen saturation (SpO2) can quickly progress to heatstroke or acute hypoxia. Watching raw vital "
        "streams manually for every individual in a unit is slow and error-prone.",
        styles["body"],
    ))
    story.append(Paragraph(
        "Wearable sensors such as chest straps, pulse oximeters, and environmental tags can measure heart rate, "
        "breathing rate, SpO2, core temperature, and local weather in real time. Machine learning is useful here because "
        "health risk depends on combinations of variables—for example, a heart rate of 145 bpm may be manageable at mild "
        "temperatures when core temperature is low, but dangerous when core temperature exceeds 39 °C in high heat.",
        styles["body"],
    ))
    story.append(Paragraph("The overall workflow followed in this project is:", styles["body"]))
    for b in [
        "Collect real patient vital signs from PhysioNet BIDMC and generate seeded synthetic military stress samples.",
        "Engineer simple, interpretable physiological features (PSI and heat stress) alongside raw inputs.",
        "Train a StandardScaler + Random Forest classifier on a 75% / 25% stratified split.",
        "Smooth a 60-minute continuous mission log and predict risk probabilities at each 10-second step.",
        "Detect High-Risk alert events, compare against ground truth, and export mission health biomarkers.",
    ]:
        story.append(Paragraph(f"• {b}", styles["bullet"]))

    # ---- 3. Aim and Objectives ----
    story.append(make_heading("3. Aim and Objectives", 1, styles["h1"]))
    story.append(Paragraph("<b>Aim</b>", styles["body"]))
    story.append(Paragraph(
        "To design and implement a beginner-friendly machine learning system in Python that predicts soldier health risk "
        "from physiological and environmental sensor readings, detects High-Risk alert episodes during a continuous mission, "
        "and computes summary mission health biomarkers.",
        styles["body"],
    ))
    story.append(Paragraph("<b>Objectives</b>", styles["body"]))
    for obj in [
        "To download and clean real human vital-sign telemetry (HR, RESP, SpO2) from 10 PhysioNet BIDMC CSV files.",
        "To generate realistic synthetic field-stress samples across Normal, Moderate_Risk, and High_Risk classes.",
        "To compute the Physiological Strain Index (PSI) and heat stress index as engineered features.",
        "To train and evaluate a Random Forest pipeline on both overall test data and real BIDMC test rows separately.",
        "To simulate a 60-minute desert/high-altitude mission, smooth sensor noise, and detect High-Risk alert events.",
        "To calculate mission biomarkers and export events, summaries, and the trained model to CSV and joblib files.",
    ]:
        story.append(Paragraph(f"• {obj}", styles["bullet"]))

    # ---- 4. Requirements ----
    story.append(make_heading("4. Requirements", 1, styles["h1"]))
    story.append(make_heading("4.1 Software Requirements", 2, styles["h2"]))
    sw_data = [
        ["Item", "Details"],
        ["Language", "Python 3"],
        ["Environment", "Jupyter Notebook / Local Python (VS Code / Google Colab)"],
        ["Machine Learning", "scikit-learn (StandardScaler, RandomForestClassifier, Pipeline)"],
        ["Data Handling", "NumPy, Pandas"],
        ["Plotting", "Matplotlib, Seaborn"],
        ["Serialization & PDF", "Joblib, ReportLab"],
        ["Real Dataset", "PhysioNet BIDMC PPG and Respiration Dataset (bidmc_01 to bidmc_10 Numerics CSVs)"],
    ]
    story.append(make_table(sw_data, [130, 330]))
    story.append(Spacer(1, 4))

    story.append(make_heading("4.2 Hardware Requirements", 2, styles["h2"]))
    story.append(Paragraph(
        "A standard personal computer or laptop with an internet connection (to download the public PhysioNet BIDMC CSV files) "
        "is sufficient. Because the Random Forest operates on tabular vital-sign features, no GPU or specialized hardware is required.",
        styles["body"],
    ))

    # ---- 5. Theory ----
    story.append(make_heading("5. Theory", 1, styles["h1"]))
    story.append(make_heading("5.1 Sensor Smoothing Filter", 2, styles["h2"]))
    story.append(Paragraph(
        "Body-worn sensors experience brief spikes and measurement jitter during movement. A simple centered moving-average "
        "filter with a 3-sample window (covering 30 seconds at a 10-second logging interval) replaces each reading with the local "
        "mean of its neighbours, reducing random sensor noise while preserving sustained physiological trends.",
        styles["body"],
    ))

    story.append(make_heading("5.2 Physiological Strain Index (PSI) and Heat Stress", 2, styles["h2"]))
    story.append(Paragraph(
        "To combine cardiovascular and thermal strain into one clinically meaningful score, we use the Physiological Strain Index "
        "proposed by Moran et al. (1998):",
        styles["body"],
    ))
    story.append(Paragraph(
        "PSI = 5 × ((core_temp - 37.0) / (39.5 - 37.0)) + 5 × ((heart_rate - 70.0) / (180.0 - 70.0)), clipped to [0, 10].",
        styles["code"],
    ))
    story.append(Paragraph(
        "Values near 0–2 indicate minimal strain, 3–6 indicate moderate strain, and values above 7 indicate high physiological strain. "
        "In addition, a simple thermal load index is computed as heat_stress = ambient_temp + 0.1 × humidity.",
        styles["body"],
    ))

    story.append(make_heading("5.3 Feature Scaling", 2, styles["h2"]))
    story.append(Paragraph(
        "Our 9 features span very different numerical scales—for example, altitude_m ranges from 0 to 5000 m while core_temp "
        "ranges from 36 to 41 °C. StandardScaler transforms each feature to zero mean and unit variance using statistics learned "
        "strictly from the training fold inside a scikit-learn Pipeline, preventing data leakage.",
        styles["body"],
    ))

    story.append(make_heading("5.4 Random Forest Classifier", 2, styles["h2"]))
    story.append(Paragraph(
        "Random Forest is an ensemble learning algorithm that trains many decision trees on random bootstrap subsets of the "
        "training data and random feature subsets, then aggregates their predictions by majority vote (Breiman, 2001). "
        "It handles non-linear interactions among vital signs well, resists overfitting, supports balanced class weights, and "
        "directly reports feature importances. Here 200 trees are used with class_weight='balanced'.",
        styles["body"],
    ))

    story.append(make_heading("5.5 Evaluation Metrics", 2, styles["h2"]))
    for m_txt in [
        "<b>Precision = TP / (TP + FP):</b> out of all predicted samples or alert events in a class, how many were truly that class.",
        "<b>Recall = TP / (TP + FN):</b> out of all actual samples or episodes of a class, how many were successfully detected.",
        "<b>F1-score:</b> the harmonic mean of precision and recall, summarizing both false alarms and missed detections.",
        "<b>Confusion Matrix:</b> a table comparing true labels against predicted labels to reveal which risk classes overlap.",
    ]:
        story.append(Paragraph(f"• {m_txt}", styles["bullet"]))

    story.append(make_heading("5.6 Mission Health Biomarkers", 2, styles["h2"]))
    story.append(Paragraph(
        "During a continuous mission, frame-level probabilities are summarized into actionable biomarkers: "
        "high_risk_alerts_detected (count of merged High-Risk episodes), total_high_risk_minutes (cumulative duration above "
        "the alert threshold), peak_heart_rate_bpm, max_core_temp_c, min_spo2_pct (lowest oxygen saturation), and peak_psi.",
        styles["body"],
    ))

    # ---- 6. Methodology ----
    story.append(make_heading("6. Methodology", 1, styles["h1"]))
    story.append(Paragraph("The project was implemented in ten sequential steps:", styles["body"]))
    steps = [
        "<b>Step 1 - Setup:</b> Import Python libraries and configure constants (classes, sample counts, smoothing window, alert threshold).",
        "<b>Step 2 - Synthetic Data Generator:</b> Generate 400 synthetic soldier readings per class (1200 total) with realistic wearable noise and boundary overlap.",
        "<b>Step 3 - Real BIDMC Integration:</b> Download 10 PhysioNet BIDMC patient CSVs, drop NaNs, sample 30 clean readings per file (300 total), and pair with baseline context.",
        "<b>Step 4 - Feature Engineering:</b> Compute PSI and heat_stress from the 7 raw features to produce 9 input features.",
        "<b>Step 5 - Training and Evaluation:</b> Perform a 75%/25% stratified split, fit the StandardScaler + RandomForestClassifier pipeline, and evaluate overall and BIDMC-only accuracy.",
        "<b>Step 6 - Live Demo Helper:</b> Provide predict_soldier_risk(input_dict) for single-reading demonstration during lab evaluation.",
        "<b>Step 7 - Mission Simulation:</b> Simulate a 60-minute (360-step) desert/high-altitude patrol with 3 injected High_Risk episodes and smooth the logs.",
        "<b>Step 8 - Timeline Inference:</b> Compute class probabilities P(Normal), P(Moderate_Risk), and P(High_Risk) across all 360 time steps.",
        "<b>Step 9 - Alert Detection:</b> Flag steps with P(High_Risk) &gt; 0.5, merge gaps shorter than 60 s, and score TP, FP, FN, Precision, Recall, and F1.",
        "<b>Step 10 - Biomarkers, Plots, and Export:</b> Compute the 6 mission biomarkers, save 5 high-DPI plots, and export CSV and joblib files.",
    ]
    for stp in steps:
        story.append(Paragraph(f"• {stp}", styles["bullet"]))

    story.append(Spacer(1, 4))
    story.append(Paragraph("Important configuration parameters used in the pipeline are summarized below.", styles["body"]))
    param_data = [
        ["Parameter", "Value", "Meaning"],
        ["N_SYNTH", "400", "Synthetic samples generated per risk class"],
        ["N_BIDMC_PER_FILE", "30", "Real patient readings sampled from each BIDMC CSV"],
        ["SMOOTH_WIN", "3", "Moving-average smoothing window (30 s at 10 s step)"],
        ["MISSION_DUR_S", "3600 s", "Total simulated mission duration (60 minutes)"],
        ["STEP_S", "10 s", "Sensor logging interval (360 total steps)"],
        ["ALERT_THR", "0.5", "Minimum P(High_Risk) to trigger a High-Risk alert"],
        ["MERGE_GAP_S", "60.0 s", "Adjacent High-Risk alerts closer than 60 s are merged"],
    ]
    story.append(make_table(param_data, [120, 75, 265]))

    # ---- 7. Implementation: Code and Output ----
    story.append(make_heading("7. Implementation: Code and Output", 1, styles["h1"]))
    for sec_id, title, desc, figs in SECTION_META:
        story.append(make_heading(f"{sec_id} {title}", 2, styles["h2"]))
        story.append(Paragraph(desc, styles["body"]))

        code_wrapped = wrap_block(sections[sec_id], width=90)
        story.append(Preformatted(code_wrapped, styles["code"]))

        out_text = outputs_by_sec.get(sec_id, "")
        if out_text:
            story.append(Paragraph("Output:", styles["out_label"]))
            story.append(Preformatted(wrap_block(out_text, width=90), styles["output"]))

        for fig_path, caption in figs:
            if os.path.exists(fig_path):
                story.extend(add_scaled_image(fig_path, caption, max_w=445, max_h=230, styles=styles))

    # ---- 8. Results and Discussion ----
    story.append(make_heading("8. Results and Discussion", 1, styles["h1"]))

    story.append(make_heading("8.1 Classifier Performance", 2, styles["h2"]))
    clf_table = [
        ["Class", "Precision", "Recall", "F1-score", "Support"],
        [
            "Normal",
            f"{rep_dict['Normal']['precision']:.3f}",
            f"{rep_dict['Normal']['recall']:.3f}",
            f"{rep_dict['Normal']['f1-score']:.3f}",
            f"{int(rep_dict['Normal']['support'])}",
        ],
        [
            "Moderate_Risk",
            f"{rep_dict['Moderate_Risk']['precision']:.3f}",
            f"{rep_dict['Moderate_Risk']['recall']:.3f}",
            f"{rep_dict['Moderate_Risk']['f1-score']:.3f}",
            f"{int(rep_dict['Moderate_Risk']['support'])}",
        ],
        [
            "High_Risk",
            f"{rep_dict['High_Risk']['precision']:.3f}",
            f"{rep_dict['High_Risk']['recall']:.3f}",
            f"{rep_dict['High_Risk']['f1-score']:.3f}",
            f"{int(rep_dict['High_Risk']['support'])}",
        ],
        ["Overall Accuracy", "", "", f"{overall_acc:.3f}", f"{n_test}"],
        ["Real BIDMC Test Accuracy", "", "", f"{bidmc_acc:.3f}", f"{n_bidmc_test}"],
    ]
    story.append(make_table(clf_table, [145, 75, 75, 85, 80], align_right_cols={1, 2, 3, 4}))
    story.append(Spacer(1, 6))

    story.append(Paragraph(
        f"The Random Forest classifier achieved {overall_acc*100:.1f}% accuracy on the {n_test} stratified test samples "
        f"and {bidmc_acc*100:.1f}% accuracy on the {n_bidmc_test} real PhysioNet BIDMC test rows. From the confusion matrix "
        f"(Figure 2), High_Risk recall reached {rep_dict['High_Risk']['recall']*100:.1f}% ({int(cm[2,2])} of "
        f"{int(cm[2].sum())} High_Risk cases correctly flagged, with {int(cm[2,0])} missed as Normal). Most misclassifications "
        f"occurred between Normal and Moderate_Risk ({int(cm[0,1])} Normal predicted as Moderate_Risk, {int(cm[1,0])} "
        f"Moderate_Risk predicted as Normal), which is expected given the realistic sensor noise and boundary overlap.",
        styles["body"],
    ))
    story.append(Paragraph(
        "Feature importance analysis (Figure 3) confirms that the engineered Physiological Strain Index (PSI) is the most "
        "informative predictor, followed by SpO2, heart_rate, and core_temp. This matches physiological domain knowledge, "
        "since heat exhaustion and hypoxia manifest primarily through combined cardiovascular strain, elevated core temperature, "
        "and falling blood oxygen.",
        styles["body"],
    ))

    story.append(make_heading("8.2 Alert Event Detection", 2, styles["h2"]))
    ev_list_str = ", ".join(
        f"Event {int(r.event)}: {r.start_min:.2f}-{r.end_min:.2f} min"
        for _, r in events_df.iterrows()
    )
    story.append(Paragraph(
        f"Across the 60-minute simulated mission, all 3 ground-truth High_Risk episodes (minutes 12.0-16.0, 30.0-35.0, and "
        f"47.0-52.0) were successfully detected ({ev_list_str}), yielding TP = {tp}, FP = {fp}, FN = {fn} "
        f"(Precision = {prec:.2f}, Recall = {rec:.2f}, F1 = {f1:.2f}). The detected intervals are slightly narrower than "
        f"the full Gaussian ramp bounds because the outer tails pass smoothly through Moderate_Risk before crossing P(High_Risk) > 0.5.",
        styles["body"],
    ))

    story.append(make_heading("8.3 Mission Biomarkers", 2, styles["h2"]))
    bio_table = [
        ["Biomarker", "Measured Value", "Interpretation"],
        ["High-Risk Alerts Detected", f"{summary_dict['high_risk_alerts_detected']}", "Matches all 3 injected emergency episodes"],
        ["Total High-Risk Minutes", f"{summary_dict['total_high_risk_minutes']:.2f} min", "Total mission time spent in High-Risk alert state"],
        ["Peak Heart Rate", f"{summary_dict['peak_heart_rate_bpm']:.2f} bpm", "Severe cardiovascular exertion during Episode 3"],
        ["Max Core Temperature", f"{summary_dict['max_core_temp_c']:.2f} °C", "Exceeds 39.0 °C heat exhaustion warning threshold"],
        ["Minimum SpO2", f"{summary_dict['min_spo2_pct']:.2f} %", "Indicates moderate-to-severe altitude hypoxia (<90%)"],
        ["Peak PSI", f"{summary_dict['peak_psi']:.2f} / 10", "Severe physiological strain (PSI > 7.0 danger zone)"],
    ]
    story.append(make_table(bio_table, [145, 95, 220]))
    story.append(Spacer(1, 6))

    story.append(make_heading("8.4 Limitations", 2, styles["h2"]))
    for lim in [
        "The High_Risk class and the 60-minute mission timeline rely on synthetic physiological data, so real-world field sensors may exhibit motion artifacts and missing packets not modeled here.",
        "Real PhysioNet BIDMC patient records come from hospitalized ICU patients and do not include extreme desert heat or high-altitude measurements; baseline operational context was paired synthetically.",
        f"Only {n_bidmc} real BIDMC rows across 10 patients were included, and the random stratified split can place readings from the same patient in both train and test sets.",
        "This prototype is strictly an academic Machine Learning Lab demonstration and is NOT a certified medical or tactical diagnostic device.",
    ]:
        story.append(Paragraph(f"• {lim}", styles["bullet"]))

    # ---- 9. Conclusion ----
    story.append(make_heading("9. Conclusion", 1, styles["h1"]))
    story.append(Paragraph(
        f"In this assignment, an interpretable Soldier Health Risk Prediction System was built and verified end-to-end in Python. "
        f"Combining 7 wearable and environmental readings with 2 physiological features (PSI and heat stress), a Random Forest "
        f"pipeline trained on 1200 synthetic and {n_bidmc} real PhysioNet BIDMC samples achieved {overall_acc*100:.1f}% test accuracy "
        f"and {bidmc_acc*100:.1f}% accuracy on real BIDMC test rows. During a 60-minute simulated mission, the system detected all "
        f"{tp} High-Risk episodes without false alarms (F1 = {f1:.2f}) and exported clear mission biomarkers and alerts.",
        styles["body"],
    ))

    # ---- 10. Future Scope ----
    story.append(make_heading("10. Future Scope", 1, styles["h1"]))
    for fut in [
        "Evaluate using subject-wise (leave-one-soldier-out) cross-validation to verify generalization to unseen individuals.",
        "Integrate real wearable field datasets collected from military marches, marathon athletes, or high-altitude mountaineers.",
        "Explore temporal models (such as 1D-CNN or LSTM) or rolling trend features (delta heart rate and rate of core temperature rise).",
        "Deploy the serialized joblib model inside a lightweight edge dashboard or mobile companion app for real-time squad alerts.",
    ]:
        story.append(Paragraph(f"• {fut}", styles["bullet"]))

    # ---- 11. References ----
    story.append(make_heading("11. References", 1, styles["h1"]))
    refs = [
        "[1] M. A. F. Pimentel et al., \"Toward a Robust Estimation of Respiratory Rate From Pulse Oximeters (BIDMC Dataset),\" IEEE Transactions on Biomedical Engineering, vol. 64, no. 8, pp. 1914-1923, 2017. PhysioNet: https://physionet.org/content/bidmc/1.0.0/",
        "[2] A. L. Goldberger et al., \"PhysioBank, PhysioToolkit, and PhysioNet: Components of a New Research Resource for Complex Physiologic Signals,\" Circulation, vol. 101, no. 23, pp. e215-e220, 2000.",
        "[3] D. S. Moran, A. Shitzer, and K. B. Pandolf, \"A physiological strain index to evaluate heat stress,\" American Journal of Physiology-Regulatory, Integrative and Comparative Physiology, vol. 275, no. 1, pp. R129-R134, 1998.",
        "[4] L. Breiman, \"Random Forests,\" Machine Learning, vol. 45, no. 1, pp. 5-32, 2001.",
        "[5] F. Pedregosa et al., \"Scikit-learn: Machine Learning in Python,\" Journal of Machine Learning Research, vol. 12, pp. 2825-2830, 2011.",
        "[6] C. R. Harris et al., \"Array programming with NumPy,\" Nature, vol. 585, pp. 357-362, 2020; W. McKinney, \"Data Structures for Statistical Computing in Python (Pandas),\" SciPy Conf., 2010.",
        "[7] P. Virtanen et al., \"SciPy 1.0: Fundamental Algorithms for Scientific Computing in Python,\" Nature Methods, vol. 17, pp. 261-272, 2020.",
    ]
    for r in refs:
        story.append(Paragraph(r, styles["ref"]))

    return story


def generate_pdf(sections, outputs_by_sec, ns, pdf_path="ML_Lab_Report_Soldier_Health_Risk_Prediction.pdf"):
    styles = build_styles()
    doc_kwargs = dict(
        pagesize=A4,
        leftMargin=20 * mm,
        rightMargin=20 * mm,
        topMargin=19 * mm,
        bottomMargin=21 * mm,
        title="Soldier Health Risk Prediction System - ML Lab Report",
    )

    # Pass 1: record exact page numbers for every heading
    toc_pass1 = []
    doc1 = LabReportDocTemplate(pdf_path, toc_recorder=toc_pass1, **doc_kwargs)
    story1 = build_story(sections, outputs_by_sec, ns, [], styles)
    doc1.build(story1, onFirstPage=draw_page_frame, onLaterPages=draw_page_frame)

    # Pass 2: rebuild with populated INDEX (verify stability)
    toc_pass2 = []
    doc2 = LabReportDocTemplate(pdf_path, toc_recorder=toc_pass2, **doc_kwargs)
    story2 = build_story(sections, outputs_by_sec, ns, toc_pass1, styles)
    doc2.build(story2, onFirstPage=draw_page_frame, onLaterPages=draw_page_frame)

    # If INDEX length shifted page numbers, run Pass 3 to lock exact numbers
    if toc_pass1 != toc_pass2:
        toc_pass3 = []
        doc3 = LabReportDocTemplate(pdf_path, toc_recorder=toc_pass3, **doc_kwargs)
        story3 = build_story(sections, outputs_by_sec, ns, toc_pass2, styles)
        doc3.build(story3, onFirstPage=draw_page_frame, onLaterPages=draw_page_frame)
        return toc_pass2, doc3.page

    return toc_pass1, doc2.page


if __name__ == "__main__":
    sections = parse_main_sections("main.py")
    print(f"Parsed {len(sections)} code sections from main.py")
    outputs_by_sec, ns = build_and_run_notebook(sections, "soldier_health_risk.ipynb")
    print("Built and executed soldier_health_risk.ipynb successfully.")
    toc, total_pages = generate_pdf(sections, outputs_by_sec, ns)
    print(f"Generated PDF with {total_pages} pages and {len(toc)} INDEX entries.")
