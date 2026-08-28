const pptxgen = require("pptxgenjs");

const FIG = "/home/claude/nectar-ds-challenge/outputs/figures";
const NAVY = "1B2A4A";
const ACCENT = "2E86AB";
const GRAY = "6B7280";
const LIGHT = "F4F6F9";

let pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.3 x 7.5

// ---------- Slide 1: Title ----------
let s1 = pres.addSlide();
s1.background = { color: NAVY };
s1.addText("Nectar Intelligent Facilities Platform", {
  x: 0.8, y: 2.3, w: 11.7, h: 1, fontSize: 34, bold: true, color: "FFFFFF", isTextBox: true, margin: 0,
});
s1.addText("Data Scientist Challenge — Submission Summary", {
  x: 0.8, y: 3.15, w: 11.7, h: 0.6, fontSize: 18, color: "9FB3D9", isTextBox: true, margin: 0,
});
s1.addText("EDA · Predictive Maintenance · Energy Forecasting · Anomaly Detection · Asset Connectivity", {
  x: 0.8, y: 4.9, w: 11.7, h: 0.5, fontSize: 13, color: "6C86B5", isTextBox: true, margin: 0,
});
s1.addText("Note: built end-to-end on realistic synthetic data (no dataset was provided with the schema — see README).", {
  x: 0.8, y: 6.6, w: 11.7, h: 0.5, fontSize: 10.5, italic: true, color: "6C86B5", isTextBox: true, margin: 0,
});

// ---------- Slide 2: EDA ----------
let s2 = pres.addSlide();
s2.background = { color: "FFFFFF" };
s2.addText("Task 1 — Exploratory Data Analysis", { x: 0.6, y: 0.4, w: 12, h: 0.6, fontSize: 24, bold: true, color: NAVY, isTextBox: true, margin: 0 });
s2.addImage({ path: `${FIG}/02_temporal_patterns.png`, x: 0.6, y: 1.25, w: 6.1, h: 2.5 });
s2.addImage({ path: `${FIG}/05_pre_fault_degradation.png`, x: 6.9, y: 1.25, w: 5.9, h: 2.5 });
const eda_bullets = [
  { text: "Power peaks ~15:00 on weekdays; weekday avg (~25 kWh) is ~2x weekend avg (~14 kWh)", options: { bullet: true, breakLine: true } },
  { text: "Vibration is the strongest single correlate of fault_flag across all sensor features", options: { bullet: true, breakLine: true } },
  { text: "Faults show a clear ~18-hour degradation ramp (vibration, temp, power) before failure — used directly as PM features", options: { bullet: true } },
];
s2.addText(eda_bullets, { x: 0.6, y: 3.95, w: 12.1, h: 2.7, fontSize: 13.5, color: "2B2B2B", isTextBox: true, margin: 0, paraSpaceAfter: 10 });

// ---------- Slide 3: Predictive Maintenance ----------
let s3 = pres.addSlide();
s3.background = { color: "FFFFFF" };
s3.addText("Task 2 — Predictive Maintenance (XGBoost)", { x: 0.6, y: 0.4, w: 12, h: 0.6, fontSize: 24, bold: true, color: NAVY, isTextBox: true, margin: 0 });
s3.addImage({ path: `${FIG}/08_pm_roc_curve.png`, x: 0.6, y: 1.2, w: 4.6, h: 4.1 });
s3.addImage({ path: `${FIG}/09_pm_feature_importance.png`, x: 5.4, y: 1.2, w: 7.3, h: 4.1 });

const metrics = [
  ["Precision", "0.49"], ["Recall", "0.65"], ["F1 Score", "0.55"], ["ROC-AUC", "0.90"],
];
s3.addTable(
  [
    metrics.map(m => ({ text: m[0], options: { bold: true, color: "FFFFFF", fill: { color: ACCENT }, align: "center", fontSize: 12 } })),
    metrics.map(m => ({ text: m[1], options: { align: "center", fontSize: 13, fill: { color: LIGHT } } })),
  ],
  { x: 0.6, y: 5.55, w: 6.0, h: 0.9, colW: [1.5, 1.5, 1.5, 1.5] }
);
s3.addText("24h-ahead failure prediction using rolling vibration/temperature/power features, time-split validation (no leakage). At 65% recall, ~2 in 3 failures can be caught a day ahead for scheduled maintenance.", {
  x: 6.9, y: 5.55, w: 5.8, h: 1.6, fontSize: 12, color: "2B2B2B", isTextBox: true, margin: 0,
});

// ---------- Slide 4: Forecasting + Anomaly Detection ----------
let s4 = pres.addSlide();
s4.background = { color: "FFFFFF" };
s4.addText("Task 3 & 4 — Energy Forecasting & Anomaly Detection", { x: 0.6, y: 0.4, w: 12, h: 0.6, fontSize: 22, bold: true, color: NAVY, isTextBox: true, margin: 0 });
s4.addImage({ path: `${FIG}/10_energy_forecast.png`, x: 0.6, y: 1.15, w: 6.1, h: 2.6 });
s4.addImage({ path: `${FIG}/12_anomaly_detection.png`, x: 6.9, y: 1.15, w: 5.9, h: 2.6 });
const t34_bullets = [
  { text: "Forecasting: MAE 11.6 kWh, RMSE 17.3 kWh, MAPE 8.1% — 1-week lag is the dominant feature (weekly seasonality)", options: { bullet: true, breakLine: true } },
  { text: "Anomaly detection: Isolation Forest + rolling z-score combined; 100% of known faults were also flagged unsupervised", options: { bullet: true, breakLine: true } },
  { text: "High-confidence anomalies (flagged by both methods) exported for ops triage rather than raw alerts", options: { bullet: true } },
];
s4.addText(t34_bullets, { x: 0.6, y: 4.0, w: 12.1, h: 2.6, fontSize: 13.5, color: "2B2B2B", isTextBox: true, margin: 0, paraSpaceAfter: 10 });

// ---------- Slide 5: Connectivity + Conclusion ----------
let s5 = pres.addSlide();
s5.background = { color: "FFFFFF" };
s5.addText("Task 5 — Asset Connectivity & Failure Propagation", { x: 0.6, y: 0.4, w: 12, h: 0.6, fontSize: 22, bold: true, color: NAVY, isTextBox: true, margin: 0 });
s5.addImage({ path: `${FIG}/15_failure_propagation.png`, x: 0.6, y: 1.15, w: 7.2, h: 5.2 });
const t5_bullets = [
  { text: "Graph built from asset hierarchy + explicit connectivity edges (networkx)", options: { bullet: true, breakLine: true } },
  { text: "A single chiller failure impacts 7 downstream assets — AHUs, sensors, and metering — not just cooling", options: { bullet: true, breakLine: true } },
  { text: "Data quality checks: found 1 orphan asset, 1 duplicate connection — general-purpose validation, not one-off", options: { bullet: true, breakLine: true } },
  { text: "Recommendation: alert on chiller degradation before failure — it silently degrades monitoring coverage too", options: { bullet: true } },
];
s5.addText(t5_bullets, { x: 8.0, y: 1.3, w: 4.7, h: 5.0, fontSize: 13, color: "2B2B2B", isTextBox: true, margin: 0, paraSpaceAfter: 12 });

pres.writeFile({ fileName: "/home/claude/nectar-ds-challenge/reports/Nectar_Challenge_Report.pptx" }).then(() => {
  console.log("Deck written.");
});
