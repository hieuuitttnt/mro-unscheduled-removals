"""Build REPORT.docx and its figures from the results in out/. Run: python make_report.py

Result tables and figures are read from out/. Numbers inside sentences are typed: check them if the results change.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

import prep

ROOT = prep.Path(__file__).parent
OUT = ROOT / "out"
BLUE, GREY, INK, SOFT = "#257de0", "#c9c9c9", "#191919", "#666666"
plt.rcParams.update({"font.family": ["Carlito", "DejaVu Sans"], "font.size": 11, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT,
                     "ytick.color": SOFT, "axes.edgecolor": "#cccccc", "axes.spines.top": False, "axes.spines.right": False})
NAMES = {"air_cycle_machine": "Air cycle machine", "apu_fuel_control": "APU fuel control", "bleed_air_valve": "Bleed air valve",
         "fuel_boost_pump": "Fuel boost pump", "hydraulic_pump": "Hydraulic pump", "inertial_reference_unit": "Inertial reference unit",
         "integrated_drive_generator": "Integrated drive generator", "starter_control_valve": "Starter control valve"}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)


def fig_leadup():
    parts, _, df, part = prep.dataset(0)
    X, d = parts["train"][0], df[part.eq("train")]
    rem = pd.read_parquet(prep.DATA / "removals.parquet")
    left = d.install_id.map(rem[rem.removal_type == "unscheduled"].set_index("install_id").aircraft_fc) - d.aircraft_fc
    b = (left // 10 * 10).where(left.between(0, 299))
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.9))
    for ax, c, t in zip(axes, ["max_abs_shift", "fault_30fc"], ["Largest sensor shift (robust SD)", "Fault messages in the last 30 FC"]):
        m = X[c].groupby(b).mean()
        ax.axvspan(0, 30, color="#efefef", lw=0)
        ax.plot(m.index, m, color=BLUE, lw=2)
        ax.annotate(f"{m.iloc[0]:.1f}", (0, m.iloc[0]), xytext=(-6, 0), textcoords="offset points", ha="right", va="center", color=INK)
        ax.set_title(t, loc="left", fontsize=11.5, color=INK)
        ax.set(xlabel="Flight cycles left before removal", xlim=(295, -5), ylim=(0, None))
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.1f}")
        ax.grid(axis="y", color="#eeeeee", lw=.8); ax.set_axisbelow(True)
    save(fig, "fig1.png")


def bars(name, labels, values, digits, hi=(), line=None, xlabel=""):
    fig, ax = plt.subplots(figsize=(8, 0.36 * len(labels) + 0.9))
    ax.barh(labels, values, height=.58, color=[BLUE if (not hi or l in hi) else GREY for l in labels])
    for i, v in enumerate(values):
        ax.text(v, i, " " + f"{v:.{digits}f}", va="center", color=INK, zorder=3,
                bbox=dict(facecolor="white", edgecolor="none", pad=1) if line else None)
    if line:
        ax.axvline(line, color=INK, lw=1, ls=(0, (4, 3)))
        ax.text(line, -0.72, f"Target {line}%", ha="center", va="bottom", color=INK, fontsize=10)
    ax.invert_yaxis(); ax.set_xlabel(xlabel); ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.set_xlim(0, max(values) * 1.1)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.{0 if line else 1}f}")
    save(fig, name)


def cell_bg(cell, color):
    s = OxmlElement("w:shd")
    for k, v in (("val", "clear"), ("color", "auto"), ("fill", color)):
        s.set(qn(f"w:{k}"), v)
    cell._tc.get_or_add_tcPr().append(s)


def signed(v):
    """+1.3, \u22120.4 or 0.0, never \u22120.0."""
    return "0.0" if abs(v) < 0.05 else f"{v:+.1f}".replace("-", "\u2212")


def results(name):
    """Read a table printed by experiments.py: a setup name followed by seven numbers."""
    cols = ["val", "test", "recall", "alerts", "precision", "scale", "sd"]
    rows = [line.rsplit(None, 7) for line in (OUT / name).read_text(encoding="utf-8").splitlines()[2:] if line.strip()]
    return pd.DataFrame({r[0].strip(): dict(zip(cols, map(float, r[1:]))) for r in rows}).T


def operating_points(t):
    """Per setup: recall mean / min / max, alerts, precision, removals caught and splits that meet the target."""
    out = {}
    for c in [c for c in t if "|" in c]:
        rows = []
        for _, g in t.groupby("seed"):
            pos = g[g.y == 1]
            rows.append((100 * pos[c].mean(), 100 * g[c].mean(), 100 * g.y[g[c]].mean(), 100 * pos.groupby("install_id")[c].max().mean()))
        r = pd.DataFrame(rows, columns=["recall", "alerts", "precision", "removals"])
        out[c] = {**r.mean(), "low": r.recall.min(), "high": r.recall.max(), "ok": int(((r.recall >= 80) & (r.alerts <= 5)).sum()), "n": len(r)}
    return out


def build():
    t = pd.concat(map(pd.read_parquet, sorted(OUT.glob("final_?.parquet"))))
    rec = (100 * t[t.y == 1].groupby("component_type")["LogReg|0.04"].mean()).sort_values(ascending=False)
    bal, feat, ops = results("balance.txt"), results("features.txt"), operating_points(t)
    comp = pd.concat(map(pd.read_csv, sorted(OUT.glob("compare_?.csv")))).groupby("setup").mean()
    fig_leadup()
    sets = {"sensors + faults + context (48)": "Sensors + faults + context (48)", "sensors + faults (27)": "Sensors + faults (27)",
            "ALL (60)": "All features (60)", "all sensor features (20)": "Sensors only (20)", "faults only (7)": "Faults only (7)",
            "usage + context only (29)": "Usage + context only (29)"}
    bars("fig2.png", list(sets.values()), feat.val[list(sets)].tolist(), 3, hi=("Sensors + faults (27)",), xlabel="PR-AUC on validation (number of features in brackets)")
    bars("fig3.png", [NAMES[i] for i in rec.index], rec.tolist(), 1, line=80, xlabel="Recall on test (%)")

    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(2.3)
    sec.top_margin = sec.bottom_margin = Cm(2.2)
    for name, size, before, after in (("Normal", 11, 0, 7), ("Title", 21, 0, 4), ("Heading 1", 15, 16, 5), ("Heading 2", 12, 10, 3), ("List Bullet", 11, 0, 3), ("Caption", 10, 2, 10)):
        s = doc.styles[name]
        s.font.name, s.font.size = "Calibri", Pt(size)
        fonts = s.element.get_or_add_rPr().get_or_add_rFonts()
        for a in list(fonts.attrib):
            if a.endswith("Theme"):
                del fonts.attrib[a]
        for a in ("ascii", "hAnsi", "eastAsia", "cs"):
            fonts.set(qn(f"w:{a}"), "Calibri")
        s.font.color.rgb = RGBColor(0x19, 0x19, 0x19) if name != "Caption" else RGBColor(0x66, 0x66, 0x66)
        s.font.bold, s.font.italic = name.startswith(("Heading", "Title")), False
        s.paragraph_format.space_before, s.paragraph_format.space_after = Pt(before), Pt(after)
        s.paragraph_format.keep_with_next = name.startswith("Heading")
    border = doc.styles["Title"].element.pPr.find(qn("w:pBdr"))
    if border is not None:
        doc.styles["Title"].element.pPr.remove(border)

    def rich(p, text):
        for i, bit in enumerate(text.split("**")):
            p.add_run(bit).bold = True if i % 2 else None
        return p

    P = lambda text, style=None: rich(doc.add_paragraph(style=style), text)
    B = lambda *items: [P(i, "List Bullet") for i in items]
    H = lambda text, level=1: doc.add_heading(text, level)

    def T(head, rows, widths, bold_row=None):
        tb = doc.add_table(rows=0, cols=len(head), style="Table Grid")
        tb.autofit = False
        for r, row in enumerate([head, *rows]):
            cells = tb.add_row().cells
            for c, (cell, text) in enumerate(zip(cells, row)):
                cell.width = Cm(widths[c])
                p = rich(cell.paragraphs[0], text)
                p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(2.5)
                p.paragraph_format.keep_with_next = r < len(rows)
                numeric = c > 0 and all(x[c].lstrip("*+\u2212")[:1].isdigit() for x in rows)
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if numeric else WD_ALIGN_PARAGRAPH.LEFT
                for run in p.runs:
                    run.font.size = Pt(10)
                    if r == 0 or r - 1 == bold_row:
                        run.bold = True
                if r == 0:
                    cell_bg(cell, "EFEFEF")
        for i, w in enumerate(widths):
            tb.columns[i].width = Cm(w)
        trp = tb.rows[0]._tr.get_or_add_trPr(); trp.append(OxmlElement("w:tblHeader"))
        for row in tb.rows:
            row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        b = tb._tbl.tblPr.find(qn("w:tblBorders"))
        b = OxmlElement("w:tblBorders") if b is None else b
        for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
            e = OxmlElement(f"w:{side}")
            for k, v in (("val", "single"), ("sz", "4"), ("space", "0"), ("color", "CCCCCC")):
                e.set(qn(f"w:{k}"), v)
            b.append(e)
        tb._tbl.tblPr.append(b)
        doc.add_paragraph().paragraph_format.space_after = Pt(2)

    def F(name, caption, alt):
        p = doc.add_paragraph(); p.paragraph_format.keep_with_next = True; p.paragraph_format.space_after = Pt(0)
        p.add_run().add_picture(str(OUT / name), width=Cm(16.2))
        p._p.xpath(".//wp:docPr")[0].set("descr", alt)
        P(caption, "Caption")
    doc.core_properties.title = "Predicting unscheduled component removals within 30 flight cycles"
    doc.core_properties.author = ""
    doc.add_paragraph("Predicting unscheduled component removals within 30 flight cycles", "Title")
    P("Data analysis and model selection report · 28 December 2026", "Caption")

    P("**The recommended model catches 84.8% of the snapshots taken in the last 30 flight cycles before an unscheduled removal, while raising 4.5 alerts per 100 component snapshots.** "
      "The target was at least 80% recall with no more than 5 alerts. These are averages over six different aircraft splits, and all six met the target.")
    B("**Model:** logistic regression on 27 features built from sensors and fault messages. XGBoost performs almost the same and is kept as the challenger.",
      "**Class balance:** no resampling is needed. Keep the natural rate of about 2% positives and set the alert threshold instead.",
      "**Main limitation:** the data is fully simulated. The results show that the method works, not how it would perform on a real fleet.")

    H("1. Problem and data")
    P("Every 10 flight cycles (FC), each installed component gets one row of data, called a snapshot. The model answers one question: will this component be removed unexpectedly within the next 30 FC? "
      "The data covers 120 aircraft and 8 component types over 2024 and 2025.")
    T(["Table", "Rows", "Content"],
      [["snapshots", "573,497", "Component condition every 10 FC, with the label"], ["removals", "4,140", "Removal events: 4,053 unscheduled and 87 scheduled"],
       ["aircraft", "120", "Aircraft type, age and operating region"]], [3.2, 2.6, 10.6])
    P("Main fields in the snapshots table:")
    T(["Group", "Main fields", "Role"],
      [["Identifiers", "aircraft_id, component_sn, install_id, position", "Splitting and joining only"],
       ["Sensors", "vibration_ips, temperature, pressure_psi, current_a", "Physical signs of wear"],
       ["Events", "fault_count, fault_code, fault_severity, pilot_report_count", "System faults and pilot reports"],
       ["Usage and history", "cycles_since_install, cycles_since_new, prior_unscheduled_removals, last_shop_finding", "Age and repair history"],
       ["Context", "component_type, vendor, aircraft_type, operator_region, oat_c", "Operating conditions"],
       ["Target", "label", "1 if an unscheduled removal follows within 30 FC"]], [3.2, 8.2, 5.0])

    H("How the data was simulated", 2)
    P("The brief refers to historical data, but no dataset was attached, so the data was generated by a simulation script. "
      "It contains no real aircraft, operator or vendor data, and no rate was fitted to a real fleet. The simulation works in six steps:")
    T(["Step", "What is simulated", "Main settings"],
      [["1. Fleet", "Aircraft with a type, a home region and a fixed set of monitored positions", "120 aircraft, 4 types, 3 climate regions, 14 positions each"],
       ["2. Component life", "Each installed component gets a time to failure drawn from a Weibull distribution", "Depends on component type, vendor, climate and number of earlier repairs"],
       ["3. Degradation", "A hidden wear variable grows before failure. It shifts the sensor readings and makes fault messages more frequent", "Starts about 130 FC before failure. 12% of failures give no warning. Some units degrade, then recover after on-wing work"],
       ["4. Removal and repair", "The component is removed, given a shop finding and replaced. A repaired unit can return on another aircraft", "4,053 unscheduled and 87 scheduled removals"],
       ["5. Snapshots and label", "The state of each component is recorded at a fixed interval. The label comes from the removal dates", "One row every 10 FC. Label is 1 if an unscheduled removal follows within 30 FC"],
       ["6. Data errors", "Errors are added on purpose, to resemble operational data", "3% of sensor values dropped, whole-aircraft outages, -999 codes, spikes of 4 to 12 times, 6 aircraft in Fahrenheit, inconsistent vendor names, 0.1% duplicate rows, a new vendor from July 2025"]],
      [3.0, 6.7, 6.7])
    P("The wear variable is not in the dataset, so the model sees only its effects on sensors and fault messages. The analysis finds the patterns that were built in: "
      "sensors drift from about 100 to 150 FC before removal, 11.5% of positive rows show no signal, and the positive rate differs by vendor and region.")
    P("**What this means for the results.** The model can find a warning signal because the simulation put one there. The 12% of failures without warning is an assumption, not a measured value, and it limits the recall that can be reached. "
      "The results show that the method works on data of this kind. They do not predict performance on a real fleet.")

    H("2. Cleaning and splitting")
    T(["Problem", "Treatment"],
      [["573 duplicate rows", "Removed"], ["-999 error codes and abnormal spikes", "Set to missing. Values more than 20 robust SD from normal are rejected, then the median of the last 3 readings is used"],
       ["5,188 temperature rows in Fahrenheit", "Converted to Celsius"], ["Vendor names in two spellings", "Merged into one spelling"],
       ["Sensor not fitted to that component type", "Left empty and not counted as lost data"],
       ["5,046 final rows without a known label", "Dropped. Treating them as 0 would teach the model wrong answers"]], [6.4, 10.0])
    P("A repaired component can be installed on another aircraft, so a random split would leak information. Training, validation and test data are therefore separated by **time, aircraft and serial number** together. "
      "Training data is from before 1 April 2025, validation from 1 April to 31 July 2025, and test from 1 August 2025. Rows whose 30 FC window crosses a boundary are dropped.")
    P("Every feature uses only current and past data. The statistics used to scale sensors and to score fault codes are learned from training data only. Automated tests check the split and check that features cannot see the future.")

    H("3. What stands out in the data")
    P("**Most components give a warning before they are removed.** Sensors start to drift about 100 to 150 FC before removal, and the drift then speeds up. Fault messages follow the same pattern.")
    F("fig1.png", "Figure 1. Average values in the training data. The grey band is the last 30 FC, where the label is 1.", "Two line charts: sensor shift and fault messages both rise quickly as removal approaches")
    B("**Repeated faults are a very strong signal.** The positive rate is 0.5% with no fault in the last 30 FC, 29.9% with two faults and 74.1% with four or more.",
      "**Sensors drift in a consistent direction.** Pressure falls, while vibration, temperature and current rise.",
      "**Age alone does not predict removal.** A rule based only on cycles since installation reaches 5.4% recall.",
      "**Some removals come without warning.** In 11.5% of positive rows, no sensor has moved by 2 SD and there was no fault in the last 30 FC. These cases are very hard to catch.",
      "**Vendor C has a higher positive rate:** 2.4%, compared with 1.6% for vendors A and B.")

    H("4. Does the data need balancing?")
    P("No. Five approaches were tested with the same XGBoost model on three splits. Recall differs by less than one point, while every balancing method pushes the risk scores above the true rate.")
    names = {"none (natural 2%)": "None (natural rate)", "class weight": "Class weights", "undersample 10:1": "Undersampling 10:1",
             "oversample 10:1": "Oversampling 10:1", "SMOTE 10:1 (needs imputation)": "SMOTE 10:1"}
    T(["Method", "PR-AUC validation", "Recall test", "Mean score / true rate"],
      [[v, f"{bal.val[k]:.3f}", f"{bal.recall[k]:.1f}%", f"{bal.scale[k]:.1f}x"] for k, v in names.items()], [5.2, 3.9, 3.2, 4.1], bold_row=0)
    P("Without balancing, the average score matches the true removal rate, so the threshold can later be set from costs (section 9 lists a remaining calibration gap). "
      "Accuracy is not a useful measure here: predicting “no removal” for every row already scores about 98%. This report uses PR-AUC, recall and alerts per 100 snapshots.")

    H("5. Choosing and combining features")
    P("**Sensors and fault messages together work clearly better than either source alone.** Sensors measure physical wear, while fault messages show what the aircraft systems have already detected. "
      "Adding context raises PR-AUC by only 0.003, far less than the variation between splits (about 0.035), so the 27-feature set was chosen.")
    F("fig2.png", "Figure 2. XGBoost, average of three splits.", "Bar chart: sensors plus faults reach PR-AUC 0.614, above sensors only at 0.546 and faults only at 0.473")
    T(["Feature group", "How it is built", "Finding"],
      [["Current level", "Compared with the median for the same component type", "Kept. Removing it alone changes little"],
       ["Shift", "Compared with the first 5 readings of the same unit", "Kept. Removing it alone changes little"],
       ["Trend and noise", "Change over 50 FC, variation over 100 FC", "**Important:** PR-AUC drops by about 0.04 without it"],
       ["Faults and pilot reports", "Count and severity over 30 and 100 FC, risk of each fault code", "**Important:** PR-AUC drops by about 0.04 without it"],
       ["Sister unit gap", "Difference from the same component on the same aircraft", "No clear gain. Still in the 27, could be removed later"],
       ["Manual combinations", "Largest shift, number of shifted sensors, shift multiplied by faults", "No gain, not used"],
       ["Usage and context", "Age, repair history, vendor, region", "No clear gain, not used"]], [3.9, 7.0, 5.5])

    H("6. Model evaluation and threshold selection")
    P("The finalists were compared on six aircraft splits. In this table, the threshold is set to give 4.5 alerts per 100 snapshots on validation data.")
    T(["Model", "Features", "PR-AUC validation", "PR-AUC test", "Recall test", "Alerts per 100"],
      [[m, n, f"{comp.loc[k, 'val PR-AUC']:.3f}", f"{comp.loc[k, 'test PR-AUC']:.3f}", f"{comp.loc[k, 'test recall %']:.1f}%", f"{comp.loc[k, 'alerts/100']:.2f}"]
       for m, n, k in (("Logistic regression", "27", "LogReg, lean"), ("XGBoost, depth 3", "60", "XGB depth 3, all"),
                       ("XGBoost, depth 3", "27", "XGB depth 3, lean"), ("LightGBM", "60", "LightGBM, all"))],
      [4.0, 2.0, 3.1, 2.4, 2.3, 2.6], bold_row=0)
    B("**Why logistic regression:** its validation PR-AUC beats the 60-feature XGBoost on five of six splits, it needs fewer features, and engineers can inspect every coefficient.",
      "**Why XGBoost stays as the challenger:** the two models are almost level on test data. Real data may be less linear than simulated data, so the comparison should be repeated there.",
      "**Random forest** was weaker on validation (0.585) in an earlier three-split run.")

    H("Alert threshold", 2)
    P("Test data usually produces slightly more alerts than validation data, so a threshold set close to the limit of 5 is easily exceeded. Setting it at **4.0** keeps recall high and meets the target on all six splits.")
    T(["Logistic regression", "Recall (lowest to highest)", "Alerts per 100", "Precision", "Target met"],
      [[n, f"{o['recall']:.1f}% ({o['low']:.1f} to {o['high']:.1f})", f"{o['alerts']:.1f}", f"{o['precision']:.1f}%", f"{o['ok']}/{o['n']}"]
       for n, o in (("Threshold 3.5", ops["LogReg|0.035"]), ("Threshold 4.0 (recommended)", ops["LogReg|0.04"]),
                    ("Threshold 4.5", ops["LogReg|0.045"]), ("Threshold 4.5, max 5% per day", ops["LogReg|cap"]))],
      [5.2, 4.7, 2.4, 2.0, 2.1], bold_row=1)
    P(f"At the recommended threshold, {ops['LogReg|0.04']['removals']:.1f}% of unscheduled removals have at least one alert in the 30 FC before them. "
      f"XGBoost at the same threshold reaches {ops['XGBoost|0.04']['recall']:.1f}% recall with {ops['XGBoost|0.04']['alerts']:.1f} alerts.")

    H("7. Example predictions and explanations")
    P("The model is linear, so each score splits exactly into a contribution from each signal. The table shows four rows from test split 0. "
      "They were picked by a fixed rule, not by hand: the row with the median score in each outcome group.")
    ex = pd.read_csv(OUT / "examples.csv").set_index("outcome")
    signals = ["faults", "temperature", "vibration", "pressure", "current"]
    T(["Outcome", "Component", "Score", *[x.capitalize() for x in signals]],
      [[f"**{o.capitalize()}**", NAMES[e.component], f"{100 * e.score:.1f}%", *[signed(e[x]) for x in signals]] for o, e in ex.iterrows()],
      [2.7, 3.1, 1.5, 1.5, 2.4, 1.9, 1.8, 1.7])
    P(f"Contributions are in log-odds, compared with an average training row. Above 0 raises the risk. The alert threshold is a score of {100 * ex.threshold.iloc[0]:.1f}%.", "Caption")
    hit, false, miss = ex.loc["correct alert"], ex.loc["false alert"], ex.loc["missed removal"]
    B(f"**Correct alert.** There were {hit.fault_30fc:.0f} faults in the last 30 FC, and temperature and vibration had each moved {hit.temp_shift:.1f} SD from the unit’s own baseline. The unit was removed {hit['FC to unscheduled removal']:.0f} FC later.",
      f"**False alert.** Vibration had moved {false.vib_shift:.1f} SD and there was one fault. The unit was removed {false['FC to unscheduled removal']:.0f} FC later, so this looks like an early warning that fell outside the 30 FC window.",
      f"**Missed removal.** The unit was {miss['FC to unscheduled removal']:.0f} FC from removal, but had no fault in the last 30 FC and almost no sensor movement. The model had almost nothing to detect.",
      "**Correct no alert.** No recent faults and no signal pointing strongly to wear.")
    P("**Most false alerts are early rather than wrong.** Over the six splits, 65.7% of them were followed by an unscheduled removal of the same unit within 100 FC, compared with 4.9% of all rows labelled 0. "
      "Contributions explain the score, not the physical cause. An engineer still has to find the fault.")

    H("8. Proposed deployment and monitoring")
    P("This is a proposal. Nothing has been deployed. A scheduled batch job is enough, because each component gets new data only every 10 FC.")
    T(["Step", "What happens"],
      [["1. Check the data", "Validate units, error codes and missing readings. Hold back units with too little data and list them"],
       ["2. Build features", "Use the same code as training. Save the training medians and fault-code risks with the model version, and never recalculate them on live data"],
       ["3. Score", "Run the logistic regression and store the score, contributions, model version and input data"],
       ["4. Alert", "Group repeated alerts into one case per installed unit, showing the main reasons as in section 7"],
       ["5. Decide", "An engineer chooses to inspect, watch or prepare a spare, and records the decision and the finding"]], [3.6, 12.8])
    P("**Workload:** 120 aircraft with 14 monitored positions give 1,680 components. At 4.5 alerts per 100, about 76 are flagged each time the whole fleet is scored. The same unit can be flagged several times in a row, so step 4 matters.")
    P("**Rollout:** first run in shadow mode, where alerts are recorded but not acted on. Then pilot on a few component types, and expand only if the targets hold. Keep the previous model version ready for rollback.")
    H("What to monitor", 2)
    T(["Signal", "How often", "Suggested trigger"],
      [["Missing sensor readings, by aircraft and sensor", "Every run", "Twice the normal rate"],
       ["Alerts per 100 snapshots", "Weekly", "Outside 3 to 5"],
       ["Shift in feature and score distributions", "Weekly", "PSI above 0.2"],
       ["New vendors, fault codes or component types", "Every run", "Any new value"],
       ["Recall and precision, overall and by component", "Monthly, once the 30 FC outcome is known", "Recall below 80%"],
       ["Predicted risk against actual removals", "Monthly", "Gap above 1.5 times in any score band"]], [6.6, 5.0, 4.8])
    P("The triggers are starting values and should be adjusted during shadow mode. A trigger starts an investigation, not an automatic retrain. "
      "A new model replaces the current one only if it does better on later data from aircraft it has not seen.")
    P("**Alerts will change the labels.** If an alert leads to an early planned removal, the failure never happens and the row looks like a false alert. Record every removal caused by an alert, with the workshop finding, and use that finding as the label.")

    H("9. Limitations and future improvements")
    H("Where the model is weak", 2)
    F("fig3.png", "Figure 3. Logistic regression at threshold 4.0, six splits combined.", "Bar chart of recall by component type, from 79.4% to 92.1%, against the 80% target")
    B("**Air cycle machines** reach 79.4%, just below the target.",
      "**Components installed for fewer than 50 FC** reach only 30% recall (40 positive rows), because there is not yet enough data for a baseline. Keep the existing post-installation checks for this group.",
      "**Risk scores between 5% and 30% are too low.** For example, rows predicted at 18% on average have a true rate of 30%. Calibrate the scores before using them in cost calculations.",
      "**Losing 50% of sensor readings** lowers recall from 85.5% to 82.2% at threshold 4.5.")

    H("Limits of this study", 2)
    B("**Simulated data.** The share of removals without warning was set by the simulation. On a real fleet, this share will limit the recall that any model can reach.",
      "**The six splits are not independent.** They share one fleet and one test period, so the real variation may be larger.",
      "**Threshold 4.0 was chosen after seeing test results.** It needs to be confirmed on new data.",
      "**Limited tuning.** XGBoost and LightGBM may still improve.")
    H("Future improvements", 2)
    for s in ("Collect real removal records and measure how many show a warning.",
              "Repeat the logistic regression and XGBoost comparison on real data with the same splitting method.",
              "Calibrate the scores, then set the threshold from the real cost of a missed removal and of an unnecessary inspection.",
              "Test a second alert level for the 30 to 100 FC window, because many false alerts are early warnings."):
        P(s, "List Number").paragraph_format.space_after = Pt(3)

    H("Appendix: running the project")
    P("Python 3.12 or later is required. README.md has the full steps for Windows, macOS and Linux.").paragraph_format.keep_with_next = True
    T(["Command", "Result"],
      [["pip install -r requirements.txt", "Installs the pinned packages"], ["python -m pytest", "Runs the 4 tests: cleaning, no view of the future, separate splits, explanations"],
       ["python run_all.py", "Repeats every experiment and rebuilds this report"]], [6.4, 10.0])
    T(["File", "Content"],
      [["prep.py", "Cleaning, splitting and features"], ["eda.py", "Findings in section 3"], ["experiments.py", "Sections 4 and 5, and the first model comparison"],
       ["compare.py", "Model comparison in section 6 and the sensor-loss test"], ["final.py", "Alert threshold in section 6 and weak points in section 9"], ["explain.py", "Example predictions in section 7"], ["make_report.py", "Figures and this document"]], [6.4, 10.0])
    P("Data: “Mock MRO unscheduled component removals”, licence CC BY 4.0.")
    doc.save(ROOT / "REPORT.docx")


if __name__ == "__main__":
    build()
