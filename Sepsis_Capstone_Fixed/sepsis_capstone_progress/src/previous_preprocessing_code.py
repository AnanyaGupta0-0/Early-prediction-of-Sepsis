#!/usr/bin/env python3
"""
Preprocessing_Code.py  (stage 2: data preprocessing of the selected 5,001-patient dataset)
==========================================================================================
Project : Early Sepsis Detection and Mortality Risk Prediction Using Machine Learning
Input   : Sepsis_5001_Patient_Dataset.zip  (output of the patient-selection stage; read-only)
Output  : Sepsis_5001_Preprocessed_Dataset.zip containing
            Sepsis_5001_Preprocessed.csv, Preprocessing_Summary.csv,
            Preprocessing_Report.txt, Preprocessing_Code.py

What this script does
---------------------
* Reads the selected dataset EXACTLY as text (every cell kept as its original string), so that no
  value can be altered by number parsing or formatting.
* Audits missing values, data types, invalid values, outliers, duplicates and temporal consistency.
* Makes ONE scientific correction only: FiO2 values outside the physical range 0-1 are set to
  missing (empty cell) in the cleaned output. Every such change is listed in the report.
* Everything else (missing values, extreme-but-plausible clinical values, labels, timing, row order,
  column order) is kept exactly as in the source. Other unusual values are FLAGGED, not changed.

What this script deliberately does NOT do
-----------------------------------------
No imputation, scaling, normalisation, resampling/SMOTE, feature selection, train/test split or model
training. Those belong to the modelling stage and must be fitted on training patients only.

Usage:  python Preprocessing_Code.py --input Sepsis_5001_Patient_Dataset.zip --output out_dir
"""
import argparse
import hashlib
import io
import os
import re
import sys
import zipfile

import numpy as np
import pandas as pd

COLUMNS = ["Patient_ID", "HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "FiO2", "pH", "BUN",
           "Creatinine", "Glucose", "Lactate", "WBC", "Platelets", "Age", "Gender", "ICULOS", "SepsisLabel"]
CLINICAL = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "FiO2", "pH", "BUN", "Creatinine",
            "Glucose", "Lactate", "WBC", "Platelets"]
NUMERIC = COLUMNS[1:]
EXPECTED = dict(patients=5001, pos=2932, neg=2069, rows=248973)
MISSING_TOKENS = {"", "nan", "na", "n/a", "null", "none", "?", "-", "--", "inf", "-inf"}  # recognised textual NaNs

# "Hard" limits: a value outside these is physically impossible by definition of the variable.
HARD = {"HR": (0, None), "O2Sat": (0, 100), "Temp": (0, None), "SBP": (0, None), "MAP": (0, None),
        "DBP": (0, None), "Resp": (0, None), "FiO2": (0, 1), "pH": (0, 14), "BUN": (0, None),
        "Creatinine": (0, None), "Glucose": (0, None), "Lactate": (0, None), "WBC": (0, None),
        "Platelets": (0, None), "Age": (0, 120), "ICULOS": (1, None)}
# "Plausibility" limits: generous adult-ICU ranges. Values outside are FLAGGED for review only.
PLAUSIBLE = {"HR": (20, 250), "O2Sat": (50, 100), "Temp": (30, 43), "SBP": (40, 260), "MAP": (30, 200),
             "DBP": (20, 150), "Resp": (4, 60), "FiO2": (0.21, 1.0), "pH": (6.8, 7.8), "BUN": (1, 200),
             "Creatinine": (0.1, 15), "Glucose": (20, 800), "Lactate": (0.1, 20), "WBC": (0.1, 100),
             "Platelets": (5, 1000), "Age": (18, 100)}
UNITS = {"HR": "beats/min", "O2Sat": "%", "Temp": "deg C", "SBP": "mm Hg", "MAP": "mm Hg", "DBP": "mm Hg",
         "Resp": "breaths/min", "FiO2": "fraction", "pH": "-", "BUN": "mg/dL", "Creatinine": "mg/dL",
         "Glucose": "mg/dL", "Lactate": "mg/dL", "WBC": "10^3/uL", "Platelets": "10^3/uL", "Age": "years"}


def read_text_table(buf):
    """Read a CSV with every cell kept as its original string (no NA conversion, no number parsing)."""
    return pd.read_csv(buf, dtype=str, keep_default_na=False, na_filter=False)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fmt(x):
    return f"{x:,}" if isinstance(x, (int, np.integer)) else str(x)


# ------------------------------------------------------------------------------------------------
def load_input(path):
    if zipfile.is_zipfile(path):
        z = zipfile.ZipFile(path)
        names = {os.path.basename(n): n for n in z.namelist()}
        for need in ("Sepsis_5001_Patients.csv", "Patient_Summary.csv"):
            if need not in names:
                sys.exit(f"ERROR: {need} not found in the ZIP")
        raw = read_text_table(io.BytesIO(z.read(names["Sepsis_5001_Patients.csv"])))
        summ = read_text_table(io.BytesIO(z.read(names["Patient_Summary.csv"])))
        found = sorted(names)
    else:
        raw = read_text_table(path)
        summ = None
        found = [os.path.basename(path)]
    return raw, summ, found


def to_numeric_frame(df):
    num = pd.DataFrame({"Patient_ID": df["Patient_ID"]})
    for c in NUMERIC:
        num[c] = pd.to_numeric(df[c].where(~df[c].str.strip().str.lower().isin(MISSING_TOKENS)), errors="coerce")
    return num


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="Sepsis_5001_Patient_Dataset.zip")
    ap.add_argument("--output", default="Sepsis_5001_Preprocessed_Dataset")
    args = ap.parse_args()
    os.makedirs(args.output, exist_ok=True)
    R = []  # report lines
    A = R.append

    raw, summ_in, found = load_input(args.input)
    n_rows_in, n_cols_in = raw.shape
    if list(raw.columns) != COLUMNS:
        sys.exit(f"ERROR: input columns differ from the expected 20 columns: {list(raw.columns)}")

    out = raw.copy()          # the cleaned dataset starts as an exact text copy of the source
    changes = []              # every modification: (Patient_ID, ICULOS, column, original, new, reason)

    # ---- 1. missing-value representation ------------------------------------------------------
    tokens = {}
    for c in NUMERIC:
        s = raw[c]
        low = s.str.strip().str.lower()
        for t in MISSING_TOKENS:
            k = int((low == t).sum())
            if k:
                tokens[(c, t if t else "<empty cell>")] = k
    nonrecognised = {}
    for c in NUMERIC:
        s = raw[c]
        recognised = s.str.strip().str.lower().isin(MISSING_TOKENS)
        parsed = pd.to_numeric(s.where(~recognised), errors="coerce")
        bad = s[(~recognised) & parsed.isna()]
        if len(bad):
            nonrecognised[c] = sorted(bad.unique())[:10]
    sentinels = {}
    num0 = to_numeric_frame(raw)
    for c in NUMERIC:
        for v in (-999, -9999, 999, 9999, -99, 99999, -1):
            k = int((num0[c] == v).sum())
            if k and c not in ("Gender", "ICULOS", "SepsisLabel"):
                sentinels[(c, v)] = k
    infinite = {c: int(np.isinf(num0[c]).sum()) for c in NUMERIC if np.isinf(num0[c]).any()}
    # normalise every recognised textual missing token to a truly empty cell (none expected)
    n_token_converted = 0
    for c in NUMERIC:
        low = out[c].str.strip().str.lower()
        m = low.isin(MISSING_TOKENS) & (out[c] != "")
        n_token_converted += int(m.sum())
        out.loc[m, c] = ""
    num = to_numeric_frame(out)

    # ---- 2. FiO2 invalid values ---------------------------------------------------------------
    lo, hi = HARD["FiO2"]
    fio2_bad = num["FiO2"].notna() & ((num["FiO2"] < lo) | (num["FiO2"] > hi))
    fio2_rows = np.where(fio2_bad.values)[0]
    for i in fio2_rows:
        changes.append((raw.at[i, "Patient_ID"], raw.at[i, "ICULOS"], "FiO2", raw.at[i, "FiO2"], "",
                        "FiO2 is a fraction (0-1); value outside this range is physically impossible -> set to missing"))
        out.at[i, "FiO2"] = ""
    num = to_numeric_frame(out)

    # ---- 3. typed view (used for checks and for the data-type documentation) ------------------
    typed = num.copy()
    typed["Patient_ID"] = typed["Patient_ID"].astype("string")
    for c in ("Gender", "ICULOS", "SepsisLabel"):
        if typed[c].isna().any() or not (typed[c] == typed[c].round()).all():
            sys.exit(f"ERROR: {c} has missing or non-integer values; cannot store as integer")
        typed[c] = typed[c].astype("int64")

    # ---- write the cleaned dataset (strings, so untouched cells stay byte-identical) ----------
    csv_path = os.path.join(args.output, "Sepsis_5001_Preprocessed.csv")
    out.to_csv(csv_path, index=False, lineterminator="\n")

    # ---- patient summary (from the cleaned data) ----------------------------------------------
    g = typed.groupby("Patient_ID", sort=False)
    pid_order = list(g.size().index)
    lab_max = g["SepsisLabel"].max()
    summary = pd.DataFrame({
        "Patient_ID": pid_order,
        "Patient_Sepsis_Status": np.where(lab_max.reindex(pid_order).values == 1, "Sepsis-positive", "Sepsis-negative"),
        "Total_Hourly_Records": g.size().reindex(pid_order).values,
    })
    summary.to_csv(os.path.join(args.output, "Preprocessing_Summary.csv"), index=False, lineterminator="\n")

    # ================================================================ analysis for the report
    n_pat = typed["Patient_ID"].nunique()
    n_pos = int((lab_max == 1).sum())
    n_neg = int((lab_max == 0).sum())
    rows1 = int((typed["SepsisLabel"] == 1).sum())
    rows0 = int((typed["SepsisLabel"] == 0).sum())

    # missing values
    miss_before = (num0.isna().sum())
    miss_after = (num.isna().sum())
    # duplicates / consistency
    dup_key = int(typed.duplicated(["Patient_ID", "ICULOS"]).sum())
    dup_full = int(raw.duplicated().sum())
    ids_arr = typed["Patient_ID"].astype(str).values
    n_blocks = 1 + int((ids_arr[1:] != ids_arr[:-1]).sum())   # number of consecutive same-ID blocks
    contiguous = n_blocks == n_pat
    d_iculos = typed.groupby("Patient_ID", sort=False)["ICULOS"].diff()
    nonincreasing = int((d_iculos <= 0).sum())
    gaps = int((d_iculos > 1).sum())
    start = typed.groupby("Patient_ID", sort=False)["ICULOS"].first()
    start_not1 = int((start != 1).sum())
    id_ok = bool(typed["Patient_ID"].str.fullmatch(r"p\d{6}").all())
    label_vals = sorted(typed["SepsisLabel"].unique().tolist())
    d_lab = typed.groupby("Patient_ID", sort=False)["SepsisLabel"].diff()
    non_mono = int(typed.loc[d_lab < 0, "Patient_ID"].nunique())
    age_var = int((typed.groupby("Patient_ID")["Age"].nunique() > 1).sum())
    gen_var = int((typed.groupby("Patient_ID")["Gender"].nunique() > 1).sum())
    gender_vals = sorted(typed["Gender"].unique().tolist())
    status_by_pid = pd.Series(np.where(lab_max == 1, "Sepsis-positive", "Sepsis-negative"), index=lab_max.index)
    pos_first = (lab_max.reindex(pid_order).values[:-1] >= lab_max.reindex(pid_order).values[1:]).all()
    summ_agree = None
    if summ_in is not None:
        m = summ_in.set_index("Patient_ID")
        same_status = (m["Patient_Sepsis_Status"] == status_by_pid.reindex(m.index)).all()
        same_count = (m["Total_Hourly_Records"].astype(int) == g.size().reindex(m.index)).all()
        summ_agree = bool(same_status and same_count and set(m.index) == set(pid_order) and len(m) == n_pat)
    sbp_lt_dbp = int((typed["SBP"] < typed["DBP"]).sum())
    map_out = int(((typed["MAP"] > typed["SBP"]) | (typed["MAP"] < typed["DBP"])).sum())

    # ---- outlier / plausibility analysis
    out_rows = []
    flagged_detail = {}
    pile_up = {}
    for c in CLINICAL + ["Age"]:
        s = typed[c].dropna()
        q1, q3 = s.quantile(.25), s.quantile(.75)
        iqr = q3 - q1
        extreme = int(((s < q1 - 3 * iqr) | (s > q3 + 3 * iqr)).sum())
        hl, hh = HARD[c]
        hard_mask = pd.Series(False, index=typed.index)
        if hl is not None: hard_mask |= typed[c] < hl
        if hh is not None: hard_mask |= typed[c] > hh
        pl, ph = PLAUSIBLE[c]
        flag_mask = (typed[c] < pl) | (typed[c] > ph)
        # values already set to missing by the FiO2 correction are excluded automatically (they are NaN now)
        out_rows.append((c, len(s), s.min(), s.quantile(.01), s.median(), s.quantile(.99), s.max(),
                         int(hard_mask.sum()), int(flag_mask.sum()), extreme))
        idx = typed.index[flag_mask.fillna(False)]
        flagged_detail[c] = (typed.loc[idx, ["Patient_ID", "ICULOS", c]], pl, ph)
        pile_up[c] = (s.min(), int((s == s.min()).sum()), s.max(), int((s == s.max()).sum()))
    hard_after = {r[0]: r[7] for r in out_rows if r[7]}
    hard_neg_other = {c: h for c, h in hard_after.items()}

    # ---- change detection between the source and the cleaned file (independent of the code above)
    cmp_changed = []
    for c in COLUMNS:
        diff = np.where(raw[c].values != out[c].values)[0]
        for i in diff:
            cmp_changed.append((raw.at[i, "Patient_ID"], raw.at[i, "ICULOS"], c, raw.at[i, c], out.at[i, c]))

    # ================================================================ report
    def hdr(t):
        A(""); A(t); A("-" * 100)

    A("PREPROCESSING REPORT - Sepsis_5001_Preprocessed_Dataset")
    A("=" * 100)
    A("Project : Early Sepsis Detection and Mortality Risk Prediction Using Machine Learning")
    A("Data    : PhysioNet/CinC Challenge 2019 (training sets A + B), 5,001 pre-selected patients")
    A("Scope   : data preprocessing ONLY. No model training, imputation, scaling, resampling or splitting.")
    A(f"Input   : {os.path.basename(args.input)}  files: {', '.join(found)}")
    A("The original CSV was opened read-only and never overwritten; all outputs are new files.")

    hdr("1. PREPROCESSING STEPS")
    for i, t in enumerate([
        "Read Sepsis_5001_Patients.csv with every cell kept as its original text (no automatic NaN or number conversion).",
        "Audited how missing values are written (empty cells, text tokens such as NaN/NA/null/?, sentinel numbers such as -999, infinities).",
        "Converted recognised missing-value representations to proper missing (empty) cells: "
        f"{n_token_converted} cell(s) needed conversion (all missing values were already empty cells).",
        "Checked/assigned data types (Patient_ID string; clinical measures and Age float; Gender, ICULOS, SepsisLabel integer).",
        f"Detected physically impossible FiO2 values (outside 0-1) and set exactly {len(fio2_rows)} cell(s) to missing in the CLEANED output only.",
        "Flagged (but did NOT change) other unusual values using plausibility ranges and a 3xIQR extreme-value rule.",
        "Checked duplicates, patient grouping, ICULOS order, label validity, ID format and patient-level status consistency.",
        "Wrote the cleaned dataset and patient summary; then reopened the files and compared them cell by cell with the source.",
    ], 1):
        A(f"  {i}. {t}")
    A("  NOT done on purpose: zero-filling, mean/median imputation, deleting rows or patients, scaling/normalisation,")
    A("  resampling (SMOTE), feature selection, aggregation of hours, reordering of rows, relabelling.")

    hdr("2. DATASET DIMENSIONS AND PATIENT DISTRIBUTION")
    A(f"Original dataset : {n_rows_in:,} rows x {n_cols_in} columns")
    A(f"Cleaned dataset  : {len(out):,} rows x {out.shape[1]} columns")
    A(f"Unique patients  : {n_pat:,}   (sepsis-positive {n_pos:,} = {n_pos/n_pat*100:.2f}%, sepsis-negative {n_neg:,} = {n_neg/n_pat*100:.2f}%)")
    A(f"Hourly rows      : SepsisLabel=0: {rows0:,} ({rows0/len(out)*100:.2f}%)   SepsisLabel=1: {rows1:,} ({rows1/len(out)*100:.2f}%)")
    ln = summary["Total_Hourly_Records"]
    A(f"Hours per patient: min {ln.min()}, median {int(ln.median())}, mean {ln.mean():.1f}, max {ln.max()}")
    A("Row order      : sepsis-positive patients first, then sepsis-negative; original hourly order inside each patient.")

    hdr("3. MISSING-VALUE ANALYSIS (counts and % of the 248,973 hourly rows)")
    A(f"{'Column':<13}{'Missing (source)':>18}{'%':>9}{'Missing (cleaned)':>20}{'%':>9}{'Change':>8}")
    for c in COLUMNS:
        b, a = int(miss_before[c]) if c in miss_before else 0, int(miss_after[c]) if c in miss_after else 0
        A(f"{c:<13}{b:>18,}{b/len(out)*100:>8.3f}%{a:>20,}{a/len(out)*100:>8.3f}%{a-b:>+8d}")
    A("")
    A("Representation check:")
    A("  * Every missing value in the source is an EMPTY cell; no text tokens (NaN, NA, null, ?, -) were found."
      if not tokens or set(k[1] for k in tokens) == {"<empty cell>"} else f"  * Token counts: {tokens}")
    A(f"  * Non-numeric text in numeric columns   : {'none' if not nonrecognised else nonrecognised}")
    A(f"  * Infinite values                       : {'none' if not infinite else infinite}")
    A(f"  * Sentinel-like codes (-999, 9999, -99...): {'none found' if not sentinels else sentinels}")
    A("  * Patient_ID, Age, Gender, ICULOS and SepsisLabel have no missing values.")
    A("Treatment: missing values were PRESERVED. In ICU data a blank usually means 'not measured in that hour'")
    A("(laboratory tests especially), so the pattern itself carries information. No zero-filling, no mean/median")
    A("imputation and no row/patient deletion was done. Any imputation (e.g. forward-fill within patient, then a")
    A("training-set statistic) should be done by the modelling team AFTER the patient-level train/test split.")
    A("The only change in missing counts is FiO2 (+%d), caused by the documented invalid-value correction." % (int(miss_after['FiO2'] - miss_before['FiO2'])))

    hdr("4. DATA TYPES")
    A(f"{'Column':<13}{'Type in cleaned data':<28}{'Observed values / note'}")
    for c in COLUMNS:
        if c == "Patient_ID":
            note, t = "format p + 6 digits, e.g. p000009", "string"
        elif c in ("Gender", "ICULOS", "SepsisLabel"):
            t = "integer (int64)"
            note = {"Gender": f"values {gender_vals} (0 = female, 1 = male)",
                    "ICULOS": f"{typed[c].min()} to {typed[c].max()} (hours since ICU admission)",
                    "SepsisLabel": f"values {label_vals}"}[c]
        else:
            t = "numeric (float64)"
            note = UNITS.get(c, "")
        A(f"{c:<13}{t:<28}{note}")
    A("CSV files carry no types. Load with:  pd.read_csv('Sepsis_5001_Preprocessed.csv', dtype={'Patient_ID': str})")
    A("Float columns containing blanks are read as float with NaN; Gender/ICULOS/SepsisLabel load as int64.")
    A("Gender was kept as the original 0/1 codes (no re-coding).")

    hdr("5. INVALID-VALUE DETECTION")
    A("Hard limits (physically impossible by definition) checked for every numeric column:")
    A("  negative values for all measurements; O2Sat > 100; FiO2 outside 0-1; pH outside 0-14; Age outside 0-120; ICULOS < 1.")
    A(f"Impossible values in the SOURCE data: FiO2: {len(fio2_rows)} cell(s). "
      + ("No impossible values in any other column." if not any(c != 'FiO2' for c in hard_after) else ""))
    A("")
    A("FiO2 values outside the 0-1 range (confirmed invalid -> set to missing in the cleaned output only):")
    A(f"  {'#':<3}{'Patient_ID':<12}{'ICULOS (hour)':<15}{'Original FiO2':<16}{'Cleaned value':<15}Reason")
    for k, (pid, ic, col, o, n, why) in enumerate(changes, 1):
        A(f"  {k:<3}{pid:<12}{ic:<15}{o:<16}{'(missing)':<15}outside 0-1")
    A(f"  Affected patients: {len(set(c[0] for c in changes))} ({', '.join(sorted(set(c[0] for c in changes)))}); "
      f"affected hourly rows: {len(changes)}.")
    A("  Justification: FiO2 is a fraction of inspired oxygen, so it cannot be negative or above 1. The values")
    A("  (e.g. -50) cannot be recovered or re-scaled with certainty, so they were set to missing rather than guessed.")
    A("  The untouched source file still contains the original values.")

    hdr("6. OUTLIER AND PLAUSIBILITY ANALYSIS (cleaned data; flagged only - NOT changed)")
    A("Plausible range = generous adult-ICU limits used only for flagging. 'Extreme' = outside Q1-3*IQR / Q3+3*IQR.")
    A(f"{'Column':<12}{'N obs':>9}{'Min':>9}{'P1':>9}{'Median':>9}{'P99':>9}{'Max':>9}{'Hard':>6}{'Flag':>7}{'Extr.':>8}  Plausible range")
    for r in out_rows:
        c = r[0]
        pl, ph = PLAUSIBLE[c]
        A(f"{c:<12}{r[1]:>9,}{r[2]:>9.4g}{r[3]:>9.4g}{r[4]:>9.4g}{r[5]:>9.4g}{r[6]:>9.4g}{r[7]:>6}{r[8]:>7}{r[9]:>8,}  {pl} - {ph}")
    A("  Hard = impossible values remaining after cleaning (should be 0); Flag = outside plausible range; Extr. = 3xIQR extremes.")
    A("")
    A("Flagged values by column (kept unchanged; listed for review; first 12 shown for long lists):")
    for c in CLINICAL + ["Age"]:
        d, pl, ph = flagged_detail[c]
        if len(d) == 0:
            continue
        dd = d.copy(); dd["dist"] = np.where(dd[c] < pl, pl - dd[c], dd[c] - ph)
        dd = dd.sort_values("dist", ascending=False)
        A(f"  {c}: {len(d):,} value(s) outside {pl}-{ph}, in {d['Patient_ID'].nunique():,} patient(s)")
        for _, rr in dd.head(12).iterrows():
            A(f"      {rr['Patient_ID']}  ICULOS={int(rr['ICULOS'])}  {c}={rr[c]:g}")
        if len(d) > 12:
            A(f"      ... {len(d)-12:,} more")
    A("")
    A("Possible value pile-ups at the observed minimum/maximum (may indicate clipping in the source data):")
    for c, (mn, kmn, mx, kmx) in pile_up.items():
        if kmn >= 20 or kmx >= 20:
            A(f"  {c}: min {mn:g} occurs {kmn:,}x, max {mx:g} occurs {kmx:,}x")
    A("Interpretation: extreme values such as very high glucose, lactate, WBC or platelets can be real in critically")
    A("ill patients, so none were removed. Models that are sensitive to outliers (e.g. Logistic Regression) may need")
    A("robust scaling or winsorising chosen on the training set; tree models are largely insensitive to them.")
    A(f"Physiological consistency (information only): rows with SBP < DBP: {sbp_lt_dbp:,}; rows with MAP outside DBP-SBP: {map_out:,}.")

    hdr("7. DUPLICATE AND TEMPORAL-CONSISTENCY CHECKS")
    def yn(b): return "PASS" if b else "FAIL"
    A(f"Duplicate (Patient_ID, ICULOS) combinations           : {dup_key}  -> {yn(dup_key == 0)}")
    A(f"Fully duplicated hourly rows (all 20 columns)         : {dup_full}  -> {yn(dup_full == 0)}")
    A(f"Each patient's rows grouped in one contiguous block   : {contiguous}  -> {yn(contiguous)}")
    A(f"ICULOS strictly increasing within every patient       : violations {nonincreasing}  -> {yn(nonincreasing == 0)}")
    A(f"Gaps in the hourly sequence (ICULOS step > 1)         : {gaps}   (information; no hours were added or removed)")
    A(f"Patients whose first ICULOS is not 1                  : {start_not1:,}   (information; original timing kept)")
    A(f"SepsisLabel missing values                            : {int(num0['SepsisLabel'].isna().sum())}  -> {yn(num0['SepsisLabel'].isna().sum() == 0)}")
    A(f"SepsisLabel values                                    : {label_vals}  -> {yn(set(label_vals) <= {0, 1})}")
    A(f"Patient_ID format p###### for every row               : {id_ok}  -> {yn(id_ok)}")
    A(f"Patients whose label goes 1 -> 0 within the stay      : {non_mono}  (information)")
    A(f"Patients with changing Age / Gender within the stay   : {age_var} / {gen_var}  -> {yn(age_var == 0 and gen_var == 0)}")
    A(f"Patient-level status agrees with hourly SepsisLabel   : positive={n_pos:,}, negative={n_neg:,}  (status = any hourly label 1)")
    if summ_agree is not None:
        A(f"Agrees with the original Patient_Summary.csv          : {summ_agree}  -> {yn(summ_agree)}")
    A(f"Sepsis-positive patients listed before negatives      : {bool(pos_first)}  -> {yn(bool(pos_first))}")
    A("No record was deleted because of any of these checks.")

    hdr("8. EVERY MODIFICATION MADE (source CSV vs cleaned CSV, cell-by-cell comparison)")
    A(f"Cells compared: {len(raw) * len(COLUMNS):,}. Cells that differ: {len(cmp_changed)}.")
    A(f"  {'Patient_ID':<12}{'ICULOS':<8}{'Column':<8}{'Original':<10}Cleaned")
    for pid, ic, c, o, n in cmp_changed:
        A(f"  {pid:<12}{ic:<8}{c:<8}{o:<10}{'(missing)' if n == '' else n}")
    A("All other cells (including every SepsisLabel, ICULOS, Age and Gender value) are identical to the source.")
    A("Rows removed: 0.  Patients removed: 0.  Columns added/removed: 0.  Rows reordered: 0.")

    # ---- verification after writing -----------------------------------------------------------
    ver = verify(args.input, csv_path, os.path.join(args.output, "Preprocessing_Summary.csv"), changes)
    hdr("9. FINAL VALIDATION (files reopened from disk and compared with the source)")
    for k, (ok, text) in enumerate(ver, 1):
        A(f"{k:>2}. {text:<86} {'PASS' if ok else 'FAIL'}")
    all_ok = all(o for o, _ in ver)
    A(f"OVERALL: {'ALL CHECKS PASSED' if all_ok else 'SOME CHECKS FAILED - do not use'}")
    A("Checksum of the source CSV : " + hashlib.sha256(
        zipfile.ZipFile(args.input).read([n for n in zipfile.ZipFile(args.input).namelist() if n.endswith('Sepsis_5001_Patients.csv')][0])
    ).hexdigest() if zipfile.is_zipfile(args.input) else "")
    A("Checksum of the cleaned CSV: " + sha256(csv_path))

    hdr("10. NOTES FOR THE MODELLING TEAM")
    for t in [
        "Patient_ID must NOT be used as a predictive feature; use it only to group rows (GroupKFold / GroupShuffleSplit).",
        "Split by PATIENT before imputation, scaling, resampling or feature selection; fit those steps on training patients only.",
        "Use only past/current hours for features at each time step (lags, rolling stats); never future rows of the same patient.",
        "SepsisLabel in the PhysioNet 2019 data already turns 1 about 6 hours before clinical onset (early-prediction target).",
        "Positive patients are over-represented relative to the full cohort (about 7% sepsis), so probabilities need recalibration.",
        "Hour-level classes are imbalanced (about 11% positive rows); handle inside training folds only; report AUPRC.",
        "Very high missingness in laboratory variables (92-96%) is expected: consider 'measured?' indicators and last-value-carried-forward features.",
    ]:
        A("  * " + t)

    with open(os.path.join(args.output, "Preprocessing_Report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(R) + "\n")
    print("\n".join(R[R.index("9. FINAL VALIDATION (files reopened from disk and compared with the source)"):][:-14]))
    if not all_ok:
        sys.exit("VALIDATION FAILED")


# ------------------------------------------------------------------------------------------------
def verify(input_path, csv_path, summary_path, changes):
    """Re-open the written files and independently re-check every requirement. Returns [(ok, text)]."""
    raw, _, _ = load_input(input_path)
    new = read_text_table(csv_path)
    summ = read_text_table(summary_path)
    res = []
    add = lambda ok, t: res.append((bool(ok), t))
    nn = to_numeric_frame(new)
    lab = nn.groupby("Patient_ID", sort=False)["SepsisLabel"].max()
    add(new["Patient_ID"].nunique() == EXPECTED["patients"], f"Exactly 5,001 unique patients (found {new['Patient_ID'].nunique():,})")
    add((lab == 1).sum() == EXPECTED["pos"], f"Exactly 2,932 sepsis-positive patients (found {int((lab == 1).sum()):,})")
    add((lab == 0).sum() == EXPECTED["neg"], f"Exactly 2,069 sepsis-negative patients (found {int((lab == 0).sum()):,})")
    add(len(new) == len(raw) == EXPECTED["rows"], f"All {EXPECTED['rows']:,} hourly records preserved (found {len(new):,})")
    add(new.shape[1] == 20, f"Exactly 20 columns (found {new.shape[1]})")
    add(list(new.columns) == COLUMNS, "Column order identical to the required order")
    add(new["Patient_ID"].nunique() == lab.index.nunique() == len(summ) and not summ["Patient_ID"].duplicated().any(),
        "No duplicate patient selections (summary has one row per patient)")
    add(set(nn["SepsisLabel"].unique()) <= {0, 1} and nn["SepsisLabel"].notna().all(), "SepsisLabel contains only 0 and 1, no missing")
    add((new["Patient_ID"].values == raw["Patient_ID"].values).all(), "Patient_ID values and row order identical to the source")
    add((new["SepsisLabel"].values == raw["SepsisLabel"].values).all(), "SepsisLabel identical to the source in every row")
    add((new["ICULOS"].values == raw["ICULOS"].values).all(), "ICULOS (timing) identical to the source in every row")
    d = nn.groupby("Patient_ID", sort=False)["ICULOS"].diff()
    add((d.dropna() > 0).all(), "ICULOS strictly increasing within every patient")
    ids_v = new["Patient_ID"].values
    add(1 + int((ids_v[1:] != ids_v[:-1]).sum()) == new["Patient_ID"].nunique(), "Each patient's hourly rows form one contiguous block")
    add(int(((new.drop(columns=[]) != raw)).sum().sum()) == len(changes) and
        {(a, b, c) for a, b, c, _, _, _ in changes} ==
        {(raw.at[i, "Patient_ID"], raw.at[i, "ICULOS"], COLUMNS[j]) for i, j in zip(*np.where(new.values != raw.values))},
        f"Only the {len(changes)} documented FiO2 cells differ from the source; no silent changes")
    oth = [c for c in COLUMNS if c != "FiO2"]
    add((new[oth].values == raw[oth].values).all(), "All 19 non-FiO2 columns are byte-identical to the source")
    f = nn["FiO2"]
    add(((f.dropna() >= 0) & (f.dropna() <= 1)).all(), "All remaining FiO2 values lie within 0-1")
    add(not (new[COLUMNS[1:]].apply(lambda s: s.str.contains(r"[A-Za-z]", regex=True)).any().any()), "No text tokens in numeric columns")
    add(summ["Total_Hourly_Records"].astype(int).sum() == len(new) and
        (summ["Patient_Sepsis_Status"] == "Sepsis-positive").sum() == EXPECTED["pos"], "Preprocessing_Summary.csv matches the cleaned data")
    add(list(summ.columns) == ["Patient_ID", "Patient_Sepsis_Status", "Total_Hourly_Records"], "Preprocessing_Summary.csv has the 3 required columns")
    return res


if __name__ == "__main__":
    main()
