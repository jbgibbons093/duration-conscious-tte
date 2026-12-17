"""Estimate 18-month risks and duration curves in the GLP-1 RA versus SGLT-2 inhibitor study."""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"  # one BLAS thread per worker
import argparse
import gc
import hashlib
import json
from pathlib import Path
import time
from concurrent.futures import ProcessPoolExecutor
from numba import njit
from statsmodels.api import GLM, families
from scipy.stats import chi2
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import expit
from statsmodels.tools import add_constant
import duration_snmm as dsm

# Study settings
PANEL = Path(__file__).resolve().parent.parent / "raw data" / "derived" / "glp1_oud_analytic_acute_any.csv.gz"
HORIZON = 18  # months
GRACE = 6  # months
STUDY_END = pd.Timestamp("2026-07-31")  # data cutoff
LTFU_GAP = pd.Timedelta(days=60)  # last claim this far before the cutoff = lost to follow-up
TRUNCATION = (0.01, 0.99)  # weight truncation quantiles
PROBABILITY_FLOOR = 0.01  # floor on P(uncensored)
SCORE_CLIP = 1e-6  # keeps the baseline-score logits finite
KNOT_QUANTILE = 0.5  # single knot at the median duration
FALLBACK_KNOT = 2.0  # only when no duration is longer than a month
CURVE_MONTHS = 12  # months shown in the curves
REFERENCE_INDEX_YEAR = 2022  # reference index year
BOOTSTRAP_SEED = 42
MODIFIER_SPREAD = 1e-10  # drop a modifier with no post-grace variation
TIME_VARYING = ["tv_buprenorphine", "tv_naltrexone", "tv_methadone"]  # OUD medication in the month
BASELINE_COVARIATES = [
    "age",
    "flag_male",
    "bs_depression",
    "bs_anxiety",
    "bs_bipolar",
    "bs_schizophrenia",
    "bs_adhd",
    "bs_personality_d",
    "bs_any_sud",
    "bs_aud",
    "bs_oud_dependence",
    "bs_oud_unspecified",
    "bs_prior_overdose",
    "bs_suicidal_ideation",
    "bs_cvd",
    "bs_ckd",
    "bs_liver",
    "bs_hypertension",
    "bs_hyperlipidemia",
    "bs_sleep_apnea",
    "bs_obesity",
    "bs_chronic_pain",
    "bs_buprenorphine",
    "bs_naltrexone",
    "bs_methadone",
    "bs_n_claims",
    "bs_n_inpatient",
    "bs_heart_failure",
    "payer_dual",
    "payer_medicare",
    "payer_medicaid",
    "payer_none",  # reference payer is commercial
    "index_2023",
    "index_2024",
    "index_2025_on",
]  # index year, 2025 and 2026 pooled
BY_CLONE = ["id", "Z_clone"]
PANEL_COLUMNS = (
    [
        "patient_id",
        "t",
        "month_start",
        "month_end",
        "last_claim_date",
        "index_year",
        "A_glp1",
        "A_sglt2",
        "Y",
        "flag_female",
    ]
    + TIME_VARYING
    + [name for name in BASELINE_COVARIATES if not name.startswith("index_")]
)


# 1. Panel


def harmonize_sex(panel):
    """0/1 sex flags. Both are cleared when both were recorded."""
    male = (pd.to_numeric(panel["flag_male"], errors="coerce").fillna(0) > 0).astype(int)
    female = (pd.to_numeric(panel["flag_female"], errors="coerce").fillna(0) > 0).astype(int)
    conflict = (male == 1) & (female == 1)
    panel["flag_male"], panel["flag_female"] = male.mask(conflict, 0), female.mask(conflict, 0)
    return panel


def baseline_scores(df):
    """Three baseline scores on the logit scale: starting a GLP-1 RA among patients who started exactly one study drug
    in the grace period (X), and starting only a GLP-1 RA (X_glp1) or only an SGLT-2 inhibitor (X_sglt2) among everyone."""
    baseline = df.loc[df["t"] == 1]
    design = add_constant(baseline[BASELINE_COVARIATES].fillna(0).astype(float), has_constant="add")

    def logit(outcome, fitted_rows):
        model = sm.GLM(
            outcome[fitted_rows].to_numpy(dtype=float), design.loc[fitted_rows], family=sm.families.Binomial()
        ).fit()
        probability = np.clip(np.asarray(model.predict(design), dtype=float), SCORE_CLIP, 1 - SCORE_CLIP)
        return np.log(probability / (1 - probability))

    one_drug = baseline["Z_observed"].notna()
    scores = pd.DataFrame(
        dict(
            id=baseline["id"].to_numpy(),
            X=logit(baseline["Z_observed"], one_drug),
            X_glp1=logit(
                ((baseline["init_glp1"] == 1) & (baseline["init_sglt2"] == 0)).astype(float), slice(None)
            ),
            X_sglt2=logit(
                ((baseline["init_glp1"] == 0) & (baseline["init_sglt2"] == 1)).astype(float), slice(None)
            ),
        )
    )
    return df.drop(columns=["X", "X_glp1", "X_sglt2"], errors="ignore").merge(
        scores, on="id", how="left", validate="many_to_one"
    )


def prepare_panel(path=PANEL):
    """Read the panel and add grace-period drug starts, the loss-to-follow-up flag, and the baseline scores."""
    panel = pd.read_csv(path, usecols=PANEL_COLUMNS)
    if panel["patient_id"].isna().any():
        raise ValueError("Panel rows without a patient identifier")
    final = panel.loc[panel["t"] == HORIZON]
    completed = set(
        final.loc[
            pd.to_datetime(final["last_claim_date"]) >= pd.to_datetime(final["month_end"]), "patient_id"
        ]
    )
    year = panel["index_year"]
    if year.min() != REFERENCE_INDEX_YEAR:
        raise ValueError(
            f"The earliest calendar year of time zero is {year.min()}, and the reference year is {REFERENCE_INDEX_YEAR}"
        )
    panel["index_2023"], panel["index_2024"], panel["index_2025_on"] = (
        (year == 2023).astype(int),
        (year == 2024).astype(int),
        (year >= 2025).astype(int),
    )
    panel = panel.loc[pd.to_datetime(panel["month_start"]) <= STUDY_END].copy()
    panel = harmonize_sex(panel).rename(columns={"patient_id": "id", "A_glp1": "A"})
    for column in ("A", "A_sglt2", "Y", "t"):
        panel[column] = panel[column].astype(int)
    panel = panel.loc[panel["t"] <= HORIZON].copy()
    starts = (
        panel.loc[panel["t"] <= GRACE]
        .groupby("id")
        .agg(init_glp1=("A", "max"), init_sglt2=("A_sglt2", "max"))
        .reset_index()
    )
    starts["Z_observed"] = (
        starts["init_glp1"].astype(float).where(starts["init_glp1"] != starts["init_sglt2"])
    )
    panel = panel.merge(starts, on="id", how="left")
    last_claim = pd.to_datetime(panel["last_claim_date"], errors="coerce")
    final_month = panel["t"] == panel.groupby("id")["t"].transform("max")
    panel["C_ltfu"] = (
        final_month & last_claim.notna() & (last_claim < STUDY_END - LTFU_GAP) & (panel["Y"] == 0)
    ).astype(int)
    # claims run through the end of month 18, so follow-up was completed
    panel.loc[(panel["t"] == HORIZON) & panel["id"].isin(completed), "C_ltfu"] = 0
    panel[TIME_VARYING] = panel[TIME_VARYING].fillna(0).astype(float)
    keep = (
        ["id", "t", "A", "A_sglt2", "Y", "C_ltfu", "init_glp1", "init_sglt2", "Z_observed"]
        + TIME_VARYING
        + BASELINE_COVARIATES
    )
    panel = panel[keep].sort_values(["id", "t"]).reset_index(drop=True)
    dsm.require_monthly_order(panel, ("id",))
    return baseline_scores(panel)


# 2. Clones and weights


def clone_rows(df):
    """Uncensored clone rows with truncated stabilized weights in sw."""
    # baseline covariates are joined only where the adherence models need them (saves memory)
    covariates = df.loc[df["t"] == 1].set_index("id")[BASELINE_COVARIATES]
    longitudinal = df.drop(columns=BASELINE_COVARIATES)
    rows = (
        pd.concat([longitudinal.assign(Z_clone=0), longitudinal.assign(Z_clone=1)], ignore_index=True)
        .sort_values(BY_CLONE + ["t"])
        .reset_index(drop=True)
    )
    dsm.require_monthly_order(rows, BY_CLONE)

    def baseline_for(selected):
        return covariates.loc[rows.loc[selected, "id"].to_numpy()].set_axis(rows.index[selected.to_numpy()])

    grace, end, post = rows["t"] <= GRACE, rows["t"] == GRACE, rows["t"] > GRACE
    keys = [rows[column] for column in BY_CLONE]
    started_glp1 = (rows["A"] * grace).groupby(keys).transform("max")
    started_sglt2 = (rows["A_sglt2"] * grace).groupby(keys).transform("max")
    glp1 = rows["Z_clone"] == 1
    # censor at a fill of the other drug, or at month 6 if the assigned drug was never started
    rows["C_adherence"] = (
        (glp1 & grace & (rows["A_sglt2"] == 1))
        | (glp1 & end & (started_glp1 == 0))
        | (~glp1 & grace & (rows["A"] == 1))
        | (~glp1 & end & (started_sglt2 == 0))
    ).astype(int)

    for column in ("X", "X_glp1", "X_sglt2", "t"):
        rows[f"{column}_s"] = dsm.standardize(rows[column])
    rows["A_lag"] = rows.groupby(BY_CLONE)["A"].shift(1).fillna(0)
    rows["A_sglt2_lag"] = rows.groupby(BY_CLONE)["A_sglt2"].shift(1).fillna(0)
    binomial = sm.families.Binomial()

    def remain_probability(outcome, design):
        fitted = sm.GLM(np.asarray(outcome, dtype=float), design, family=binomial).fit()
        probability = np.clip(np.asarray(fitted.predict(design), dtype=float), PROBABILITY_FLOOR, 1.0)
        del fitted
        gc.collect()  # statsmodels holds reference cycles, so free the arrays now
        return probability

    # loss to follow-up
    design = add_constant(
        rows[["t_s", "A_lag", "X_s", "X_glp1_s", "X_sglt2_s"] + TIME_VARYING], has_constant="add"
    )
    marginal = rows.groupby("t")["C_ltfu"].transform(lambda s: 1 - s.mean()).clip(PROBABILITY_FLOOR, 1.0)
    rows["w_ltfu_period"] = marginal.to_numpy() / remain_probability(1 - rows["C_ltfu"], design)
    rows["w_ltfu"] = dsm.cumulative_weights(rows, "w_ltfu_period", BY_CLONE, lag=True)

    # staying in the strategy: months 1-5, then month 6, whose weight carries forward
    rows["adherent"] = (rows.groupby(BY_CLONE)["C_adherence"].cumsum() == 0).astype(float)
    early = rows["t"] < GRACE
    pooled = rows.loc[early].groupby("t")["adherent"].mean()
    rows["w_adherence"] = 1.0
    for strategy in (0, 1):
        arm = early & (rows["Z_clone"] == strategy)
        months = pd.get_dummies(
            rows.loc[arm, "t"].astype(int), prefix="grace_t", drop_first=True, dtype=float
        )
        design = add_constant(
            pd.concat(
                [rows.loc[arm, ["A_lag", "A_sglt2_lag"] + TIME_VARYING], baseline_for(arm), months], axis=1
            ),
            has_constant="add",
        )
        numerator = rows.loc[arm, "t"].map(pooled).clip(PROBABILITY_FLOOR, 1.0).to_numpy()
        rows.loc[arm, "w_adherence"] = numerator / remain_probability(rows.loc[arm, "adherent"], design)
    history = [f"{column}_grace_history" for column in TIME_VARYING]
    for column, name in zip(TIME_VARYING, history):
        rows[name] = rows.groupby(BY_CLONE)[column].cummax()
    pooled_end = np.clip(rows.loc[end, "adherent"].mean(), PROBABILITY_FLOOR, 1.0)
    for strategy in (0, 1):
        arm = end & (rows["Z_clone"] == strategy)
        design = add_constant(
            pd.concat([baseline_for(arm), rows.loc[arm, history]], axis=1), has_constant="add"
        )
        rows.loc[arm, "w_adherence"] = pooled_end / remain_probability(rows.loc[arm, "adherent"], design)
    end_weight = rows["w_adherence"].where(end).groupby(keys).transform("max")
    rows.loc[post, "w_adherence"] = end_weight[post].fillna(1.0)

    rows = dsm.retain_uncensored(rows, by=BY_CLONE)
    rows["sw"] = dsm.truncate_weights(rows["w_ltfu"] * rows["w_adherence"], *TRUNCATION)
    return rows


# 3. Treatment history and duration splines


def treatment_history(rows):
    """ever_on, t_on (consecutive GLP-1 RA months) and t_off (months since the last GLP-1 RA month), within clone.

    Every GLP-1 RA month is treated, with or without an SGLT-2 inhibitor, and t_off keeps counting through SGLT-2 inhibitor months.
    """
    rows = rows.sort_values(BY_CLONE + ["t"]).copy()
    glp1 = rows["A"].to_numpy(dtype=np.int8)
    keys = rows[BY_CLONE].to_numpy()
    first = np.ones(len(rows), dtype=bool)
    first[1:] = np.any(keys[1:] != keys[:-1], axis=1)
    on, off, ever = (np.zeros(len(rows), dtype=np.int32) for _ in range(3))
    for i in range(len(rows)):
        if glp1[i] == 1:
            on[i], ever[i] = (1 if first[i] else on[i - 1] + 1), 1
        elif not first[i]:
            ever[i] = ever[i - 1]
            off[i] = off[i - 1] + 1 if ever[i] else 0
    rows["t_on"], rows["t_off"], rows["ever_on"] = on, off, ever
    return rows


def piecewise_basis(duration, knots):
    """Piecewise-linear spline: months up to the first knot, then months past each knot."""
    duration = np.asarray(duration, dtype=float)
    columns, previous = [], 0.0
    for knot in np.sort(np.asarray(knots, dtype=float)):
        columns.append(np.clip(duration - previous, 0.0, max(knot - previous, 1e-6)))
        previous = knot
    columns.append(np.maximum(duration - previous, 0.0))
    return np.column_stack(columns)


def choose_knot(durations):
    durations = np.asarray(durations, dtype=float)
    if durations.size == 0 or durations.max() <= 1:
        return np.array([FALLBACK_KNOT])
    return np.unique(np.quantile(durations, [KNOT_QUANTILE]))


def choose_knots(rows):
    """Median months on treatment, and median months since stopping."""
    stopped = (rows["t_off"] > 0) & (rows["ever_on"] == 1) & (rows["A"] == 0)
    return dict(
        on=choose_knot(rows.loc[rows["t_on"] > 0, "t_on"]), wash=choose_knot(rows.loc[stopped, "t_off"])
    )


# 4. Structural model and comparators


def structural_inputs(rows, knots):
    """Background design, basis and contrast equations for the structural fit.

    The basis is treatment, the two splines, and the switch state (SGLT-2 inhibitor alone after GLP-1 RA use).
    The contrast equations use the residualized strategy, alone and times OUD medication in the month.
    """
    post = (rows["t"] > GRACE).to_numpy()
    y = rows["Y"].to_numpy(dtype=float)
    treated = (rows["A"] == 1).to_numpy(dtype=float)
    stopped = ((rows["A"] == 0) & (rows["ever_on"] == 1) & (rows["t_off"] > 0)).to_numpy(dtype=float)
    switch = ((rows["A"] == 0) & (rows["A_sglt2"] == 1) & (rows["ever_on"] == 1)).to_numpy(dtype=float)
    on, wash = piecewise_basis(rows["t_on"], knots["on"]), piecewise_basis(rows["t_off"], knots["wash"])
    columns = [treated[:, None], treated[:, None] * on, stopped[:, None] * wash]
    # switch coefficient only if that state has a post-grace event
    if y[post & (switch == 1)].sum() > 0:
        columns.append(switch[:, None])
    basis = np.concatenate(columns, axis=1)
    grace_treated = (rows["A"] * (rows["t"] <= GRACE)).rename("A_pre")
    months = pd.get_dummies(rows["t"].astype(int), prefix="t", drop_first=True, dtype=float)
    background = dsm.float_design(
        add_constant(
            pd.concat([rows[["X_s", "X_glp1_s", "X_sglt2_s"] + TIME_VARYING], grace_treated, months], axis=1),
            has_constant="add",
        )
    )
    weights = rows["sw"].to_numpy(dtype=float)
    medication = rows[TIME_VARYING].max(axis=1).to_numpy(dtype=float)
    modifiers = [np.ones(len(rows)), medication - medication[post].mean()]
    modifiers = [modifiers[0]] + [
        values for values in modifiers[1:] if np.std(values[post]) > MODIFIER_SPREAD
    ]
    # instrument: strategy minus its baseline probability
    residual = rows["Z_clone"].to_numpy(dtype=float) - expit(rows["X"].to_numpy(dtype=float))
    return dict(
        outcome=y,
        weights=weights,
        background_design=background.to_numpy(dtype=float),
        untreated=(rows["ever_on"] == 0).to_numpy(),
        basis=basis,
        post=post,
        grace_treated=grace_treated.to_numpy(dtype=float),
        contrast=dsm.contrast_factors(weights, residual, modifiers, basis),
        strategy=rows["Z_clone"].to_numpy(dtype=int),
        month=rows["t"].to_numpy(dtype=int),
        clusters=rows["id"].to_numpy(),
        duration_columns=on.shape[1] + wash.shape[1],
    )


def curve_designs(knots, size):
    """Design rows for the on-treatment and washout curves."""
    month = np.arange(CURVE_MONTHS + 1.0)
    on_spline, wash_spline = piecewise_basis(month, knots["on"]), piecewise_basis(month, knots["wash"])
    end_on = 1 + on_spline.shape[1]
    on, wash = np.zeros((len(month), size)), np.zeros((len(month), size))
    on[:, 0], on[:, 1:end_on] = month > 0, on_spline
    wash[:, end_on : end_on + wash_spline.shape[1]] = wash_spline
    return dict(on=on, wash=wash)


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    raise TypeError(f"Unserializable value of type {type(value)}")


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, default=_json_default, indent=1), encoding="utf-8")
    temporary.replace(path)


def source_hashes(panel):
    paths = (Path(__file__).resolve(), Path(dsm.__file__).resolve(), Path(panel))
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


STRATEGIES = {0: "SGLT-2 inhibitor strategy", 1: "GLP-1 RA strategy"}
GROUPS = {0: "SGLT-2 inhibitor", 1: "GLP-1 RA"}
BASELINE_WINDOW = "dated within the 365 days before time zero or on time zero"
COVARIATES = {
    "age": ("Age, years", "Calendar year of time zero minus birth year"),
    "flag_male": (
        "Male sex",
        "Male in the Kythera demographic fields, with patients recorded as both male and female counted as neither",
    ),
    "bs_depression": ("Depression", "ICD-10-CM F32, F33, or F34"),
    "bs_anxiety": ("Anxiety disorders", "ICD-10-CM F40 or F41"),
    "bs_bipolar": ("Bipolar disorder", "ICD-10-CM F30 or F31"),
    "bs_schizophrenia": ("Schizophrenia-spectrum disorders", "ICD-10-CM F20 or F25"),
    "bs_adhd": ("Attention-deficit/hyperactivity disorder", "ICD-10-CM F90"),
    "bs_personality_d": ("Personality disorders", "ICD-10-CM F60 or F61"),
    "bs_any_sud": ("Any substance use disorder", "ICD-10-CM F10–F19"),
    "bs_aud": ("Alcohol use disorder", "ICD-10-CM F10"),
    "bs_oud_dependence": ("Opioid use disorder, dependence", "ICD-10-CM F11.2"),
    "bs_oud_unspecified": ("Opioid use disorder, unspecified", "ICD-10-CM F11.9"),
    "bs_prior_overdose": (
        "Prior opioid overdose",
        f"ICD-10-CM T40.0–T40.4 or T40.6 on a medical claim {BASELINE_WINDOW}",
    ),
    "bs_suicidal_ideation": ("Suicidal ideation", "ICD-10-CM R45.851"),
    "bs_cvd": ("Cardiovascular disease composite", "ICD-10-CM I20–I25, I50, I60–I69, or I70–I73"),
    "bs_ckd": ("Chronic kidney disease", "ICD-10-CM N18.1–N18.5"),
    "bs_liver": ("Liver disease", "ICD-10-CM K70–K77"),
    "bs_hypertension": ("Hypertension", "ICD-10-CM I10"),
    "bs_hyperlipidemia": ("Hyperlipidemia", "ICD-10-CM E78"),
    "bs_sleep_apnea": ("Sleep apnea", "ICD-10-CM G47.33"),
    "bs_obesity": ("Obesity", "ICD-10-CM E66"),
    "bs_chronic_pain": ("Chronic pain composite", "ICD-10-CM G89, M54, or M79"),
    "bs_buprenorphine": (
        "Baseline buprenorphine fill",
        f"Pharmacy fill of a buprenorphine, Suboxone, Sublocade, or Zubsolv product {BASELINE_WINDOW}",
    ),
    "bs_naltrexone": (
        "Baseline naltrexone fill",
        f"Pharmacy fill of a naltrexone or Vivitrol product whose name omits methylnaltrexone, "
        f"morphine, and bupropion, {BASELINE_WINDOW}",
    ),
    "bs_methadone": (
        "Baseline methadone fill",
        f"Pharmacy fill of a methadone, Dolophine, or Methadose product {BASELINE_WINDOW}",
    ),
    "bs_n_claims": (
        "Medical-claim service dates",
        "Number of distinct service dates of medical claims with a diagnosis code",
    ),
    "bs_n_inpatient": (
        "Inpatient service dates",
        "Number of distinct service dates with place of service 21 (inpatient hospital), "
        "51 (inpatient psychiatric facility), or 61 (comprehensive inpatient rehabilitation facility)",
    ),
    "bs_heart_failure": (
        "Heart failure",
        "ICD-10-CM I50, I11.0, I13.0, or I13.2 on any medical claim dated on or before time zero",
    ),
    "payer_dual": (
        "Dual Medicare and Medicaid",
        "Medicare and Medicaid each recorded in at least half of the baseline calendar months with a medical claim",
    ),
    "payer_medicare": (
        "Medicare",
        "Medicare recorded in at least half of the baseline calendar months with a medical claim, and Medicaid in fewer than half",
    ),
    "payer_medicaid": (
        "Medicaid",
        "Medicaid recorded in at least half of the baseline calendar months with a medical claim, and Medicare in fewer than half",
    ),
    "payer_commercial": (
        "Commercial insurance (reference)",
        "A commercial payer recorded, with neither Medicare nor Medicaid in half of the months",
    ),
    "payer_none": (
        "No payer recorded",
        "No baseline calendar month with a medical claim, or no Medicare, Medicaid, or commercial payer recorded",
    ),
    "index_2022": ("Time zero in 2022 (reference)", "Calendar year of time zero"),
    "index_2023": ("Time zero in 2023", "Calendar year of time zero"),
    "index_2024": ("Time zero in 2024", "Calendar year of time zero"),
    "index_2025_on": ("Time zero in 2025 or 2026", "Calendar year of time zero"),
}
REFERENCE_CATEGORIES = {
    "payer_commercial": ["payer_dual", "payer_medicare", "payer_medicaid", "payer_none"],
    "index_2022": ["index_2023", "index_2024", "index_2025_on"],
}


def baseline_with_references(source):
    """One row per patient with the baseline covariates and indicators of the reference payer and calendar year, after
    checking that every patient falls in exactly one category of each."""
    baseline = source.loc[source["t"] == 1].set_index("id")
    for reference, others in REFERENCE_CATEGORIES.items():
        total = baseline[others].sum(axis=1)
        if not total.isin([0, 1]).all():
            raise RuntimeError(f"Some patients fall in more than one of {others}")
        baseline[reference] = 1 - total
    return baseline


def grace_status(source, rows):
    """Treatment during the grace period among eligible patients, and the clone rows and outcomes after censoring."""
    if source.groupby("id")["Y"].sum().max() > 1:
        raise RuntimeError("A patient has more than one outcome month in the panel")
    first = source.loc[source["t"] == 1]
    eligible = len(first)
    glp1, sglt2 = first["init_glp1"].to_numpy() == 1, first["init_sglt2"].to_numpy() == 1
    status = {
        f"{GROUPS[1]} only during the grace period": glp1 & ~sglt2,
        f"{GROUPS[0]} only during the grace period": ~glp1 & sglt2,
        "Both drug classes during the grace period": glp1 & sglt2,
        "Neither drug class during the grace period": ~glp1 & ~sglt2,
    }
    represented = rows["id"].nunique()
    out = [(f"Panel A. Treatment during the grace period among all {eligible:,} eligible patients", "", "")]
    out += [(label, f"{mask.sum():,}", f"{100 * mask.mean():.1f}") for label, mask in status.items()]
    out += [
        ("Panel B. Analysis population and contributions", "", ""),
        ("Eligible patients cloned at time zero", f"{eligible:,}", "100.0"),
        (
            "Patients represented after strategy and loss-to-follow-up censoring",
            f"{represented:,}",
            f"{100 * represented / eligible:.1f}",
        ),
    ]
    for strategy in (1, 0):
        clones = rows.loc[rows["Z_clone"] == strategy]
        out.append((f"Clone-person-months after censoring, {STRATEGIES[strategy]}", f"{len(clones):,}", ""))
        out.append(
            (f"First outcomes after censoring, {STRATEGIES[strategy]}", f"{int(clones['Y'].sum()):,}", "")
        )
    out.append(("First outcomes in the person-month panel before cloning", f"{int(source['Y'].sum()):,}", ""))
    return pd.DataFrame(
        out, columns=["Cohort or analysis measure", "Number", "Percentage of eligible patients"]
    )


def balance_table(source, rows):
    """Baseline characteristics of patients who started only one study drug during the grace period, and of the clones
    remaining in each strategy at the end of the grace period weighted by their analysis weights, with standardized
    differences (GLP-1 RA minus SGLT-2 inhibitor, divided by the root mean of the two variances)."""
    baseline = baseline_with_references(source)
    columns = list(COVARIATES)
    before = baseline.loc[baseline["Z_observed"].notna(), columns + ["Z_observed"]].rename(
        columns={"Z_observed": "group"}
    )
    end = rows.loc[rows["t"] == GRACE, ["id", "Z_clone", "sw"]]
    after = baseline.loc[end["id"].to_numpy(), columns].assign(
        group=end["Z_clone"].to_numpy(), weight=end["sw"].to_numpy()
    )
    before["weight"] = 1.0

    def describe(frame):
        means, variances = {}, {}
        for group in (0, 1):
            part = frame.loc[frame["group"] == group]
            w = part["weight"].to_numpy()
            values = part[columns].to_numpy(dtype=float)
            means[group] = w @ values / w.sum()
            variances[group] = w @ (values - means[group]) ** 2 / w.sum()
        with np.errstate(invalid="ignore", divide="ignore"):
            difference = (means[1] - means[0]) / np.sqrt((variances[0] + variances[1]) / 2)
        return means, difference

    (before_means, before_difference), (after_means, after_difference) = describe(before), describe(after)
    out = pd.DataFrame(
        {
            "Covariate": [COVARIATES[c][0] for c in columns],
            f"{GROUPS[0]} before weighting": before_means[0],
            f"{GROUPS[1]} before weighting": before_means[1],
            "Standardized difference before weighting": before_difference,
            f"{GROUPS[0]} after weighting": after_means[0],
            f"{GROUPS[1]} after weighting": after_means[1],
            "Standardized difference after weighting": after_difference,
        }
    )
    out = out.iloc[np.argsort(-np.abs(np.nan_to_num(before_difference)), kind="stable")]
    counts = {
        "Covariate": "Number of patients (before) or clones (after)",
        f"{GROUPS[0]} before weighting": f"{(before['group'] == 0).sum():,}",
        f"{GROUPS[1]} before weighting": f"{(before['group'] == 1).sum():,}",
        "Standardized difference before weighting": "",
        f"{GROUPS[0]} after weighting": f"{(after['group'] == 0).sum():,}",
        f"{GROUPS[1]} after weighting": f"{(after['group'] == 1).sum():,}",
        "Standardized difference after weighting": "",
    }
    formatted = out.copy()
    for column in out.columns[1:]:
        formatted[column] = out[column].map(lambda value: f"{value:.3f}")
    return pd.concat([pd.DataFrame([counts]), formatted], ignore_index=True)


# Estimate the full cohort with one set of equations across all months.
def say(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def make(B, C, L, y, n, W, strength):
    obj = dsm.ContrastCriterion(B, C, L, y, W, strength)
    obj.n = n
    obj.target = C.T @ y / n
    return obj


def fit(a):
    B, C, x, y, w, z, t, post, ids, unt = [
        a[k]
        for k in (
            "basis",
            "contrast",
            "background_design",
            "outcome",
            "weights",
            "strategy",
            "month",
            "post",
            "clusters",
            "untreated",
        )
    ]
    H = HORIZON
    n = int(post.sum())
    k = B.shape[1]
    q = C.shape[1]
    use = (B != 0).any(axis=1)
    assert np.all(C[~use] == 0) and use[~post].any() and use[post].any()
    assert np.array_equal(unt, ~use)
    L, bg = dsm.fit_background(x, unt, y, w)
    reg = dsm.regression_start(B[post], L[post], y[post], w[post])
    starts = [np.zeros(k)] + ([np.clip(reg, -dsm.BOUND, dsm.BOUND)] if reg is not None else [])
    inputs = B[use], C[use], L[use], y[use], n
    first = dsm.solve(make(*inputs, np.eye(q), 0.0), starts)
    b1 = first["beta"]
    score = C * (y - expit(L + B @ b1))[:, None]
    ridge = dsm.COVARIANCE_RIDGE * np.eye(q)
    meat = (dsm.cluster_covariance(score, ids) - ridge) * (len(ids) / n)
    W = dsm.full_inverse(meat + ridge)
    del score
    obj = make(*inputs, W, dsm.PENALTY_STRENGTH)
    starts = dsm.starting_values(reg, b1, k, a["duration_columns"])
    say("Fitting the pooled equations from all starting values.")
    sol = dsm.solve(obj, starts)
    b = sol["beta"]
    m, J, _, _ = obj.parts(b)
    v = expit(L + B @ b)
    cell = z * H + t - 1
    h, risks = dsm.strategy_hazards(v, w, cell, H)
    _, obs = dsm.strategy_hazards(y, w, cell, H)
    # Check both the equations and the penalized score with all rows restored.
    direct = make(B, C, L, y, n, W, dsm.PENALTY_STRENGTH)
    m0, J0, _, _ = direct.parts(b)
    np.testing.assert_allclose(m, m0, atol=1e-12)
    np.testing.assert_allclose(J, J0, atol=1e-12)
    val, grad = obj.value_gradient(b)
    v2, g2 = direct.value_gradient(b)
    np.testing.assert_allclose(np.r_[val, grad], np.r_[v2, g2], atol=2e-7, rtol=1e-7)
    eps = 1.0e-5
    pt = 0.8 * b
    fd = np.array(
        [(obj.value_gradient(pt + e)[0] - obj.value_gradient(pt - e)[0]) / (2 * eps) for e in eps * np.eye(k)]
    )
    g1 = obj.value_gradient(pt)[1]
    np.testing.assert_allclose(fd, g1, rtol=2e-5, atol=1e-4)
    # The reported covariance uses the same fixed final moment transformation as the simulation.
    T = C @ (W @ J)
    cov, se, check = uncertainty(a, bg, L, b, T, h)
    info = n * J.T @ W @ J
    eig = np.linalg.eigvalsh(info)
    stat = float(n * m @ W @ m)
    assert (
        abs(
            stat - dsm.PENALTY_STRENGTH * np.linalg.slogdet(info + dsm.INFORMATION_RIDGE * np.eye(k))[1] - val
        )
        < 1.0e-7
    )
    designs = a["curve_designs"]
    curves = {label: M @ b for label, M in designs.items()}
    se.update({key: dsm.linear_standard_errors(M, cov) for key, M in designs.items()})
    risk_curves = 1 - np.cumprod(1 - h.reshape(2, H), axis=1)
    assert np.allclose(risk_curves[:, -1], risks)
    sols = []
    for r in sol["distinct_terminal_groups"]:
        _, rr = dsm.strategy_hazards(expit(L + B @ r["beta"]), w, cell, H)
        sols.append(dict(**r, rd=rr[1] - rr[0], gap=r["criterion"] - val))
    flags = dsm.numerical_flags(sol, b)
    details = dict(
        moment_count=q,
        parameters=k,
        weight_rank=int(np.linalg.matrix_rank(meat)),
        jacobian_rank=int(np.linalg.matrix_rank(J)),
        information_rank=int(np.linalg.matrix_rank(info)),
        information_eigenvalues=eig,
        condition_number=float(np.linalg.cond(info)),
        moment_condition=float(np.linalg.cond(meat + ridge)),
        post_normalizer=n,
        active_rows=int(use.sum()),
        grace_active_rows=int((use & ~post).sum()),
        starts=len(starts),
        criterion=val,
        first_boundary=first["boundary"],
        projected_gradient=sol["projected_gradient"],
        gradient_difference=float(abs(fd - g1).max()),
        standard_error_check=check,
        flags=flags,
        solutions=sols,
        J=stat,
        df=q - k,
        approximate_p=float(chi2.sf(stat, q - k)),
        observed_weighted_risks=obs,
        full_row_check=True,
        background_active=int(bg["active_columns"].sum()),
    )
    return dict(
        risks=risks,
        rd=risks[1] - risks[0],
        risk_curves=risk_curves,
        monthly_hazards=h.reshape(2, H),
        beta=b,
        curves=curves,
        se=se,
        covariance=cov,
        diagnostics=details,
    ), v


def uncertainty(a, bg, L, b, T, h):
    # Accumulate patient contributions without retaining any patient data on disk.
    B, x, y, w, z, t, ids, unt = [
        a[k]
        for k in (
            "basis",
            "background_design",
            "outcome",
            "weights",
            "strategy",
            "month",
            "clusters",
            "untreated",
        )
    ]
    x = x[:, bg["active_columns"]]
    N, p = x.shape
    k = len(b)
    r = p + k
    cell = z * HORIZON + t - 1
    dim = r + len(h)
    _, ix = np.unique(ids, return_inverse=True)
    G = int(ix.max()) + 1
    M = np.zeros((G, dim))
    A = np.zeros((dim, dim))
    base = expit(L)
    v = expit(L + B @ b)
    V = v * (1 - v)
    A[:p, :p] = -x.T @ ((unt * w * base * (1 - base))[:, None] * x)
    A[p:r, :p] = -T.T @ (V[:, None] * x)
    A[p:r, p:r] = -T.T @ (V[:, None] * B)
    for j in range(p):
        M[:, j] = np.bincount(ix, weights=unt * w * (y - base) * x[:, j])
    for j in range(k):
        M[:, p + j] = np.bincount(ix, weights=(y - v) * T[:, j])
    for j in range(r):
        col = x[:, j] if j < p else B[:, j - p]
        A[r:, j] = np.bincount(cell, weights=w * V * col)
    A[r:, r:] = -np.diag(np.bincount(cell, weights=w))
    np.add.at(M, (ix, cell + r), w * (v - h[cell]))

    def total(theta):
        bgp = x @ theta[:p]
        prob = expit(bgp + B @ theta[p:r])
        return np.r_[
            x.T @ (unt * w * (y - expit(bgp))),
            T.T @ (y - prob),
            np.bincount(cell, weights=w * (prob - theta[r:][cell])),
        ]

    theta = np.r_[bg["coefficients"][bg["active_columns"]], b, h]
    np.testing.assert_allclose(M.sum(axis=0), total(theta), atol=1e-7, rtol=1e-7)
    # Check every derivative against direct differences, holding the final projection fixed.
    step = 1.0e-5
    An = np.column_stack([(total(theta + e) - total(theta - e)) / (2 * step) for e in step * np.eye(dim)])
    np.testing.assert_allclose(A, An, rtol=1e-4, atol=2.0e-5)

    def sandwich(H):
        J = np.linalg.inv(H)
        return J @ (M.T @ M) @ J.T * (G / (G - 1))

    cov = sandwich(A)
    ncov = sandwich(An)
    np.testing.assert_allclose(ncov, cov, rtol=2e-4, atol=2e-7)
    R = np.zeros((3, dim))
    h2 = h.reshape(2, -1)
    ratio = np.prod(1 - h2, axis=1, keepdims=True) / (1 - h2)
    R[0, r : r + HORIZON] = ratio[0]
    R[1, r + HORIZON :] = ratio[1]
    R[2] = R[1] - R[0]
    sigma = np.sqrt(np.diag(R @ cov @ R.T))
    assert np.isfinite(cov).all() and np.all(sigma > 0)
    test = float(abs(sigma - np.sqrt(np.diag(R @ ncov @ R.T))).max())
    return (
        cov[p:r, p:r],
        dict(risk0=sigma[0], risk1=sigma[1], rd=sigma[2], beta=np.sqrt(np.diag(cov)[p:r])),
        test,
    )


def fit_cohort(panel, D):
    sources = source_hashes(panel)
    source = prepare_panel(panel)
    cohort = dict(patients=int(source.id.nunique()), person_months=len(source), events=int(source.Y.sum()))
    rows = treatment_history(clone_rows(source))
    grace_status(source, rows).to_csv(D / "grace_status.csv", index=False)
    balance_table(source, rows).to_csv(D / "balance.csv", index=False)
    del source
    gc.collect()
    K = choose_knots(rows)
    a = structural_inputs(rows, K)
    a["curve_designs"] = curve_designs(K, a["basis"].shape[1])
    cohort.update(clone_rows=len(rows), clone_patients=int(rows.id.nunique()))
    weights = rows.sw.describe().to_dict()
    comparators = {}
    for label, flexible in [("flexible", True), ("constant", False)]:
        s, c = dsm.weighted_comparator(rows, "Z_clone", HORIZON, flexible)
        c.to_csv(D / (label + "_monthly.csv"), index=False)
        comparators[label] = s
    y, w, g, z, t, post, ids = [
        a[k] for k in ["outcome", "weights", "grace_treated", "strategy", "month", "post", "clusters"]
    ]
    assert np.all(z[g > 0] == 1)
    if a["basis"].shape[1] == 6:
        assert not np.any(a["basis"][~post, -1])
    res, v = fit(a)
    say("Pooled estimate and stacked covariance checked.")
    H = HORIZON
    states = {
        "on_treatment": rows.A.to_numpy() == 1,
        "washout": (rows.t_off.to_numpy() > 0) & (rows.A.to_numpy() == 0),
        "never_treated": a["untreated"],
        "switch": (rows.t_off.to_numpy() > 0) & (rows.A_sglt2.to_numpy() == 1) & (rows.A.to_numpy() == 0),
    }
    assert np.all(sum(x.astype(int) for x in list(states.values())[:3]) == 1)

    def describe(sel):
        pos = sel & (y > 0)
        e = w[pos]
        return dict(
            rows=int(sel.sum()),
            patients=int(len(np.unique(ids[sel]))),
            events=int(y[sel].sum()),
            unique_events=int(len(np.unique(ids[pos]))),
            weighted_events=float(e.sum()),
            predicted_weighted_events=float(w[sel] @ v[sel]),
            effective_rows=float(w[sel].sum() ** 2 / (w[sel] @ w[sel])) if sel.any() else 0.0,
            top_five_event_share=float(np.sort(e)[-5:].sum() / e.sum()) if len(e) else None,
        )

    support = []
    months = []
    for phase, mask in [("grace", ~post), ("post", post), ("all", np.ones(len(y), dtype=bool))]:
        for name, active in states.items():
            support.append(dict(phase=phase, state=name, **describe(mask & active)))
        for name, clock in [("on_treatment", "t_on"), ("washout", "t_off")]:
            values = rows[clock].to_numpy()
            for j in range(1, H + 1):
                months.append(
                    dict(phase=phase, state=name, duration=j, **describe(mask & states[name] & (values == j)))
                )
    pd.DataFrame(support).to_csv(D / "support.csv", index=False)
    pd.DataFrame(months).to_csv(D / "support_by_month.csv", index=False)
    curves = []
    for label, mat in a["curve_designs"].items():
        for j in range(1, len(mat)):
            val = res["curves"][label][j]
            se = res["se"][label][j]
            curves.append(
                dict(curve=label, month=j, estimate=val, se=se, lower=val - 1.96 * se, upper=val + 1.96 * se)
            )
    pd.DataFrame(curves).to_csv(D / "curves.csv", index=False)

    cells = []
    for strategy in (0, 1):
        for j in range(1, H + 1):
            mask = (z == strategy) & (t == j)
            cells.append(
                dict(
                    strategy=strategy,
                    month=j,
                    weighted_hazard=w[mask] @ y[mask] / w[mask].sum(),
                    model_hazard=res["monthly_hazards"][strategy, j - 1],
                    model_risk=res["risk_curves"][strategy, j - 1],
                    **describe(mask),
                )
            )
    pd.DataFrame(cells).to_csv(D / "monthly.csv", index=False)
    results = []
    for label, m in [
        (
            "pooled",
            dict(
                risk0=res["risks"][0],
                risk1=res["risks"][1],
                rd=res["rd"],
                se=res["se"]["rd"],
                risk0_se=res["se"]["risk0"],
                risk1_se=res["se"]["risk1"],
            ),
        ),
        *comparators.items(),
    ]:
        for key in ["risk0", "risk1", "rd"]:
            est = m[key] * 1000
            se = m["se" if key == "rd" else key + "_se"] * 1000
            results.append(
                dict(
                    model=label,
                    measure=key,
                    per_1000=est,
                    analytical_se=se,
                    lower=est - 1.96 * se,
                    upper=est + 1.96 * se,
                )
            )
    pd.DataFrame(results).to_csv(D / "risks.csv", index=False)

    save_json(
        D / "results.json",
        dict(
            sources=sources,
            cohort=cohort,
            knots=K,
            weights=weights,
            model=res,
            comparators=comparators,
            calibrated=False,
            grace=GRACE,
            horizon=H,
        ),
    )
    say(f"18-month risk difference per 1,000: {1000 * res['rd']:.4f}")


# Bootstrap computations keep one copy of each patient's records and use their draw multiplicity.
@njit(cache=True)
def accumulate(V, W, who, eta, residual, variance, fy, fu, ff):
    for i in range(len(who)):
        j = who[i]
        if W[i] == 0.0:
            continue
        value = eta[j]
        for k in range(V.shape[1]):
            value += V[i, k] * fy[k]
        p = 1.0 / (1.0 + np.exp(-value))
        g = (residual[i] - p) * W[i]
        h = p * (1.0 - p) * W[i]
        variance[j] += h
        fu[j] += g
        for k in range(V.shape[1]):
            a = V[i, k]
            if a != 0:
                ff[j, k] += a * h
                ff[-1, k] += a * g
                for l in range(k + 1):
                    ff[-2 - l, k] += a * V[i, l] * h


def logistic(X, y, w, V=None, who=None, tol=1e-9):
    # Split time-constant and varying columns to accumulate the same score and information by patient.
    p = X.shape[1]
    q = 0 if V is None else V.shape[1]
    b = np.zeros(p + q)
    b[0] = np.log((w @ y) / (w @ (1.0 - y)))
    for it in range(65):
        lin = X @ b[:p]
        if q:
            h = np.zeros(len(X))
            g = np.zeros(len(X))
            cross = np.zeros((len(X) + 1 + q, q))
            accumulate(V, w, who, lin, y, h, b[p:], g, cross)
            xy = X.T @ cross[: len(X)]
            Q = cross[-2 : -2 - q : -1].copy()
            xx = X.T @ (h[:, None] * X)
            H = np.block([[xx, xy], [xy.T, Q + np.triu(Q, 1).T]])
            G = np.r_[X.T @ g, cross[-1]]
        else:
            v = expit(lin)
            G = X.T @ (w * (y - v))
            H = X.T @ ((w * v * (1 - v))[:, None] * X)
        if np.max(abs(G)) < tol:
            break
        step = np.linalg.lstsq(H, G, rcond=1.0e-14)[0]
        if np.max(abs(step)) < 1.0e-11:
            break
        b += step
    if np.max(abs(G)) / w.sum() > 1.0e-8:
        raise ArithmeticError(("score", it, np.max(abs(G)) / w.sum()))
    return (X @ b[:p])[who] + V @ b[p:] if q else X @ b


@njit(cache=True)
def histories(t, y, A, S, C, TV):
    n = len(t)
    lag = np.zeros((n, 2))
    follow = np.zeros((n, 3))
    okay = np.zeros((n, 2), np.bool_)
    retain = np.zeros((n, 2), np.bool_)
    times = np.zeros((n, 2), np.int32)
    for i in range(n):
        if t[i] == 1:
            gl = False
            sg = False
            lost = False
        else:
            lag[i, 0] = A[i - 1]
            lag[i, 1] = S[i - 1]
            for k in range(3):
                follow[i, k] = follow[i - 1, k]
            if A[i] == 1:
                times[i, 0] = times[i - 1, 0]
            elif times[i - 1, 0] + times[i - 1, 1] > 0:
                times[i, 1] = times[i - 1, 1] + 1
        if A[i] == 1:
            times[i, 0] += 1
        for k in range(3):
            follow[i, k] = max(follow[i, k], TV[i, k])
        if t[i] <= 6:
            gl = gl or A[i] == 1
            sg = sg or S[i] == 1
        okay[i, 0] = not gl and (t[i] < 6 or sg)
        okay[i, 1] = not sg and (t[i] < 6 or gl)
        for k in range(2):
            retain[i, k] = okay[i, k] and not lost
        if C[i]:
            lost = True
    return lag, follow, okay, retain, times


@njit(cache=True)
def prior_prod(t, wp):
    ans = np.ones(len(t))
    for i in range(1, len(t)):
        if t[i] > 1:
            ans[i] = ans[i - 1] * wp[i - 1]
    return ans


class Panel:
    def __init__(self, panel, full):
        x = prepare_panel(panel)
        x.drop(columns=["id"], inplace=True)
        t = x.t.to_numpy(int)
        first = t == 1
        self.n = n = int(first.sum())
        assert n == full["cohort"]["patients"] and len(x) == full["cohort"]["person_months"]
        self.base = np.ascontiguousarray(
            np.column_stack((np.ones(n), x.loc[first, BASELINE_COVARIATES].fillna(0))), float
        )
        self.one = x.Z_observed.to_numpy(float)[first]
        self.t = t
        self.i = i = np.cumsum(first) - 1
        self.tv = np.ascontiguousarray(x[TIME_VARYING].values, float)
        self.A = x.A.to_numpy(int).copy()
        self.S = x.A_sglt2.to_numpy(int).copy()
        self.Y = x.Y.to_numpy(float).copy()
        self.C = x.C_ltfu.to_numpy(float).copy()
        del x
        gc.collect()
        self.lag, self.history, self.okay, self.retain, self.times = histories(
            t, self.Y, self.A, self.S, self.C, self.tv
        )
        self.j, self.z = np.where(self.retain)
        assert len(self.j) == full["cohort"]["clone_rows"]
        self.early = early = t < 6
        self.end = end = t == 6
        self.earlyV = np.ascontiguousarray(
            np.column_stack((self.lag[early], self.tv[early], np.eye(5)[t[early] - 1, 1:]))
        )
        self.endV = np.ascontiguousarray(self.history[end])
        self.ltfuV = np.ascontiguousarray(np.column_stack((t, self.lag[:, 0], self.tv)))
        assert len(self.endV) == len(np.unique(i[end]))

    def rows(self, rep=-1):
        n, i, t = self.n, self.i, self.t
        count = np.ones(n)
        if rep >= 0:
            rng = np.random.default_rng(np.random.SeedSequence(BOOTSTRAP_SEED, spawn_key=(rep,)))
            count = np.bincount(rng.choice(n, n, replace=True), minlength=n).astype(float)
        w = count[i]
        one = self.one
        scores = []
        for yy, c in [
            (np.nan_to_num(one), count * np.isfinite(one)),
            ((one == 1).astype(float), count),
            ((one == 0).astype(float), count),
        ]:
            p = np.clip(expit(logistic(self.base, yy, c)), SCORE_CLIP, 1 - SCORE_CLIP)
            scores.append(np.log(p / (1.0 - p)))
        by = np.bincount(i, weights=w)

        def scale(val):
            u = val - by @ val / by.sum()
            return u / np.sqrt((by @ np.square(u)) / (by.sum() - 0.5))

        X = np.column_stack([np.ones(n)] + [scale(v) for v in scores])
        pr = expit(logistic(X, 1.0 - self.C, 2 * w, self.ltfuV, i))
        marg = 1.0 - np.bincount(t, weights=w * self.C)[1:] / np.bincount(t, weights=w)[1:]
        ltfu = prior_prod(t, marg[t - 1].clip(0.01, 1) / pr.clip(0.01, 1))
        wt = np.ones((len(t), 2))
        for sel, V in ((self.early, self.earlyV), (self.end, self.endV)):
            J = i[sel]
            W = count[J]
            outcome = self.okay[sel].astype(float)
            tt = t[sel] - int(t[sel].min())
            num = np.bincount(tt, weights=W * outcome.mean(1)) / np.bincount(tt, weights=W)
            for z in (0, 1):
                p = expit(logistic(self.base, outcome[:, z], W, V, J, tol=2e-8))
                wt[sel, z] = num[tt].clip(0.01, 1.0) / p.clip(0.01, 1.0)
        post = t > 6
        positions = np.flatnonzero(post)
        wt[positions] = wt[positions - (t[post] - 6)]
        j, z = self.j, self.z
        use = w[j] > 0
        j, z = j[use], z[use]
        ids = i[j]
        cnt = count[ids]
        raw = ltfu[j] * wt[j, z]
        bounds = np.quantile(np.repeat(raw, cnt.astype(int)), [0.01, 0.99])
        return dict(
            ids=ids,
            m=cnt,
            weights=raw.clip(*bounds),
            X=X[ids],
            res=z - expit(scores[0][ids]),
            tv=self.tv[j],
            y=self.Y[j],
            t=t[j],
            z=z,
            on=self.times[j, 0],
            off=self.times[j, 1],
            sg=self.S[j],
            count=count,
        )


@njit(cache=True)
def totals(odds, denom, off, alpha, weight, modifier):
    out = np.zeros((3, 2, len(off) - 1))
    for j in range(len(off) - 1):
        a = b = c = d = e = f = 0.0
        for i in range(off[j], off[j + 1]):
            p = 1.0 / (1.0 + odds[i] * denom[j])
            v = p * (1.0 - p)
            dv = v * (1.0 - 2.0 * p)
            u = weight[i]
            r = modifier[i]
            a += u * p
            b += u * v
            c += u * dv
            d += r * p
            e += r * v
            f += r * dv
        out[0, 0, j] = a
        out[0, 1, j] = d
        out[1, 0, j] = b
        out[1, 1, j] = e
        out[2, 0, j] = c
        out[2, 1, j] = f
    return out


class Fit:
    def __init__(self, B, C, L, y, n, weight, mod):
        self.B, ix = np.unique(B, axis=0, return_inverse=True)
        ix = ix.ravel()
        p = np.argsort(ix)
        self.n = n
        self.t = C.T @ y / n
        self.k = B.shape[1]
        self.offset = np.exp(-L[p])
        self.bounds = np.r_[0, np.cumsum(np.bincount(ix))]
        self.weight = weight[p]
        self.mod = mod[p] * self.weight
        self.W = np.eye(C.shape[1])
        self.pen = 0.0
        np.testing.assert_allclose(
            C, np.column_stack([weight[:, None] * B, (mod * weight)[:, None] * B]), atol=1e-12
        )

    def parts(self, b):
        g = totals(self.offset, np.exp(-(self.B @ b)), self.bounds, 0.0, self.weight, self.mod)
        m = self.t - (g[0] @ self.B).ravel() / self.n
        J = -((g[1][:, None, :] * self.B.T) @ self.B).reshape(-1, self.k) / self.n
        return m, J, g[2]

    def value_gradient(self, b):
        m, J, s = self.parts(b)
        wj = self.W @ J
        value = self.n * m @ self.W @ m
        grad = 2 * self.n * wj.T @ m
        if self.pen:
            info = self.n * J.T @ wj + dsm.INFORMATION_RIDGE * np.eye(self.k)
            sign, det = np.linalg.slogdet(info)
            assert sign > 0
            value -= self.pen * det
            P = (wj @ np.linalg.inv(info)).reshape(2, self.k, self.k)
            term = ((self.B @ P) * self.B).sum(axis=2)
            grad += 2 * self.pen * ((term * s).sum(axis=0) @ self.B)
        return float(value), grad


def cluster_sum(ids, v, n):
    return np.column_stack([np.bincount(ids, weights=a, minlength=n) for a in v.T])


def comparator(r):
    m, w, y, ids, t, z, c = [r[k] for k in ("m", "weights", "y", "ids", "t", "z", "count")]
    cell = z * 18 + t - 1
    W = m * w
    d = np.bincount(cell, weights=W)
    raw = np.bincount(cell, weights=W * y) / d
    x = np.column_stack([np.ones(36), np.repeat([0, 1], 18), np.tile(np.eye(18)[:, 1:], (2, 1))])
    G = c[np.unique(ids)].sum()
    ans = {}
    for key in ["flexible", "constant"]:
        if key == "flexible":
            h = raw
        else:
            fit = GLM(raw, x, family=families.Binomial(), freq_weights=d).fit(maxiter=100, tol=1e-10)
            assert fit.converged
            h = fit.predict(x)
        R, g, _ = dsm._risk_and_gradient(h)
        g[0] *= -1
        g = g.ravel()
        if key == "flexible":
            a = g / d
        else:
            a = x @ np.linalg.solve(x.T @ ((d * h * (1 - h))[:, None] * x), x.T @ (g * h * (1 - h)))
        s = np.bincount(ids, weights=w * (y - h[cell]) * a[cell], minlength=len(c))
        ans[key] = dict(rd=R[1] - R[0], risks=R, se=np.sqrt(c @ (s * s) * G / (G - 1)))
    return ans


def cov_rd(X, B, unt, y, w, ids, m, c, cell, L, v, T, h):
    # Solve the stacked equations in the risk-difference direction only.
    p = X.shape[1]
    q = p + B.shape[1]
    H = np.zeros((q, q))
    z = expit(L)
    V = v * (1.0 - v)
    W = w * m
    H[:p, :p] = X.T @ ((unt * W * z * (1 - z))[:, None] * X)
    H[p:, :p] = T.T @ ((V * m)[:, None] * X)
    H[p:, p:] = T.T @ ((V * m)[:, None] * B)
    R, g, _ = dsm._risk_and_gradient(h)
    g[0] *= -1
    d = g.ravel() / np.bincount(cell, weights=W)
    a = W * V * d[cell]
    u = np.linalg.solve(H.T, np.r_[X.T @ a, B.T @ a])
    terms = unt * w * (y - z) * (X @ u[:p]) + (T @ u[p:]) * (y - v) + w * d[cell] * (v - h[cell])
    scores = np.bincount(ids, weights=terms, minlength=len(c))
    n = c[np.unique(ids)].sum()
    return np.sqrt((c @ scores**2) * n / (n - 1))


def background(x, y, W):
    # Month intercepts are an equivalent coding of the intercept and month indicators.
    a = x[:, :7]
    t = x[:, 7].astype(int) - 1
    p = a.shape[1] - 1
    X = np.ascontiguousarray(a[:, 1:])
    d = np.bincount(t, weights=W)
    yy = np.bincount(t, weights=W * y)
    assert (d > 0).all()
    b = np.r_[np.zeros(p), np.log((yy + 0.1) / (d - yy + 0.1))]
    for _ in range(50):
        lin = X @ b[:p] + b[p:][t]
        prob = expit(lin)
        v = W * prob * (1.0 - prob)
        r = W * (y - prob)
        grad = np.r_[X.T @ r, np.bincount(t, weights=r)]
        if np.max(np.abs(grad)) < 1.0e-9:
            break
        M = cluster_sum(t, v[:, None] * X, 18)
        H = np.block([[X.T @ (v[:, None] * X), M.T], [M, np.diag(np.bincount(t, weights=v))]])
        step = np.linalg.solve(H, grad)
        b += step
    assert np.max(abs(grad)) / np.sum(W) < dsm.SCORE_TOLERANCE
    return lin, np.column_stack([X, np.eye(18)[t]])


def bootstrap_fit(r, K):
    z, t, ids, x, y, w, m, c, sg, on, off, TV, res = [
        r[k] for k in ["z", "t", "ids", "X", "y", "weights", "m", "count", "sg", "on", "off", "tv", "res"]
    ]
    W = m * w
    post = t > 6
    n = int(m[post].sum())
    cell = z * 18 + t - 1
    treated = on > 0
    use = treated | (off > 0)
    unt = ~use
    B = np.column_stack([treated, piecewise_basis(on, K["on"]), piecewise_basis(off, K["wash"])])
    sw = (off > 0) & (sg == 1)
    if y[sw & post].sum() > 0:
        B = np.column_stack([B, sw.astype(float)])
    k = B.shape[1]
    mod = TV.max(1)
    mod -= m[post] @ mod[post] / n
    C = dsm.contrast_factors(w, res, [np.ones(len(ids)), mod], B)
    L, X = background(np.column_stack([x, TV, t]), y, unt * W)
    i = post & use
    reg = dsm.regression_start(B[i], L[i], y[i], W[i])
    starts = [np.zeros(k)] + ([np.clip(reg, -dsm.BOUND, dsm.BOUND)] if reg is not None else [])
    inputs = B[use], C[use] * m[use, None], L[use], y[use], n
    obj = Fit(*inputs, (W * res)[use], mod[use])
    b1 = dsm.solve(obj, starts)["beta"]
    score = C[use] * (y[use] - expit(L[use] + B[use] @ b1))[:, None]
    cluster = cluster_sum(ids[use], score, len(c))
    meat = cluster.T @ (cluster * c[:, None]) / n
    obj.W = dsm.full_inverse(meat + dsm.COVARIANCE_RIDGE * np.eye(k * 2))
    obj.pen = dsm.PENALTY_STRENGTH
    starts = dsm.starting_values(reg, b1, k, 4)
    sol = dsm.solve(obj, starts)
    b = sol["beta"]
    M, J, _ = obj.parts(b)
    v = expit(L + B @ b)
    h, R = dsm.strategy_hazards(v, W, cell, 18)
    se = cov_rd(X, B, unt, y, w, ids, m, c, cell, L, v, C @ (obj.W @ J), h)
    curves = {key: v @ b for key, v in curve_designs(K, k).items()}
    return dict(
        rd=R[1] - R[0],
        risks=R,
        rd_se=se,
        beta=b,
        **curves,
        flags=dsm.numerical_flags(sol, b),
        criterion=sol["criterion"],
        solutions=len(sol["distinct_terminal_groups"]),
        starts=len(starts),
        J=n * M @ obj.W @ M,
    )


def load_result(path):
    return json.loads(path.read_bytes())


def initialize(panel, full):
    global sample, study
    study = full
    sample = Panel(panel, full)


def resample(i):
    r = sample.rows(i)
    comp = comparator(r)
    result = bootstrap_fit(r, study["knots"])
    if (
        not np.isfinite(
            np.r_[
                result["risks"], result["rd"], result["rd_se"], result["on"], result["wash"], result["beta"]
            ]
        ).all()
        or result["rd_se"] <= 0
    ):
        raise ArithmeticError(f"Non-finite estimate or invalid standard error in draw {i}")
    return dict(index=i, comparators=comp, **result)


def run_bootstrap(panel, output, full, n, jobs):
    if source_hashes(panel) != full["sources"]:
        raise ValueError("The cohort or programs differ from the full fit. Use a new output folder.")
    pending = [i for i in range(n) if not (output / "bootstrap" / f"draw_{i:04d}.json").exists()]
    if not pending:
        return
    with ProcessPoolExecutor(max_workers=jobs, initializer=initialize, initargs=(panel, full)) as workers:
        for j, v in enumerate(workers.map(resample, pending), 1):
            v["sources"] = full["sources"]
            save_json(output / "bootstrap" / f"draw_{v['index']:04d}.json", v)
            if j % 25 == 0 or j == len(pending):
                say(f"Completed {j} of {len(pending)} remaining resamples")


def summarize(output, full, n):
    draws = [load_result(output / "bootstrap" / f"draw_{i:04d}.json") for i in range(n)]
    if not all(d["index"] == i and d["sources"] == full["sources"] for i, d in enumerate(draws)):
        raise ValueError("Bootstrap draw and cohort provenance differ.")

    def stat(est, se, y):
        lo, hi = np.percentile(y, [2.5, 97.5])
        return dict(
            estimate=est,
            stacked_se=se,
            bootstrap=dict(mean=np.mean(y), sd=np.std(y, ddof=1), percentile_2_5=lo, percentile_97_5=hi),
        )

    m = full["model"]
    out = dict(
        draws=n,
        failed=0,
        bound=sum(x["flags"]["boundary"] for x in draws),
        switch_coefficient_dropped=sum(len(x["beta"]) == 5 for x in draws),
        adopted=stat(m["rd"], m["se"]["rd"], [x["rd"] for x in draws]),
        comparators={
            k: stat(v["rd"], v["se"], [x["comparators"][k]["rd"] for x in draws])
            for k, v in full["comparators"].items()
        },
    )
    out["curves"] = {
        k: [stat(est, m["se"][k][t], [x[k][t] for x in draws]) for t, est in enumerate(m["curves"][k])]
        for k in ["on", "wash"]
    }
    save_json(output / "bootstrap_summary.json", out)
    pd.DataFrame(
        [
            dict(
                estimator=k,
                estimate=x["estimate"] * 1000,
                analytical_se=x["stacked_se"] * 1000,
                **{key: y * 1000 for key, y in x["bootstrap"].items()},
            )
            for k, x in {"structural": out["adopted"], **out["comparators"]}.items()
        ]
    ).to_csv(output / "bootstrap_rd_per_1000.csv", index=False)
    print(json.dumps(out["adopted"], default=_json_default))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("fit", "bootstrap", "summary"), required=True)
    parser.add_argument("--panel", type=Path, default=PANEL)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=1000)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.jobs < 1 or args.replicates < 2:
        parser.error("Use positive jobs and at least two patient resamples.")
    args.output.mkdir(exist_ok=True, parents=True)
    path = args.output / "results.json"
    if args.stage == "fit":
        if path.exists() and load_result(path)["sources"] != source_hashes(args.panel):
            parser.error("The panel or programs changed. Use a new output folder.")
        return fit_cohort(args.panel, args.output)
    full = load_result(path)
    if args.stage == "bootstrap":
        run_bootstrap(args.panel, args.output, full, args.replicates, args.jobs)
    summarize(args.output, full, args.replicates)


if __name__ == "__main__":
    main()
