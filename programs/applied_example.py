"""Applied example: GLP-1 receptor agonists versus SGLT-2 inhibitors after metformin, in adults with T2DM and OUD.

Needs the person-month claims panel (PANEL below), which is not public. OUT gets aggregate results only.

    python applied_example.py --stage fit --output OUT
    python applied_example.py --stage bootstrap --replicates 1000 --output OUT    # resumable
    python applied_example.py --stage summary --output OUT
"""
import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"  # one BLAS thread per worker
import argparse
import gc
import hashlib
import json
from pathlib import Path
import time
import traceback
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import expit
from statsmodels.tools import add_constant
import duration_snmm as dsm

# Study settings
PANEL = Path(__file__).resolve().parent.parent/"raw data"/"derived"/"glp1_oud_analytic_acute_any.csv.gz"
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
    "age", "flag_male", "bs_depression", "bs_anxiety", "bs_bipolar", "bs_schizophrenia", "bs_adhd", "bs_personality_d",
    "bs_any_sud", "bs_aud", "bs_oud_dependence", "bs_oud_unspecified", "bs_prior_overdose", "bs_suicidal_ideation",
    "bs_cvd", "bs_ckd", "bs_liver", "bs_hypertension", "bs_hyperlipidemia", "bs_sleep_apnea", "bs_obesity",
    "bs_chronic_pain", "bs_buprenorphine", "bs_naltrexone", "bs_methadone", "bs_n_claims", "bs_n_inpatient",
    "bs_heart_failure", "payer_dual", "payer_medicare", "payer_medicaid", "payer_none",  # reference payer is commercial
    "index_2023", "index_2024", "index_2025_on"]  # index year, 2025 and 2026 pooled
BY_CLONE = ["id", "Z_clone"]
PANEL_COLUMNS = (["patient_id", "t", "month_start", "month_end", "last_claim_date", "index_year", "A_glp1", "A_sglt2", "Y",
    "flag_female"]+TIME_VARYING+[name for name in BASELINE_COVARIATES if not name.startswith("index_")])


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
        model = sm.GLM(outcome[fitted_rows].to_numpy(dtype=float), design.loc[fitted_rows], family=sm.families.Binomial()).fit()
        probability = np.clip(np.asarray(model.predict(design), dtype=float), SCORE_CLIP, 1-SCORE_CLIP)
        return np.log(probability/(1-probability))
    one_drug = baseline["Z_observed"].notna()
    scores = pd.DataFrame(dict(id=baseline["id"].to_numpy(),
        X=logit(baseline["Z_observed"], one_drug),
        X_glp1=logit(((baseline["init_glp1"] == 1) & (baseline["init_sglt2"] == 0)).astype(float), slice(None)),
        X_sglt2=logit(((baseline["init_glp1"] == 0) & (baseline["init_sglt2"] == 1)).astype(float), slice(None))))
    return df.drop(columns=["X", "X_glp1", "X_sglt2"], errors="ignore").merge(scores, on="id", how="left", validate="many_to_one")


def prepare_panel(path=PANEL):
    """Read the panel and add grace-period drug starts, the loss-to-follow-up flag, and the baseline scores."""
    panel = pd.read_csv(path, usecols=PANEL_COLUMNS)
    if panel["patient_id"].isna().any():
        raise ValueError("Panel rows without a patient identifier")
    final = panel.loc[panel["t"] == HORIZON]
    completed = set(final.loc[pd.to_datetime(final["last_claim_date"]) >= pd.to_datetime(final["month_end"]), "patient_id"])
    year = panel["index_year"]
    if year.min() != REFERENCE_INDEX_YEAR:
        raise ValueError(f"The earliest calendar year of time zero is {year.min()}, and the reference year is {REFERENCE_INDEX_YEAR}")
    panel["index_2023"], panel["index_2024"], panel["index_2025_on"] = ((year == 2023).astype(int), (year == 2024).astype(int),
        (year >= 2025).astype(int))
    panel = panel.loc[pd.to_datetime(panel["month_start"]) <= STUDY_END].copy()
    panel = harmonize_sex(panel).rename(columns={"patient_id": "id", "A_glp1": "A"})
    for column in ("A", "A_sglt2", "Y", "t"):
        panel[column] = panel[column].astype(int)
    panel = panel.loc[panel["t"] <= HORIZON].copy()
    starts = panel.loc[panel["t"] <= GRACE].groupby("id").agg(init_glp1=("A", "max"), init_sglt2=("A_sglt2", "max")).reset_index()
    starts["Z_observed"] = starts["init_glp1"].astype(float).where(starts["init_glp1"] != starts["init_sglt2"])
    panel = panel.merge(starts, on="id", how="left")
    last_claim = pd.to_datetime(panel["last_claim_date"], errors="coerce")
    final_month = panel["t"] == panel.groupby("id")["t"].transform("max")
    panel["C_ltfu"] = (final_month & last_claim.notna() & (last_claim < STUDY_END-LTFU_GAP) & (panel["Y"] == 0)).astype(int)
    # claims run through the end of month 18, so follow-up was completed
    panel.loc[(panel["t"] == HORIZON) & panel["id"].isin(completed), "C_ltfu"] = 0
    panel[TIME_VARYING] = panel[TIME_VARYING].fillna(0).astype(float)
    keep =["id", "t", "A", "A_sglt2", "Y", "C_ltfu", "init_glp1", "init_sglt2", "Z_observed"]+TIME_VARYING+BASELINE_COVARIATES
    panel = panel[keep].sort_values(["id", "t"]).reset_index(drop=True)
    dsm.require_monthly_order(panel, ("id",))
    return baseline_scores(panel)


# 2. Clones and weights

def clone_rows(df):
    """Uncensored clone rows with truncated stabilized weights in sw."""
    # baseline covariates are joined only where the adherence models need them (saves memory)
    covariates = df.loc[df["t"] == 1].set_index("id")[BASELINE_COVARIATES]
    longitudinal = df.drop(columns=BASELINE_COVARIATES)
    rows = (pd.concat([longitudinal.assign(Z_clone=0), longitudinal.assign(Z_clone=1)], ignore_index=True)
        .sort_values(BY_CLONE+["t"]).reset_index(drop=True))
    dsm.require_monthly_order(rows, BY_CLONE)
    def baseline_for(selected):
        return covariates.loc[rows.loc[selected, "id"].to_numpy()].set_axis(rows.index[selected.to_numpy()])
    grace, end, post = rows["t"] <= GRACE, rows["t"] == GRACE, rows["t"] > GRACE
    keys = [rows[column] for column in BY_CLONE]
    started_glp1 = (rows["A"]*grace).groupby(keys).transform("max")
    started_sglt2 = (rows["A_sglt2"]*grace).groupby(keys).transform("max")
    glp1 = rows["Z_clone"] == 1
    # censor at a fill of the other drug, or at month 6 if the assigned drug was never started
    rows["C_adherence"] = ((glp1 & grace & (rows["A_sglt2"] == 1)) | (glp1 & end & (started_glp1 == 0))
        | (~glp1 & grace & (rows["A"] == 1)) | (~glp1 & end & (started_sglt2 == 0))).astype(int)

    for column in ("X", "X_glp1", "X_sglt2", "t"):
        rows[f"{column}_s"] = dsm.standardize(rows[column])
    rows["A_lag"] = rows.groupby(BY_CLONE)["A"].shift(1).fillna(0)
    rows["A_sglt2_lag"] = rows.groupby(BY_CLONE)["A_sglt2"].shift(1).fillna(0)
    binomial = sm.families.Binomial()
    def remain_probability(outcome, design):
        fitted = sm.GLM(np.asarray(outcome, dtype=float), design, family=binomial).fit()
        probability = np.clip(np.asarray(fitted.predict(design), dtype=float), PROBABILITY_FLOOR, 1.)
        del fitted
        gc.collect()  # statsmodels holds reference cycles, so free the arrays now
        return probability

    # loss to follow-up
    design = add_constant(rows[["t_s", "A_lag", "X_s", "X_glp1_s", "X_sglt2_s"]+TIME_VARYING], has_constant="add")
    marginal = rows.groupby("t")["C_ltfu"].transform(lambda s: 1-s.mean()).clip(PROBABILITY_FLOOR, 1.)
    rows["w_ltfu_period"] = marginal.to_numpy()/remain_probability(1-rows["C_ltfu"], design)
    rows["w_ltfu"] = dsm.cumulative_weights(rows, "w_ltfu_period", BY_CLONE, lag=True)

    # staying in the strategy: months 1-5, then month 6, whose weight carries forward
    rows["adherent"] = (rows.groupby(BY_CLONE)["C_adherence"].cumsum() == 0).astype(float)
    early = rows["t"] < GRACE
    pooled = rows.loc[early].groupby("t")["adherent"].mean()
    rows["w_adherence"] = 1.0
    for strategy in (0, 1):
        arm = early & (rows["Z_clone"] == strategy)
        months = pd.get_dummies(rows.loc[arm, "t"].astype(int), prefix="grace_t", drop_first=True, dtype=float)
        design = add_constant(pd.concat([rows.loc[arm, ["A_lag", "A_sglt2_lag"]+TIME_VARYING], baseline_for(arm), months], axis=1),
            has_constant="add")
        numerator = rows.loc[arm, "t"].map(pooled).clip(PROBABILITY_FLOOR, 1.).to_numpy()
        rows.loc[arm, "w_adherence"] = numerator/remain_probability(rows.loc[arm, "adherent"], design)
    history = [f"{column}_grace_history" for column in TIME_VARYING]
    for column, name in zip(TIME_VARYING, history):
        rows[name] = rows.groupby(BY_CLONE)[column].cummax()
    pooled_end = np.clip(rows.loc[end, "adherent"].mean(), PROBABILITY_FLOOR, 1.)
    for strategy in (0, 1):
        arm = end & (rows["Z_clone"] == strategy)
        design = add_constant(pd.concat([baseline_for(arm), rows.loc[arm, history]], axis=1), has_constant="add")
        rows.loc[arm, "w_adherence"] = pooled_end/remain_probability(rows.loc[arm, "adherent"], design)
    end_weight = rows["w_adherence"].where(end).groupby(keys).transform("max")
    rows.loc[post, "w_adherence"] = end_weight[post].fillna(1.)

    rows = dsm.retain_uncensored(rows, by=BY_CLONE)
    rows["sw"] = dsm.truncate_weights(rows["w_ltfu"]*rows["w_adherence"], *TRUNCATION)
    return rows


# 3. Treatment history and duration splines

def treatment_history(rows):
    """ever_on, t_on (consecutive GLP-1 RA months) and t_off (months since the last GLP-1 RA month), within clone.

    An SGLT-2 inhibitor month ends the treated spell, and t_off keeps counting through it.
    """
    rows = rows.sort_values(BY_CLONE+["t"]).copy()
    glp1, sglt2 = rows["A"].to_numpy(dtype=np.int8), rows["A_sglt2"].to_numpy(dtype=np.int8)
    keys = rows[BY_CLONE].to_numpy()
    first = np.ones(len(rows), dtype=bool)
    first[1:] = np.any(keys[1:] != keys[:-1], axis=1)
    on, off, ever = (np.zeros(len(rows), dtype=np.int32) for _ in range(3))
    for i in range(len(rows)):
        if first[i]:
            on[i], ever[i], off[i] = int(glp1[i] == 1 and sglt2[i] == 0), glp1[i], 0
        elif sglt2[i] == 1:
            ever[i] = max(ever[i-1], glp1[i])
            off[i] = off[i-1]+1 if glp1[i] == 0 and ever[i-1] == 1 else 0
        elif glp1[i] == 1:
            on[i], ever[i] = on[i-1]+1, 1
        else:
            ever[i] = ever[i-1]
            off[i] = off[i-1]+1 if ever[i] else 0
    rows["t_on"], rows["t_off"], rows["ever_on"] = on, off, ever
    return rows


def piecewise_basis(duration, knots):
    """Piecewise-linear spline: months up to the first knot, then months past each knot."""
    duration = np.asarray(duration, dtype=float)
    columns, previous = [], 0.
    for knot in np.sort(np.asarray(knots, dtype=float)):
        columns.append(np.clip(duration-previous, 0., max(knot-previous, 1e-6)))
        previous = knot
    columns.append(np.maximum(duration-previous, 0.))
    return np.column_stack(columns)


def choose_knot(durations):
    durations = np.asarray(durations, dtype=float)
    if durations.size == 0 or durations.max() <= 1:
        return np.array([FALLBACK_KNOT])
    return np.unique(np.quantile(durations, [KNOT_QUANTILE]))


def choose_knots(rows):
    """Median months on treatment, and median months since stopping among months off both drugs."""
    stopped = (rows["t_off"] > 0) & (rows["ever_on"] == 1) & (rows["A"] == 0) & (rows["A_sglt2"] == 0)
    return dict(on=choose_knot(rows.loc[rows["t_on"] > 0, "t_on"]), wash=choose_knot(rows.loc[stopped, "t_off"]))


# 4. Structural model and comparators

def structural_inputs(rows, knots):
    """Background design, basis and contrast equations for the structural fit.

    The basis is treatment, the two splines, and the switch state (SGLT-2 inhibitor during or after GLP-1 RA use).
    The contrast equations use the residualized strategy, alone and times OUD medication in the month.
    """
    post = (rows["t"] > GRACE).to_numpy()
    y = rows["Y"].to_numpy(dtype=float)
    treated = ((rows["A"] == 1) & (rows["A_sglt2"] == 0)).to_numpy(dtype=float)
    stopped = ((rows["A"] == 0) & (rows["A_sglt2"] == 0) & (rows["ever_on"] == 1) & (rows["t_off"] > 0)).to_numpy(dtype=float)
    switch = ((rows["A_sglt2"] == 1) & (rows["ever_on"] == 1)).to_numpy(dtype=float)
    on, wash = piecewise_basis(rows["t_on"], knots["on"]), piecewise_basis(rows["t_off"], knots["wash"])
    columns = [treated[:, None], treated[:, None]*on, stopped[:, None]*wash]
    # switch coefficient only if that state has a post-grace event
    if y[post & (switch == 1)].sum() > 0:
        columns.append(switch[:, None])
    basis = np.concatenate(columns, axis=1)
    grace_treated = (rows["A"]*(rows["t"] <= GRACE)).rename("A_pre")
    months = pd.get_dummies(rows["t"].astype(int), prefix="t", drop_first=True, dtype=float)
    background = dsm.float_design(add_constant(pd.concat([rows[["X_s", "X_glp1_s", "X_sglt2_s"]+TIME_VARYING], grace_treated, months],
        axis=1), has_constant="add"))
    weights = rows["sw"].to_numpy(dtype=float)
    medication = rows[TIME_VARYING].max(axis=1).to_numpy(dtype=float)
    modifiers = [np.ones(len(rows)), medication-medication[post].mean()]
    modifiers = [modifiers[0]]+[values for values in modifiers[1:] if np.std(values[post]) > MODIFIER_SPREAD]
    # instrument: strategy minus its baseline probability
    residual = rows["Z_clone"].to_numpy(dtype=float)-expit(rows["X"].to_numpy(dtype=float))
    return dict(outcome=y, weights=weights, background_design=background.to_numpy(dtype=float),
        untreated=(rows["ever_on"] == 0).to_numpy(), basis=basis, post=post, grace_treated=grace_treated.to_numpy(dtype=float),
        contrast=dsm.contrast_factors(weights, residual, modifiers, basis), strategy=rows["Z_clone"].to_numpy(dtype=int),
        month=rows["t"].to_numpy(dtype=int), clusters=rows["id"].to_numpy(), duration_columns=on.shape[1]+wash.shape[1])


def curve_designs(knots, size):
    """Design rows for the on-treatment and washout curves."""
    month = np.arange(CURVE_MONTHS+1.)
    on_spline, wash_spline = piecewise_basis(month, knots["on"]), piecewise_basis(month, knots["wash"])
    end_on = 1+on_spline.shape[1]
    on, wash = np.zeros((len(month), size)), np.zeros((len(month), size))
    on[:, 0], on[:, 1:end_on] = month > 0, on_spline
    wash[:, end_on:end_on+wash_spline.shape[1]] = wash_spline
    return dict(on=on, wash=wash)


def analyze(source, knots=None):
    """Clone, weight, and fit DC-TTE and both comparators. Knots come from the data unless passed in."""
    rows = treatment_history(clone_rows(source))
    knots = choose_knots(rows) if knots is None else knots
    inputs = structural_inputs(rows, knots)
    fit = dsm.fit_structural_model(**inputs, horizon=HORIZON, curve_designs=curve_designs(knots, inputs["basis"].shape[1]))
    comparators = {}
    for label, flexible in (("flexible", True), ("constant", False)):
        comparators[label] = dsm.weighted_comparator(rows, "Z_clone", HORIZON, flexible)[0]
    return rows, inputs, knots, fit, comparators


def support(rows, inputs):
    """Post-grace rows and events by treatment state."""
    post, neither = inputs["post"], (rows["A"] == 0) & (rows["A_sglt2"] == 0)
    states = dict(on_treatment=((rows["A"] == 1) & (rows["A_sglt2"] == 0)).to_numpy(),
        washout=(neither & (rows["ever_on"] == 1) & (rows["t_off"] > 0)).to_numpy(), never_treated=inputs["untreated"],
        switch=((rows["A_sglt2"] == 1) & (rows["ever_on"] == 1)).to_numpy())
    y, w = inputs["outcome"], inputs["weights"]
    return {name: dict(rows=int((post & mask).sum()), events=int(y[post & mask].sum()), weighted_events=float(w[post & mask]@y[post & mask]))
        for name, mask in states.items()}


# 5. Runs

def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    raise TypeError(f"Unserializable value of type {type(value)}")


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value, default=_json_default, indent=1), encoding="utf-8")
    temporary.replace(path)


def source_hashes():
    paths = (Path(__file__).resolve(), Path(dsm.__file__).resolve(), PANEL)
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def adopted_summary(fit):
    return dict(rd=fit["rd"], rd_se=fit["se"]["rd"], risks=fit["risks"], risks_se=[fit["se"]["risk0"], fit["se"]["risk1"]],
        beta=fit["beta"], beta_se=fit["se"]["beta"], on=fit["curves"]["on"], wash=fit["curves"]["wash"],
        on_se=fit["se"]["on"], wash_se=fit["se"]["wash"], flags=fit["flags"],
        solutions=[dict(beta=group["beta"], criterion=group["criterion"]) for group in fit["solutions"]],
        overidentification=fit["overidentification"], information_eigenvalues=fit["information_eigenvalues"],
        grace=fit["grace"], observed_risks=fit["observed_risks"], background=fit["background"],
        analysis_rows=fit["analysis_rows"], post_rows=fit["post_rows"])


def fit_cohort(output):
    started = time.time()
    source = prepare_panel()
    rows, inputs, knots, fit, comparators = analyze(source)
    save_json(Path(output)/"results.json", dict(sources=source_hashes(), horizon=HORIZON, grace=GRACE, study_end=str(STUDY_END.date()),
        baseline_covariates=BASELINE_COVARIATES, patients=int(source["id"].nunique()), person_months=len(source),
        events=int(source["Y"].sum()), clone_rows=len(rows), clone_patients=int(rows["id"].nunique()), knots=knots,
        coefficients=inputs["basis"].shape[1], contrast_equations=inputs["contrast"].shape[1], weights=rows["sw"].describe().to_dict(),
        support=support(rows, inputs), adopted=adopted_summary(fit), comparators=comparators, seconds=time.time()-started))


_SOURCE = None


def bootstrap_draw(index, knots, output):
    """One bootstrap draw. Patients are resampled and every step after panel preparation is redone with the full-cohort knots."""
    global _SOURCE
    path = Path(output)/"bootstrap"/f"draw_{index:04d}.json"
    if path.exists():
        return
    started = time.time()
    if _SOURCE is None:
        _SOURCE = prepare_panel()  # once per worker
    rng = np.random.default_rng(np.random.SeedSequence(BOOTSTRAP_SEED, spawn_key=(index,)))
    patients = _SOURCE["id"].unique()
    draw = pd.DataFrame(dict(source_id=rng.choice(patients, size=len(patients), replace=True), id=np.arange(len(patients))))
    sample = baseline_scores(draw.merge(_SOURCE.rename(columns={"id": "source_id"}), on="source_id", how="left", sort=False)
        .drop(columns="source_id"))
    record = dict(index=index)
    try:
        _, _, _, fit, comparators = analyze(sample, knots)
        record.update(rd=fit["rd"], rd_se=fit["se"]["rd"], risks=fit["risks"], beta=fit["beta"], on=fit["curves"]["on"],
            wash=fit["curves"]["wash"], flags=fit["flags"], solutions=len(fit["solutions"]),
            comparators={label: dict(rd=value["rd"], se=value["se"]) for label, value in comparators.items()})
    except dsm.NUMERICAL_ERRORS+(AssertionError,):
        record.update(error=traceback.format_exc())
    record.update(seconds=time.time()-started, sources=source_hashes())
    save_json(path, record)
    print(json.dumps(dict(index=index, seconds=round(record["seconds"], 1), error="error" in record)), flush=True)
    gc.collect()  # free memory before the next draw


def run_bootstrap(output, replicates, jobs):
    from joblib import Parallel, delayed, parallel_config
    results = json.loads((Path(output)/"results.json").read_text())
    if results["sources"] != source_hashes():
        raise RuntimeError("The program, methods file, or panel changed after the fit to the full cohort. Use a new output folder.")
    knots = {key: np.asarray(value) for key, value in results["knots"].items()}
    with parallel_config(backend="loky", inner_max_num_threads=1):
        Parallel(n_jobs=jobs)(delayed(bootstrap_draw)(index, knots, output) for index in range(replicates))


def summarize(output):
    """Bootstrap spread of the risk difference and curves, next to the standard errors of the full fit."""
    output = Path(output)
    results = json.loads((output/"results.json").read_text())
    draws = [json.loads(path.read_text()) for path in sorted((output/"bootstrap").glob("draw_*.json"))]
    fitted = [draw for draw in draws if "error" not in draw]
    adopted = results["adopted"]
    rd = np.array([draw["rd"] for draw in fitted])
    # a draw with no switch-state event has one fewer coefficient
    complete = [draw for draw in fitted if len(draw["beta"]) == len(adopted["beta"])]
    def spread(values):
        return dict(sd=float(np.std(values, ddof=1)), mean=float(np.mean(values)), percentile_2_5=float(np.quantile(values, .025)),
            percentile_97_5=float(np.quantile(values, .975)))
    summary = dict(draws=len(draws), failed=len(draws)-len(fitted), bound=sum(draw["flags"]["boundary"] for draw in fitted),
        multiple_solutions=sum(draw["solutions"] > 1 for draw in fitted),
        inference_unsupported=sum(not draw["flags"]["inference_numerically_supported"] for draw in fitted),
        adopted=dict(estimate=adopted["rd"], stacked_se=adopted["rd_se"], bootstrap=spread(rd),
            mean_draw_stacked_se=float(np.mean([draw["rd_se"] for draw in fitted]))),
        curves={name: dict(month=list(range(CURVE_MONTHS+1)), estimate=adopted[name], stacked_se=adopted[f"{name}_se"],
            bootstrap_sd=np.std([draw[name] for draw in fitted], axis=0, ddof=1)) for name in ("on", "wash")},
        switch_coefficient_dropped=len(fitted)-len(complete),
        beta=dict(estimate=adopted["beta"], stacked_se=adopted["beta_se"], draws=len(complete),
            bootstrap_sd=np.std([draw["beta"] for draw in complete], axis=0, ddof=1)),
        comparators={label: dict(estimate=results["comparators"][label]["rd"], analytic_se=results["comparators"][label]["se"],
            bootstrap=spread(np.array([draw["comparators"][label]["rd"] for draw in fitted]))) for label in ("flexible", "constant")},
        mean_seconds=float(np.mean([draw["seconds"] for draw in draws])) if draws else None)
    save_json(output/"bootstrap_summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=("fit", "bootstrap", "summary"), required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--replicates", type=int, default=100)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    if args.stage == "fit":
        fit_cohort(args.output)
    elif args.stage == "bootstrap":
        run_bootstrap(args.output, args.replicates, args.jobs)
        print(json.dumps(summarize(args.output)["adopted"], default=_json_default), flush=True)
    else:
        print(json.dumps(summarize(args.output), default=_json_default, indent=1), flush=True)


if __name__ == "__main__":
    main()
