"""Simulation study for DC-TTE. The estimator is in duration_snmm.py.

    python simulation_study.py --stage smoke --output OUT      # first 20 datasets of each scenario
    python simulation_study.py --stage full --output OUT       # all 8,500 datasets, resumable
    python simulation_study.py --stage exhibits --output OUT   # tables and figures from the saved records

The full run took about two days with 12 workers on a 32-core machine.
"""
import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"  # one BLAS thread per worker
import argparse
import hashlib
import json
from pathlib import Path
import time
import traceback
import numpy as np
import pandas as pd
from scipy.special import expit
from statsmodels.tools import add_constant
import duration_snmm as dsm

# Study settings
HORIZON = 12  # months
TRUNCATION = (0.01, 0.99)  # weight truncation quantiles
SEED_STEP = 1000  # seed = scenario seed + 1000*rep
PRIMARY_REPS, SENSITIVITY_REPS, SMOKE_REPS = 1000, 500, 20
BASE_DGP = dict(N=25000, T=HORIZON, grace_len=3, conf_strength=1, beta_Z=0.87)
LARGE_N = 25000  # bigger scenarios get half the workers (memory)
SCENARIO_CHANGES = {
    "baseline": (123, {}),
    "n5000": (150123, dict(N=5000)),
    "n50000": (160123, dict(N=50000)),
    "no_confounding": (170123, dict(conf_strength=0)),
    "strong_confounding": (180123, dict(conf_strength=2)),
    "grace1": (190123, dict(grace_len=1)),
    "grace5": (200123, dict(grace_len=5)),
    "persistence050": (210123, dict(rho_A=.50)),
    "persistence070": (220123, dict(rho_A=.70)),
    "strong_separation": (230123, dict(beta_Z=1.50)),
    "zero_duration": (240123, dict(dyn_on1=0., dyn_on2=0., dyn_off1=0., dyn_off2=0.)),
    "weak_duration": (250123, dict(dyn_on1=-.11, dyn_on2=-.05, dyn_off1=.09, dyn_off2=.05)),
    "strong_duration": (260123, dict(dyn_on1=-.33, dyn_on2=-.15, dyn_off1=.27, dyn_off2=.15)),
    "no_direct_effect": (270123, dict(beta_A_to_Y=0., dyn_on1=0., dyn_on2=0., dyn_off1=0., dyn_off2=0.)),
}
PRIMARY_SCENARIOS = ("baseline", "zero_duration", "strong_duration")
SCENARIOS = {name: dict(seed=seed, dgp=BASE_DGP | changes, reps=PRIMARY_REPS if name in PRIMARY_SCENARIOS else SENSITIVITY_REPS)
             for name, (seed, changes) in SCENARIO_CHANGES.items()}
CLONE_COMPARATORS = (("clone_flexible", True), ("clone_constant", False))  # (name, flexible?)
ORIGINAL_COMPARATORS = (("flexible", True), ("constant", False))
MODELS = ("adopted", "clone_flexible", "clone_constant", "flexible", "constant")
PRIMARY_MODELS = ("adopted", "clone_flexible", "clone_constant")
TARGETS = ("clone_label", "encouragement")
Z_95 = 1.96


# 1. Simulated trial and truths

def simulate_trial_data(
    N=3000, T=10, grace_len=3, conf_strength=1, seed=123,
    base_logitA=-0.77, beta_Z=0.87, beta_L_to_A=-0.20, beta_X_to_A=0.15, beta_U_to_A=0.25,
    rho_A=0.30, psi_off=-1.20, sd_eta_A=0, sd_tau_A=0,
    base_logitY=-3.00, beta_L_to_Y=0.70, beta_A_to_Y=-0.70, beta_U_to_Y=0.45, sd_eta_Y=0,
    base_logit_notC=2.94, gamma_A=0.20, gamma_L=-0.15, sd_eta_C=0, sd_tau_C=0,
    p_dev_base=0.10, p_dev_L_coef=0.05,
    knot=3, dyn_on1=-0.22, dyn_on2=-0.10, dyn_off1=0.18, dyn_off2=0.10,
    phi_U=0.70, sd_U=0.60
):
    """One simulated trial: person-month records, the random draws behind them, and the parameters.

    Duration effects on the outcome log-odds are piecewise linear in months on treatment and months since stopping,
    with a knot at `knot`. The sd_* random intercepts are zero in every scenario.
    """
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 1, N)
    V = rng.normal(0, 1, N)
    Z = rng.binomial(1, 0.5, N)
    eta_A = rng.normal(0, sd_eta_A, N)
    eta_Y = rng.normal(0, sd_eta_Y, N)
    eta_C = rng.normal(0, sd_eta_C, N)
    tau_A = rng.normal(0, sd_tau_A, T+1)
    tau_C = rng.normal(0, sd_tau_C, T+1)
    U_epsL = rng.normal(0, 1, (N, T))
    U_dev = rng.uniform(0, 1, (N, T))
    U_Au = rng.uniform(0, 1, (N, T))
    U_Yu = rng.uniform(0, 1, (N, T))
    U_Cu = rng.uniform(0, 1, (N, T))
    # unmeasured confounder, AR(1) over months
    U_path = rng.normal(0, sd_U, (N, T))
    for i in range(N):
        for t in range(1, T):
            U_path[i, t] = phi_U*U_path[i, t-1]+rng.normal(0, sd_U)

    records = []
    for i in range(N):
        L_prev, alive, A_prev = None, 1, 0
        ever_on, t_on, t_off = 0, 0, 0
        for t in range(1, T+1):
            if alive == 0:
                break
            U_t = U_path[i, t-1]
            eps_L = U_epsL[i, t-1]
            if t == 1:
                L = 0.35*X[i]+0.35*V[i]+0.20*U_t+eps_L
            else:
                L = 0.45*L_prev+0.25*X[i]+0.20*V[i]+0.20*U_t-0.35*A_prev+eps_L
            if t <= grace_len:
                # grace period: take Z unless the patient deviates
                p_dev = float(np.minimum(np.maximum(p_dev_base+p_dev_L_coef*(L > 1.2), 0.05), 0.25))
                A = Z[i] if U_dev[i, t-1] > p_dev else (1-Z[i])
            else:
                # afterwards treatment depends on Z, L, X, U and treatment history
                etaA = (base_logitA+beta_Z*Z[i]+beta_L_to_A*L+beta_X_to_A*X[i]+beta_U_to_A*conf_strength*U_t
                        + rho_A*A_prev+psi_off*(1 if t_off > 0 else 0)+eta_A[i]+tau_A[t])
                A = 1 if U_Au[i, t-1] < expit(etaA) else 0
            if A == 1:
                t_on, t_off, ever_on = t_on+1, 0, 1
            else:
                t_on = 0
                t_off = t_off+1 if ever_on else 0
            add_dyn = (A*(dyn_on1*min(t_on, knot)+dyn_on2*max(t_on-knot, 0))
                       + (1-A)*ever_on*(dyn_off1*min(t_off, knot)+dyn_off2*max(t_off-knot, 0)))
            etaY = base_logitY+beta_L_to_Y*L+beta_A_to_Y*A+beta_U_to_Y*conf_strength*U_t+eta_Y[i]+add_dyn
            Y = 1 if U_Yu[i, t-1] < expit(etaY) else 0
            p_notC = expit(base_logit_notC+gamma_A*A_prev+gamma_L*L+eta_C[i]+tau_C[t])
            C_ltfu = 1-(1 if U_Cu[i, t-1] < p_notC else 0)
            alive = 0 if (Y == 1 or C_ltfu == 1) else 1
            records.append({"id": i, "t": t, "X": X[i], "V": V[i], "Z": Z[i], "L": L, "A": A, "Y": Y, "C_ltfu": C_ltfu, "alive": alive})
            L_prev, A_prev = L, A

    draws = dict(X=X, V=V, Z=Z, eta_A=eta_A, eta_Y=eta_Y, tau_A=tau_A, U_epsL=U_epsL, U_dev=U_dev, U_Au=U_Au, U_Yu=U_Yu,
                 U_path=U_path)
    dgp = dict(N=N, T=T, grace_len=grace_len, conf_strength=conf_strength, base_logitA=base_logitA, beta_Z=beta_Z,
               beta_L_to_A=beta_L_to_A, beta_X_to_A=beta_X_to_A, beta_U_to_A=beta_U_to_A, rho_A=rho_A, psi_off=psi_off,
               base_logitY=base_logitY, beta_L_to_Y=beta_L_to_Y, beta_A_to_Y=beta_A_to_Y, beta_U_to_Y=beta_U_to_Y,
               p_dev_base=p_dev_base, p_dev_L_coef=p_dev_L_coef, knot=knot, dyn_on1=dyn_on1, dyn_on2=dyn_on2,
               dyn_off1=dyn_off1, dyn_off2=dyn_off2)
    return pd.DataFrame(records), draws, dgp


def twin_world_risks(draws, dgp, assignment, grace_deviations):
    """Cumulative incidence by month with everyone's Z set to `assignment` and nobody lost to follow-up, from the trial's
    own random draws. With grace_deviations=False, grace-period treatment equals the assignment."""
    d = dgp
    X, V, U_path = draws["X"], draws["V"], draws["U_path"]
    N, knot = int(d["N"]), d["knot"]
    t_on, t_off, ever_on = np.zeros(N), np.zeros(N), np.zeros(N, dtype=int)
    ever_event = np.zeros(N, dtype=int)
    L_prev, A_prev = None, np.zeros(N, dtype=int)
    incidence = []
    for t in range(1, int(d["T"])+1):
        U_t, eps_L = U_path[:, t-1], draws["U_epsL"][:, t-1]
        L = 0.35*X+0.35*V+0.20*U_t+eps_L if t == 1 else 0.45*L_prev+0.25*X+0.20*V+0.20*U_t-0.35*A_prev+eps_L
        if t <= int(d["grace_len"]):
            if grace_deviations:
                p_dev = np.clip(d["p_dev_base"]+d["p_dev_L_coef"]*(L > 1.2), 0.05, 0.25)
                A = np.where(draws["U_dev"][:, t-1] > p_dev, assignment, 1-assignment).astype(int)
            else:
                A = np.full(N, assignment, dtype=int)
        else:
            etaA = (d["base_logitA"]+d["beta_Z"]*assignment+d["beta_L_to_A"]*L+d["beta_X_to_A"]*X
                    + d["beta_U_to_A"]*d["conf_strength"]*U_t+d["rho_A"]*A_prev+d["psi_off"]*(t_off > 0).astype(float)
                    + draws["eta_A"]+draws["tau_A"][t])
            A = (draws["U_Au"][:, t-1] < expit(etaA)).astype(int)
        on, off = A == 1, A == 0
        t_on = np.where(on, t_on+1, 0)
        t_off = np.where(off & (ever_on == 1), t_off+1, np.where(off, t_off, 0))
        ever_on = np.maximum(ever_on, on.astype(int))
        add_dyn = (A*(d["dyn_on1"]*np.minimum(t_on, knot)+d["dyn_on2"]*np.maximum(t_on-knot, 0))
                   + (1-A)*ever_on*(d["dyn_off1"]*np.minimum(t_off, knot)+d["dyn_off2"]*np.maximum(t_off-knot, 0)))
        etaY = (d["base_logitY"]+d["beta_L_to_Y"]*L+d["beta_A_to_Y"]*A+d["beta_U_to_Y"]*d["conf_strength"]*U_t
                + draws["eta_Y"]+add_dyn)
        ever_event = np.maximum(ever_event, ((draws["U_Yu"][:, t-1] < expit(etaY)) & (ever_event == 0)).astype(int))
        incidence.append(ever_event.mean())
        L_prev, A_prev = L, A
    return np.array(incidence)


def truths(draws, dgp):
    """True risks under both definitions, and the true duration curves."""
    out = {}
    # clone_label holds grace-period treatment at the strategy. encouragement lets patients deviate.
    for name, deviations in (("clone_label", False), ("encouragement", True)):
        curve0, curve1 = (twin_world_risks(draws, dgp, z, deviations) for z in (0, 1))
        out[name] = dict(rd=float(curve1[-1]-curve0[-1]), risk0=float(curve0[-1]), risk1=float(curve1[-1]), curves={"0": curve0, "1": curve1})
    out["duration"] = true_duration_curves(dgp, int(dgp["T"]))
    return out


def true_duration_curves(dgp, months):
    """True log-odds effects by months on treatment (current-treatment effect included) and months since stopping."""
    d, k = np.arange(months+1), dgp["knot"]
    first, second = np.minimum(d, k), np.maximum(d-k, 0)
    on = dgp["beta_A_to_Y"]*(d > 0)+dgp["dyn_on1"]*first+dgp["dyn_on2"]*second
    return dict(on=on, wash=dgp["dyn_off1"]*first+dgp["dyn_off2"]*second)


# 2. Analysis of one simulated trial

def scenario_knots(spec):
    """Spline knots from the scenario's first dataset, reused for every dataset in the scenario."""
    df, _, _ = simulate_trial_data(seed=spec["seed"], **spec["dgp"])
    timers = dsm.treatment_timers(df, by=("id",))
    return dict(on=dsm.choose_knots(timers["t_on"]), wash=dsm.choose_knots(timers["t_off"]))


def clone_rows(df, grace_len):
    """Cloned person-months with the analysis weight in sw, before censoring is applied."""
    clone = ("id", "Z_clone")
    work = dsm.make_clones(df, grace_len)
    work["L_s"], work["t_s"] = dsm.standardize(work["L"]), dsm.standardize(work["t"])
    work["A_lag"] = work.groupby(list(clone))["A"].shift(1).fillna(0)
    # loss to follow-up
    work["w_ltfu_period"] = dsm.stabilized_period_weights(work, "C_ltfu", add_constant(work[["t_s", "L_s", "A_lag"]]), ["t"])
    work["w_ltfu"] = dsm.cumulative_weights(work, "w_ltfu_period", clone, lag=True)
    # grace-period adherence, modeled on rows that have not deviated yet
    work["w_adherence_period"] = 1.0
    at_risk = dsm.adherence_risk_set(work, grace_len, clone)
    adherence = work.loc[at_risk]
    design = add_constant(adherence[["t_s", "L_s", "Z", "Z_clone"]])
    design["same"] = (adherence["Z"].to_numpy() == adherence["Z_clone"].to_numpy()).astype(float)
    design["same_x_t"] = design["same"].to_numpy()*design["t_s"].to_numpy()
    design["same_x_L"] = design["same"].to_numpy()*design["L_s"].to_numpy()
    work.loc[at_risk, "w_adherence_period"] = dsm.stabilized_period_weights(adherence, "C_adherence", design, ["t", "Z", "Z_clone"])
    work["w_adherence"] = dsm.cumulative_weights(work, "w_adherence_period", clone, lag=False)
    # clones that disagree with the randomized Z get zero weight (their later treatment came from the other Z)
    concordant = work["Z"].to_numpy() == work["Z_clone"].to_numpy()
    weights = np.zeros(len(work))
    weights[concordant] = dsm.truncate_weights(np.asarray(work["w_ltfu"]*work["w_adherence"], dtype=float)[concordant], *TRUNCATION)
    work["sw"] = weights
    return work


def analysis_rows(df, grace_len):
    """Uncensored clone rows with weights, timers, and the grace-period treatment flag."""
    rows = dsm.treatment_timers(dsm.retain_uncensored(clone_rows(df, grace_len)))
    rows["A_pre"] = rows["A"]*(rows["t"] <= grace_len).astype(int)
    return rows


def original_rows(df):
    """Uncloned person-months with loss-to-follow-up weights, for the comparators by randomized Z."""
    rows = df.sort_values(["id", "t"]).copy()
    rows["L_s"], rows["t_s"] = dsm.standardize(rows["L"]), dsm.standardize(rows["t"])
    rows["A_lag"] = rows.groupby("id")["A"].shift(1).fillna(0)
    rows["w_period"] = dsm.stabilized_period_weights(rows, "C_ltfu", add_constant(rows[["t_s", "L_s", "A_lag"]]), ["t"])
    rows["sw"] = dsm.truncate_weights(dsm.cumulative_weights(rows, "w_period", ("id",), lag=True), *TRUNCATION)
    return dsm.retain_uncensored(rows, by=("id",), deviation=None)


def structural_inputs(rows, grace_len, knots):
    """Inputs for the structural fit: background design, the 5-column basis, and the 10 contrast equations
    (basis x weight x centered strategy, alone and times L centered at its post-grace mean)."""
    post = (rows["t"] > grace_len).to_numpy()
    basis, duration = dsm.structural_basis(rows, knots["on"], knots["wash"])
    weights = rows["sw"].to_numpy(dtype=float)
    covariate = rows["L"].to_numpy(dtype=float)
    centered = covariate-covariate[post].mean()
    months = pd.get_dummies(rows["t"].astype(int), prefix="t", drop_first=True, dtype=float)
    background = dsm.float_design(add_constant(pd.concat([rows[["L", "A_pre"]], months], axis=1)))
    return dict(outcome=rows["Y"].to_numpy(dtype=float), weights=weights, background_design=background.to_numpy(dtype=float),
        untreated=np.all(duration == 0, axis=1), basis=basis, post=post, grace_treated=rows["A_pre"].to_numpy(dtype=float),
        contrast=dsm.contrast_factors(weights, rows["Z_clone"].to_numpy(dtype=float)-.5, [np.ones(len(rows)), centered], basis),
        strategy=rows["Z_clone"].to_numpy(dtype=int), month=rows["t"].to_numpy(dtype=int), clusters=rows["id"].to_numpy())


def fit_adopted(rows, grace_len, knots, horizon):
    return dsm.fit_structural_model(**structural_inputs(rows, grace_len, knots), horizon=horizon,
                                    curve_designs=dsm.duration_curve_designs(knots["on"], knots["wash"], horizon))


def analyze(df, grace_len, knots, horizon):
    """Run every estimator on one dataset. A failed step is logged and whatever depends on it is skipped."""
    models, errors = {}, {}
    def attempt(label, step):
        try:
            return step()
        except dsm.NUMERICAL_ERRORS+(AssertionError,):
            errors[label] = traceback.format_exc()
            return None
    def store(label, fit):
        value = attempt(label, fit)
        if value is not None:
            models[label] = value
    rows = attempt("clone_rows", lambda: analysis_rows(df, grace_len))
    if rows is not None:
        def adopted():
            fit = fit_adopted(rows, grace_len, knots, horizon)
            return dict(rd=fit["rd"], se=fit["se"]["rd"], risk0=fit["risks"][0], risk1=fit["risks"][1], risk0_se=fit["se"]["risk0"],
                risk1_se=fit["se"]["risk1"], risk_curves=1-np.cumprod(1-fit["hazards"].reshape(2, horizon), axis=1),
                beta=fit["beta"], beta_se=fit["se"]["beta"], on=fit["curves"]["on"], wash=fit["curves"]["wash"],
                on_se=fit["se"]["on"], wash_se=fit["se"]["wash"], flags=fit["flags"], solutions=len(fit["solutions"]),
                overidentification=fit["overidentification"], grace_coefficient=fit["grace"]["coefficient"])
        store("adopted", adopted)
        weighted = rows.loc[rows["sw"].to_numpy() > 0]
        for label, flexible in CLONE_COMPARATORS:
            store(label, lambda flexible=flexible: dsm.weighted_comparator(weighted, "Z_clone", horizon, flexible)[0])
    original = attempt("original_rows", lambda: original_rows(df))
    if original is not None:
        for label, flexible in ORIGINAL_COMPARATORS:
            store(label, lambda flexible=flexible: dsm.weighted_comparator(original, "Z", horizon, flexible)[0])
    return models, errors


# 3. Monte Carlo run

def replicate(name, rep, knots):
    spec = SCENARIOS[name]
    seed = spec["seed"]+rep*SEED_STEP
    df, draws, dgp = simulate_trial_data(seed=seed, **spec["dgp"])
    models, errors = analyze(df, spec["dgp"]["grace_len"], knots, spec["dgp"]["T"])
    return dict(scenario=name, rep=rep, seed=seed, truth=truths(draws, dgp), models=models, errors=errors)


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
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (Path(__file__).resolve(), Path(dsm.__file__).resolve())}


def knots_for(name, output):
    path = Path(output)/"knots"/f"{name}.json"
    if not path.exists():
        save_json(path, scenario_knots(SCENARIOS[name]))
    return {key: np.asarray(value) for key, value in json.loads(path.read_text()).items()}


def run_task(name, rep, output):
    path = Path(output)/"records"/name/f"rep_{rep:04d}.json"
    if path.exists():
        return dict(scenario=name, rep=rep, errors=sorted(json.loads(path.read_text())["errors"]))
    started = time.time()
    record = replicate(name, rep, knots_for(name, output))
    record.update(seconds=time.time()-started, sources=source_hashes())
    save_json(path, record)
    print(json.dumps(dict(scenario=name, rep=rep, seconds=round(record["seconds"], 1), errors=sorted(record["errors"]))), flush=True)
    return dict(scenario=name, rep=rep, errors=sorted(record["errors"]))


def check_manifest(output):
    """Write the run's manifest, or stop if the folder holds a run made with different code or settings."""
    manifest = json.loads(json.dumps(dict(sources=source_hashes(), scenarios=SCENARIOS, truncation=TRUNCATION), default=_json_default))
    path = Path(output)/"manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise RuntimeError(f"{path} records a different program, methods file, or settings. Use a new output folder.")
    else:
        save_json(path, manifest)


def run(output, stage, jobs):
    """Fit every dataset in the stage, skipping the ones already saved."""
    from joblib import Parallel, delayed, parallel_config
    check_manifest(output)
    for name in SCENARIOS:
        knots_for(name, output)
    tasks = [(name, rep) for name, spec in SCENARIOS.items() for rep in range(SMOKE_REPS if stage == "smoke" else spec["reps"])]
    large = [task for task in tasks if SCENARIOS[task[0]]["dgp"]["N"] > LARGE_N]
    results = []
    for group, workers in (([task for task in tasks if task not in large], jobs), (large, max(1, jobs//2))):
        if group:
            with parallel_config(backend="loky", inner_max_num_threads=1):
                results += Parallel(n_jobs=workers)(delayed(run_task)(name, rep, output) for name, rep in group)
    return results


def load_records(output):
    return [json.loads(path.read_text()) for path in sorted((Path(output)/"records").glob("*/rep_*.json"))]


# 4. Exhibits

def performance(records):
    """Bias, empirical SE, model SE, RMSE and coverage of the month-12 risk difference, in percentage points.

    Each estimate is compared with its own dataset's truth. Monte Carlo standard errors follow Morris, White and Crowther
    (Stat Med 2019), and coverage uses the datasets with a finite, positive standard error.
    """
    rows = [dict(scenario=r["scenario"], model=model, target=target, truth=r["truth"][target]["rd"],
                 estimate=r["models"].get(model, {}).get("rd", np.nan), se=r["models"].get(model, {}).get("se", np.nan))
            for r in records for model in MODELS for target in TARGETS]
    out = []
    for (scenario, model, target), sub in (pd.DataFrame(rows).groupby(["scenario", "model", "target"], sort=False) if rows else ()):
        fitted = sub.loc[np.isfinite(sub.estimate)]
        n = len(fitted)
        error, estimate, se = 100*(fitted.estimate-fitted.truth), 100*fitted.estimate, 100*fitted.se
        usable = np.isfinite(se) & (se > 0)
        covers = (error.abs() <= Z_95*se)[usable]
        result = dict(scenario=scenario, model=model, target=target, datasets=len(sub), fitted=n,
                      primary=bool(model in PRIMARY_MODELS and target == "clone_label"), coverage_datasets=int(len(covers)))
        if n >= 2:
            empirical, squared = float(estimate.std(ddof=1)), error**2
            mse = float(squared.mean())
            model_se = float(np.sqrt((se[usable]**2).mean())) if usable.any() else np.nan
            coverage = float(covers.mean()) if len(covers) else np.nan
            result.update(mean_truth_pp=float(100*fitted.truth.mean()), bias_pp=float(error.mean()),
                bias_mcse_pp=float(error.std(ddof=1))/np.sqrt(n), empirical_se_pp=empirical,
                empirical_se_mcse_pp=empirical/np.sqrt(2*(n-1)), model_se_pp=model_se,
                se_ratio=model_se/empirical if empirical > 0 else np.nan, rmse_pp=np.sqrt(mse),
                rmse_mcse_pp=float(np.sqrt(((squared-mse)**2).sum()/(n*(n-1)))/(2*np.sqrt(mse))) if mse > 0 else np.nan,
                coverage=coverage, coverage_mcse=float(np.sqrt(coverage*(1-coverage)/len(covers))) if len(covers) else np.nan)
        out.append(result)
    return pd.DataFrame(out)


def numerical_summary(records):
    """Counts of failed fits, fits at the bound, fits with several solutions, and failed numerical checks."""
    out = []
    for scenario in SCENARIOS:
        group = [r for r in records if r["scenario"] == scenario]
        fits = [r["models"]["adopted"] for r in group if "adopted" in r["models"]]
        out.append(dict(scenario=scenario, datasets=len(group), failed=len(group)-len(fits), bound=sum(f["flags"]["boundary"] for f in fits),
            multiple_solutions=sum(f["solutions"] > 1 for f in fits),
            inference_unsupported=sum(not f["flags"]["inference_numerically_supported"] for f in fits),
            comparator_failures=sum(len(r["errors"])-("adopted" in r["errors"]) for r in group)))
    return pd.DataFrame(out)


def curve_performance(records):
    """Pointwise bias, standard errors and coverage of the on-treatment and washout curves, by scenario and month."""
    out = []
    for scenario in SCENARIOS:
        group = [r for r in records if r["scenario"] == scenario and "adopted" in r["models"]]
        for curve in ("on", "wash") if len(group) >= 2 else ():
            estimate = np.array([r["models"]["adopted"][curve] for r in group])
            se = np.array([r["models"]["adopted"][f"{curve}_se"] for r in group], dtype=float)
            truth = np.array([r["truth"]["duration"][curve] for r in group])
            usable = np.isfinite(se) & (se > 0)
            covers = (np.abs(estimate-truth) <= Z_95*se) & usable
            for month in range(1, estimate.shape[1]):
                eligible = usable[:, month]
                out.append(dict(scenario=scenario, curve=curve, month=month, truth=float(truth[:, month].mean()),
                    mean_estimate=float(estimate[:, month].mean()), bias=float((estimate-truth)[:, month].mean()),
                    empirical_se=float(estimate[:, month].std(ddof=1)),
                    model_se=float(np.sqrt((se[eligible, month]**2).mean())) if eligible.any() else np.nan,
                    coverage=float(covers[:, month].sum()/eligible.sum()) if eligible.any() else np.nan,
                    coverage_datasets=int(eligible.sum())))
    return pd.DataFrame(out)


def plot_duration_curves(records, scenarios, path):
    """Mean estimated curves with 2.5th-97.5th percentile bands, against the true curves."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(len(scenarios), 2, figsize=(9, 3.2*len(scenarios)), squeeze=False, sharey="row")
    for row, scenario in zip(axes, scenarios):
        group = [r for r in records if r["scenario"] == scenario and "adopted" in r["models"]]
        for axis, curve, title in zip(row, ("on", "wash"), ("Months on treatment", "Months since stopping")):
            estimate = np.array([r["models"]["adopted"][curve] for r in group])
            months = np.arange(estimate.shape[1])
            axis.fill_between(months, *np.percentile(estimate, [2.5, 97.5], axis=0), color="0.85", label="2.5th to 97.5th percentile")
            axis.plot(months, estimate.mean(axis=0), color="black", label="Mean estimate")
            axis.plot(months, group[0]["truth"]["duration"][curve], color="black", linestyle="--", label="Generating curve")
            axis.axhline(0, color="0.6", linewidth=0.8)
            axis.set(title=f"{scenario}: {title.lower()}", xlabel=title, ylabel="Log-odds of the monthly outcome")
    axes[0, 0].legend(frameon=False, fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=300)
    plt.close(figure)


def plot_risk_difference_errors(records, scenarios, path):
    """Box plots of estimate minus truth for the three primary estimators."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, len(scenarios), figsize=(3.4*len(scenarios), 3.6), squeeze=False, sharey=True)
    for axis, scenario in zip(axes[0], scenarios):
        group = [r for r in records if r["scenario"] == scenario]
        errors = [[100*(r["models"][m]["rd"]-r["truth"]["clone_label"]["rd"]) for r in group if m in r["models"]] for m in PRIMARY_MODELS]
        axis.boxplot(errors, showfliers=False)
        axis.set_xticks(range(1, len(PRIMARY_MODELS)+1), ["Structural", "Flexible", "Constant"])
        axis.axhline(0, color="0.6", linewidth=0.8)
        axis.set(title=scenario, ylabel="Estimate minus truth (percentage points)")
    figure.tight_layout()
    figure.savefig(path, dpi=300)
    plt.close(figure)


def exhibits(output):
    records = load_records(output)
    folder = Path(output)/"exhibits"
    folder.mkdir(parents=True, exist_ok=True)
    tables = dict(performance=performance(records), numerical_summary=numerical_summary(records), curve_performance=curve_performance(records))
    for name, table in tables.items():
        table.to_csv(folder/f"{name}.csv", index=False)
    present = [s for s in PRIMARY_SCENARIOS if sum(r["scenario"] == s and "adopted" in r["models"] for r in records) >= 2]
    if present:
        plot_duration_curves(records, present, folder/"duration_curves.png")
        plot_risk_difference_errors(records, present, folder/"risk_difference_errors.png")
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("smoke", "full", "exhibits"), required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--jobs", type=int, default=12)
    args = parser.parse_args()
    if args.stage != "exhibits":
        results = run(args.output, args.stage, args.jobs)
        print(json.dumps(dict(stage=args.stage, datasets=len(results), with_errors=sum(bool(r["errors"]) for r in results))), flush=True)
    tables = exhibits(args.output)
    if len(tables["performance"]):
        print(tables["performance"].query("primary").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
