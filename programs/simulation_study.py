"""Monte Carlo study of pooled duration equations and two weighted logistic estimators."""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"  # one BLAS thread per worker
import argparse
import inspect
import hashlib
import json
from pathlib import Path
import time
from concurrent.futures import ProcessPoolExecutor
from numba import njit
from scipy.stats import chi2
import numpy as np
import pandas as pd
from scipy.special import expit
from statsmodels.tools import add_constant
import duration_snmm as dsm

# Study settings
HORIZON = 12  # months of follow-up
TRUNCATION = (0.01, 0.99)  # quantiles at which analysis weights are truncated
SEED_STEP = 1000  # seed of repetition r is the scenario seed plus r times this step
PRIMARY_REPS, SENSITIVITY_REPS = 1000, 500
BASE_DGP = dict(N=25000, T=HORIZON, grace_len=3, conf_strength=1, beta_Z=0.87, first_start_shift=-3.7742)
LARGE_N = 25000  # scenarios above this size run with half the workers to bound memory
SCENARIO_CHANGES = {
    "baseline": (761001907, {}),
    "n5000": (762001907, dict(N=5000)),
    "n50000": (763001907, dict(N=50000)),
    "no_confounding": (764001907, dict(conf_strength=0)),
    "strong_confounding": (765001907, dict(conf_strength=2)),
    "grace1": (766001907, dict(grace_len=1)),
    "grace5": (767001907, dict(grace_len=5)),
    "persistence050": (768001907, dict(rho_A=0.50)),
    "persistence070": (769001907, dict(rho_A=0.70)),
    "strong_separation": (770001907, dict(beta_Z=1.50)),
    "zero_duration": (771001907, dict(dyn_on1=0.0, dyn_on2=0.0, dyn_off1=0.0, dyn_off2=0.0)),
    "weak_duration": (772001907, dict(dyn_on1=-0.11, dyn_on2=-0.05, dyn_off1=0.09, dyn_off2=0.05)),
    "strong_duration": (773001907, dict(dyn_on1=-0.33, dyn_on2=-0.15, dyn_off1=0.27, dyn_off2=0.15)),
    "no_direct_effect": (
        774001907,
        dict(beta_A_to_Y=0.0, dyn_on1=0.0, dyn_on2=0.0, dyn_off1=0.0, dyn_off2=0.0),
    ),
}
PRIMARY_SCENARIOS = ("baseline", "zero_duration", "strong_duration")
SCENARIOS = {
    name: dict(
        seed=seed,
        dgp=BASE_DGP | changes,
        reps=PRIMARY_REPS if name in PRIMARY_SCENARIOS else SENSITIVITY_REPS,
    )
    for name, (seed, changes) in SCENARIO_CHANGES.items()
}
CLONE_COMPARATORS = (
    ("clone_flexible", True),
    ("clone_constant", False),
)  # name and whether the comparator is flexible

PRIMARY_MODELS = ("adopted", "clone_flexible", "clone_constant")
TARGET = "clone_label"
Z_95 = 1.96
HIGHER = dict(seed=123, dgp=BASE_DGP | dict(first_start_shift=0.0), reps=1000)
DESIGNS = {**SCENARIOS, "higher_first_use": HIGHER}


# Draw one observed trajectory per patient before cloning.
def simulate_trial_data(
    N=25000,
    T=HORIZON,
    grace_len=3,
    conf_strength=1,
    seed=SCENARIOS["baseline"]["seed"],
    base_logitA=-0.77,
    beta_Z=0.87,
    beta_L_to_A=-0.20,
    beta_X_to_A=0.15,
    beta_U_to_A=0.25,
    rho_A=0.30,
    psi_off=-1.20,
    sd_eta_A=0,
    sd_tau_A=0,
    base_logitY=-3.00,
    beta_L_to_Y=0.70,
    beta_A_to_Y=-0.70,
    beta_U_to_Y=0.45,
    sd_eta_Y=0,
    base_logit_notC=2.94,
    gamma_A=0.20,
    gamma_L=-0.15,
    sd_eta_C=0,
    sd_tau_C=0,
    p_dev_base=0.10,
    p_dev_L_coef=0.05,
    knot=3,
    dyn_on1=-0.22,
    dyn_on2=-0.10,
    dyn_off1=0.18,
    dyn_off2=0.10,
    phi_U=0.70,
    sd_U=0.60,
    first_start_shift=-3.7742,
):
    """The post-grace model uses treatment at the end of the grace period and subsequent history."""
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 1, N)
    V = rng.normal(0, 1, N)
    Z = rng.binomial(1, 0.5, N)
    eta_A = rng.normal(0, sd_eta_A, N)
    eta_Y = rng.normal(0, sd_eta_Y, N)
    eta_C = rng.normal(0, sd_eta_C, N)
    tau_A = rng.normal(0, sd_tau_A, T + 1)
    tau_C = rng.normal(0, sd_tau_C, T + 1)
    U_epsL = rng.normal(0, 1, (N, T))
    U_dev = rng.uniform(0, 1, (N, T))
    U_Au = rng.uniform(0, 1, (N, T))
    U_Yu = rng.uniform(0, 1, (N, T))
    U_Cu = rng.uniform(0, 1, (N, T))
    U_path = rng.normal(0, sd_U, (N, T))
    innovation = rng.normal(0, sd_U, (N, T - 1))
    for j in range(1, T):
        U_path[:, j] = phi_U * U_path[:, j - 1] + innovation[:, j - 1]
    t_on = np.zeros(N, dtype=int)
    t_off = t_on.copy()
    A_prev = t_on.copy()
    L_prev = t_on.copy()
    ever_on = t_on.copy()
    observed = np.ones(N, dtype=bool)
    panel = np.empty(
        (N, T),
        dtype=[
            ("id", "i8"),
            ("t", "i8"),
            ("X", "f8"),
            ("V", "f8"),
            ("Z", "i8"),
            ("L", "f8"),
            ("A", "i8"),
            ("Y", "i8"),
            ("C_ltfu", "i8"),
            ("alive", "i8"),
        ],
    )
    keep = np.empty((N, T), dtype=bool)
    for j in range(T):
        t = j + 1
        keep[:, j] = observed
        u = U_path[:, j]
        if t == 1:
            L = 0.35 * X + 0.35 * V + 0.20 * u + U_epsL[:, j]
        else:
            L = 0.45 * L_prev + 0.25 * X + 0.20 * V + 0.20 * u - 0.35 * A_prev + U_epsL[:, j]
        if t <= grace_len:
            dev = np.clip(p_dev_base + p_dev_L_coef * (L > 1.2), 0.05, 0.25)
            A = np.where(U_dev[:, j] > dev, Z, 1 - Z)
            if t == grace_len:
                A_G = A.copy()
        else:
            eta = (
                base_logitA
                + beta_Z * A_G
                + beta_L_to_A * L
                + beta_X_to_A * X
                + beta_U_to_A * conf_strength * u
                + rho_A * A_prev
                + psi_off * (t_off > 0)
                + eta_A
                + tau_A[t]
            )
            eta += first_start_shift * ((A_G == 0) & (ever_on == 0))
            A = (U_Au[:, j] < expit(eta)).astype(int)
        t_on = np.where(A == 1, t_on + 1, 0)
        t_off = np.where((A == 0) & (ever_on == 1), t_off + 1, 0)
        ever_on = np.maximum(A, ever_on)
        add_dyn = A * (dyn_on1 * np.minimum(t_on, knot) + dyn_on2 * np.maximum(t_on - knot, 0)) + (
            1 - A
        ) * ever_on * (dyn_off1 * np.minimum(t_off, knot) + dyn_off2 * np.maximum(t_off - knot, 0))
        Y = (
            U_Yu[:, j]
            < expit(
                base_logitY
                + beta_L_to_Y * L
                + beta_A_to_Y * A
                + beta_U_to_Y * conf_strength * u
                + eta_Y
                + add_dyn
            )
        ).astype(int)
        C = (U_Cu[:, j] >= expit(base_logit_notC + gamma_A * A_prev + gamma_L * L + eta_C + tau_C[t])).astype(
            int
        )
        observed = observed & (Y == 0) & (C == 0)
        for k, v in zip(panel.dtype.names, [np.arange(N), t, X, V, Z, L, A, Y, C, observed]):
            panel[k][:, j] = v
        L_prev, A_prev = L, A
    records = panel[keep]

    draws = dict(
        X=X,
        V=V,
        Z=Z,
        eta_A=eta_A,
        eta_Y=eta_Y,
        tau_A=tau_A,
        U_epsL=U_epsL,
        U_dev=U_dev,
        U_Au=U_Au,
        U_Yu=U_Yu,
        U_path=U_path,
    )
    dgp = dict(
        first_start_shift=first_start_shift,
        N=N,
        T=T,
        grace_len=grace_len,
        conf_strength=conf_strength,
        base_logitA=base_logitA,
        beta_Z=beta_Z,
        beta_L_to_A=beta_L_to_A,
        beta_X_to_A=beta_X_to_A,
        beta_U_to_A=beta_U_to_A,
        rho_A=rho_A,
        psi_off=psi_off,
        base_logitY=base_logitY,
        beta_L_to_Y=beta_L_to_Y,
        beta_A_to_Y=beta_A_to_Y,
        beta_U_to_Y=beta_U_to_Y,
        p_dev_base=p_dev_base,
        p_dev_L_coef=p_dev_L_coef,
        knot=knot,
        dyn_on1=dyn_on1,
        dyn_on2=dyn_on2,
        dyn_off1=dyn_off1,
        dyn_off2=dyn_off2,
    )
    return pd.DataFrame(records), draws, dgp


def twin_world_risks(draws, dgp, assignment):
    """Set treatment in every grace-period month, then allow natural use and prevent loss to follow-up."""
    d = dgp
    X, V, U_path = draws["X"], draws["V"], draws["U_path"]
    N, knot = int(d["N"]), d["knot"]
    t_on, t_off, ever_on = np.zeros(N), np.zeros(N), np.zeros(N, dtype=int)
    ever_event = np.zeros(N, dtype=int)
    L_prev, A_prev = None, np.zeros(N, dtype=int)
    incidence = []
    for t in range(1, int(d["T"]) + 1):
        U_t, eps_L = U_path[:, t - 1], draws["U_epsL"][:, t - 1]
        L = (
            0.35 * X + 0.35 * V + 0.20 * U_t + eps_L
            if t == 1
            else 0.45 * L_prev + 0.25 * X + 0.20 * V + 0.20 * U_t - 0.35 * A_prev + eps_L
        )
        if t <= int(d["grace_len"]):
            A = np.full(N, assignment, dtype=int)
            if t == int(d["grace_len"]):
                A_G = A.copy()
        else:
            etaA = (
                d["base_logitA"]
                + d["beta_Z"] * A_G
                + d["beta_L_to_A"] * L
                + d["beta_X_to_A"] * X
                + d["beta_U_to_A"] * d["conf_strength"] * U_t
                + d["rho_A"] * A_prev
                + d["psi_off"] * (t_off > 0).astype(float)
                + draws["eta_A"]
                + draws["tau_A"][t]
            )
            etaA += d["first_start_shift"] * ((A_G == 0) & (ever_on == 0))
            A = (draws["U_Au"][:, t - 1] < expit(etaA)).astype(int)
        on, off = A == 1, A == 0
        t_on = np.where(on, t_on + 1, 0)
        t_off = np.where(off & (ever_on == 1), t_off + 1, np.where(off, t_off, 0))
        ever_on = np.maximum(ever_on, on.astype(int))
        add_dyn = A * (d["dyn_on1"] * np.minimum(t_on, knot) + d["dyn_on2"] * np.maximum(t_on - knot, 0)) + (
            1 - A
        ) * ever_on * (d["dyn_off1"] * np.minimum(t_off, knot) + d["dyn_off2"] * np.maximum(t_off - knot, 0))
        etaY = (
            d["base_logitY"]
            + d["beta_L_to_Y"] * L
            + d["beta_A_to_Y"] * A
            + d["beta_U_to_Y"] * d["conf_strength"] * U_t
            + draws["eta_Y"]
            + add_dyn
        )
        ever_event = np.maximum(
            ever_event, ((draws["U_Yu"][:, t - 1] < expit(etaY)) & (ever_event == 0)).astype(int)
        )
        incidence.append(ever_event.mean())
        L_prev, A_prev = L, A
    return np.array(incidence)


def true_duration_curves(dgp, months):
    """Generating log-odds effects by months on treatment (including current treatment) and months since stopping."""
    d, k = np.arange(months + 1), dgp["knot"]
    first, second = np.minimum(d, k), np.maximum(d - k, 0)
    on = dgp["beta_A_to_Y"] * (d > 0) + dgp["dyn_on1"] * first + dgp["dyn_on2"] * second
    return dict(on=on, wash=dgp["dyn_off1"] * first + dgp["dyn_off2"] * second)


# 2. Analysis of one simulated trial


def scenario_knots(spec):
    """Spline knots at the 10th, 50th, and 90th percentiles of observed months on treatment and months since stopping
    in the scenario's first dataset, fixed for every dataset of the scenario."""
    df, _, _ = simulate_trial_data(seed=spec["seed"], **spec["dgp"])
    timers = dsm.treatment_timers(df, by=("id",))
    return dict(on=dsm.choose_knots(timers["t_on"]), wash=dsm.choose_knots(timers["t_off"]))


def clone_rows(df, grace_len):
    """Stabilize adherence and retention weights. Truncate the product before applying censoring."""
    clone = ("id", "Z_clone")
    work = dsm.make_clones(df, grace_len)
    work["L_s"], work["t_s"] = dsm.standardize(work["L"]), dsm.standardize(work["t"])
    work["A_lag"] = work.groupby(list(clone))["A"].shift(1).fillna(0)
    work["w_ltfu_period"] = dsm.stabilized_period_weights(
        work, "C_ltfu", add_constant(work[["t_s", "L_s", "A_lag"]]), ["t"]
    )
    work["w_ltfu"] = dsm.cumulative_weights(work, "w_ltfu_period", clone, lag=True)
    work["w_adherence_period"] = 1.0
    at_risk = dsm.adherence_risk_set(work, grace_len, clone)
    adherence = work.loc[at_risk]
    design = add_constant(adherence[["t_s", "L_s", "Z", "Z_clone"]])
    design["same"] = (adherence["Z"].to_numpy() == adherence["Z_clone"].to_numpy()).astype(float)
    design["same_x_t"] = design["same"].to_numpy() * design["t_s"].to_numpy()
    design["same_x_L"] = design["same"].to_numpy() * design["L_s"].to_numpy()
    work.loc[at_risk, "w_adherence_period"] = dsm.stabilized_period_weights(
        adherence, "C_adherence", design, ["t", "Z", "Z_clone"]
    )
    work["w_adherence"] = dsm.cumulative_weights(work, "w_adherence_period", clone, lag=False)
    work["sw"] = dsm.truncate_weights(work["w_ltfu"] * work["w_adherence"], *TRUNCATION)
    return work


def analysis_rows(df, grace_len):
    """Uncensored clone rows with their weights, treatment-history timers, and grace-period treatment indicator."""
    rows = dsm.treatment_timers(dsm.retain_uncensored(clone_rows(df, grace_len)))
    rows["A_pre"] = rows["A"] * (rows["t"] <= grace_len).astype(int)
    return rows


def structural_inputs(rows, grace_len, knots):
    """Inputs of the structural model: background design (intercept, L, grace-period treatment, month indicators),
    the five-column basis, and ten contrast equations (each basis column times the weight, the centered strategy, and
    either one or L centered at its post-grace mean)."""
    post = (rows["t"] > grace_len).to_numpy()
    basis, duration = dsm.structural_basis(rows, knots["on"], knots["wash"])
    weights = rows["sw"].to_numpy(dtype=float)
    covariate = rows["L"].to_numpy(dtype=float)
    centered = covariate - covariate[post].mean()
    months = pd.get_dummies(rows["t"].astype(int), prefix="t", drop_first=True, dtype=float)
    background = dsm.float_design(add_constant(pd.concat([rows[["L", "A_pre"]], months], axis=1)))
    return dict(
        outcome=rows["Y"].to_numpy(dtype=float),
        weights=weights,
        background_design=background.to_numpy(dtype=float),
        untreated=np.all(duration == 0, axis=1),
        basis=basis,
        post=post,
        grace_treated=rows["A_pre"].to_numpy(dtype=float),
        contrast=dsm.contrast_factors(
            weights, rows["Z_clone"].to_numpy(dtype=float) - 0.5, [np.ones(len(rows)), centered], basis
        ),
        strategy=rows["Z_clone"].to_numpy(dtype=int),
        month=rows["t"].to_numpy(dtype=int),
        clusters=rows["id"].to_numpy(),
    )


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


def source_hashes():
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (Path(__file__).resolve(), Path(dsm.__file__).resolve())
    }


# Group identical basis rows while preserving individual offsets and weights.
@njit(cache=True)
def totals(odds, scalars, starts, ratios, second):
    n = len(starts)
    y = np.zeros((3, 2, n))
    for j in range(n):
        end = starts[j + 1] if j < n - 1 else len(odds)
        r = ratios[j]
        p0 = p1 = v0 = v1 = u0 = u1 = 0.0
        for i in range(starts[j], end):
            p = 1.0 / (1.0 + odds[i] * r)
            v = p * (1.0 - p)
            a = scalars[0, i]
            b = scalars[1, i]
            p0 += p * a
            p1 += p * b
            v0 += v * a
            v1 += v * b
            if second:
                u = v * (1.0 - 2.0 * p)
                u0 += u * a
                u1 += u * b
        y[0, 0, j] = p0
        y[0, 1, j] = p1
        y[1, 0, j] = v0
        y[1, 1, j] = v1
        y[2, 0, j] = u0
        y[2, 1, j] = u1
    return y


class DurationGroups:
    """Group identical duration terms without averaging individual risk predictions."""

    def __init__(self, basis, factors, linear, outcome, weight, strength):
        self.n = len(outcome)
        self.weight, self.strength = weight, strength
        self.target = factors.T @ outcome / self.n
        active = (basis != 0).any(axis=1)
        assert not factors[~active].any()
        b = basis[active]
        self.B, rev = np.unique(b, axis=0, return_inverse=True)
        rev = rev.ravel()
        j = np.argmax(abs(b), axis=1)
        f = factors[active].reshape(len(b), 2, 5)
        scalar = f[np.arange(len(b)), :, j] / b[np.arange(len(b)), j, None]
        np.testing.assert_allclose(f, scalar[:, :, None] * b[:, None, :], rtol=1e-12, atol=1e-12)
        ix = np.argsort(rev)
        self.idx = rev[ix]
        self.start = np.r_[0, np.cumsum(np.bincount(rev))[:-1]]
        self.offset = linear[active][ix]
        self.scalar = np.ascontiguousarray(scalar[ix].T)
        self.odds = np.exp(-self.offset)


# The baseline calibration sensitivity profiles an intercept for treated grace-period months.
@njit
def grace_parts(odds, w, start, mult, observed):
    """Match treated grace-period events only for the calibration sensitivity."""
    n = len(start)
    delta = 0.0
    out = np.zeros((3, n))
    lo = -100.0
    hi = 100.0
    for it in range(80):
        rate = np.exp(-delta)
        for j in range(n):
            stop = start[j + 1] if j + 1 < n else len(w)
            u = v = q = 0.0
            factor = mult[j] * rate
            for k in range(start[j], stop):
                p = 1.0 / (1 + odds[k] * factor)
                d = w[k] * p * (1 - p)
                u += w[k] * p
                v += d
                q += d * (1 - 2 * p)
            out[0, j] = u
            out[1, j] = v
            out[2, j] = q
        e = observed - out[0].sum()
        if abs(e) < 1e-9:
            return delta, out
        if e > 0:
            lo = delta
        else:
            hi = delta
        trial = delta + e / max(out[1].sum(), 1e-20)
        delta = trial if lo < trial < hi else (lo + hi) * 0.5
    raise ValueError("Calibration root")


class PooledCriterion:
    """Combine both periods in the same ten equations. The post-grace count sets their scale."""

    def __init__(self, a, L, grace):
        self.B, self.C, self.w, self.g, self.y, self.post = [
            a[k] for k in ("basis", "contrast", "weights", "grace_treated", "outcome", "post")
        ]
        self.L = L
        self.n = int(self.post.sum())
        assert np.all((a["month"] > grace) == self.post)
        ix = self.g > 0
        assert not self.B[~(self.post | ix)].any() and not self.C[~(self.post | ix)].any()
        assert np.all(a["strategy"][ix] == 1) and np.all(self.g[self.post] == 0)
        self.parts = [
            DurationGroups(self.B[k], self.C[k], L[k], self.y[k], np.eye(10), 0.0) for k in (self.post, ix)
        ]
        gr = self.parts[1]
        self.n0 = len(self.parts[0].B)
        self.X = np.vstack([h.B for h in self.parts])
        self.obs = self.w[ix] @ self.y[ix]
        self.target = self.C.T @ self.y / self.n
        self.ww = 2 * gr.scalar[0]
        np.testing.assert_allclose(gr.B, a["curve_designs"]["on"][1 : grace + 1], atol=1e-12)
        np.testing.assert_allclose(self.ww.sum(), self.w[ix].sum())
        self.cal = False
        self.weight = np.eye(10)
        self.strength = 0.0

    def approximation(self, b, need_grad):
        n0 = self.n0
        x = self.X
        h0, h1 = self.parts
        ratios = np.exp(-(x @ b))
        degree = bool(self.strength and need_grad)
        left = totals(h0.odds, h0.scalar, h0.start, ratios[:n0], degree)
        delta = 0.0
        if self.cal:
            delta, _ = grace_parts(h1.odds, self.ww, h1.start, ratios[n0:], float(self.obs))
            ratios[n0:] *= np.exp(-delta)
        right = totals(h1.odds, h1.scalar, h1.start, ratios[n0:], degree)
        sums = np.concatenate([left, right], axis=2)
        m = self.target - (sums[0] @ x).ravel() / self.n
        D = x.copy()
        center = np.zeros(10)
        if self.cal:
            denom = 2 * right[1, 0].sum()
            center = (right[1] @ h1.B).ravel() / denom
            D[n0:] -= 2 * center[:5]
        J = -((sums[1, :, None, :] * x.T) @ D).reshape(10, 5) / self.n
        return delta, m, J, D, sums, center

    def value_gradient(self, b):
        _, m, J, D, sums, center = self.approximation(b, True)
        loss = self.n * m @ self.weight @ m
        grad = 2 * self.n * J.T @ self.weight @ m
        if self.strength:
            wj = self.weight @ J
            M = self.n * J.T @ wj + dsm.INFORMATION_RIDGE * np.eye(5)
            sign, ld = np.linalg.slogdet(M)
            assert sign > 0
            loss -= self.strength * ld
            q = wj @ np.linalg.inv(M)
            # The second derivative of the profiled intercept centers the factors in this term.
            r = ((self.X @ q.reshape(2, 5, 5)) * D).sum(axis=2)
            h = (r * sums[2]).sum(axis=0)
            if self.cal:
                h[self.n0 :] -= 2 * sums[2, 0, self.n0 :] * (D[self.n0 :] @ (center @ q))
            grad += 2 * self.strength * (h @ D)
        return float(loss), grad

    def audit(self, b):
        delta, m, J, _, _, center = self.approximation(b, False)
        eta = self.L + self.B @ b
        if self.cal:
            _, v = dsm.calibrate_grace(self.y, self.w, self.g, eta, self.post)
            assert abs(v["coefficient"] - delta) < 1e-9
        p = expit(eta + delta * self.g)
        V = p * (1 - p)
        if self.cal:
            np.testing.assert_allclose(
                center, (self.C.T @ (self.g * V)) / ((self.g * self.w) @ V), atol=1e-10
            )
        adjusted = self.C - (self.w * self.g)[:, None] * center
        J0 = -adjusted.T @ (V[:, None] * self.B) / self.n
        m0 = self.C.T @ (self.y - p) / self.n
        np.testing.assert_allclose(m, m0, atol=1e-11)
        np.testing.assert_allclose(J, J0, atol=1e-11)
        if not self.cal:
            original = dsm.ContrastCriterion(self.B, self.C, self.L, self.y, self.weight, self.strength)
            original.n = self.n
            original.target = self.C.T @ self.y / self.n
            u, du = original.value_gradient(b)
            v, dv = self.value_gradient(b)
            np.testing.assert_allclose(np.r_[u, du], np.r_[v, dv], atol=1e-6, rtol=1e-7)
        return p, adjusted, J, delta


def covariance(a, beta, L, bg, delta, hazards, instrument, cal):
    """Stack the untreated regression, projected GMM equations and monthly risks by patient."""
    x = a["background_design"][:, bg["active_columns"]]
    g, w, y, unt, t, z, B, ids = [
        a[k]
        for k in (
            "grace_treated",
            "weights",
            "outcome",
            "untreated",
            "month",
            "strategy",
            "basis",
            "clusters",
        )
    ]
    n, p = x.shape
    q = p + B.shape[1]
    r = q + int(cal)
    cell = z * 12 + t - 1
    theta = np.r_[bg["coefficients"][bg["active_columns"]], beta, [delta] if cal else [], hazards]
    Z = np.column_stack((x, B, g)) if cal else np.column_stack((x, B))
    assert len(theta) == r + 24 and Z.shape[1] == r

    def rows(v):
        prob = expit(Z @ v[:r])
        u = (unt * w * (y - expit(x @ v[:p])))[:, None] * x
        score = instrument * (y - prob)[:, None]
        risk = np.zeros((n, 24))
        risk[np.arange(n), cell] = w * (prob - v[r:][cell])
        terms = [u, score]
        if cal:
            terms.append(w * g * (y - prob))
        return np.column_stack(terms + [risk])

    base = expit(L)
    prob = expit(L + B @ beta + g * delta)
    V = prob * (1 - prob)
    J = np.zeros((len(theta), len(theta)))
    J[:p, :p] = -x.T @ ((unt * w * base * (1 - base))[:, None] * x)
    J[p:q, :r] = -instrument.T @ (V[:, None] * Z)
    if cal:
        J[q, :r] = -(g * w * V) @ Z
    J[r:, r:] = -np.diag(np.bincount(cell, weights=w))
    for j in range(r):
        J[r:, j] = np.bincount(cell, weights=w * V * Z[:, j])
    _, idx = np.unique(ids, return_inverse=True)
    meat = rows(theta)
    sums = np.column_stack([np.bincount(idx, weights=v) for v in meat.T])
    inv = np.linalg.solve(J, np.eye(len(J)))
    cov = inv @ (sums.T @ sums) @ inv.T * (len(sums) / (len(sums) - 1))
    ratio = np.prod(1 - hazards.reshape(2, 12), axis=1, keepdims=True) / (1 - hazards.reshape(2, 12))
    R = np.zeros((3, len(theta)))
    R[0, r : r + 12] = ratio[0]
    R[1, r + 12 :] = ratio[1]
    R[2] = R[1] - R[0]
    risk_se = np.sqrt(np.diag(R @ cov @ R.T))
    block = cov[p:q, p:q]
    curve_se = {
        key: np.sqrt(np.maximum(np.diag(M @ block @ M.T), 0)) for key, M in a["curve_designs"].items()
    }
    assert np.isfinite(cov).all() and np.all(risk_se > 0)
    out = np.zeros((6, 6))
    out[: r - p, : r - p] = cov[p:r, p:r]
    return dict(
        risk0=risk_se[0], risk1=risk_se[1], rd=risk_se[2], beta=np.sqrt(np.diag(block)), **curve_se
    ), out


def fit(a, opt, bg, reg, cal):
    """Use the same coefficients during and after the grace period."""
    opt.cal = cal
    opt.weight = np.eye(10)
    opt.strength = 0.0
    g, w, y, C, L = opt.g, opt.w, opt.y, opt.C, opt.L
    t, z, ids = a["month"], a["strategy"], a["clusters"]
    starts = [np.zeros(5)] + ([np.clip(reg, -4, 4)] if reg is not None else [])
    first = dsm.solve(opt, starts)
    b1 = first["beta"]
    p, c, _, _ = opt.audit(b1)
    mat = c * (y - p)[:, None]
    ridge = dsm.COVARIANCE_RIDGE * np.eye(10)
    cov = (dsm.cluster_covariance(mat, ids) - ridge) * (len(y) / opt.n) + ridge
    opt.weight = dsm.full_inverse(cov)
    opt.strength = dsm.PENALTY_STRENGTH
    out = dsm.solve(opt, dsm.starting_values(reg, b1, 5))
    b = out["beta"]
    p, c, J, delta = opt.audit(b)
    if cal:
        assert abs((w * g) @ (y - p)) < 1e-7
    else:
        assert delta == 0
    h, risks = dsm.strategy_hazards(p, w, z * 12 + t - 1, 12)
    basis = C @ (opt.weight @ J)
    se, block = covariance(a, b, L, bg, delta, h, basis, cal)
    return dict(
        beta=b,
        coefficient_covariance=block,
        risk0=risks[0],
        risk1=risks[1],
        rd=risks[1] - risks[0],
        se=se["rd"],
        risk0_se=se["risk0"],
        risk1_se=se["risk1"],
        beta_se=se["beta"],
        on_se=se["on"],
        wash_se=se["wash"],
        risk_curves=1 - np.cumprod(1 - h.reshape(2, 12), axis=1),
        grace_coefficient=delta,
        flags=dsm.numerical_flags(out, b),
        solutions=len(out["distinct_terminal_groups"]),
        criterion=out["criterion"],
        moment_count=10,
        first_bound=first["boundary"],
        event_error_per_1000=float(1000 * ((w * g) @ (p - y)) / ((w * g).sum())),
        **{k: v @ b for k, v in a["curve_designs"].items()},
    )


def j_test(opt, model):
    assert not opt.cal and opt.strength == dsm.PENALTY_STRENGTH
    b = np.asarray(model["beta"])
    _, mom, J, _, _, _ = opt.approximation(b, False)
    stat = float(opt.n * mom @ opt.weight @ mom)
    info = opt.n * J.T @ opt.weight @ J + dsm.INFORMATION_RIDGE * np.eye(5)
    np.testing.assert_allclose(
        stat - opt.strength * np.linalg.slogdet(info)[1], model["criterion"], atol=1.0e-7, rtol=1.0e-8
    )
    assert stat >= 0 and np.linalg.matrix_rank(J) == 5
    return dict(statistic=stat, df=5)


def replicate(name, rep, knots):
    spec = DESIGNS[name]
    seed = spec["seed"] + rep * SEED_STEP
    df, dr, tr = simulate_trial_data(seed=seed, **spec["dgp"])
    risk0, risk1 = [twin_world_risks(dr, tr, z) for z in (0, 1)]
    truth = dict(
        clone_label=dict(
            risk0=risk0[-1], risk1=risk1[-1], rd=risk1[-1] - risk0[-1], curves={"0": risk0, "1": risk1}
        ),
        duration=true_duration_curves(tr, HORIZON),
    )
    del dr
    g = spec["dgp"]["grace_len"]
    rows = analysis_rows(df, g)
    del df
    a = structural_inputs(rows, g, knots)
    a.update(horizon=HORIZON, curve_designs=dsm.duration_curve_designs(knots["on"], knots["wash"], HORIZON))
    L, bg = dsm.fit_background(a["background_design"], a["untreated"], a["outcome"], a["weights"])
    opt = PooledCriterion(a, L, g)
    post = opt.post
    reg = dsm.regression_start(opt.B[post], L[post], opt.y[post], opt.w[post])

    def estimate(cal):
        m = fit(a, opt, bg, reg, cal)
        if not cal:
            m["overidentification"] = j_test(opt, m)
        return m

    models = {"adopted": estimate(False)}
    record = dict(scenario=name, rep=rep, seed=seed, truth=truth, models=models, errors={})
    if name == "baseline":
        record["calibrated"] = estimate(True)
    if name in SCENARIOS:
        weighted = rows.loc[rows["sw"].to_numpy() > 0]
        for label, flexible in CLONE_COMPARATORS:
            result, curves = dsm.weighted_comparator(weighted, "Z_clone", HORIZON, flexible)
            if name == "baseline":
                result["risk_curves"] = curves.cumulative_risk.to_numpy().reshape(2, HORIZON)
            models[label] = result
    return record


def run_task(task):
    name, i, knots, output = task
    path = output / "records" / name / f"rep_{i:04d}.json"
    if not path.exists():
        save_json(path, replicate(name, i, knots))
    return i


def read(path):
    return json.loads(path.read_bytes())


def run(output, jobs):
    manifest = output / "manifest.json"
    settings = dict(
        sources=source_hashes(), scenarios=DESIGNS, seed_step=SEED_STEP, truncation=list(TRUNCATION)
    )
    if manifest.exists():
        if read(manifest) != settings:
            raise ValueError("Changed code or settings. Choose a new output folder.")
    elif (output / "records").exists():
        raise ValueError("Missing manifest for existing records.")
    else:
        save_json(manifest, settings)
    for name, spec in DESIGNS.items():
        path = output / "knots" / f"{name}.json"
        if not path.exists():
            save_json(path, scenario_knots(spec))
        K = {k: np.array(v) for k, v in read(path).items()}
        workers = max(1, jobs // 2) if spec["dgp"]["N"] > LARGE_N else jobs
        print(time.strftime("%H:%M:%S"), name, flush=True)
        todo = [
            (name, i, K, output)
            for i in range(spec["reps"])
            if not (output / "records" / name / f"rep_{i:04d}.json").exists()
        ]
        if todo:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for j, _ in enumerate(pool.map(run_task, todo), 1):
                    if j % 100 == 0:
                        print(f"{name}: {j} of {len(todo)} remaining datasets", flush=True)


DECIMALS = 4
OVERIDENTIFICATION_LEVEL = 0.05
OMITTED_PARAMETERS = ("seed", "sd_eta_A", "sd_tau_A", "sd_eta_Y", "sd_eta_C", "sd_tau_C")
PARAMETER_DESCRIPTIONS = {
    "N": "Number of individuals",
    "T": "Maximum number of monthly follow-up periods",
    "base_logitA": "Intercept in the post-grace treatment model",
    "base_logitY": "Intercept in the monthly outcome model",
    "base_logit_notC": "Intercept in the monthly model for remaining uncensored",
    "beta_A_to_Y": "Change in monthly outcome log odds associated with current treatment, before adding the duration terms",
    "beta_L_to_A": "Change in treatment log odds per one-unit increase in L",
    "beta_L_to_Y": "Change in monthly outcome log odds per one-unit increase in L",
    "beta_U_to_A": "Change in treatment log odds per one-unit increase in U, before applying the confounding-strength multiplier",
    "beta_U_to_Y": "Change in monthly outcome log odds per one-unit increase in U, before applying the confounding-strength multiplier",
    "beta_X_to_A": "Change in treatment log odds per one-unit increase in baseline X",
    "first_start_shift": "Change in post-grace treatment log odds before first use",
    "beta_Z": "Change in post-grace treatment log odds for treatment versus no treatment in the last grace month",
    "conf_strength": "Multiplier applied to the U coefficients in the treatment and outcome models",
    "dyn_off1": "Change in monthly outcome log odds per additional washout month before the knot",
    "dyn_off2": "Change in monthly outcome log odds per additional washout month after the knot",
    "dyn_on1": "Change in monthly outcome log odds per additional on-treatment month before the knot",
    "dyn_on2": "Change in monthly outcome log odds per additional on-treatment month after the knot",
    "gamma_A": "Change in the log odds of remaining uncensored associated with treatment in the preceding month",
    "gamma_L": "Change in the log odds of remaining uncensored per one-unit increase in L",
    "grace_len": "Number of months in the grace period",
    "knot": "Treatment duration at which the piecewise-linear slope changes",
    "p_dev_L_coef": "Additional probability of grace-period strategy deviation when L > 1.2",
    "p_dev_base": "Probability of grace-period strategy deviation when L is at most 1.2",
    "phi_U": "Coefficient of U in the preceding month in the autoregressive model for U",
    "psi_off": "Change in treatment log odds while off treatment after prior treatment",
    "rho_A": "Change in current treatment log odds associated with treatment in the preceding month",
    "sd_U": "Standard deviation of U in month 1 and of its monthly innovation",
}


def parameter_table():
    """Generating parameters of the baseline scenario: the defaults of `simulate_trial_data` with the scenario's settings."""
    defaults = {name: p.default for name, p in inspect.signature(simulate_trial_data).parameters.items()}
    values = defaults | SCENARIOS["baseline"]["dgp"]
    if any(values[name] != 0 for name in OMITTED_PARAMETERS[1:]):
        raise RuntimeError(
            "A random-intercept standard deviation left out of the parameter table is not zero"
        )
    values = {name: value for name, value in values.items() if name not in OMITTED_PARAMETERS}
    if set(values) != set(PARAMETER_DESCRIPTIONS):
        raise RuntimeError(
            f"Parameters without a description or descriptions without a parameter: {sorted(set(values) ^ set(PARAMETER_DESCRIPTIONS))}"
        )
    return pd.DataFrame(
        [
            dict(Parameter=name, Value=f"{values[name]:g}", Description=PARAMETER_DESCRIPTIONS[name])
            for name in sorted(values)
        ]
    )


def performance(records):
    """Bias, empirical SE, model SE, RMSE and coverage of the month-12 risk difference, in percentage points.

    Each estimate is compared with its own dataset's truth. Monte Carlo standard errors follow Morris, White and Crowther
    (Stat Med 2019), and coverage uses the datasets with a finite, positive standard error.
    """
    rows = [
        dict(
            scenario=r["scenario"],
            model=model,
            target=target,
            truth=r["truth"][target]["rd"],
            estimate=r["models"].get(model, {}).get("rd", np.nan),
            se=r["models"].get(model, {}).get("se", np.nan),
        )
        for r in records
        for model in r["models"]
        for target in [TARGET]
    ]
    out = []
    for (scenario, model, target), sub in (
        pd.DataFrame(rows).groupby(["scenario", "model", "target"], sort=False) if rows else ()
    ):
        fitted = sub.loc[np.isfinite(sub.estimate)]
        n = len(fitted)
        error, estimate, se = 100 * (fitted.estimate - fitted.truth), 100 * fitted.estimate, 100 * fitted.se
        usable = np.isfinite(se) & (se > 0)
        covers = (error.abs() <= Z_95 * se)[usable]
        result = dict(
            scenario=scenario,
            model=model,
            target=target,
            datasets=len(sub),
            fitted=n,
            primary=bool(scenario in SCENARIOS and model in PRIMARY_MODELS and target == "clone_label"),
            coverage_datasets=int(len(covers)),
        )
        if n >= 2:
            empirical, squared = float(estimate.std(ddof=1)), error**2
            mse = float(squared.mean())
            model_se = float(np.sqrt((se[usable] ** 2).mean())) if usable.any() else np.nan
            coverage = float(covers.mean()) if len(covers) else np.nan
            result.update(
                mean_truth_pp=float(100 * fitted.truth.mean()),
                bias_pp=float(error.mean()),
                bias_mcse_pp=float(error.std(ddof=1)) / np.sqrt(n),
                empirical_se_pp=empirical,
                empirical_se_mcse_pp=empirical / np.sqrt(2 * (n - 1)),
                model_se_pp=model_se,
                se_ratio=model_se / empirical if empirical > 0 else np.nan,
                rmse_pp=np.sqrt(mse),
                rmse_mcse_pp=float(np.sqrt(((squared - mse) ** 2).sum() / (n * (n - 1))) / (2 * np.sqrt(mse)))
                if mse > 0
                else np.nan,
                coverage=coverage,
                coverage_mcse=float(np.sqrt(coverage * (1 - coverage) / len(covers)))
                if len(covers)
                else np.nan,
            )
            # The two additional analyses used the sample SD of the coverage indicators.
            if scenario in ("higher_first_use", "calibrated_baseline") and len(covers) > 1:
                result["coverage_mcse"] = float(covers.std(ddof=1) / np.sqrt(len(covers)))
        out.append(result)
    return pd.DataFrame(out)


def numerical_summary(records):
    """Counts of failed fits, fits at the bound, fits with several solutions, and failed numerical checks."""
    out = []
    for scenario in dict.fromkeys(r["scenario"] for r in records):
        group = [r for r in records if r["scenario"] == scenario]
        fits = [r["models"]["adopted"] for r in group if "adopted" in r["models"]]
        out.append(
            dict(
                scenario=scenario,
                datasets=len(group),
                failed=len(group) - len(fits),
                bound=sum(f["flags"]["boundary"] for f in fits),
                multiple_solutions=sum(f["solutions"] > 1 for f in fits),
                inference_unsupported=sum(not f["flags"]["inference_numerically_supported"] for f in fits),
                comparator_failures=sum(len(r["errors"]) - ("adopted" in r["errors"]) for r in group),
            )
        )
    return pd.DataFrame(out)


def curve_performance(records):
    """Pointwise bias, standard errors and coverage of the on-treatment and washout curves, by scenario and month."""
    out = []
    for scenario in dict.fromkeys(r["scenario"] for r in records):
        group = [r for r in records if r["scenario"] == scenario and "adopted" in r["models"]]
        for curve in ("on", "wash") if len(group) >= 2 else ():
            estimate = np.array([r["models"]["adopted"][curve] for r in group])
            se = np.array([r["models"]["adopted"][f"{curve}_se"] for r in group], dtype=float)
            truth = np.array([r["truth"]["duration"][curve] for r in group])
            usable = np.isfinite(se) & (se > 0)
            covers = (np.abs(estimate - truth) <= Z_95 * se) & usable
            for month in range(1, estimate.shape[1]):
                eligible = usable[:, month]
                out.append(
                    dict(
                        scenario=scenario,
                        curve=curve,
                        month=month,
                        truth=float(truth[:, month].mean()),
                        mean_estimate=float(estimate[:, month].mean()),
                        bias=float((estimate - truth)[:, month].mean()),
                        empirical_se=float(estimate[:, month].std(ddof=1)),
                        model_se=float(np.sqrt((se[eligible, month] ** 2).mean()))
                        if eligible.any()
                        else np.nan,
                        coverage=float(covers[:, month].sum() / eligible.sum()) if eligible.any() else np.nan,
                        coverage_datasets=int(eligible.sum()),
                    )
                )
    return pd.DataFrame(out)


COMPARISON_GROUPS = {0: "Comparison strategy (Z = 0)", 1: "Treatment strategy (Z = 1)"}
WEIGHT_COLUMNS = {
    "w_ltfu": "Loss-to-follow-up weight",
    "w_adherence": "Grace-period adherence weight",
    "sw": "Analysis weight",
}


def treatment_weight_table(df, rows):
    """Treatment prevalence by randomized assignment in the person-months, and the analysis weights of the clone rows
    that all three estimators use."""
    prevalence = df.groupby("Z")["A"].mean()
    out = [
        (
            "Proportion of follow-up person-months on treatment",
            COMPARISON_GROUPS[z],
            f"{prevalence[z]:.{DECIMALS}f}",
        )
        for z in (0, 1)
    ]
    out.append(
        (
            "Difference in treatment prevalence",
            "Treatment strategy minus comparison strategy",
            f"{prevalence[1] - prevalence[0]:.{DECIMALS}f}",
        )
    )
    if not (rows["sw"] > 0).all():
        raise RuntimeError("Every retained clone must have positive analysis weight")
    out.append(("Clone person-months after censoring", "Both strategies", f"{len(rows):,}"))
    for column, label in WEIGHT_COLUMNS.items():
        values = rows[column].to_numpy(dtype=float)
        for measure, value in (
            ("Mean", values.mean()),
            ("Standard deviation", values.std(ddof=1)),
            ("Minimum", values.min()),
            ("1st percentile", np.quantile(values, 0.01)),
            ("99th percentile", np.quantile(values, 0.99)),
            ("Maximum", values.max()),
        ):
            out.append((f"{measure}, retained clone person-months", label, f"{value:.{DECIMALS}f}"))
    return pd.DataFrame(out, columns=["Measure", "Group or weight", "Value"])


def balance_table(df):
    """Baseline covariate X and month-1 L by randomized assignment, for eTable 3."""
    first = df.loc[df["t"] == 1]
    out = []
    for column, label in (
        ("X", "Baseline covariate, X"),
        ("L", "Measured time-varying confounder at month 1, L"),
    ):
        groups = [first.loc[first["Z"] == z, column] for z in (0, 1)]
        difference = (groups[1].mean() - groups[0].mean()) / np.sqrt((groups[0].var() + groups[1].var()) / 2)
        out.append(
            {
                "Baseline measure": label,
                **{COMPARISON_GROUPS[z]: f"{groups[z].mean():.3f} ({groups[z].std():.3f})" for z in (0, 1)},
                "Standardized difference": f"{difference:.3f}",
            }
        )
    out.append(
        {
            "Baseline measure": "Number of people",
            **{COMPARISON_GROUPS[z]: f"{(first['Z'] == z).sum():,}" for z in (0, 1)},
            "Standardized difference": "",
        }
    )
    return pd.DataFrame(out)


def monthly_table(df):
    """People observed, loss to follow-up, first outcomes, and grace-period deviations by month, for
    eTable 4."""
    grace = SCENARIOS["baseline"]["dgp"]["grace_len"]

    def share(count, total):
        return f"{count:,} ({100 * count / total:.2f})"

    out = []
    for month, group in df.groupby("t"):
        n = len(group)
        deviations = int((group["A"] != group["Z"]).sum()) if month <= grace else None
        out.append(
            {
                "Month": month,
                "People observed at start of month": f"{n:,}",
                "Lost to follow-up during month, number (%)": share(int(group["C_ltfu"].sum()), n),
                "First outcomes during month, number (%)": share(int(group["Y"].sum()), n),
                "Grace-period strategy deviations, number (%)": ""
                if deviations is None
                else share(deviations, n),
            }
        )
    people = df["id"].nunique()
    out.append(
        {
            "Month": f"Cumulative across {df['t'].max()} months",
            "People observed at start of month": f"{people:,}-person starting cohort",
            "Lost to follow-up during month, number (%)": share(
                int(df.groupby("id")["C_ltfu"].max().sum()), people
            ),
            "First outcomes during month, number (%)": share(int(df.groupby("id")["Y"].max().sum()), people),
            "Grace-period strategy deviations, number (%)": "",
        }
    )
    return pd.DataFrame(out)


ESTIMATORS = dict(
    adopted="DC-TTE",
    clone_constant="Constant-effect pooled logistic model",
    clone_flexible="Flexible pooled logistic model",
)


def with_mcse(value, mcse, scale=1 / 100, decimals=DECIMALS):
    return f"{value * scale:.{decimals}f} ({mcse * scale:.{decimals}f})"


def table2(records, performance):
    """Performance of each estimator in the baseline scenario, with Monte Carlo standard errors in parentheses."""
    rows = []
    for key, label in ESTIMATORS.items():
        row = performance.loc[
            (performance.scenario == "baseline") & (performance.model == key) & (performance.target == TARGET)
        ].iloc[0]
        entry = {
            "Estimator": label,
            "Datasets fitted": f"{row.fitted} of {row.datasets}",
            "True RD": f"{row.mean_truth_pp / 100:.{DECIMALS}f}",
            "Mean RD": f"{(row.mean_truth_pp + row.bias_pp) / 100:.{DECIMALS}f}",
            "Bias": with_mcse(row.bias_pp, row.bias_mcse_pp),
            "Empirical SE": with_mcse(row.empirical_se_pp, row.empirical_se_mcse_pp),
            "RMSE": with_mcse(row.rmse_pp, row.rmse_mcse_pp),
            "Model SE": f"{row.model_se_pp / 100:.{DECIMALS}f}",
            "SE ratio": f"{row.se_ratio:.3f}",
            "95% CI coverage": with_mcse(row.coverage, row.coverage_mcse, scale=100, decimals=1),
            "Mean overidentification statistic (df)": "",
            f"Share with P < {OVERIDENTIFICATION_LEVEL}": "",
        }
        if key == "adopted":
            fits = [
                r["models"]["adopted"]["overidentification"]
                for r in records
                if r["scenario"] == "baseline" and "adopted" in r["models"]
            ]
            statistic = np.array([fit["statistic"] for fit in fits])
            df = {fit["df"] for fit in fits}
            if len(df) != 1:
                raise RuntimeError(
                    f"Overidentification degrees of freedom vary across datasets: {sorted(df)}"
                )
            df = df.pop()
            entry["Mean overidentification statistic (df)"] = f"{statistic.mean():.2f} ({df})"
            entry[f"Share with P < {OVERIDENTIFICATION_LEVEL}"] = (
                f"{100 * np.mean(chi2.sf(statistic, df) < OVERIDENTIFICATION_LEVEL):.1f}%"
            )
        rows.append(entry)
    return pd.DataFrame(rows)


def scenario_table(records, performance):
    """Bias, root mean squared error, and coverage of each estimator in every scenario, with the structural model's
    numerical diagnostics."""
    numerical = numerical_summary(records).set_index("scenario")
    rows = []
    for scenario in dict.fromkeys(performance.scenario):
        for key, label in ESTIMATORS.items():
            if scenario in ("higher_first_use", "calibrated_baseline") and key != "adopted":
                continue
            row = performance.loc[
                (performance.scenario == scenario)
                & (performance.model == key)
                & (performance.target == TARGET)
            ].iloc[0]
            rows.append(
                {
                    "Scenario": scenario,
                    "Estimator": label,
                    "Datasets fitted": f"{row.fitted} of {row.datasets}",
                    "True RD": f"{row.mean_truth_pp / 100:.{DECIMALS}f}",
                    "Bias": with_mcse(row.bias_pp, row.bias_mcse_pp),
                    "Empirical SE": with_mcse(row.empirical_se_pp, row.empirical_se_mcse_pp),
                    "RMSE": with_mcse(row.rmse_pp, row.rmse_mcse_pp),
                    "SE ratio": f"{row.se_ratio:.3f}",
                    "95% CI coverage": with_mcse(row.coverage, row.coverage_mcse, scale=100, decimals=1),
                    "Fits at a coefficient bound": numerical.loc[scenario, "bound"]
                    if key == "adopted"
                    else "",
                    "Fits with more than one solution": numerical.loc[scenario, "multiple_solutions"]
                    if key == "adopted"
                    else "",
                }
            )
    return pd.DataFrame(rows)


def baseline_tables(folder):
    spec = SCENARIOS["baseline"]
    df, _, _ = simulate_trial_data(seed=spec["seed"], **spec["dgp"])
    rows = analysis_rows(df, spec["dgp"]["grace_len"])
    parameter_table().to_csv(folder / "eTable1_Simulation_Parameters.csv", index=False)
    treatment_weight_table(df, rows).to_csv(folder / "eTable2_Treatment_and_Weights.csv", index=False)
    balance_table(df).to_csv(folder / "eTable3_Baseline_Balance.csv", index=False)
    monthly_table(df).to_csv(folder / "eTable4_Monthly_Follow_Up.csv", index=False)
    counts = []
    for key, clock, mask in [
        ("on", "t_on", rows.A == 1),
        ("wash", "t_off", (rows.A == 0) & (rows.ever_on == 1)),
        ("never", "t", rows.ever_on == 0),
    ]:
        by_month = (
            rows.loc[mask]
            .groupby(clock)
            .agg(person_months=("Y", "size"), first_outcomes=("Y", "sum"))
            .reset_index()
        )
        counts.append(by_month.rename(columns={clock: "duration"}).assign(state=key))
    pd.concat(counts)[["state", "duration", "person_months", "first_outcomes"]].to_csv(
        folder / "eFigure1_Duration_Support.csv", index=False
    )
    # Retain the three weight distributions as counts at each observed value.
    for column in WEIGHT_COLUMNS:
        rows[column].value_counts().sort_index().to_csv(folder / f"eFigure2_{column}.csv")


def baseline_curves(records, folder):
    group = [r for r in records if r["scenario"] == "baseline"]
    incidence = []
    for panel in ("truth", *ESTIMATORS):
        for z in [0, 1]:
            data = np.array(
                [
                    r["truth"][TARGET]["curves"][str(z)]
                    if panel == "truth"
                    else r["models"][panel]["risk_curves"][z]
                    for r in group
                ]
            )
            lo, hi = np.percentile(data, [2.5, 97.5], axis=0)
            for j, mean in enumerate(data.mean(axis=0)):
                incidence.append(
                    dict(
                        panel=panel,
                        strategy=z,
                        month=j + 1,
                        datasets=len(data),
                        mean=mean,
                        lower=lo[j],
                        upper=hi[j],
                    )
                )
    pd.DataFrame(incidence).to_csv(folder / "Figure2_Cumulative_Incidence.csv", index=False)
    curves = []
    for label in ("on", "wash"):
        data = np.asarray([r["models"]["adopted"][label] for r in group])
        lo, hi = np.percentile(data, [2.5, 97.5], axis=0)
        for j, mean in enumerate(data.mean(axis=0)):
            curves.append(
                dict(
                    curve=label,
                    month=j,
                    truth=group[0]["truth"]["duration"][label][j],
                    mean_estimate=mean,
                    lower=lo[j],
                    upper=hi[j],
                )
            )
    pd.DataFrame(curves).to_csv(folder / "Figure3_Duration_Curves.csv", index=False)


def summarize(records, folder):
    folder.mkdir(exist_ok=True, parents=True)
    baseline_tables(folder)
    baseline_curves(records, folder)
    calibrated = [
        dict(r, scenario="calibrated_baseline", models={"adopted": r["calibrated"]})
        for r in records
        if r["scenario"] == "baseline"
    ]
    core = [r for r in records if r["scenario"] in SCENARIOS]
    ordered = core + calibrated + [r for r in records if r["scenario"] == "higher_first_use"]
    perf = performance(ordered)
    table2(core, perf).to_csv(folder / "Table2_Simulation_Performance.csv", index=False)
    scenario_table(ordered, perf).to_csv(folder / "eTable5_Scenarios.csv", index=False)
    curve_performance(core).to_csv(folder / "curve_performance.csv", index=False)
    # The same records supply the mean risk differences and Monte Carlo errors in eFigures 4 and 5.
    perf.to_csv(folder / "performance.csv", index=False)
    absolute = []
    for scenario in ["baseline", "higher_first_use"]:
        group = [r for r in ordered if r["scenario"] == scenario]
        errors = np.array(
            [[r["models"]["adopted"][k] - r["truth"][TARGET][k] for k in ["risk0", "risk1"]] for r in group]
        )
        rmse = np.sqrt((errors**2).mean(axis=0))
        absolute.append(
            dict(
                scenario=scenario,
                comparator_rmse=rmse[0],
                index_rmse=rmse[1],
                error_correlation=np.corrcoef(errors.T)[0, 1],
            )
        )
    pd.DataFrame(absolute).to_csv(folder / "strategy_risk_errors.csv", index=False)


def exhibits(output):
    if read(output / "manifest.json")["sources"] != source_hashes():
        raise ValueError("The programs differ from those that generated these results.")
    records = []
    for name, spec in DESIGNS.items():
        for i in range(spec["reps"]):
            r = read(output / "records" / name / f"rep_{i:04d}.json")
            if (r["scenario"], r["rep"], r["seed"]) != (name, i, spec["seed"] + SEED_STEP * i):
                raise ValueError(f"Unexpected dataset in {name}, replication {i}")
            records.append(r)
    summarize(records, output / "exhibits")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("full", "exhibits"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("Use at least one worker.")
    if args.stage == "full":
        run(args.output, args.jobs)
    exhibits(args.output)


if __name__ == "__main__":
    main()
