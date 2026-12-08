"""DC-TTE: duration-conscious target trial emulation with a grace period (estimation code).

Data are one row per patient-month (id, t, A, Y, C_ltfu) with t = 1, 2, ... and no gaps, ending at the outcome or at
loss to follow-up. The structural model is fitted on post-grace rows.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import brentq, minimize
from scipy.special import expit
from scipy.stats import qmc
from statsmodels.tools.sm_exceptions import PerfectSeparationError

KNOT_QUANTILES = (0.10, 0.50, 0.90)  # rcs knots, as quantiles of the observed durations
FALLBACK_KNOTS = (2.0, 4.0, 6.0)  # only when no duration is longer than a month
BOUND = 4.0  # box on the structural coefficients (log-odds)
PENALTY_STRENGTH = 1.0  # weight on the log-det information penalty
INFORMATION_RIDGE = 1e-8  # keeps the log-det finite near singularity
COVARIANCE_RIDGE = 1e-8  # ridge on the clustered covariance before inverting
SOBOL_SEED = 20261109
SOBOL_POINTS_LOG2 = 3  # 2**3 = 8 Sobol starts
DURATION_COEFFICIENTS = 4  # 2 on-treatment + 2 washout
SCORE_TOLERANCE = 1e-8  # a regression counts as solved below this score
STATIONARITY_TOLERANCE = 1e-5  # projected gradient below this = stationary
SAME_SOLUTION = 1e-5  # terminals this close are the same solution
SANDWICH_STEP = 1e-5  # finite-difference step for the stacked Jacobian
NUMERICAL_ERRORS = (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError, PerfectSeparationError)


# 1. Cloning and censoring

def require_monthly_order(rows, by):
    """Raise unless rows are sorted by `by` and t, with t = 1, 2, ... in each group."""
    months = rows["t"].to_numpy()
    keys = rows[list(by)].to_numpy()
    first = np.ones(len(rows), dtype=bool)
    first[1:] = np.any(keys[1:] != keys[:-1], axis=1)
    following = np.r_[False, months[1:] == months[:-1]+1]
    if not np.all(np.where(first, months == 1, following)):
        raise ValueError(f"Rows must be sorted by {list(by)} and month, with consecutive months starting at 1")


def make_clones(df, grace_len):
    """Two copies of every person-month, one per strategy. C_adherence flags a grace-period deviation."""
    clones = pd.concat([df.assign(Z_clone=0), df.assign(Z_clone=1)]).sort_values(["id", "Z_clone", "t"]).reset_index(drop=True)
    require_monthly_order(clones, ("id", "Z_clone"))
    clones["C_adherence"] = ((clones["t"] <= grace_len) & (clones["A"] != clones["Z_clone"])).astype(int)
    return clones


def adherence_risk_set(rows, grace_len, by=("id", "Z_clone")):
    """Grace-period rows that have not deviated yet."""
    by = list(by)
    require_monthly_order(rows, by)
    prior = rows.groupby(by)["C_adherence"].cumsum().groupby([rows[c] for c in by]).shift(1).fillna(0)
    return (rows["t"] <= grace_len) & (prior == 0)


def retain_uncensored(rows, by=("id", "Z_clone"), deviation="C_adherence"):
    """Keep rows before the first deviation and through the month of loss to follow-up."""
    by = list(by)
    rows = rows.sort_values(by+["t"]).copy()
    keep = rows.groupby(by)["C_ltfu"].shift(1).fillna(0).groupby([rows[c] for c in by]).cumsum() == 0
    if deviation is not None:
        keep &= rows.groupby(by)[deviation].cumsum() == 0
    return rows[keep].copy()


# 2. Weights

def standardize(values):
    spread = values.std()
    return (values-values.mean())/(spread if spread > 0 else 1.0)


def float_design(design):
    design = design.astype(float)
    if not np.isfinite(design.to_numpy()).all():
        raise ValueError("Design matrix has missing or infinite entries")
    return design


def stabilized_period_weights(rows, censored, design, numerator_by):
    """Marginal P(uncensored) within `numerator_by` over the fitted logistic P(uncensored)."""
    design = float_design(design)
    probability = sm.GLM(1-rows[censored], design, family=sm.families.Binomial()).fit().predict(design)
    marginal = rows.groupby(numerator_by)[censored].transform(lambda s: 1-s.mean())
    return marginal.values/probability


def cumulative_weights(rows, column, by, lag):
    """Running product within clone. With lag=True it stops at the previous month."""
    by = list(by)
    require_monthly_order(rows, by)
    product = rows.groupby(by)[column].cumprod()
    return product.groupby([rows[c] for c in by]).shift(1).fillna(1.0) if lag else product


def truncate_weights(weights, low, high):
    weights = np.asarray(weights, dtype=float)
    if not np.isfinite(weights).all():
        raise ValueError("Weights have missing or infinite entries")
    lower, upper = np.quantile(weights, [low, high])
    return np.clip(weights, lower, upper)


# 3. Treatment history and duration splines

def treatment_timers(rows, by=("id", "Z_clone")):
    """Adds ever_on, t_on (months in the current treated spell) and t_off (months since stopping)."""
    rows = rows.sort_values(list(by)+["t"]).copy()
    require_monthly_order(rows, by)
    treated = rows["A"].to_numpy(dtype=np.int8)
    keys = rows[list(by)].to_numpy()
    first = np.ones(len(rows), dtype=bool)
    first[1:] = np.any(keys[1:] != keys[:-1], axis=1)
    ever_values, on_values, off_values = (np.zeros(len(rows), dtype=np.int32) for _ in range(3))
    ever = on = off = 0
    for index in range(len(rows)):
        if first[index]:
            ever = on = off = 0
        if treated[index] == 1:
            on, off, ever = on+1, 0, 1
        else:
            on = 0
            off = off+1 if ever else 0
        ever_values[index], on_values[index], off_values[index] = ever, on, off
    rows["ever_on"], rows["t_on"], rows["t_off"] = ever_values.astype(np.int8), on_values, off_values
    return rows


def choose_knots(durations, quantiles=KNOT_QUANTILES):
    """Knots at quantiles of the positive durations. Tied quantiles are spread out, and fewer than three knots is an error."""
    if len(quantiles) < 3:
        raise ValueError("A restricted cubic spline needs at least three knot quantiles")
    durations = np.asarray(durations, dtype=float)
    durations = durations[durations > 0]
    if durations.size == 0 or np.max(durations) <= 1:
        return np.array(FALLBACK_KNOTS)
    knots = np.unique(np.quantile(durations, np.clip(np.asarray(quantiles, dtype=float), 0., 1.)))
    if knots.size == 1:
        knots = np.unique(np.array([max(knots[0]*0.5, 1.0), knots[0], knots[0]*1.5]))
    elif knots.size == 2:
        knots = np.unique(np.array([knots[0], (knots[0]+knots[1])/2, knots[1]]))
    if knots.size < 3:
        raise ValueError(f"Fewer than three distinct knots from durations: {knots.tolist()}")
    return knots.astype(float)


def rcs_basis(d, knots):
    """Restricted cubic spline basis (Harrell). A linear term plus k-2 cubic terms, linear past the outer knots."""
    d = np.asarray(d, dtype=float)
    knots = np.sort(np.asarray(knots, dtype=float))
    if len(knots) < 3 or len(np.unique(knots)) < len(knots) or not np.isfinite(knots).all():
        raise ValueError("A restricted cubic spline requires at least three distinct finite knots")
    cube = lambda x: np.where(x > 0, x**3, 0.0)
    last, penultimate = knots[-1], knots[-2]
    columns = [d]
    for knot in knots[:-2]:
        column = (cube(d-knot)-cube(d-penultimate)*(last-knot)/(last-penultimate)
                  + cube(d-last)*(penultimate-knot)/(last-penultimate))
        columns.append(column/(last-knots[0])**2)
    return np.column_stack(columns)


# 4. Structural design

def structural_basis(rows, knots_on, knots_wash):
    """Basis for the structural model: current treatment, the on-treatment spline in treated months, and the washout
    spline in months after stopping. Also returns the duration columns, which are all zero for never-treated rows."""
    treated = rows["A"].to_numpy(dtype=float)
    stopped = (1-treated)*rows["ever_on"].to_numpy(dtype=float)
    on = rcs_basis(rows["t_on"].to_numpy(dtype=float), knots_on)
    wash = rcs_basis(rows["t_off"].to_numpy(dtype=float), knots_wash)
    duration = np.concatenate([treated[:, None]*on, stopped[:, None]*wash], axis=1)
    return np.column_stack([treated, duration]), duration


def contrast_factors(weights, strategy_residual, modifiers, basis):
    """weight x centered strategy x modifier x basis column, stacked over the modifiers."""
    return np.concatenate([(weights*strategy_residual*values)[:, None]*basis for values in modifiers], axis=1)


def duration_curve_designs(knots_on, knots_wash, months, columns=None):
    """Design rows that turn the coefficients into the on-treatment and washout curves."""
    month = np.arange(months+1)
    on_spline, wash_spline = rcs_basis(month, knots_on), rcs_basis(month, knots_wash)
    end_on = 1+on_spline.shape[1]
    end_wash = end_on+wash_spline.shape[1]
    columns = end_wash if columns is None else columns
    if columns < end_wash:
        raise ValueError("Fewer coefficients than the treatment and spline columns")
    on, wash = np.zeros((len(month), columns)), np.zeros((len(month), columns))
    on[:, 0], on[:, 1:end_on] = month > 0, on_spline
    wash[:, end_on:end_wash] = wash_spline
    return dict(on=on, wash=wash)


# 5. Estimation

def fit_background(design, untreated, outcome, weights):
    """Weighted logit on never-treated rows, predicted for every row. Columns that are all zero there are dropped."""
    design = np.asarray(design, dtype=float)
    untreated = np.asarray(untreated, dtype=bool)
    if not untreated.any():
        raise ValueError("No observations without a treatment history")
    active = np.any(design[untreated] != 0, axis=0)
    training = design[untreated][:, active]
    rank = np.linalg.matrix_rank(training)
    if rank != training.shape[1]:
        raise ValueError("Untreated background design is not full rank")
    fitted = sm.GLM(outcome[untreated], training, family=sm.families.Binomial(),
        freq_weights=weights[untreated]).fit(maxiter=100, tol=1e-10)
    score = training.T@(weights[untreated]*(outcome[untreated]-expit(training@fitted.params)))/weights[untreated].sum()
    if not fitted.converged or np.max(np.abs(score)) > SCORE_TOLERANCE:
        raise RuntimeError("Untreated background regression failed its score check")
    coefficients = np.zeros(design.shape[1])
    coefficients[active] = fitted.params
    return design@coefficients, dict(coefficients=coefficients, active_columns=active, training_rows=int(untreated.sum()),
        training_score_max=float(np.max(np.abs(score))))


class ContrastCriterion:
    """n*g'Wg for the mean contrast equations g, minus strength*log det(information)."""
    def __init__(self, basis, factors, linear, outcome, weight, strength):
        self.basis, self.factors, self.linear, self.outcome = basis, factors, linear, outcome
        self.weight, self.strength, self.n = weight, strength, len(outcome)
        self.target = factors.T@outcome/self.n

    def parts(self, beta):
        probability = expit(self.linear+self.basis@beta)
        variance = probability*(1-probability)
        mean = self.target-self.factors.T@probability/self.n
        jacobian = -(self.factors.T@(variance[:, None]*self.basis))/self.n
        return mean, jacobian, probability, variance

    def value_gradient(self, beta):
        size = self.basis.shape[1]
        mean, jacobian, probability, variance = self.parts(beta)
        value = self.n*mean@self.weight@mean
        gradient = 2*self.n*jacobian.T@self.weight@mean
        # information penalty and its gradient
        if self.strength:
            info = self.n*jacobian.T@self.weight@jacobian+INFORMATION_RIDGE*np.eye(size)
            sign, logdet = np.linalg.slogdet(info)
            if sign <= 0:
                raise FloatingPointError("Nonpositive information determinant")
            value -= self.strength*logdet
            inverse = np.linalg.solve(info, np.eye(size))
            for index in range(size):
                second = variance*(1-2*probability)*self.basis[:, index]
                derivative_j = -(self.factors.T@(second[:, None]*self.basis))/self.n
                derivative_i = self.n*(derivative_j.T@self.weight@jacobian+jacobian.T@self.weight@derivative_j)
                gradient[index] -= self.strength*np.trace(inverse@derivative_i)
        return float(value), gradient


def projected_gradient(beta, gradient, bound=BOUND):
    """Largest gradient component that can still move inside the box."""
    result = np.asarray(gradient).copy()
    result[(beta <= -bound+1e-7) & (gradient > 0)] = 0.
    result[(beta >= bound-1e-7) & (gradient < 0)] = 0.
    return float(np.max(np.abs(result)))


def solve(problem, starts):
    """L-BFGS-B from each start (coarse pass, then tight), a few nudges around the best point, lowest criterion wins."""
    size = len(starts[0])
    attempts = []
    def attempt(start, tight):
        scale = 1. if tight else problem.n
        def objective(beta):
            value, gradient = problem.value_gradient(beta)
            return value/scale, gradient/scale
        result = minimize(objective, np.clip(start, -BOUND, BOUND), jac=True, method="L-BFGS-B", bounds=[(-BOUND, BOUND)]*size,
            options=dict(maxiter=1000 if tight else 750, ftol=1e-15 if tight else 1e-12,
                gtol=1e-10 if tight else 1e-8, maxls=50))
        value, gradient = problem.value_gradient(result.x)
        record = dict(beta=result.x, criterion=value, success=bool(result.success), tight=tight,
            projected_gradient=projected_gradient(result.x, gradient), message=str(result.message))
        attempts.append(record)
        return record
    terminals = []
    for start in starts:
        coarse = attempt(start, False)
        terminals.append(attempt(coarse["beta"], True))
    initial = min(terminals, key=lambda row: row["criterion"])
    # nudge each coefficient by 0.02 and search again
    for change in [np.zeros(size)]+[direction*.02*np.eye(size)[index] for index in range(size) for direction in (-1, 1)]:
        terminals.append(attempt(np.asarray(initial["beta"])+change, True))
    selected = min(terminals, key=lambda row: row["criterion"])
    tight = attempt(selected["beta"], True)
    stable = abs(tight["criterion"]-selected["criterion"]) < 1e-6 and np.max(abs(tight["beta"]-selected["beta"])) < 1e-3
    groups = []
    for row in terminals:
        group = next((g for g in groups if np.max(abs(np.asarray(g["beta"])-row["beta"])) < SAME_SOLUTION), None)
        if group is None:
            groups.append(dict(beta=row["beta"], criterion=row["criterion"], terminal_count=1))
        else:
            group["terminal_count"] += 1
    return dict(**selected, attempts=attempts, stationarity=bool(selected["projected_gradient"] < STATIONARITY_TOLERANCE),
        tight_stable=bool(stable), boundary=bool(np.any(np.isclose(abs(selected["beta"]), BOUND, atol=1e-6, rtol=0))),
        distinct_terminal_groups=groups)


def numerical_flags(solver, beta):
    """Stationary, stable under one more tight search, and off the bound?"""
    equivalent = [row for row in solver["attempts"] if row["projected_gradient"] < STATIONARITY_TOLERANCE
        and abs(row["criterion"]-solver["criterion"]) < 1e-8 and np.max(abs(np.asarray(row["beta"])-beta)) < SAME_SOLUTION]
    return dict(stationarity=solver["stationarity"], tight_stable=solver["tight_stable"],
        equivalent_stationary_attempt_exists=bool(equivalent), boundary=solver["boundary"],
        inference_numerically_supported=bool((solver["stationarity"] or equivalent) and solver["tight_stable"] and not solver["boundary"]))


def regression_start(basis, linear, outcome, weights, maxiter=200):
    """Plain weighted logit with the background as offset. Only a starting value, and None if it did not solve."""
    try:
        fitted = sm.GLM(outcome, basis, family=sm.families.Binomial(), offset=linear,
            freq_weights=weights).fit(maxiter=maxiter, tol=1e-12)
        beta = np.asarray(fitted.params)
        score = float(np.max(abs(basis.T@(weights*(outcome-expit(linear+basis@beta)))/weights.sum())))
    except NUMERICAL_ERRORS:
        return None
    if not np.isfinite(score) or score > SCORE_TOLERANCE:
        return None
    return beta


def starting_values(regression, first, size, duration_columns=DURATION_COEFFICIENTS):
    """Zero, 8 Sobol points for the duration coefficients, the plain regression, and the step-1 solution."""
    sobol = 2*qmc.Sobol(duration_columns, scramble=True, seed=SOBOL_SEED).random_base2(SOBOL_POINTS_LOG2)-1
    starts = [np.r_[0., start] for start in [np.zeros(duration_columns), *sobol]]
    if regression is not None:
        starts.append(np.clip(regression, -BOUND, BOUND))
    starts.append(np.asarray(first, dtype=float))
    return [np.r_[start, np.zeros(size-len(start))] for start in starts]


def cluster_covariance(moments, clusters):
    """Patient-clustered covariance of the row contributions, plus a small ridge."""
    moments = np.asarray(moments, dtype=float)
    _, index = np.unique(np.asarray(clusters), return_inverse=True)
    sums = np.zeros((index.max()+1, moments.shape[1]), dtype=float)
    np.add.at(sums, index, moments)
    return (sums.T@sums)/moments.shape[0]+COVARIANCE_RIDGE*np.eye(moments.shape[1])


def full_inverse(covariance):
    weight = np.linalg.solve(covariance, np.eye(len(covariance)))
    np.testing.assert_allclose(covariance@weight, np.eye(len(covariance)), atol=1e-9, rtol=0)
    return (weight+weight.T)/2


def calibrate_grace(outcome, weights, grace_treated, offset, post):
    """One coefficient on grace-period treatment, so predicted and observed weighted events match in treated grace rows."""
    grace_treated = np.asarray(grace_treated, dtype=float)
    assert np.all(grace_treated[post] == 0)
    selected = grace_treated != 0
    if not selected.any():
        raise ValueError("No treated grace observations")
    if not np.all(grace_treated[selected] == 1):
        raise ValueError("Expected a binary grace-treatment indicator")
    outcome, weights, offset = np.asarray(outcome), np.asarray(weights), np.asarray(offset)
    observed = float(weights[selected]@outcome[selected])
    total = float(weights[selected].sum())
    if not 0 < observed < total:
        raise ValueError("No finite grace coefficient: outcomes are all zero or all one")
    def score(coefficient):
        return float(weights[selected]@(outcome[selected]-expit(offset[selected]+coefficient))/total)
    width = 1.
    while score(-width)*score(width) > 0:
        width *= 2
        if width > 4096:
            raise RuntimeError("Unable to bracket the grace score root")
    coefficient, root = brentq(score, -width, width, xtol=1e-13, rtol=1e-14, full_output=True)
    updated = offset+grace_treated*coefficient
    normalized_score = score(coefficient)
    if not root.converged or abs(normalized_score) > 1e-12:
        raise RuntimeError("Grace score root failed numerical verification")
    np.testing.assert_array_equal(updated[post], offset[post])
    return updated, dict(coefficient=float(coefficient), normalized_score=normalized_score, observed_weighted_events=observed,
        predicted_weighted_events=float(weights[selected]@expit(updated[selected])))


def strategy_hazards(probability, weights, cells, horizon):
    """Weighted mean hazard in each strategy-month (strategy 0 first) and the two cumulative risks."""
    denominator = np.bincount(cells, weights=weights, minlength=2*horizon)
    if np.any(denominator <= 0):
        raise ValueError("Missing strategy-month risk denominator")
    hazards = np.bincount(cells, weights=weights*probability, minlength=2*horizon)/denominator
    risks = 1-np.prod(1-hazards.reshape(2, horizon), axis=1)
    return hazards, risks


def stacked_rows(theta, data, size, p):
    """Row contributions to the stacked equations: background, structural, grace calibration, hazards."""
    gamma, beta, delta, hazards = theta[:size], theta[size:size+p], theta[size+p], theta[size+p+1:]
    y, w = data["y"], data["w"]
    linear = data["x_active"]@gamma
    treated = linear+data["basis"]@beta
    background = data["untreated"]*w*(y-expit(linear))
    structure = data["post"]*(y-expit(treated))
    calibration = data["grace"]*w*(y-expit(treated+delta))
    hazard = np.zeros((len(y), len(hazards)))
    hazard[np.arange(len(y)), data["cells"]] = w*(expit(treated+delta*data["grace"])-hazards[data["cells"]])
    return np.column_stack([background[:, None]*data["x_active"], structure[:, None]*data["instrument"], calibration, hazard])


def sandwich(rows, theta, clusters, step=SANDWICH_STEP):
    """Patient-clustered sandwich for stacked equations. Central-difference Jacobian, G/(G-1) correction."""
    theta = np.asarray(theta, dtype=float)
    size = len(theta)
    jacobian = np.empty((size, size))
    for column in range(size):
        shift = np.zeros(size)
        shift[column] = step
        jacobian[:, column] = (rows(theta+shift).sum(axis=0)-rows(theta-shift).sum(axis=0))/(2*step)
    _, index = np.unique(clusters, return_inverse=True)
    contributions = rows(theta)
    sums = np.column_stack([np.bincount(index, weights=contributions[:, column]) for column in range(size)])
    inverse = np.linalg.solve(jacobian, np.eye(size))
    return inverse@(sums.T@sums)@inverse.T*len(sums)/(len(sums)-1)


def linear_standard_errors(design, covariance):
    return np.sqrt(np.clip(np.einsum("ij,jk,ik->i", design, covariance, design), 0., None))


def fit_structural_model(outcome, weights, background_design, untreated, basis, contrast, post, grace_treated,
                         strategy, month, clusters, horizon, curve_designs, duration_columns=DURATION_COEFFICIENTS):
    """Fit DC-TTE, with standard errors from the stacked estimating equations.

    Arrays have one entry per analysis row. Basis columns are current treatment, the duration splines, then any extras.
    """
    y, w = np.asarray(outcome, dtype=float), np.asarray(weights, dtype=float)
    x, basis, contrast = np.asarray(background_design, dtype=float), np.asarray(basis, dtype=float), np.asarray(contrast, dtype=float)
    post, grace_treated = np.asarray(post, dtype=bool), np.asarray(grace_treated, dtype=float)
    clusters, size = np.asarray(clusters), basis.shape[1]
    if size < 1+duration_columns:
        raise ValueError("The basis needs a current-treatment column and every duration column")
    empty = np.flatnonzero(~np.any(basis[post] != 0, axis=0))
    if empty.size:
        raise ValueError(f"Basis columns {empty.tolist()} are zero in every post-grace row, so their effects are not identified")
    month = np.asarray(month, dtype=int)
    if month.min() < 1 or month.max() > horizon:
        raise ValueError("Months must run from 1 to the horizon")
    cells = np.asarray(strategy, dtype=int)*horizon+month-1
    linear, background = fit_background(x, untreated, y, w)
    regression = regression_start(basis[post], linear[post], y[post], w[post])
    # step 1: identity weight, no penalty
    first_starts = [np.zeros(size)]+([np.clip(regression, -BOUND, BOUND)] if regression is not None else [])
    first = solve(ContrastCriterion(basis[post], contrast[post], linear[post], y[post], np.eye(contrast.shape[1]), 0.), first_starts)
    # step 2: inverse clustered covariance as the weight, with the penalty
    moments = contrast[post]*(y[post]-expit(linear[post]+basis[post]@first["beta"]))[:, None]
    covariance = cluster_covariance(moments, clusters[post])
    weight = full_inverse(covariance)
    problem = ContrastCriterion(basis[post], contrast[post], linear[post], y[post], weight, PENALTY_STRENGTH)
    solver = solve(problem, starting_values(regression, first["beta"], size, duration_columns))
    beta = np.asarray(solver["beta"])
    if not np.isfinite(beta).all() or np.max(abs(beta)) > BOUND+1e-8:
        raise RuntimeError("Structural coefficients are nonfinite or outside the bounds")
    prediction, grace = calibrate_grace(y, w, grace_treated, linear+basis@beta, post)
    hazards, risks = strategy_hazards(expit(prediction), w, cells, horizon)
    mean, jacobian, _, _ = problem.parts(beta)
    information = np.linalg.eigvalsh(problem.n*jacobian.T@weight@jacobian)

    # stacked sandwich. Weights, knots, W and the instrument are held fixed, and the penalty is ignored.
    active = background["active_columns"]
    background_size = int(active.sum())
    data = dict(x_active=x[:, active], untreated=np.asarray(untreated, dtype=float), basis=basis, post=post.astype(float),
        grace=grace_treated, cells=cells, y=y, w=w, instrument=contrast@weight@jacobian)
    theta = np.r_[background["coefficients"][active], beta, grace["coefficient"], hazards]
    stacked = sandwich(lambda value: stacked_rows(value, data, background_size, size), theta, clusters)
    # delta method for the risks and the risk difference
    ratio = np.prod(1-hazards.reshape(2, horizon), axis=1, keepdims=True)/(1-hazards.reshape(2, horizon))
    lead, empty = np.zeros(background_size+size+1), np.zeros(horizon)
    gradients = dict(risk0=np.r_[lead, ratio[0], empty], risk1=np.r_[lead, empty, ratio[1]], rd=np.r_[lead, -ratio[0], ratio[1]])
    block = stacked[background_size:background_size+size, background_size:background_size+size]
    with np.errstate(invalid="ignore"):
        se = {name: float(np.sqrt(gradient@stacked@gradient)) for name, gradient in gradients.items()}
        se.update(beta=np.sqrt(np.diag(block)), **{name: linear_standard_errors(design, block) for name, design in curve_designs.items()})
    _, observed_risks = strategy_hazards(y, w, cells, horizon)
    return dict(beta=beta, rd=float(risks[1]-risks[0]), risks=risks, hazards=hazards, grace=grace,
        curves={name: design@beta for name, design in curve_designs.items()}, se=se,
        flags=numerical_flags(solver, beta), solutions=solver["distinct_terminal_groups"], criterion=solver["criterion"],
        overidentification=dict(statistic=float(problem.n*mean@weight@mean), df=contrast.shape[1]-size),
        information_eigenvalues=information, first_stage=dict(beta=first["beta"], boundary=first["boundary"],
        stationarity=first["stationarity"]), regression_start_available=regression is not None,
        background=dict(training_rows=background["training_rows"], coefficients=background["coefficients"]),
        covariance_condition=float(np.linalg.cond(covariance)), observed_risks=observed_risks,
        analysis_rows=len(y), post_rows=int(post.sum()))


# 6. Comparators

def _risk_and_gradient(hazards):
    hazards = np.asarray(hazards).reshape(2, -1)
    survival = np.cumprod(1-hazards, axis=1)
    derivative = np.empty_like(hazards)
    for z in (0, 1):
        for j in range(hazards.shape[1]):
            derivative[z, j] = np.prod(np.delete(1-hazards[z], j))
    return 1-survival[:, -1], derivative, 1-survival


def _cluster_variance(influence, ids):
    groups, names = pd.factorize(ids, sort=False)
    count = len(names)
    totals = np.bincount(groups, weights=influence, minlength=count)
    return float((totals@totals)*count/(count-1)), count


def weighted_comparator(rows, strategy_column, horizon, flexible=True):
    """Weighted comparator with patient-clustered standard errors.

    flexible=True takes the weighted hazard in every strategy-month and flexible=False fits month indicators plus one
    strategy coefficient. Weights in sw must be positive and are treated as fixed.
    """
    z = rows[strategy_column].to_numpy(dtype=int)
    t = rows["t"].to_numpy(dtype=int)
    y = rows["Y"].to_numpy(dtype=float)
    w = rows["sw"].to_numpy(dtype=float)
    assert np.isin(z, [0, 1]).all() and np.isin(y, [0, 1]).all() and ((t >= 1) & (t <= horizon)).all()
    assert np.isfinite(w).all() and (w > 0).all()
    cells = z*horizon+t-1
    den = np.bincount(cells, weights=w, minlength=2*horizon)
    num = np.bincount(cells, weights=w*y, minlength=2*horizon)
    if (den == 0).any():
        raise ValueError(f"Empty strategy-month risk set: {np.flatnonzero(den == 0).tolist()}")
    observed = num/den
    cell_z, cell_t = np.repeat([0, 1], horizon), np.tile(np.arange(horizon), 2)
    if flexible:
        h = observed
    else:
        # month indicators plus one strategy coefficient, fitted to the cell hazards
        design = np.column_stack([np.ones(2*horizon), cell_z, np.eye(horizon)[cell_t, 1:]])
        fit = sm.GLM(observed, design, family=sm.families.Binomial(), freq_weights=den).fit(maxiter=100, tol=1e-10)
        if not fit.converged:
            raise RuntimeError("Constant-effect comparator failed to converge")
        h = fit.predict(design)
    risks, grad_h, cumulative = _risk_and_gradient(h)
    grad_rd = grad_h.copy()
    grad_rd[0] *= -1
    gradients = [grad_rd.ravel()]
    for strategy in (0, 1):
        gradient = np.zeros(2*horizon)
        gradient[strategy*horizon:(strategy+1)*horizon] = grad_h[strategy]
        gradients.append(gradient)
    ses = []
    for gradient in gradients:
        if flexible:
            influence = gradient[cells]*w*(y-h[cells])/den[cells]
        else:
            info = design.T@((den*h*(1-h))[:, None]*design)
            direction = np.linalg.solve(info, design.T@(gradient*h*(1-h)))
            influence = w*(y-h[cells])*(design@direction)[cells]
        variance, clusters = _cluster_variance(influence, rows["id"].to_numpy())
        ses.append(np.sqrt(max(variance, 0)))
    summary = dict(risk0=float(risks[0]), risk1=float(risks[1]), rd=float(risks[1]-risks[0]), se=float(ses[0]),
        risk0_se=float(ses[1]), risk1_se=float(ses[2]), n_rows=len(rows), n_clusters=clusters, zero_event_cells=int((num == 0).sum()))
    curves = pd.DataFrame(dict(strategy=cell_z, month=cell_t+1, hazard=h, cumulative_risk=cumulative.ravel(), weighted_events=num, weight_sum=den))
    return summary, curves
