# Duration-conscious target trial emulation

Analysis code for *Estimating Duration-Varying Treatment Effects Within Target Trial Emulation via GMM Estimation of a Structural Model with Strategy-Based Instruments*.

The primary structural model uses one set of estimating equations across the grace period and subsequent follow-up. It uses a log-determinant penalty and bounds each structural coefficient between −4 and 4. The two comparison models fit weighted pooled logistic regressions with either a constant strategy coefficient or a strategy-by-month interaction.

- [duration_snmm.py](programs/duration_snmm.py) contains the shared weighting, duration, optimization and inference functions and the weighted comparators.
- [simulation_study.py](programs/simulation_study.py) generates the simulated trials, calculates the counterfactual risks and fits the models.
- [applied_example.py](programs/applied_example.py) analyzes the claims panel and resamples patients for the bootstrap.

## Setup

Run the commands from the repository root. The analyses used Python 3.13.16 with the following packages.

```sh
python -m pip install numpy==2.3.4 pandas==2.3.3 scipy==1.16.3 statsmodels==0.14.6 numba==0.63.1
```

Use separate output directories for the two studies. Both programs save completed fits, so repeating an interrupted command resumes the run. Use a fresh directory if you change the code or input data. The `--jobs` option limits the number of worker processes. Numerical optimizers can give slightly different results across systems.

## Simulation study

The simulation requires no external data. At baseline, 25,000 patients are followed for 12 months. To calculate the true risk difference for each dataset, the program assigns everyone to treatment for all three grace-period months in one simulated world and to no treatment in the other. Subsequent treatment depends on treatment in the last grace-period month and the patient's history. Each observed clone contributes while it follows its strategy during grace. After grace, stopping or restarting treatment does not censor the clone.

```sh
python programs/simulation_study.py --stage full --output results/simulation --jobs 4
```

The full run fits all three models in 8,500 datasets across 14 scenarios. It also fits the two structural model sensitivity analyses in eTable 5. The first calibrates the predicted number of events in treated grace-period months to the weighted event total in the same 1,000 baseline datasets. The second uses 1,000 additional datasets with more frequent first treatment after grace.

The program writes individual simulation results to `records/` and numerical tables and figure data to `exhibits/` within the output directory. Table 2 and eTable 5 give risk differences as proportions. Columns ending in `_pp` in `performance.csv` use percentage points. To rebuild the summaries from a completed run, use

```sh
python programs/simulation_study.py --stage exhibits --output results/simulation
```

## Applied example

The analysis compares initiation of a glucagon-like peptide-1 receptor agonist with initiation of a sodium-glucose cotransporter 2 inhibitor within six months of the first metformin fill. Follow-up begins at eligibility and lasts up to 18 months. The cohort includes 63,975 adults with type 2 diabetes and opioid use disorder.

The person-month claims panel is restricted and is excluded from this repository. Replace `path/to/panel.csv.gz` with its location. The required columns are listed in `PANEL_COLUMNS` in [applied_example.py](programs/applied_example.py).

```sh
python programs/applied_example.py --stage fit --panel path/to/panel.csv.gz --output results/applied
python programs/applied_example.py --stage bootstrap --panel path/to/panel.csv.gz --output results/applied --replicates 1000 --jobs 4
```

The full-cohort fit saves strategy-specific risks, risk differences, monthly estimates, on-treatment and washout curves, support counts and covariate balance. The bootstrap resamples patients with all their months and both clones together. It writes the percentile intervals and standard deviations to `bootstrap_summary.json` and reports risk differences per 1,000 patients in `bootstrap_rd_per_1000.csv`. To regenerate those summaries from the saved draws, use

```sh
python programs/applied_example.py --stage summary --output results/applied --replicates 1000
```
