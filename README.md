# Duration-conscious target trial emulation

Code for the simulation study and the applied example in the manuscript on duration-conscious target trial emulation (DC-TTE) with a grace period.

## Files

- `programs/duration_snmm.py` holds the DC-TTE estimator and the two weighted comparators.
- `programs/simulation_study.py` holds the simulation study, from the simulated trials to the tables and figures.
- `programs/applied_example.py` holds the applied example, which compares glucagon-like peptide-1 (GLP-1) receptor agonists with sodium-glucose cotransporter-2 (SGLT-2) inhibitors after metformin among adults with type 2 diabetes and opioid use disorder.

## Requirements

Tested with Python 3.13.16, NumPy 2.3.4, pandas 2.3.3, SciPy 1.16.3, statsmodels 0.14.6, joblib 1.5.3, and Matplotlib 3.10.7.

```
pip install numpy pandas scipy statsmodels joblib matplotlib
```

Under other library versions the bounded searches of the structural model can end at slightly different points.

## Simulation study

No external data are needed for the simulation. Run the commands from the `programs` folder.

```
python simulation_study.py --stage smoke --output OUT
python simulation_study.py --stage full --output OUT
python simulation_study.py --stage exhibits --output OUT
```

`smoke` fits the first 20 datasets of each of the 14 scenarios, and `full` fits all 8,500 datasets. The full run took about two days with 12 workers on a 32-core computer. A stopped run can be restarted with the same command, and it skips the datasets already saved in `OUT/records`. `exhibits` rebuilds the tables and figures in `OUT/exhibits` from the saved records.

## Applied example

The applied example needs a person-month panel built from restricted claims data, which is not included here. The panel is read from `raw data/derived/glp1_oud_analytic_acute_any.csv.gz` under the repository root, and the required columns are listed in `PANEL_COLUMNS` in `applied_example.py`.

```
python applied_example.py --stage fit --output OUT
python applied_example.py --stage bootstrap --replicates 1000 --output OUT
python applied_example.py --stage summary --output OUT
```

`fit` estimates DC-TTE and both comparators in the full cohort, `bootstrap` resamples patients and can be restarted, and `summary` reports the bootstrap results next to the model-based standard errors. The output folder holds aggregate results only.
