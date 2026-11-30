# AGENTS.md

Guidance for AI agents contributing to this repository. Read this fully before changing anything. When in doubt, make the smaller change and keep the structure as it is.

## Project

Early prediction of sepsis from hourly ICU data, on the PhysioNet/CinC Challenge 2019 dataset. This is a group project for Introduction to Machine Learning (EE418) at International University of Sarajevo, Fall 2026. The code will be presented and defended by students, so it must stay **simple, readable and easy to explain**.

The project asks two questions, and every contribution should serve them:

1. Can we predict sepsis up to 6 hours before onset from routine hourly ICU data?
2. Can that score be trusted? Is the model reading the patient's physiology or just which tests clinicians ordered, and does it generalize to a different hospital?

The full methodology lives in `README.md`. Treat it as the source of truth for what is planned, and keep it in sync with the code.

## Current status

Done: data download, loading, patient-level split, reporting, EDA notebook.
Not done: causal feature engineering, baselines and models, the patient-vs-doctor experiment, cross-hospital evaluation, final report.

Do not build later stages unprompted. Implement only what was asked.

## Project structure

```
.
├── main.py                  # entry point: a short, readable sequence of function calls
├── physionet_sepsis/
│   ├── __init__.py          # empty, marks the directory as a package
│   ├── load.py              # I/O: download, read and merge .psv files, save parquet
│   ├── preprocess.py        # transformations: patient-level stratified split
│   └── report.py            # printing summaries and diagnostics only
├── 01_eda.ipynb             # exploratory analysis on the training split only
├── requirements.txt
├── README.md
├── AGENTS.md
├── data/                    # raw .psv files (git-ignored)
└── processed/               # parquet outputs (git-ignored)
```

Planned: `physionet_sepsis/features.py` (causal per-patient features), then modeling and evaluation modules.

Always run things from the project root. `data/` and `processed/` are relative paths, and the package and notebook assume that working directory.

### What each module owns

- **`load.py`** owns everything that touches disk or network: listing and downloading files, reading `.psv` files, writing parquet. Constants: `BUCKET`, `PREFIX`, `SET_NAMES`, `DATA_DIR`, `OUT_DIR`.
- **`preprocess.py`** owns transformations that turn one DataFrame into another. Constants: `RANDOM_STATE`, `TEST_SIZE`.
- **`report.py`** owns printing. Report functions read DataFrames and print, and they never modify or return data. Constant: `META_COLS`.

A function goes in the module that matches what it does, not where it happens to be convenient. If something does not fit any module, say so and propose a new one with a specific name instead of dropping it into a catch-all.

## Architecture principles

**`main.py` is an abstracted API.** It should read like a table of contents for the pipeline: explicit imports of individual functions from the package's modules and one call per step, with no logic, no loops, no pandas operations, no paths, and no constants. Target shape:

```python
from physionet_sepsis.load import load_data, save
from physionet_sepsis.preprocess import split
from physionet_sepsis.report import report_missingness, summarize_all


def main() -> None:
    data = load_data()
    train, test = split(data)
    summarize_all(data, train, test)
    report_missingness(data)
    save(data, train, test)


if __name__ == "__main__":
    main()
```

If a change makes `main.py` longer than a handful of lines or harder to read at a glance, the logic belongs in the package behind a well-named function.

**Imports are explicit and come from the module that defines the function**, for example `from physionet_sepsis.load import load_data`. Do not add re-exports or an `__all__` to `__init__.py`, which stays empty. Helpers prefixed with an underscore are private to their module and are never imported elsewhere.

**Data flows as DataFrames.** Steps take a DataFrame (or DataFrames) in and return DataFrames out. Avoid hidden global state, singletons, and functions that depend on call order through side effects.

**Modules do not import each other.** Today only `main.py` and notebooks import from the modules. This keeps the dependency graph free of cycles. If two modules need the same constant or helper, stop and flag it rather than creating a cross-import or a `utils.py`.

**Do not create grab-bag modules** such as `utils.py`, `helpers.py`, `common.py` or `misc.py`. Name modules for what they contain.

**Do not name a module `io.py`**, `types.py`, `copy.py` or anything else that shadows the standard library.

## Code style

Match the existing files. The style below is taken directly from them.

**Type hints**
- Every function signature gets full hints for parameters and return type, including `-> None`. Use builtin generics: `list[tuple[str, str]]`, `tuple[pd.DataFrame, pd.DataFrame]`, not `typing.List`.
- Do not annotate local variables when the type is obvious from the right-hand side or from an already-annotated function. `df = pd.read_csv(fp, sep="|")` and `files = _list_files()` need no annotation.
- Do annotate locals when the type is not inferable, such as empty containers: `frames: list[pd.DataFrame] = []`.
- No hints on inner values just to be uniform. Hints exist to help the reader.

**Docstrings**
- Every function has a docstring. One short line for simple functions: `"""Print the most-missing columns."""`.
- For functions with non-obvious returns or invariants, a one-line summary, a blank line, then a short explanation (see `split` and `_load_one`). Plain prose, no heavy Sphinx or Google formatting.

**Imports**
- Explicit imports only. Never `from x import *`.
- Three groups separated by blank lines: standard library, third-party, local. Alphabetical within a group.
- No unused imports. Remove an import when you remove its last use.

**Naming and constants**
- `snake_case` for functions and variables, `UPPER_CASE` for module-level constants.
- Leading underscore for helpers that are internal to a module (`_list_files`, `_download`, `_load_one`).
- Repeated literals become constants (`DATA_DIR` instead of `"data"` three times).
- In a block of consecutive constants, align the `=` signs. A single constant gets a single space.

**General**
- Prefer f-strings. Reporting is plain `print` with fixed-width formatting; do not add `logging` or a logging framework.
- Use `assert` with a descriptive message for invariants that must never break, such as patient-disjoint splits.
- Keep functions small and single-purpose. Prefer plain functions over classes unless state genuinely needs to be held.
- Avoid redundant work (for example, casting a DataFrame to a dtype it already has).
- Keep the style plain. No clever one-liners that need a comment to decode.

## Data facts

- 40,336 patients (hospital A: 20,336, hospital B: 20,000), 1,552,210 hourly rows, 40 features plus the target. 2,932 septic patients (7.27%). Positive rows are 1.80%.
- One `.psv` file per patient, pipe-separated. After loading, three columns are added: `patient_id` (filename stem, for example `p000001`), `hospital` (`"A"` or `"B"`), and `hour` (0-based row order within the patient). These three are `META_COLS`, and everything else is a feature or the target.
- Everything numeric is `float32`. Do not upcast.
- Target: `SepsisLabel` (0/1), positive from 6 hours before clinical onset (Sepsis-3).
- Column groups: 8 vitals (HR, O2Sat, Temp, SBP, MAP, DBP, Resp, EtCO2), 26 labs, 6 demographic (Age, Gender, Unit1, Unit2, HospAdmTime, ICULOS). The full list is in the README and the EDA notebook.
- Many labs are over 90% missing. Missingness is informative, and this is central to the project.

## ML rules (non-negotiable)

These are the project's core design decisions. Violating one invalidates the results.

1. **Split by patient, never by row.** Hours from the same patient are nearly identical, and a row split leaks them across train and test. Use the stratified patient-level split, and patient-grouped K-fold (for example `GroupKFold` on `patient_id`) for cross-validation. Use `RANDOM_STATE = 42`.
2. **Causal features only.** A feature at hour *t* may use only hours up to *t* of the same patient, as a real-time system would. Every feature function must be testable: truncating a patient's future hours must not change any earlier feature. Group by `patient_id` and never look ahead (no centered rolling windows, no backward fill, no whole-stay statistics).
3. **Fit preprocessing on training data only.** Imputation and scaling statistics are computed on train and applied to test. The test set is never used to choose anything.
4. **Never touch the test set in exploration.** EDA and all decisions use the training split only.
5. **No accuracy.** With 1.8% positive rows, always predicting "no sepsis" gets 98.2%. Report AUROC, AUPRC, recall, precision, and false alarms per patient-day, plus the challenge utility score where relevant.
6. **Keep the three-way "patient vs doctor" comparison intact.** The key experiment trains the same model on measured values only (A), test-order information only (B, the "was it measured" flags and timing), and both (C). Feature code must keep these groups separable, so build value features and missingness features as distinct, clearly named groups.
7. **Evaluate across hospitals.** Train on A and test on B, and the reverse, and compare with the within-hospital score.

### Planned features (for reference)

Forward-fill of last observed values within the patient; rolling 6-hour mean, min, max and std of key vitals; 1-hour and 6-hour deltas; missingness features (measured this hour, hours since last measurement, number of measurements so far); SIRS score (also the rule-based baseline) and shock index (HR/SBP).

### Planned models

SIRS rule baseline, then Logistic Regression, Random Forest, XGBoost or LightGBM, all evaluated on the same patient-grouped folds, with SHAP for explanation. Start simple, and do not add a model or a tuning framework that was not requested.

## Notebooks

- Numbered by stage: `01_eda.ipynb`, then `02_...`, and so on.
- Import paths and constants from the package (`from physionet_sepsis.load import OUT_DIR`) instead of hard-coding them, so notebooks stay in step with the pipeline.
- Read from `processed/train.parquet` for exploration. Never load `test.parquet` in an exploratory notebook.
- Use `matplotlib` and `seaborn`, with markdown cells explaining what each section shows and why it matters for modeling.
- Keep logic that will be reused out of notebooks and move it into the package.

## Environment

- Python virtual environment at `.venv`, dependencies in `requirements.txt`. The notebook kernel is named `sepsis`.
- `pandas.to_parquet` needs `pyarrow` (or `fastparquet`). Keep it in `requirements.txt`.
- The raw data is downloaded automatically from PhysioNet's public S3 bucket on first run, without credentials (unsigned requests). `data/` and `processed/` are git-ignored. Never commit data, and never add a step that requires credentials.
- Loading uses `ProcessPoolExecutor`, so keep the `if __name__ == "__main__":` guard in `main.py`. Without it, worker processes break on macOS.
- Add a dependency only when it is clearly needed, and add it to `requirements.txt` in the same change.

## How to add a new pipeline step

1. Write the function in the module whose responsibility matches, with full type hints on the signature, a docstring, and DataFrames in and out. Private helpers get a leading underscore.
2. Import it explicitly in `main.py` from its module (`from physionet_sepsis.<module> import <function>`) and add one call in the position it belongs. No logic in `main.py`.
3. Update `README.md` (repository structure, status checklist, methodology) when the change affects any of them.
4. If the step produces features, add the causality check from rule 2.

A new stage that does not fit the existing modules, such as `features.py`, gets its own module in the package, named for its content.

## What not to do

- Do not restructure the project, rename modules, or move functions between files unless asked.
- Do not add frameworks, CLIs (`argparse`, `click`), config systems (YAML or Hydra), logging setups, class hierarchies, or experiment trackers unless asked.
- Do not add comments that only restate the code. Comment the why, not the what.
- Do not make unrelated cleanup edits in a change. Keep diffs small and focused on the task.
- Do not shuffle or split rows randomly, impute using statistics from the full dataset, or evaluate on the test set while developing.
- Do not report accuracy as a headline metric.
- Do not invent numbers. Any figure in the README or a report must come from running the code on this dataset.
- Do not silently change the project's scope or its two guiding questions.
