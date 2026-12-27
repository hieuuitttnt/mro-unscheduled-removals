# Predicting unscheduled component removals

Predicts whether an aircraft component will be removed unexpectedly within the next 30 flight cycles (FC), using sensor readings and fault messages.

**Result on simulated test data:** 84.8% recall with 4.5 alerts per 100 component snapshots (target: at least 80% recall, no more than 5 alerts). The full analysis is in [REPORT.docx](REPORT.docx).

The dataset is fully simulated. These results do not describe any real fleet.

## Quick start

You need Python 3.12 or later. Run the commands from the project folder.

**Linux or macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest
```

**Windows (PowerShell)**

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest
```

The last command should print `4 passed`.

On Ubuntu or Debian, if creating `.venv` fails, run `sudo apt install python3-venv` and try again. On macOS, if LightGBM or XGBoost reports a missing `libomp`, run `brew install libomp`.

## Run the analysis

Repeat every experiment and rebuild the report:

```bash
python run_all.py
```

This took about 6.5 minutes on a 20-thread Linux laptop with 15 GB of memory. Printed results, figures and per-split data are saved in `out/`.

To run one part only:

| Command | What it does |
| --- | --- |
| `python eda.py` | Explores the data and draws the lead-up chart |
| `python experiments.py balance` | Compares five ways to handle class imbalance |
| `python experiments.py features` | Compares feature groups |
| `python experiments.py models` | Compares models and simple rules |
| `python compare.py run 0 1 2 3 4 5`, then `python compare.py report` | Compares the finalists on six aircraft splits, including lost sensor data |
| `python final.py run 0 1 2 3 4 5`, then `python final.py report` | Tests alert thresholds and shows results by component |
| `python explain.py` | Explains one example of each outcome (run `final.py` first) |
| `python make_report.py` | Rebuilds `REPORT.docx` from the results in `out/` |

`make_report.py` reads its result tables and charts from `out/`. Numbers inside sentences are typed, so check them if you change the data or models.

## How it works

1. **Clean** (`prep.py`): remove duplicates, error codes and spikes, and convert Fahrenheit to Celsius.
2. **Split** (`prep.py`): separate training, validation and test data by time, aircraft and serial number, so no component appears in two sets.
3. **Build features** (`prep.py`): 27 features from sensor level, shift from the unit's own baseline, trend, noise, difference from the sister unit, and fault history.
4. **Train** (`final.py`): logistic regression on the natural class balance, with XGBoost as the challenger.
5. **Set the threshold** (`final.py`): chosen on validation data for 4 alerts per 100 snapshots, then applied unchanged to test data.

## Files

```text
data/             Simulated dataset and its description
out/              Saved results and figures
prep.py           Cleaning, splitting and features
eda.py            Data exploration
experiments.py    Balancing, feature and model experiments
compare.py        Comparison of the finalists
final.py          Alert threshold and results by component
explain.py        Example predictions with reasons
make_report.py    Builds REPORT.docx
run_all.py        Runs everything in order
test_prep.py      Tests for cleaning, leakage, splitting and explanations
```

## Data licence

The dataset in `data/` is licensed under CC BY 4.0. See [data/README.md](data/README.md) for its columns and known problems.
