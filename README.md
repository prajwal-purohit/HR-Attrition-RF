# Attrition Studio

**A Streamlit dashboard for employee attrition prediction, built around the original trained Random Forest classifier.**

Attrition Studio demonstrates end-to-end machine-learning inference: data validation, saved preprocessing, prediction, class scores, holdout evaluation and model documentation. It preserves the two supplied model artifacts without retraining or changing their parameters.

## Features

- Responsive dark dashboard with an interactive, four-tab form for all 30 input features.
- Prediction of the original target classes: **No** (0) and **Yes** (1).
- Raw model scores from `predict_proba` for both classes.
- Model performance page with live holdout metrics, confusion matrix, dataset snapshot and global feature importance.
- Explicit input validation, tenure consistency checks and model-version diagnostics.
- Automated inference and Streamlit interaction tests.

> **Educational / portfolio demonstration only.** Individual employment decisions must not be based on this model. The classifier uses sensitive attributes, has low recall for actual attrition, and has not undergone external validation, fairness assessment or calibration.

## Project structure

```
AttritionStudio/
├── app.py                          # Streamlit UI and navigation
├── requirements.txt                # Tested Python dependencies
├── .streamlit/
│   └── config.toml                 # Dark theme and server configuration
├── src/
│   ├── __init__.py
│   ├── model.py                    # Validation and inference
│   └── evaluation.py               # Holdout metrics
├── models/
│   ├── random_forest_model.pkl     # Original trained model (unchanged)
│   ├── preprocessor_tree.pkl      # Original fitted preprocessor (unchanged)
│   └── schema.json                 # Input contract and illustrational defaults
├── data/
│   └── HR.csv                      # Original dataset (unchanged)
├── notebooks/
│   └── DS6_RandomForest_Tree.ipynb # Original training notebook (unchanged)
├── tests/
│   ├── test_model.py
│   └── test_app.py
├── .gitignore
└── README.md
```

## Quick start (Windows / Anaconda)

Extract the ZIP, open **Anaconda Prompt**, and navigate into the extracted project directory (the folder containing `app.py`).

```bat
conda create -n attrition-studio python=3.12 -y
conda activate attrition-studio
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open **http://localhost:8501** in your browser if it does not open automatically.

For an existing Python 3.12 installation without Conda, use a new virtual environment:

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

macOS/Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Deploy to Streamlit Community Cloud

This ZIP is a deployment-ready project, not an already published URL.

1. Create a GitHub repository and push the **contents** of the extracted `AttritionStudio` directory. Keep `.streamlit/`, `src/`, `models/`, and `data/` intact.
2. Before publishing, ensure you have permission to share the supplied dataset and model. Do not upload personal employee records. The dashboard is intended for demonstration only.
3. Open [Streamlit Community Cloud](https://share.streamlit.io/) and sign in.
4. Create an app from your GitHub repository and select the branch containing these files.
5. Set the main file path to `app.py` and select Python 3.12 when configuring the app.
6. Deploy. The service installs `requirements.txt` and launches the dashboard.

No API keys, database, backend server, or separate JavaScript build are required.

## Model interface

```text
30 raw employee features
        ↓
Saved ColumnTransformer (one-hot encoding + scaling)
        ↓
34 transformed features
        ↓
RandomForestClassifier (100 trees, max_depth=5, gini)
        ↓
Original predicted class + two model scores
```

The input ranges and categorical options come from the supplied dataset. The original preprocessor has only a subset of categorical levels in its fitted encoder; unknown levels are ignored by that encoder. The app intentionally does not replace or refit it. The default profile combines representative dataset values and is not an observed employee record.

## Performance and artifact discrepancy

The dashboard recomputes the notebook's 80/20 holdout split using `random_state=42` and the **actual supplied pickles**, rather than hard-coding notebook metrics.

| Metric | Original notebook output | Recomputed saved artifacts |
| --- | ---: | ---: |
| Accuracy | 87.41% | 87.07% |
| Attrition recall | 7.69% | 5.13% |
| Actual attrition cases detected | 3 of 39 | 2 of 39 |
| Holdout records | 294 | 294 |

Recomputed confusion matrix: `[[254, 1], [37, 2]]` (rows actual No/Yes, columns predicted No/Yes). A classifier predicting No for everyone scores 86.73% on this split. The very low recall is why accuracy alone is misleading.

The artifacts were tested with the serialization-matched **scikit-learn 1.9.0**. The saved artifacts and notebook output differ even under this version; the exact cause cannot be established from the supplied files. The app reports the recomputed metrics and preserves the original notebook instead of altering or silently retraining the artifacts. The split is not independent external validation, and the notebook does not establish how the preprocessor was originally fitted.

## Verify the installation

From the project root after installing dependencies:

```bash
python -m unittest discover -s tests -v
```

Tests cover artifact compatibility, direct-pipeline prediction equivalence, feature schema, invalid inputs, holdout metrics, page navigation and form interaction.

## Original notebook

The original notebook is archived unchanged under `notebooks/`. It uses local relative paths and assumes that `HR.csv` and `preprocessor_tree.pkl` are present in its working directory. To rerun it, create a **separate sandbox** and copy the notebook, dataset, and preprocessing artifact into that directory. Do not run its final model-save cell over the bundled artifact unless you intentionally want to retrain it.

## Security and dependencies

- Tested with Python 3.12, Streamlit 1.69.0 and scikit-learn 1.9.0. The core numerical dependencies are pinned to tested versions.
- Pickle can execute code while loading. Only the trusted model/preprocessor files from the original project are loaded; the app provides no pickle upload feature.
- No entered profiles are persisted to files or a database; a submitted result is retained in the current Streamlit session.
- A version mismatch is surfaced in the UI. Prefer the exact pinned versions to reproduce the results.
- Monetary and distance inputs use the original dataset units; no conversions are assumed.

