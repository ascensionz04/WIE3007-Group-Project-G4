# WIE3007 Data Mining Group Project (Group 4)

AI-enhanced data mining on a simulated financial/business dataset: GenAI dataset simulation, LLM-based feature extraction, and predictive modelling (Decision Tree baseline + 4 models).

## Members and Roles
| Member | Role | Model(s) |
|---|---|---|
| Member 1 | Repo lead, shared pipeline, model comparison | Decision Tree (baseline), XGBoost |
| Member 2 | GenAI dataset simulation, data dictionary | Logistic Regression |
| Member 3 | LLM/SLM feature extraction, preprocessing | Random Forest |
| Member 4 | EDA, feature importance interpretation | Neural Network (MLP) |

## Repository Structure
```
data/raw/          simulated dataset (Member 2)
data/processed/    feature-engineered dataset (Member 3)
notebooks/         main.ipynb (shared notebook)
src/               shared code: data loading, split, evaluation
models/            one notebook/script per model
```

## Setup
`requirements.txt` pins exact library versions, because some models (for example class-weighted forests) give different results on different scikit-learn versions. Install them in a virtual environment so everyone runs the same versions (Python 3.13 or 3.14):

```bash
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt     # Windows
.venv/bin/pip install -r requirements.txt         # macOS / Linux
```

Then select the `.venv` kernel for each notebook (VS Code: **Select Kernel → Python Environments → .venv**). The `.venv/` folder is already ignored by git.

`transformers` and `torch` make up most of the download. They are only needed to re-score the text in `notebooks/feature_engineering.ipynb`; every other notebook, and that one with its committed cache, runs without them.

## Workflow Rules
1. Never commit directly to `main`. Create your own branch: `feature/<name>-<task>` (e.g. `feature/ali-random-forest`).
2. Make small, frequent commits with clear messages (e.g. `Add Random Forest grid search`). Minimum 6 commits per member (Weeks 5–13).
3. Open a pull request into `main`; at least one other member must review before merging.
4. Every model must use `src.data_utils.split_data()` and `src.evaluation.evaluate_classifier()` so results are comparable.
5. Re-running `notebooks/eda.ipynb` rewrites the 13 report figures in `notebooks/figures/eda/`. On another machine (different fonts or Python version) they can come out a few pixels different and show as modified in git. Don't commit them unless the figures actually changed: `git restore notebooks/figures/eda/`.
