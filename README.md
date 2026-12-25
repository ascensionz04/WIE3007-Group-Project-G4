# WIE3007 Data Mining Group Project (Group 4)

AI-enhanced data mining on a simulated financial/business dataset: GenAI dataset simulation, LLM-based feature extraction, and predictive modelling (Decision Tree baseline + 4 models).

## Members and Roles
| Member | Name | Role | Model(s) |
|---|---|---|---|
| Member 1 | Yap Yu Hang | Repo lead, shared pipeline, model comparison | Decision Tree (baseline), XGBoost |
| Member 2 | Tham Wing Shan | GenAI dataset simulation, data dictionary | Logistic Regression |
| Member 3 | Tan Wei Ren | LLM/SLM feature extraction, preprocessing | Random Forest |
| Member 4 | Chiam Huai Ren | EDA, feature importance interpretation | Neural Network (MLP) |

## Repository Structure
```
data/raw/                   simulated dataset: 1,500 SME loan applications, 20 columns
data/processed/             dataset.csv: raw columns + 8 engineered features (28 columns)
data/processed/llm_cache/   saved FinBERT and LLM outputs, so notebooks run without the models
docs/                       data dictionary
scripts/                    the two scripts that generate the dataset
notebooks/
  main.ipynb                project summary, model comparison and business insights
  eda.ipynb                 exploratory data analysis
  feature_engineering.ipynb LLM/SLM and cash-flow features, writes data/processed/dataset.csv
  shap_interpretation.ipynb SHAP feature importance and LLM interpretation
notebooks/figures/          saved EDA and SHAP figures
models/                     one notebook per model
models/results/             test metrics of each tuned model, read by main.ipynb
models/results/raw/         earlier metrics on the raw columns only
src/                        shared code: data loading, split, evaluation
requirements.txt            pinned library versions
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

## Regenerating the Dataset
The dataset is already in `data/raw/`, so this step is optional. The two scripts rebuild it with a fixed seed. Run both, in this order:

```bash
python scripts/generate_sme_dataset.py
python scripts/revise_member2_dataset.py
```

The first script overwrites the CSV with an earlier version of the text and column names, and the second turns it into the final dataset. On macOS or Linux, git may then show the CSV as modified because of line endings only; `git restore data/raw/` clears this.

## Running the Notebooks
Start with `notebooks/main.ipynb` for the overall results. To reproduce everything, run the notebooks one at a time in this order:

1. `notebooks/feature_engineering.ipynb`
2. `notebooks/eda.ipynb`
3. the five notebooks in `models/`
4. `notebooks/shap_interpretation.ipynb`
5. `notebooks/main.ipynb`

The saved results were produced on Windows. Tuned results, especially XGBoost, may differ slightly on other operating systems. `shap_interpretation.ipynb` stops if the saved XGBoost metrics do not match the model it rebuilds; `git restore models/results/` brings back the saved metrics.

## Workflow Rules
1. Never commit directly to `main`. Create your own branch: `feature/<name>-<task>` (e.g. `feature/ali-random-forest`).
2. Make small, frequent commits with clear messages (e.g. `Add Random Forest grid search`). Minimum 6 commits per member (Weeks 5–13).
3. Open a pull request into `main`; at least one other member must review before merging.
4. Every model must use `src.data_utils.split_data()` and `src.evaluation.evaluate_classifier()` so results are comparable.
5. Re-running `notebooks/eda.ipynb` rewrites the 13 report figures in `notebooks/figures/eda/`. On another machine (different fonts or Python version) they can come out a few pixels different and show as modified in git. Don't commit them unless the figures actually changed: `git restore notebooks/figures/eda/`.
