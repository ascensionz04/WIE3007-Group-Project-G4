# Data Dictionary — Synthetic Malaysian SME Loan Applications

**Course:** WIE3007 Data Mining (2026/2027 Semester 1)  
**Contributor:** Member 2 — Tham Wing Shan  
**Dataset:** `data/raw/sme_loan_applications_synthetic.csv`  
**Processed dataset (for modelling):** `data/processed/dataset.csv`: the 20 raw columns plus 8 LLM/SLM and engineered features, documented in [Processed dataset](#processed-dataset-llmslm-and-engineered-features-member-3) below.  

**Unit of observation:** One fictitious Malaysian SME loan application.  
**Dataset size:** 1,500 records × 20 columns.  
**Prediction task:** Predict a *simulated* default within 12 months of the application.  
**Currency:** MYR (Malaysian ringgit).

> **Synthetic data only.** All businesses, amounts, narratives, review dates and outcomes are invented. The simulated default rate is **not** an observed rate for Malaysian SMEs. Do not use this dataset for real credit decisions.

## Field definitions

| Field name | Type | Description | Role |
|---|---|---|---|
| `application_id` | String | Unique fictitious identifier, `SME000001` through `SME001500`. | Identifier: exclude from model features |
| `application_date` | Date (`YYYY-MM-DD`) | Simulated loan application date, from 2024-07-01 through 2025-07-31. This is the prediction cut-off date. | Context; handle with care if modelled |
| `industry` | Categorical string | SME's operating sector, such as Retail, Logistics, or Manufacturing. | Predictor |
| `state` | Categorical string | Fictional location of the SME in Malaysia (13 represented locations). | Predictor |
| `years_in_business` | Integer | Years of business operation at the application date (1–30). | Predictor |
| `employee_count` | Integer | Employees at the application date (2–180). | Predictor |
| `annual_revenue_myr` | Float (MYR) | Estimated **gross annual sales revenue** at the application date. | Predictor |
| `profit_margin_pct` | Float (%) | Estimated business profit margin in percentage points; may be negative. | Predictor |
| `monthly_net_cash_flow_myr` | Float (MYR) | Estimated average monthly net business cash flow before the loan; may be negative. | Predictor |
| `existing_monthly_debt_payment_myr` | Float (MYR) | Monthly payments on existing debt, measured before this loan. | Predictor |
| `debt_to_revenue_ratio` | Float (0–1 range here) | **Existing monthly debt payments ÷ (`annual_revenue_myr` / 12)**, rounded to three decimal places. **This is *not* the conventional debt service coverage ratio (DSCR)**, whose denominator ordinarily uses cash flow available for debt service. Renamed from the previously ambiguous `debt_service_ratio`. | Predictor |
| `credit_score` | Integer | Fictitious creditworthiness score (360–850), measured before application. | Predictor |
| `late_payments_12m` | Integer | Count of late debt payments **in the 12 months preceding** application (0–9). | Predictor |
| `requested_loan_myr` | Float (MYR) | Amount of the new business loan requested. | Predictor |
| `loan_term_months` | Integer / discrete | Requested term: 12, 24, 36, 48 or 60 months. | Predictor |
| `collateral_available` | Categorical string | Whether the applicant indicates collateral is available (`Yes` / `No`). | Predictor |
| `loan_purpose` | Categorical string | Working Capital, Business Expansion, Equipment Purchase, Inventory Purchase, Digital Transformation, Marketing or Debt Refinancing. | Predictor |
| `owner_statement` | Free text | **Pre-application** SME owner narrative about operations, finances and the proposed use of funds. GenAI-authored language variants are selected and combined using only input attributes; no outcome label is consulted. | Text input for Member 3's LLM/SLM features |
| `customer_feedback` | Free text | **Historical, pre-application** synthetic customer-review summary. Every text contains an explicit fictional review date **7–90 days before** its row's `application_date`; no review after the application or after default is included. GenAI-authored review variants are combined using pre-application signals only. | Text input for Member 3's LLM/SLM features |
| `default_within_12m` | Binary integer | **TARGET:** `1` = generated default within 12 months after application; `0` = generated non-default. Not a real observed outcome. | Target; **never use as predictor or in LLM prompts** |

## GenAI-assisted simulation: provenance and method

**AI tool:** OpenAI ChatGPT (LLM). **Data assembly:** deterministic Python processing; the original numeric records were created with a seeded synthetic simulator (`20261119`).

1. **Numeric generation:** ChatGPT assisted with the scenario, column design, synthetic finance relationships and generator code. The simulator procedurally sampled fictitious borrower attributes and the binary target, rather than copying any real borrower dataset.
2. **LLM-authored language:** In response to an instruction to *draft realistic, varied Malaysian SME owner narratives and customer-review excerpts across industries and business conditions, without referring to a future loan outcome*, ChatGPT authored the narrative-language banks. These appear in `scripts/revise_member2_dataset.py` (`SECTOR_CONTEXT`, `OWNER_FINANCIAL`, `LOAN_PURPOSE`, `CUSTOMER_FEEDBACK` and `EXTRA_CONTEXT`).
3. **Record-level text assembly:** The script deterministically selects and combines LLM-authored passages using each record's **pre-application** industry, financing purpose and financial characteristics. A fixed seed generates distinct phrasings and a fictitious feedback date. **An LLM API was not called once for each of the 1,500 records.** This is a *hybrid LLM-written-content + procedural row-level assembly* method, not 1,500 independent LLM completions.
4. **Target independence:** The revision script does **not** read `default_within_12m` while writing either text field; its labels and numeric attributes are preserved from the original dataset. Both texts reflect only information available at or before the application cut-off.

**Example LLM-authored owner narrative fragment:** “Several invoices took longer to settle, making expense timing more important this quarter.”  
**Example LLM-authored customer-review fragment:** “Several reviewers praise the staff but want more accurate delivery estimates.”

## Reproducibility

To reproduce the final dataset used in this project, run the scripts below from the repository root in the following order:

1. `python scripts/generate_sme_dataset.py`
2. `python scripts/revise_member2_dataset.py`

The first script generates the original seeded synthetic SME dataset.
The second script revises the two text fields and renames
`debt_service_ratio` to `debt_to_revenue_ratio` without changing the
financial values, labels or row order.

After running both scripts, the resulting CSV matches
`data/raw/sme_loan_applications_synthetic.csv`.

## Pre-application timing and leakage controls

The **prediction time is `application_date`**. The following are known no later than that date: financial indicators, past repayment history, loan request information, the loan-owner statement, and earlier customer feedback. `customer_feedback` records show a fictional date 7–90 days before `application_date` inside the text itself (for example, `Customer review summary recorded 2025-05-20: ...`). These dates and review contents are fabricated for the exercise; they are not actual review records.

There are **no post-loan repayment events, future customer reviews, realised default information or target-dependent text** in the features. The row's `default_within_12m` is generated separately and is never allowed as a feature. Since simulated text and simulated outcome may share underlying pre-application risk drivers, unusually high model performance should be interpreted cautiously: it is **not** evidence of real-world lending performance.

**Avoid additional modelling leakage:** Split train/test before fitting scalers, text vectorisers, encoders, imputers, or feature-selection steps; do not include `application_id` or `default_within_12m` among inputs; do not put the target into LLM sentiment/risk-category prompts. Beware of evaluating models on duplicates of training records.

## Revision responding to GitHub peer review

| Feedback | Change |
|---|---|
| Text was overly template-based | Replaced both text fields with larger LLM-authored language banks and more varied record-specific assembly. The documentation clearly states that texts were **not** 1,500 independent API calls. |
| `debt_service_ratio` used a gross-revenue denominator | Renamed it to **`debt_to_revenue_ratio`**; kept the numerical values and explained the formula. |
| `customer_feedback` timing was unclear | Each review now includes an explicit artificial date **7–90 days before the application**, with timing and no-post-outcome policy stated here. |

**Schema notice for team members:** This revision changes one header from `debt_service_ratio` to `debt_to_revenue_ratio`. Update any notebook or pipeline that uses the old name. The dataset still has **20 columns**, and the numeric values, application IDs, dates and binary target outcomes are unchanged.

## Handoff and limitations

- **Member 1:** Use `default_within_12m` as the classification target, `debt_to_revenue_ratio` as the corrected numeric feature, and one shared train/test split for all models.
- **Member 3:** Apply LLM/SLM sentiment, risk or segmentation extraction to `owner_statement` and `customer_feedback` **without revealing default labels**; store engineered features outside the raw CSV. *(Done: see [Processed dataset](#processed-dataset-llmslm-and-engineered-features-member-3).)*
- **Member 4:** EDA and interpretation should explicitly describe all observed relationships as **simulated**.
- **Member 2:** Logistic Regression is a later milestone; the current submission focuses on dataset simulation and documentation.

**Limitations:** This is synthetic, simplified text and financial data. The generated textual patterns and outcome relationships reflect modelling assumptions, not real-world evidence. Variables may share synthetic causes and the class balance may be easier to model than a real loan portfolio. Disclose all GenAI assistance in the final report.

## Processed dataset: LLM/SLM and engineered features (Member 3)

**Contributor:** Member 3 — Tan Wei Ren  
**Dataset:** `data/processed/dataset.csv`, produced by `notebooks/feature_engineering.ipynb`  
**Dataset size:** 1,500 records × 28 columns: the 20 raw columns above, **unchanged and in the same order**, followed by the 8 new features below and then the target `default_within_12m` as the last column.  
**Row order:** identical to the raw file, so `src.data_utils.split_data()` selects exactly the same 1,200 training and 300 test applications (checked in the notebook).

### New fields

| Field name | Type | Description | Values | Role |
|---|---|---|---|---|
| `owner_sentiment` | Float | FinBERT sentiment of the cleaned `owner_statement`: P(positive) − P(negative). | −0.95 to +0.94 | Predictor (continuous; scale for LR/MLP) |
| `feedback_sentiment` | Float | FinBERT sentiment of the `customer_feedback` review text, with the `Customer review summary recorded YYYY-MM-DD:` prefix removed. Same formula. | −0.96 to +0.94 | Predictor (continuous; scale for LR/MLP) |
| `owner_risk` | Integer, ordinal | Financial risk the LLM reads in the `owner_statement`. | 0 = Low, 1 = Medium, 2 = High | Predictor (ordinal: keep as 0/1/2) |
| `feedback_risk` | Integer, ordinal | Financial or operational risk the LLM reads in the customer review text. | 0 = Low, 1 = Medium, 2 = High | Predictor (ordinal: keep as 0/1/2) |
| `llm_segment` | Categorical string | Needs-based customer segment assigned by the LLM from the business profile and owner statement. | `Emerging` (111), `Growth-focused` (594), `Operations-focused` (743), `Debt-restructuring` (52) | Predictor (nominal: **one-hot encode** in the model pipeline) |
| `cash_flow_to_debt` | Float | `monthly_net_cash_flow_myr` ÷ `existing_monthly_debt_payment_myr`, rounded to 4 decimals. A rough debt-service-coverage measure. The denominator is at least MYR 176, so it is always defined. | −1.02 to 27.73 (long right tail) | Predictor (continuous; signed log helps LR/MLP) |
| `negative_cash_flow` | Binary integer | `1` if `monthly_net_cash_flow_myr` < 0, else `0`. | 0 / 1 (118 flagged) | Predictor |
| `loss_making` | Binary integer | `1` if `profit_margin_pct` < 0, else `0`. | 0 / 1 (101 flagged) | Predictor |

**Using the file in a model notebook:** keep dropping `application_id`, `application_date`, `owner_statement` and `customer_feedback` as before, and add `llm_segment` to the categorical columns that are one-hot encoded. All other new columns are already numeric.

### How the features were produced

| Feature(s) | Model / method | Settings |
|---|---|---|
| `owner_sentiment`, `feedback_sentiment` | **FinBERT** (`ProsusAI/finbert`, Hugging Face), a small language model (BERT-base, ~110M parameters) fine-tuned for financial sentiment. Run locally with `transformers` on CPU. | Inference only, no sampling: the same text always gives the same scores. Probabilities rounded to 4 decimals. |
| `owner_risk`, `feedback_risk` | **Qwen2.5 7B Instruct** (`qwen2.5:7b`, Ollama digest `845dbda0ea48`), an open-weight LLM run locally with Ollama 0.40.25. Credit-analyst system prompt defining Low / Medium / High. | Temperature 0, seed 42; answer forced to a JSON schema allowing only the three labels plus a short reason. Prompt ID `628b8f57`. |
| `llm_segment` | Same LLM, relationship-manager system prompt defining the four segments. Input: industry, years in business, employees, annual revenue, loan amount, term and purpose, and the cleaned owner statement. | Temperature 0, seed 42; JSON schema allowing only the four segments plus a short reason. Prompt ID `924f3383`. |
| `cash_flow_to_debt`, `negative_cash_flow`, `loss_making` | Plain arithmetic on raw columns, as recommended by the EDA (`notebooks/eda.ipynb`, Section 9). | None. |

The full prompts are in Sections 5 and 6 of the notebook. Each prompt ID is a hash of the prompt and schema, so it changes if a prompt is edited.

**Text cleaning and deduplication.** Both text fields were Unicode- and whitespace-normalised (no changes were needed), and the review date was split off `customer_feedback`. Identical texts were then scored once: 1,382 unique owner statements and 181 unique review texts (1,563 in total) instead of 3,000. For segmentation, every profile is unique, so there are 1,500 prompts.

### Cache files (`data/processed/llm_cache/`)

Language-model outputs are cached so the notebook reruns in seconds without `torch`, `transformers` or Ollama. Each row is keyed by `text_id`, the first 12 hex characters of the SHA-1 hash of the exact text sent to the model.

| File | Rows | Columns |
|---|---|---|
| `finbert_sentiment.csv` | 1,563 | `field`, `text_id`, `text`, `p_positive`, `p_negative`, `p_neutral`, `model` |
| `llm_risk_category.csv` | 1,563 | `field`, `text_id`, `text`, `risk_category`, `reason`, `model`, `prompt_id` |
| `llm_customer_segment.csv` | 1,500 | `text_id`, `text` (full profile prompt), `segment`, `reason`, `model`, `prompt_id` |

The `reason` columns hold the LLM's one-line explanation. They are kept for checking and reporting only and are **not** model inputs. `.gitattributes` keeps these files' line endings as LF on every OS, because the segment prompts contain line breaks inside CSV fields.

### Leakage controls

- **The target is never shown to a language model.** Prompts contain only the text (sentiment, risk) or the business profile and text (segment). The segment prompt also leaves out credit score, repayment history, profit margin, cash flow and debt, so the segments describe the customer rather than repeat the credit assessment.
- **Every feature is computed one row at a time with nothing fitted on the data.** No scaler, encoder, imputer or clustering model has seen the test rows; the ordinal and binary encodings are fixed rules. Scaling and one-hot encoding belong inside each model's pipeline, fitted after `split_data()`.
- **All reviews predate their application** by 7–90 days (re-checked in the notebook).
- **Signal checks use only the 1,200 training applications.**

### Limitations

- **The text features overlap with the numeric features.** The synthetic text was assembled from the same pre-application financial values, so the text features correlate with `credit_score` and `profit_margin_pct` (Spearman up to |0.66| for the risk category). Strong performance on their own does not mean they add information on top of the numeric columns; that has to be tested on the shared test set.
- **LLM labels are not perfectly consistent.** Owner statements that share the same financial-condition sentence get the same risk category 82% of the time. Disagreements are always between neighbouring categories, never Low vs. High.
- **LLM reasons are occasionally inaccurate.** For example, one reason mentions "delayed payments" that the review text does not contain.
- **FinBERT was trained on financial news.** It labels much mild customer praise as neutral, so the continuous score is more informative than the label.
- **Segment default rates differ (21–40%) but not significantly** (chi-square p = 0.16). Segments are mainly for business insight.
