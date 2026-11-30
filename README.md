# Customer churn: Aleta Gibson

DAPT 619 · Fall 2026 homework. Instructions: `class-material/HW_instructions.md` in the course repo.

## How to run

```bash
git clone https://github.com/gibsonal2-boop/dapt619-churn-gibson.git
cd dapt619-churn-gibson
conda create -n churn python=3.12
conda activate churn
pip install -r requirements.txt
pytest -v
python src/app.py
```

Expected: the tests in `tests/test_raw_data.py` that check for the problems below **fail** on the raw file (one per issue): `test_customer_id_unique`, `test_ages_are_plausible`, `test_monthly_charges_are_positive`, `test_total_charges_not_missing`, and `test_category_labels` for `contract_type` and `payment_method` — six failures in all. Every test in `tests/test_cleaning.py` passes. The app needs `models/churn_model.joblib`, which is committed; retrain with `python src/train.py` only if you want to reproduce it.

## 1. Data issues

| # | Problem | Rows affected | How you found it | What you did about it, and why |
|---|---|---|---|---|
| 1 | Exact duplicate rows — ten customers were exported twice | 20 extra rows (40 share a `customer_id`) | `test_customer_id_unique` fails | Dropped exact duplicates, keeping the first copy. The copies are identical in every column, so nothing is lost — but left in, they would be double-counted in every rate and leak between CV folds. |
| 2 | Age 0 used as a placeholder | 35 | `test_ages_are_plausible` fails; the age histogram jumps from 0 straight to 18 | Treated 0 as "age not recorded" and filled with the median adult age (49). These are otherwise normal customers, so dropping them would throw away 35 rows over one bad field. |
| 3 | Negative `monthly_charges` | 4 | `test_monthly_charges_are_positive` fails | Flipped the sign. For those rows `total_charges ≈ abs(monthly) × tenure`, so the magnitude is right and only the sign was mis-entered; a bill can't be negative. |
| 4 | Missing `total_charges` | 42 | `test_total_charges_not_missing` fails | Reconstructed as `monthly_charges × tenure_months` — that billing relationship holds to within a few percent everywhere else in the file (median ratio 1.00), and the models can't use missing values. |
| 5 | Inconsistent contract label `month-to-month` | 40 | `test_category_labels[contract_type]` fails | Mapped to the canonical `Month-to-month`, so it groups and one-hot encodes as a single category instead of a phantom fourth contract type. |
| 6 | Trailing space in `"Electronic check "` | 31 | `test_category_labels[payment_method]` fails | Stripped whitespace from every text column — same reasoning as #5. |
| 7 | `cancellation_reason` is filled in exactly when `churn = 1` | 877 (every churned customer) | A crosstab during exploration; `test_cancellation_reason_lines_up_with_churn` documents the pattern | Dropped the column before modeling. The reason is only written down **after** a customer cancels, so it leaks the target: a model trained on it looks perfect in CV and is useless on customers who haven't decided yet. |

There is no single right decision for some of these (e.g. imputing vs. dropping ages); the table gives the reasoning behind each call.

Final `pytest -v` output:

```
============================= test session starts ==============================
platform darwin -- Python 3.12.16, pytest-9.2.0, pluggy-1.7.0 -- /opt/anaconda3/envs/churn/bin/python
cachedir: .pytest_cache
rootdir: /Users/letag97/Documents/GitHub/dapt619-churn-gibson
configfile: pyproject.toml
plugins: anyio-4.16.0
collecting ... collected 19 items

tests/test_cleaning.py::test_duplicate_rows_removed PASSED               [  5%]
tests/test_cleaning.py::test_labels_are_canonical PASSED                 [ 10%]
tests/test_cleaning.py::test_placeholder_age_gets_median_adult_age PASSED [ 15%]
tests/test_cleaning.py::test_negative_monthly_charge_sign_flipped PASSED [ 21%]
tests/test_cleaning.py::test_missing_total_charges_reconstructed PASSED  [ 26%]
tests/test_cleaning.py::test_leaky_cancellation_reason_dropped PASSED    [ 31%]
tests/test_cleaning.py::test_input_is_not_modified PASSED                [ 36%]
tests/test_raw_data.py::test_churn_is_binary PASSED                      [ 42%]
tests/test_raw_data.py::test_customer_id_unique FAILED                   [ 47%]
tests/test_raw_data.py::test_ages_are_plausible FAILED                   [ 52%]
tests/test_raw_data.py::test_monthly_charges_are_positive FAILED         [ 57%]
tests/test_raw_data.py::test_total_charges_not_missing FAILED            [ 63%]
tests/test_raw_data.py::test_category_labels[contract_type-expected0] FAILED [ 68%]
tests/test_raw_data.py::test_category_labels[payment_method-expected1] FAILED [ 73%]
tests/test_raw_data.py::test_category_labels[internet_service-expected2] PASSED [ 78%]
tests/test_raw_data.py::test_category_labels[gender-expected3] PASSED    [ 84%]
tests/test_raw_data.py::test_category_labels[paperless_billing-expected4] PASSED [ 89%]
tests/test_raw_data.py::test_customer_id_format PASSED                   [ 94%]
tests/test_raw_data.py::test_cancellation_reason_lines_up_with_churn PASSED [100%]

=========================== short test summary info ============================
FAILED tests/test_raw_data.py::test_customer_id_unique - AssertionError: 40 r...
FAILED tests/test_raw_data.py::test_ages_are_plausible - AssertionError: 35 r...
FAILED tests/test_raw_data.py::test_monthly_charges_are_positive - AssertionE...
FAILED tests/test_raw_data.py::test_total_charges_not_missing - AssertionErro...
FAILED tests/test_raw_data.py::test_category_labels[contract_type-expected0]
FAILED tests/test_raw_data.py::test_category_labels[payment_method-expected1]
========================= 6 failed, 13 passed in 0.07s =========================
```

## 2. What drives churn?

### Churn rate by contract type

| Contract | Customers | Churn rate |
|---|---|---|
| Month-to-month | 1,638 | 43.9% |
| One year | 742 | 14.8% |
| Two year | 620 | 6.9% |

Month-to-month customers churn at six times the rate of two-year customers — contract length is the single biggest lever the retention team has.

### My question: does going without tech support hurt more on fiber?

Among customers who have internet service:

| Internet service | Tech support | Customers | Churn rate |
|---|---|---|---|
| Fiber optic | No | 856 | 47.8% |
| Fiber optic | Yes | 430 | 34.9% |
| DSL | No | 704 | 20.0% |
| DSL | Yes | 386 | 13.7% |

Fiber customers without tech support churn at 47.8% — the riskiest group in the data, at 3.5× the rate of DSL customers who have support. Support clearly travels with retention on both technologies, so bundling a tech-support offer for fiber customers is where a retention campaign has the most room to work.

### Lazy query plan

```
AGGREGATE[maintain_order: false]
  [len().alias("customers"), col("churn").mean().round().alias("churn_rate")] BY [col("contract_type")]
  FROM
  Csv SCAN [data/raw/churn_raw.csv]
  PROJECT 2/15 COLUMNS
  ESTIMATED ROWS: 2478
```

What Polars optimized: it pushed the projection down into the CSV scan (`PROJECT 2/15 COLUMNS`), so it only ever reads the two columns the query needs — `contract_type` and `churn` — instead of all 15 columns of the file.

(The lazy demo runs straight on the raw file, as the instructions ask, so the un-normalized `month-to-month` group appears as its own row in its result.)

## 3. Model comparison

3-fold stratified cross-validation, `shuffle=True`, `random_state=314`, scoring = ROC AUC. Times are wall-clock for all three folds on an M-series MacBook Air (CPU); TabICL's very first run also downloads its pretrained checkpoint from Hugging Face.

| Model | CV AUC (mean ± sd) | Time |
|---|---|---|
| Logistic regression (scaled) | 0.832 ± 0.002 | < 0.1 s |
| Gradient boosting (`HistGradientBoostingClassifier`) | 0.809 ± 0.004 | 1.0 s |
| TabICL | 0.839 ± 0.006 | 15.4 s |

Which model I would deploy, and why: **logistic regression**. TabICL wins on raw AUC, but only by 0.007 — about the size of its own fold-to-fold standard deviation — and it pays for that edge with a PyTorch dependency, a large pretrained checkpoint, and scoring that is hundreds of times slower on an ordinary laptop. Gradient boosting is the weakest of the three here, so its usual speed/accuracy trade-off doesn't buy anything. Logistic regression is within noise of the best model, scores a customer instantly in the app, retrains in under a second whenever the data refreshes (so keeping it current costs nothing), and its coefficients show the retention team *why* a customer is flagged — month-to-month contract, fiber with no tech support, electronic check — which makes the call list easier to trust and to act on. The saved model is a 4 KB file with no exotic dependencies, which is exactly what you want to hand to a stakeholder-facing app.

## 4. App

`python src/app.py` serves the calculator at http://127.0.0.1:7860. The retention team enters a customer's details and gets a churn probability from the saved logistic regression model; a non-positive monthly charge raises a clear error message instead of crashing the app.

![A prediction](screenshots/prediction.png)

![The error message for bad input](screenshots/error.png)
