"""Part 3: compare three models with 3-fold cross-validated AUC. Run from the repo root:  python src/train.py"""
import time

import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tabicl import TabICLClassifier  # if tabicl won't install, see the Google Colab note in Part 3
from cleaning import clean, load_raw

SEED = 314

df = clean(load_raw())

# step 1: features X (a pandas DataFrame of numbers) and the target y
TEXT_COLUMNS = ["gender", "contract_type", "payment_method", "paperless_billing",
                "internet_service", "phone_service", "online_security", "tech_support"]
X = (
    df.drop("customer_id", "churn")
    .to_dummies(columns=TEXT_COLUMNS)
    .to_pandas()
    .astype(float)
)
y = df["churn"].to_pandas()
assert X.notna().all().all(), "models can't use missing values"

# step 2: 3-fold stratified cross-validation
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)

# step 3: cross-validated AUC and wall-clock time for each model
models = {
    # scaled so the solver converges
    "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "Gradient boosting": HistGradientBoostingClassifier(random_state=SEED),
    "TabICL": TabICLClassifier(),
}
for name, model in models.items():
    start = time.perf_counter()
    scores = cross_val_score(model, X, y, cv=cv, scoring="roc_auc")
    elapsed = time.perf_counter() - start
    print(f"{name:<20} AUC {scores.mean():.3f} +/- {scores.std():.3f}   ({elapsed:.1f}s)")

# step 4: fit the chosen model on all of X and y, and save it together with its
# feature columns, so the app can line up a new customer's columns with these.
# Chosen: logistic regression - within 0.01 AUC of TabICL, but instant, cheap,
# and explainable (see the model choice paragraph in the README)
chosen = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X, y)
joblib.dump({"model": chosen, "columns": list(X.columns)}, "models/churn_model.joblib")
print("\nSaved the logistic regression model to models/churn_model.joblib")
