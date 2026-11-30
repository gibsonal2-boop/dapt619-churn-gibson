"""What should the raw data look like? Run from the repo root:  pytest -v tests/test_raw_data.py"""
import pytest
from cleaning import load_raw


@pytest.fixture(scope="module")
def raw():
    return load_raw()


# example 1: a test that passes
def test_churn_is_binary(raw):
    assert set(raw["churn"].unique()) <= {0, 1}


# example 2: a test that fails, and says how badly in its message
def test_customer_id_unique(raw):
    n = raw["customer_id"].is_duplicated().sum()
    assert n == 0, f"{n} rows share a customer_id"


# step 1: ages are plausible (we only sell to adults, and 0 is clearly a placeholder)
def test_ages_are_plausible(raw):
    n = ((raw["age"] < 18) | (raw["age"] > 100)).sum()
    assert n == 0, f"{n} rows have an implausible age (outside 18-100)"


# step 2: charges make sense
def test_monthly_charges_are_positive(raw):
    n = (raw["monthly_charges"] <= 0).sum()
    assert n == 0, f"{n} rows have a zero or negative monthly charge"


def test_total_charges_not_missing(raw):
    n = raw["total_charges"].null_count()
    assert n == 0, f"{n} rows are missing total_charges"


# step 3: category columns only contain the labels the billing team expects
@pytest.mark.parametrize("column,expected", [
    ("contract_type", {"Month-to-month", "One year", "Two year"}),
    ("payment_method", {"Electronic check", "Mailed check", "Bank transfer", "Credit card"}),
    ("internet_service", {"DSL", "Fiber optic", "No"}),
    ("gender", {"Male", "Female"}),
    ("paperless_billing", {"Yes", "No"}),
])
def test_category_labels(raw, column, expected):
    found = set(raw[column].unique().to_list())
    assert found <= expected, f"unexpected labels in {column}: {sorted(found - expected)}"


# step 4: my own ideas
def test_customer_id_format(raw):
    n = (~raw["customer_id"].str.contains(r"^CUST_\d{5}$")).sum()
    assert n == 0, f"{n} customer ids do not match the CUST_##### format"


def test_cancellation_reason_lines_up_with_churn(raw):
    # the reason is recorded exactly when a customer churned - so it is only
    # known after the fact, and must not be used as a model feature (leakage)
    has_reason = raw["cancellation_reason"].is_not_null()
    churned = raw["churn"] == 1
    assert (has_reason == churned).all(), "cancellation_reason does not line up with churn"
