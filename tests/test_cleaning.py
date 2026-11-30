"""Tests for clean(). Run from the repo root:  pytest -v tests/test_cleaning.py"""
import polars as pl
import pytest
from polars.testing import assert_frame_equal
from cleaning import clean


@pytest.fixture
def tiny():
    # a few hand-made rows that contain each problem found in the raw file:
    # - A appears twice (exact duplicate row)
    # - B has the placeholder age 0 and a missing total_charges
    # - C has a negative monthly charge, a lowercase contract label, and a
    #   payment method with a trailing space
    return pl.DataFrame({
        "customer_id": ["A", "A", "B", "C", "D"],
        "age": [40, 40, 0, 30, 60],
        "tenure_months": [10, 10, 4, 2, 50],
        "contract_type": ["Month-to-month", "Month-to-month", "One year", "month-to-month", "Two year"],
        "payment_method": ["Credit card", "Credit card", "Mailed check", "Electronic check ", "Bank transfer"],
        "monthly_charges": [50.0, 50.0, 80.0, -60.0, 20.0],
        "total_charges": [500.0, 500.0, None, 120.0, 1000.0],
        "cancellation_reason": [None, None, "Price", None, None],
        "churn": [0, 0, 1, 0, 0],
    })


def test_duplicate_rows_removed(tiny):
    out = clean(tiny)
    assert out.height == 4
    assert out["customer_id"].is_duplicated().sum() == 0


def test_labels_are_canonical(tiny):
    out = clean(tiny)
    assert set(out["contract_type"].unique().to_list()) <= {"Month-to-month", "One year", "Two year"}
    assert "Electronic check" in out["payment_method"].to_list()  # trailing space stripped


def test_placeholder_age_gets_median_adult_age(tiny):
    out = clean(tiny)
    assert out.filter(pl.col("customer_id") == "B")["age"][0] == 40  # median of 40, 30, 60
    assert (out["age"] >= 18).all()


def test_negative_monthly_charge_sign_flipped(tiny):
    out = clean(tiny)
    assert out.filter(pl.col("customer_id") == "C")["monthly_charges"][0] == 60.0
    assert (out["monthly_charges"] > 0).all()


def test_missing_total_charges_reconstructed(tiny):
    out = clean(tiny)
    assert out["total_charges"].null_count() == 0
    # B: monthly 80 * tenure 4 months
    assert out.filter(pl.col("customer_id") == "B")["total_charges"][0] == pytest.approx(320.0)


def test_leaky_cancellation_reason_dropped(tiny):
    assert "cancellation_reason" not in clean(tiny).columns


def test_input_is_not_modified(tiny):
    before = tiny.clone()
    clean(tiny)
    assert_frame_equal(tiny, before)
