import polars as pl

# the labels the billing team says contract_type may contain
CANONICAL_CONTRACTS = ["Month-to-month", "One year", "Two year"]


def load_raw(path="data/raw/churn_raw.csv"):
    return pl.read_csv(path)


def clean(df: pl.DataFrame) -> pl.DataFrame:
    """Return a cleaned copy of the raw data. Never modify the raw file."""
    out = df.clone()

    # 1. exact duplicate rows (the same customer exported twice): keep one copy
    out = out.unique(maintain_order=True)

    # 2. stray whitespace in text columns ("Electronic check "): strip it
    out = out.with_columns(pl.col(pl.String).str.strip_chars())

    # 3. inconsistent casing in contract_type ("month-to-month"): map to the canonical label
    lowered = {c.lower(): c for c in CANONICAL_CONTRACTS}
    out = out.with_columns(
        pl.col("contract_type").str.to_lowercase().replace_strict(lowered, default=pl.col("contract_type"))
    )

    # 4. age 0 is a data-entry placeholder, not a customer age: fill with the median adult age
    median_age = out.filter(pl.col("age") >= 18)["age"].median()
    out = out.with_columns(
        pl.when(pl.col("age") < 18).then(pl.lit(int(median_age))).otherwise(pl.col("age")).alias("age")
    )

    # 5. negative monthly_charges are sign-entry errors (total_charges matches
    #    abs(monthly) * tenure for those rows): flip the sign
    out = out.with_columns(pl.col("monthly_charges").abs())

    # 6. missing total_charges: reconstruct from the billing relationship monthly * tenure
    out = out.with_columns(
        pl.col("total_charges").fill_null(pl.col("monthly_charges") * pl.col("tenure_months"))
    )

    # 7. cancellation_reason is only written down after a customer cancels, so it
    #    leaks the target: drop it before any modeling
    out = out.drop("cancellation_reason", strict=False)

    return out
