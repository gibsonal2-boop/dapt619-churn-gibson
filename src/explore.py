"""Part 2: what drives churn? Run from the repo root:  python src/explore.py"""
import polars as pl
from cleaning import clean, load_raw

df = clean(load_raw())

# step 1: churn rate by contract type (number of customers and churn rate per contract type)
by_contract = (
    df.group_by("contract_type")
    .agg(pl.len().alias("customers"), pl.col("churn").mean().round(3).alias("churn_rate"))
    .sort("churn_rate", descending=True)
)
print("Churn rate by contract type:")
print(by_contract)

# step 2: my own question: within customers who have internet, does going without
# tech support push churn up - and is fiber worse than DSL? (the retention team can
# target support offers at the riskiest group)
support_mix = (
    df.filter(pl.col("internet_service") != "No")
    .group_by("internet_service", "tech_support")
    .agg(pl.len().alias("customers"), pl.col("churn").mean().round(3).alias("churn_rate"))
    .sort("churn_rate", descending=True)
)
print("\nChurn rate by internet service and tech support:")
print(support_mix)

# step 3: the contract query as a lazy query, straight from the raw file
q = (
    pl.scan_csv("data/raw/churn_raw.csv")
    .group_by("contract_type")
    .agg(pl.len().alias("customers"), pl.col("churn").mean().round(3).alias("churn_rate"))
)
print("\nLazy query plan:")
print(q.explain())
print("\nLazy result:")
print(q.collect().sort("churn_rate", descending=True))
