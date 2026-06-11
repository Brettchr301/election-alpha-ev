"""Small reusable loader for the Polymarket source panel.

Usage:
    from loader import load_polymarket
    df = load_polymarket()   # returns the normalized panel

Schema:
    market_uid(str), platform(str='polymarket'), question_hidden(bool),
    election_date(datetime, UTC), as_of(datetime, UTC), price(float 0-1),
    outcome(int 1/0 = canonical YES side resolution)

Guarantees (asserted): as_of < election_date for every row; outcome in {0,1};
price in [0,1]; >=7 distinct as_of days per market_uid.
"""
import os
import pandas as pd

DATA = os.path.join(os.path.dirname(__file__), "data")
PARQUET = os.path.join(DATA, "src_polymarket.parquet")
CSV = os.path.join(DATA, "src_polymarket.csv")


def load_polymarket() -> pd.DataFrame:
    path = PARQUET if os.path.exists(PARQUET) else CSV
    df = pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(
        path, parse_dates=["election_date", "as_of"]
    )
    df["election_date"] = pd.to_datetime(df["election_date"], utc=True)
    df["as_of"] = pd.to_datetime(df["as_of"], utc=True)
    # leak-safety re-assertion
    assert (df["as_of"] < df["election_date"]).all(), "LEAK: as_of >= election_date"
    assert df["outcome"].isin([0, 1]).all(), "outcome not binary"
    assert ((df["price"] >= 0) & (df["price"] <= 1)).all(), "price out of [0,1]"
    days = df.groupby("market_uid")["as_of"].nunique()
    assert (days >= 7).all(), "market with <7 pre-election days present"
    return df


if __name__ == "__main__":
    d = load_polymarket()
    print("rows:", len(d))
    print("markets:", d["market_uid"].nunique())
    print("cycles:", sorted(d["election_date"].dt.year.unique().tolist()))
    print("outcome split:", d.drop_duplicates("market_uid")["outcome"].value_counts().to_dict())
