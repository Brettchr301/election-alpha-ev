import pyarrow.parquet as pq
import os, csv

DUMP = r"~\OneDrive\Documents\polymarket_huggingface_dump"

for f in ["markets.parquet", "trades.parquet"]:
    p = pq.ParquetFile(os.path.join(DUMP, f))
    print("====", f, "====")
    print("rows:", p.metadata.num_rows, "row_groups:", p.metadata.num_row_groups)
    print("schema:")
    print(p.schema_arrow)
    print()

for f in ["election_markets_index.csv", "election_markets_with_cycle.csv", "closing_hours_trades.csv"]:
    path = os.path.join(DUMP, f)
    print("====", f, "====")
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        rdr = csv.reader(fh)
        header = next(rdr)
        print("cols:", header)
        n = 0
        sample = None
        for row in rdr:
            if sample is None:
                sample = row
            n += 1
        print("data_rows:", n)
        print("sample:", sample)
    print()
