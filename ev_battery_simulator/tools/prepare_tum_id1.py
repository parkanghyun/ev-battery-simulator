from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from evsim.config import ROOT
from evsim.field_data import prepare_sparse, extract_trips


def main():
    folder = ROOT / "datasets/tum_uds/prepared"
    cache = folder / "clean_sparse_1s.parquet"
    if cache.exists():
        wide = pd.read_parquet(cache)
    else:
        wide, _ = prepare_sparse(ROOT / "datasets/tum_uds/raw/ID1.parquet", folder,
                                 progress=lambda s: print(s, flush=True))
    print("WIDE", wide.shape, wide.index.min(), wide.index.max(), flush=True)
    summary = extract_trips(wide, folder, progress=lambda s: print(s, flush=True))
    for record in summary["trips"]:
        print(record, flush=True)


if __name__ == "__main__":
    main()
