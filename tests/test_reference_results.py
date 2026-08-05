import hashlib
import json
from pathlib import Path

import pandas as pd


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def test_reference_table_hashes_and_headline_values():
    root = Path(__file__).resolve().parents[1]
    provenance = json.loads((root / "results/provenance.json").read_text(encoding="utf-8"))

    for filename, record in provenance["reference_tables"].items():
        path = root / "results/reference/tables" / filename
        assert path.exists()
        assert file_hash(path) == record["sha256"]
        assert sum(1 for _ in path.open(encoding="utf-8")) - 1 == record["rows"]

    for relative_path, record in provenance["implementation"].items():
        path = root / relative_path
        assert path.exists()
        assert file_hash(path) == record["sha256"]

    for record in provenance["inputs"].values():
        path = root / record["path"]
        assert path.exists()
        assert file_hash(path) == record["sha256"]

    main = pd.read_csv(root / "results/reference/tables/main_results.csv")
    ordinary = main.loc[main["method"].eq("ordinary_var")].set_index("condition")
    assert abs(ordinary.loc["ideal", "f1"] - 0.3824635723073223) < 1e-12
    assert abs(ordinary.loc["observation", "f1"] - 0.2698880217005217) < 1e-12
    assert abs(ordinary.loc["context_hidden", "false_positive_rate"] - 0.107485119047619) < 1e-12
