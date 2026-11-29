"""ACS Income loader for the archived regression pilot."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from data_paths import get_data_root


def load_acs(seed, n=10000, state="CA"):
    from folktables import ACSDataSource, ACSIncome
    source = ACSDataSource(
        survey_year="2018", horizon="1-Year", survey="person", root_dir=str(get_data_root())
    )
    data = source.get_data(states=[state], download=True)
    feature_names = list(ACSIncome.features)
    if "PINCP" in feature_names: raise AssertionError("PINCP apareceu nas features")
    usable = data.dropna(subset=feature_names + ["PINCP"])
    usable = ACSIncome._preprocess(usable)
    valid = usable["PINCP"].to_numpy(dtype=float) > 0
    removed = int((~valid).sum())
    usable = usable.loc[valid]
    features, target, _ = ACSIncome.df_to_numpy(usable)
    target = np.asarray(target, dtype=float)
    if len(target) < n: raise ValueError(f"ACS CA tem apenas {len(target)} linhas validas")
    chosen = np.random.default_rng(seed).choice(len(target), size=n, replace=False)
    features, target = features[chosen], target[chosen]
    raw_group = usable["RAC1P"].to_numpy()[chosen]
    return {"X": np.asarray(features, dtype=float), "y": target, "z": (raw_group != 1).astype(int),
            "feature_names": feature_names, "target_name": "PINCP", "state": state,
            "source_rows": int(valid.size), "removed_pincp_nonpositive": removed}
