"""Generate one CSV with all seed/model/treatment results."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from .data import load_acs
from .techniques import density_weights, quantile_align_targets
from .ge_decomposition import decompose_inequality

def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--out", default="legacy/regression_pilot/output"); parser.add_argument("--seeds", type=int, default=20); parser.add_argument("--n", type=int, default=10000); args = parser.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True); rows, metadata = [], None
    for seed in range(args.seeds):
        data = load_acs(seed, args.n); metadata = {k: v for k, v in data.items() if k not in {"X", "y", "z"}}
        train, test = train_test_split(np.arange(args.n), test_size=0.2, random_state=seed)
        for model_name in ("Ridge", "HistGradientBoostingRegressor"):
            for technique in ("None", "density_bins", "quantile_align"):
                y_train = data["y"][train].copy(); fit_kwargs = {}
                if technique == "density_bins": fit_kwargs["sample_weight"] = density_weights(y_train, data["z"][train])
                elif technique == "quantile_align": y_train = quantile_align_targets(y_train, data["z"][train], seed)
                model = Ridge(solver="lsqr", random_state=seed) if model_name == "Ridge" else HistGradientBoostingRegressor(random_state=seed)
                model.fit(data["X"][train], y_train, **fit_kwargs); pred = model.predict(data["X"][test])
                y_test, z_test = data["y"][test], data["z"][test]
                row = {"seed": seed, "model": model_name, "technique": technique, "rmse": mean_squared_error(y_test, pred) ** .5, "mae": mean_absolute_error(y_test, pred), "r2": r2_score(y_test, pred)}
                for metric, values in (("pred", pred), ("abs_error", np.abs(y_test - pred))):
                    values = np.maximum(values, 0)
                    for alpha in (2.0, 1.0):
                        d = decompose_inequality(values, z_test, alpha=alpha)
                        if abs(d["total"] - d["check"]) > 1e-8: raise AssertionError("decomposicao nao fecha")
                        row.update({f"{metric}_a{alpha:g}_total": d["total"], f"{metric}_a{alpha:g}_delta_w": d["within"], f"{metric}_a{alpha:g}_delta_b": d["between"]})
                    row[f"{metric}_mean_g0"], row[f"{metric}_mean_g1"] = values[z_test == 0].mean(), values[z_test == 1].mean()
                    row[f"{metric}_n_g0"], row[f"{metric}_n_g1"] = int((z_test == 0).sum()), int((z_test == 1).sum())
                sd = np.std(pred); row["standardized_mean_pred_gap"] = (pred[z_test == 1].mean() - pred[z_test == 0].mean()) / sd if sd else np.nan
                row["mean_abs_error_gap"] = row["abs_error_mean_g1"] - row["abs_error_mean_g0"]; rows.append(row)
    pd.DataFrame(rows).to_csv(out / "per_seed.csv", index=False); (out / "data_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

if __name__ == "__main__": main()
