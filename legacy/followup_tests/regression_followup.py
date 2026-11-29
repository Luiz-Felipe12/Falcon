"""Recompute missing regression quantities and run Test 1."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from .identity_tests import closed_forms
from regression_pilot.stats_utils import bootstrap_ci, holm, wilcoxon_p
from regression_pilot.data import load_acs
from regression_pilot.techniques import density_weights, quantile_align_targets
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split


def refit(input_path, output_path):
    source = pd.read_csv(input_path, keep_default_na=False)
    rows = []
    for seed in range(20):
        data = load_acs(seed, 10000)
        train, test = train_test_split(np.arange(10000), test_size=0.2, random_state=seed)
        for model_name in ("Ridge", "HistGradientBoostingRegressor"):
            for technique in ("None", "density_bins", "quantile_align"):
                y_train = data["y"][train].copy(); fit_kwargs = {}
                if technique == "density_bins": fit_kwargs["sample_weight"] = density_weights(y_train, data["z"][train])
                elif technique == "quantile_align": y_train = quantile_align_targets(y_train, data["z"][train], seed)
                model = Ridge(solver="lsqr", random_state=seed) if model_name == "Ridge" else HistGradientBoostingRegressor(random_state=seed)
                model.fit(data["X"][train], y_train, **fit_kwargs)
                pred = model.predict(data["X"][test]); y_test = data["y"][test]; z_test = data["z"][test]
                record = {"seed": seed, "model": model_name, "technique": technique,
                          "rmse": mean_squared_error(y_test, pred) ** .5, "mae": mean_absolute_error(y_test, pred)}
                for recut, values in (("pred", np.maximum(pred, 0)), ("abs_error", np.abs(y_test - pred))):
                    record[f"{recut}_mu"] = values.mean(); record[f"{recut}_variance"] = values.var()
                    record[f"{recut}_std"] = values.std(); record[f"{recut}_cv2"] = values.var() / values.mean() ** 2
                    for group in (0, 1):
                        group_values = values[z_test == group]
                        record[f"{recut}_mean_g{group}"] = group_values.mean()
                        record[f"{recut}_variance_g{group}"] = group_values.var()
                        record[f"{recut}_n_g{group}"] = len(group_values)
                        if recut == "abs_error":
                            record[f"mae_g{group}"] = group_values.mean()
                            record[f"rmse_g{group}"] = np.sqrt(np.mean(group_values ** 2))
                    record[f"{recut}_within_variance"] = sum(record[f"{recut}_n_g{g}"] * record[f"{recut}_variance_g{g}"] for g in (0, 1)) / len(values)
                    record[f"{recut}_gap"] = record[f"{recut}_mean_g1"] - record[f"{recut}_mean_g0"]
                    record[f"{recut}_gap_normalized"] = record[f"{recut}_gap"] / record[f"{recut}_mu"]
                    record[f"{recut}_a2_delta_w"] = record[f"{recut}_within_variance"] / (2 * record[f"{recut}_mu"] ** 2)
                    record[f"{recut}_a2_delta_b"] = (record[f"{recut}_variance"] - record[f"{recut}_within_variance"]) / (2 * record[f"{recut}_mu"] ** 2)
                    record[f"{recut}_a2_total"] = record[f"{recut}_variance"] / (2 * record[f"{recut}_mu"] ** 2)
                record["abs_error_cv2"] = record["abs_error_variance"] / record["abs_error_mu"] ** 2
                rows.append(record)
    enriched = pd.DataFrame(rows)
    enriched.to_csv(output_path, index=False)
    validate_refit(source, enriched)
    return enriched


def validate_refit(source, enriched):
    source = source.sort_values(["seed", "model", "technique"]).reset_index(drop=True)
    enriched = enriched.sort_values(["seed", "model", "technique"]).reset_index(drop=True)
    if not np.array_equal(source[["seed", "model", "technique"]].to_numpy(), enriched[["seed", "model", "technique"]].to_numpy()):
        raise AssertionError("chaves do refit nao coincidem")
    for recut in ("pred", "abs_error"):
        for component in ("total", "delta_w", "delta_b"):
            expected = source[f"{recut}_a2_{component}"]
            actual = enriched[f"{recut}_within_variance"] / (2 * enriched[f"{recut}_mu"] ** 2) if component == "delta_w" else (enriched[f"{recut}_variance"] - enriched[f"{recut}_within_variance"]) / (2 * enriched[f"{recut}_mu"] ** 2) if component == "delta_b" else enriched[f"{recut}_variance"] / (2 * enriched[f"{recut}_mu"] ** 2)
            error = np.max(np.abs(expected - actual))
            if error >= 1e-10: raise AssertionError(f"reproducao falhou em {recut}/{component}: {error:.3e}")
    if np.max(np.abs(source.rmse - enriched.rmse)) >= 1e-10 or np.max(np.abs(source.mae - enriched.mae)) >= 1e-10:
        raise AssertionError("RMSE/MAE nao reproduzidos")


def bootstrap_coefficient(x, y, n_boot=10000, seed=12345):
    rng = np.random.default_rng(seed); x, y = np.asarray(x), np.asarray(y); estimates = []
    for indices in rng.integers(0, len(x), (n_boot, len(x))):
        X = np.column_stack([np.ones(len(indices)), x[indices]])
        estimates.append(np.linalg.lstsq(X, y[indices], rcond=None)[0])
    return np.quantile(np.asarray(estimates), [.025, .975], axis=0)


def regressions(enriched, output_path):
    base = enriched[enriched.technique == "None"]
    treated = enriched[enriched.technique != "None"]
    pairs = treated.merge(base[["seed", "model"] + [c for c in enriched.columns if c.startswith("pred_") or c in {"rmse", "mae"}]], on=["seed", "model"], suffixes=("", "_base"), validate="m:1")
    rows = []
    for (technique, model), group in pairs.groupby(["technique", "model"]):
        y = group["pred_a2_delta_w"].to_numpy() - group["pred_a2_delta_w_base"].to_numpy()
        x = np.column_stack([group["rmse"].to_numpy() - group["rmse_base"].to_numpy(), group["mae"].to_numpy() - group["mae_base"].to_numpy(), group["pred_std"].to_numpy() - group["pred_std_base"].to_numpy()])
        X = np.column_stack([np.ones(len(x)), x]); coefficients = np.linalg.lstsq(X, y, rcond=None)[0]
        residual = y - X @ coefficients; dof = max(1, len(y) - X.shape[1])
        covariance = np.linalg.pinv(X.T @ X) * (residual @ residual) / dof
        se = np.sqrt(np.maximum(np.diag(covariance), 0)); tcrit = stats.t.ppf(.975, dof)
        ci = bootstrap_coefficient(x, y)
        rows.append({"technique": technique, "model": model,
                     "r2": 1 - np.sum(residual ** 2) / np.sum((y - y.mean()) ** 2),
                     "intercept": coefficients[0], "intercept_p": 2 * stats.t.sf(abs(coefficients[0] / se[0]), dof) if se[0] else 1.0,
                     "intercept_ci_lo": ci[0, 0], "intercept_ci_hi": ci[1, 0],
                     "coef_rmse": coefficients[1], "coef_mae": coefficients[2], "coef_std_pred": coefficients[3],
                     "coef_ci_lo_rmse": ci[0, 1], "coef_ci_hi_rmse": ci[1, 1], "coef_ci_lo_mae": ci[0, 2], "coef_ci_hi_mae": ci[1, 2], "coef_ci_lo_std_pred": ci[0, 3], "coef_ci_hi_std_pred": ci[1, 3]})
    result = pd.DataFrame(rows); result["intercept_p_holm"] = holm(result.intercept_p.to_numpy()); result["intercept_significant_holm"] = result.intercept_p_holm < .05
    result.to_csv(output_path, index=False)
    return result


def associations(enriched, output_path):
    rows = []
    for model, group in enriched.groupby("model"):
        for recut in ("pred", "abs_error"):
            target = group[f"{recut}_a2_delta_w"]
            predictors = {
                "error_cv2": group["abs_error_cv2"] if recut == "pred" else group["abs_error_cv2"],
                "rmse": group["rmse"], "mae": group["mae"], "pred_std": group["pred_std"],
            }
            for name, values in predictors.items():
                spearman = stats.spearmanr(target, values)
                X = np.column_stack([np.ones(len(values)), values]); beta = np.linalg.lstsq(X, target, rcond=None)[0]
                fitted = X @ beta
                rows.append({"model": model, "recut": recut, "predictor": name,
                             "spearman": spearman.statistic, "spearman_p": spearman.pvalue,
                             "r2": 1 - np.sum((target - fitted) ** 2) / np.sum((target - target.mean()) ** 2)})
    result = pd.DataFrame(rows); result.to_csv(output_path, index=False)
    return result


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--input", default="legacy/regression_pilot/output_full/per_seed.csv"); parser.add_argument("--out-dir", default="legacy/followup_tests/output_regression"); args = parser.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    enriched = refit(args.input, out / "regression_enriched.csv"); result = regressions(enriched, out / "regressions.csv")
    associations(enriched, out / "associations.csv")
    result.to_markdown(out / "regressions.md", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__": main()