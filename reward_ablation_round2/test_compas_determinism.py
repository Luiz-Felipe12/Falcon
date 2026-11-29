import contextlib
import io

import numpy as np
import pytest

from reward_ablation_round2.run_compas_round2 import (
    run_one,
    split_data,
    static_reference,
)


@pytest.mark.slow
@pytest.mark.parametrize("model", ["lr", "xgb"])
def test_compas_seed_10_v0_is_deterministic(model):
    seed = 10
    split = split_data(seed, 10000)
    _, static_best, static_none, static_rows = static_reference(seed, split, model)
    static_top2 = {
        row["technique"]
        for row in sorted(
            static_rows,
            key=lambda row: row["val_fairness"],
            reverse=True,
        )[:2]
    }

    summaries = []
    for _ in range(2):
        with contextlib.redirect_stdout(io.StringIO()):
            rows = run_one(
                seed, split, model, "V0", 500,
                static_best, static_none, static_top2,
            )
        tail = [row for row in rows if 401 <= row["iteration"] <= 500]
        gain = np.mean([
            100.0 * (row["test_fairness"] - row["none_test_fairness"])
            for row in tail
        ])
        acc_vs_none = np.mean([
            row["test_acc"] - row["none_test_acc"]
            for row in tail
        ])
        summaries.append((float(gain), float(acc_vs_none)))

    assert summaries[0] == summaries[1]
