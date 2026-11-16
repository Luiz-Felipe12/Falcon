"""Write the frozen COMPAS dataset description used by round two."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from compas_loader import (  # noqa: E402
    COMPAS_FAVORABLE_CLASS,
    COMPAS_PROTECTED_VALUE,
    load_compas,
)


def main():
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else (
        ROOT / "reward_ablation_round2" / "output_compas_10_29"
    )
    _, y, z = load_compas(verbose=False)
    rows = []
    for group in (0, 1):
        mask = z == group
        rows.append({
            "group": group,
            "group_name": COMPAS_PROTECTED_VALUE if group == 1 else "Other",
            "n": int(mask.sum()),
            "proportion": float(mask.mean()),
            "label_mean": float(y[mask].mean()),
            "favorable_rate": float((y[mask] == COMPAS_FAVORABLE_CLASS).mean()),
        })
    summary = {
        "dataset": "COMPAS",
        "n": int(len(y)),
        "label": "two_year_recid",
        "label_mean": float(y.mean()),
        "favorable_class": COMPAS_FAVORABLE_CLASS,
        "favorable_class_description": "no recidivism",
        "sensitive_attribute": "race",
        "groups": rows,
    }
    (output / "compas_description.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    lines = [
        "# COMPAS — descrição do conjunto",
        "",
        f"- `n = {summary['n']}`.",
        f"- Rótulo: `{summary['label']}`; `label.mean() = {summary['label_mean']:.6f}`.",
        f"- Classe favorável: `{summary['favorable_class']}` ({summary['favorable_class_description']}).",
        "- Atributo sensível: `race`; grupo 1 = African-American e grupo 0 = Other.",
        "",
        "| Grupo | n | Proporção | Taxa do rótulo (y=1) | Taxa favorável (y=0) |",
        "|---|---:|---:|---:|---:|",
    ]
    lines.extend(
        f"| {row['group_name']} | {row['n']} | {row['proportion']:.4f} | "
        f"{row['label_mean']:.4f} | {row['favorable_rate']:.4f} |"
        for row in rows
    )
    (output / "compas_description.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
