"""Generate a LaTeX table of overall metrics by split."""

from math import isfinite
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
SCENARIOS = ("scenario-I", "scenario-II", "scenario-III")
MODELS = (
    ("convit3d", "ConViT-3D"),
    ("densenet3d", "DenseNet-3D"),
    ("resnet18_3d", "ResNet-18-3D"),
    ("resnet34_3d", "ResNet-34-3D"),
    ("swin3d", "Swin-3D"),
    ("vanilla_cnn3d", "Vanilla CNN-3D"),
)
METRICS = ("mae_overall", "rmse_overall", "r2_overall")
SPLITS = ("train", "validation", "test")
OUTPUT_PATH = ROOT / "figs" / "mean_directional_metrics.tex"


def _read_split_metrics(path: Path, split: str) -> dict[str, float]:
    data = pd.read_excel(
        path,
        sheet_name="Metrics",
        usecols=["dataset_split", "metric", "value"],
    )
    if data["dataset_split"].isna().any() or data["metric"].isna().any():
        raise ValueError(f"Missing split or metric labels in {path}.")

    data["dataset_split"] = (
        data["dataset_split"].astype(str).str.strip().str.casefold()
    )
    data["metric"] = data["metric"].astype(str).str.strip().str.casefold()
    split_metrics = data.loc[data["dataset_split"] == split]
    if split_metrics.empty:
        raise ValueError(f"No {split} metrics found in {path}.")

    values = {}
    for metric in METRICS:
        matching_values = split_metrics.loc[
            split_metrics["metric"] == metric, "value"
        ]
        if len(matching_values) != 1:
            raise ValueError(
                f"Expected exactly one {split} {metric} value in {path}; "
                f"found {len(matching_values)}."
            )
        value = pd.to_numeric(matching_values.iloc[0], errors="coerce")
        if not isfinite(float(value)):
            raise ValueError(f"Non-finite {split} {metric} value in {path}.")
        values[metric] = float(value)
    return values


def _format_table(
    results: dict[str, dict[str, dict[str, dict[str, float]]]],
) -> str:
    lines = [
        "% Requires \\usepackage{booktabs} in the preamble.",
        "\\begin{table*}[t]",
        "\\centering",
        (
            "\\caption{Overall MAE, RMSE, and $R^2$ for each model, "
            "scenario, and dataset split, taken directly from the workbook "
            "metrics.}"
        ),
        "\\label{tab:overall-model-metrics}",
        "\\begin{tabular}{lrrrrrrrrr}",
        "\\toprule",
    ]

    scenario_headers = " & ".join(
        f"\\multicolumn{{3}}{{c}}{{{scenario.replace('scenario-', 'Scenario ')}}}"
        for scenario in SCENARIOS
    )
    lines.extend(
        [
            f"Model & {scenario_headers} \\\\",
            (
                "\\cmidrule(lr){2-4} \\cmidrule(lr){5-7} "
                "\\cmidrule(lr){8-10}"
            ),
            f" & {' & '.join(['MAE', 'RMSE', r'$R^2$'] * len(SCENARIOS))} \\\\",
            "\\midrule",
        ]
    )

    for split_index, split in enumerate(SPLITS):
        if split_index:
            lines.append("\\addlinespace")
        lines.append(
            f"\\multicolumn{{10}}{{l}}{{\\textit{{{split.title()}}}}} \\\\"
        )
        for model_key, model_label in MODELS:
            values = [
                f"{results[scenario][model_key][split][metric]:.2f}"
                for scenario in SCENARIOS
                for metric in METRICS
            ]
            lines.append(f"{model_label} & {' & '.join(values)} \\\\")

    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}"])
    return "\n".join(lines) + "\n"


def main() -> None:
    results = {}
    for scenario in SCENARIOS:
        results[scenario] = {}
        for model, _ in MODELS:
            path = (
                ROOT
                / "checkpoints"
                / scenario
                / model
                / f"{model}_predictions.xlsx"
            )
            if not path.is_file():
                raise FileNotFoundError(
                    f"Missing prediction workbook for {scenario}/{model}: {path}"
                )
            results[scenario][model] = {
                split: _read_split_metrics(path, split)
                for split in SPLITS
            }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(_format_table(results), encoding="utf-8")
    print(f"Saved table to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()