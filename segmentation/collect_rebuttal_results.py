#!/usr/bin/env python3
"""Validate and collect all WACV rebuttal evaluation results.

The expected experiment matrix is intentionally defined here rather than
discovered from the filesystem.  This makes missing, duplicate, and misplaced
results hard failures instead of silently producing an incomplete table.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import pandas as pd


CONFIG = (
    "configs/cityscapes/mask2former_internimage_h_1024x1024_80k_mapillary2cityscapes.py"
)
CONVENTIONAL_METHODS = ("canny", "sobel", "sobel_per_channel", "fourier_high_pass")
SPARSITIES = tuple(Decimal(f"0.{level}") for level in range(10))
SEEDS = (0, 1, 2)

EXPECTED_DATASETS = (
    "cityscapes_val",
    "acdc_rain_val",
    "acdc_fog_val",
    "acdc_night_val",
    "acdc_snow_val",
    "darkzurich_val",
    "acdc_4_mean",
)

EXPECTED_NUM_SAMPLES = {
    "cityscapes_val": 500,
    "acdc_rain_val": 100,
    "acdc_fog_val": 100,
    "acdc_night_val": 106,
    "acdc_snow_val": 100,
    "darkzurich_val": 50,
    "acdc_4_mean": 4,
}

ACDC_SUBSETS = (
    "acdc_rain_val",
    "acdc_fog_val",
    "acdc_night_val",
    "acdc_snow_val",
)

WIDE_DATASETS = (
    ("cityscapes_val", "Cityscapes_val"),
    ("darkzurich_val", "DarkZurich_val"),
    ("acdc_4_mean", "ACDC_mean"),
    ("acdc_night_val", "ACDC_night_val"),
    ("acdc_rain_val", "ACDC_rain_val"),
    ("acdc_snow_val", "ACDC_snow_val"),
    ("acdc_fog_val", "ACDC_fog_val"),
)

REQUIRED_SOURCE_FIELDS = {
    "timestamp",
    "config",
    "checkpoint",
    "dataset",
    "metric",
    "mIoU",
    "mAcc",
    "aAcc",
    "seed",
    "preprocessing",
    "conventional_contrast_type",
    "depth",
    "sparsity",
    "num_samples",
    "forward_time_total_seconds",
    "forward_time_mean_seconds",
    "forward_time_num_passes",
    "details_json",
}

RESULT_FIELDS = (
    "family",
    "preprocessing",
    "conventional_method",
    "depth",
    "seed",
    "sparsity",
    "dataset",
    "metric",
    "mIoU",
    "mAcc",
    "aAcc",
    "num_samples",
    "forward_time_total_seconds",
    "forward_time_mean_seconds",
    "forward_time_num_passes",
    "timestamp",
    "config",
    "checkpoint",
    "training_dir",
    "source_csv",
    "details_json",
)

SUMMARY_FIELDS = (
    "family",
    "preprocessing",
    "conventional_method",
    "sparsity",
    "dataset",
    "n_seeds",
    "mIoU_mean",
    "mIoU_std",
    "mAcc_mean",
    "mAcc_std",
    "aAcc_mean",
    "aAcc_std",
)


class ValidationError(RuntimeError):
    """Raised when an expected result is missing, duplicated, or invalid."""


@dataclass(frozen=True)
class ModelSpec:
    family: str
    preprocessing: str
    conventional_method: str
    seed: int

    @property
    def depth(self) -> int:
        return 5 if self.family == "baseline" else 0

    def training_dir(self, project_root: Path) -> Path:
        work_dirs = project_root / "work_dirs"
        if self.family == "baseline":
            return (
                work_dirs / "baseline" / self.conventional_method / f"seed_{self.seed}"
            )
        if self.family == "color_opponency_isolated":
            return (
                work_dirs
                / "preprocessing"
                / "color_opponency_isolated"
                / f"seed_{self.seed}"
            )
        if self.family == "with_preprocessing":
            return (
                work_dirs
                / "preprocessing"
                / self.preprocessing
                / self.conventional_method
                / f"seed_{self.seed}"
            )
        raise AssertionError(f"Unhandled experiment family: {self.family}")

    def testing_dir(self, project_root: Path) -> Path:
        testing_root = (
            project_root / "work_dirs" / "testing_preprocessing_with_sparsity"
        )
        if self.family == "baseline":
            return (
                testing_root
                / "baseline"
                / self.conventional_method
                / f"seed_{self.seed}"
            )
        if self.family == "color_opponency_isolated":
            return testing_root / "color_opponency_isolated" / f"seed_{self.seed}"
        if self.family == "with_preprocessing":
            return (
                testing_root
                / self.preprocessing
                / self.conventional_method
                / f"seed_{self.seed}"
            )
        raise AssertionError(f"Unhandled experiment family: {self.family}")


def expected_models() -> Tuple[ModelSpec, ...]:
    """Return the 39 models in the same order as the Slurm arrays."""
    models: List[ModelSpec] = []

    for method in CONVENTIONAL_METHODS:
        for seed in SEEDS:
            models.append(ModelSpec("baseline", "baseline", method, seed))

    for seed in SEEDS:
        models.append(
            ModelSpec("color_opponency_isolated", "color_opponency", "none", seed)
        )

    for method in CONVENTIONAL_METHODS:
        for preprocessing in ("black_white", "color_opponency"):
            for seed in SEEDS:
                models.append(
                    ModelSpec("with_preprocessing", preprocessing, method, seed)
                )

    if len(models) != 39 or len(set(models)) != 39:
        raise AssertionError(
            "The rebuttal model matrix must contain exactly 39 unique models."
        )
    return tuple(models)


def _required_value(row: Mapping[str, str], field: str, source: Path) -> str:
    value = row.get(field)
    if value is None or value.strip() == "":
        raise ValidationError(f"{source}: empty required field {field!r}.")
    return value.strip()


def _parse_int(value: str, field: str, source: Path) -> int:
    try:
        return int(value)
    except ValueError as exc:
        raise ValidationError(
            f"{source}: {field} is not an integer: {value!r}."
        ) from exc


def _parse_decimal(value: str, field: str, source: Path) -> Decimal:
    try:
        parsed = Decimal(value)
    except InvalidOperation as exc:
        raise ValidationError(f"{source}: {field} is not numeric: {value!r}.") from exc
    if not parsed.is_finite():
        raise ValidationError(f"{source}: {field} is not finite: {value!r}.")
    return parsed


def _parse_metric(value: str, field: str, source: Path) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise ValidationError(f"{source}: {field} is not numeric: {value!r}.") from exc
    if not math.isfinite(parsed):
        raise ValidationError(f"{source}: {field} is not finite: {value!r}.")
    if not 0.0 <= parsed <= 1.0:
        raise ValidationError(f"{source}: {field} is outside [0, 1]: {value!r}.")
    return parsed


def _parse_positive_float(value: str, field: str, source: Path) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise ValidationError(f"{source}: {field} is not numeric: {value!r}.") from exc
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise ValidationError(
            f"{source}: {field} must be positive and finite: {value!r}.")
    return parsed


def _resolve_best_checkpoint(spec: ModelSpec, project_root: Path) -> Path:
    training_dir = spec.training_dir(project_root)
    checkpoints = sorted(
        path for path in training_dir.glob("best_mIoU_iter_*.pth") if path.is_file()
    )
    if len(checkpoints) != 1:
        raise ValidationError(
            f"{training_dir}: expected exactly one best_mIoU_iter_*.pth checkpoint, "
            f"found {len(checkpoints)}."
        )
    return checkpoints[0].resolve()


def _validate_acdc_mean(rows: Mapping[str, Mapping[str, object]], source: Path) -> None:
    mean_row = rows["acdc_4_mean"]
    for metric in ("mIoU", "mAcc", "aAcc"):
        expected = statistics.fmean(
            float(rows[dataset][metric]) for dataset in ACDC_SUBSETS
        )
        actual = float(mean_row[metric])
        if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-12):
            raise ValidationError(
                f"{source}: acdc_4_mean {metric}={actual!r}, expected {expected!r} "
                "from the four ACDC subset rows."
            )

    expected_time_total = sum(
        float(rows[dataset]["forward_time_total_seconds"])
        for dataset in ACDC_SUBSETS
    )
    expected_time_count = sum(
        int(rows[dataset]["forward_time_num_passes"])
        for dataset in ACDC_SUBSETS
    )
    if not math.isclose(
        float(mean_row["forward_time_total_seconds"]),
        expected_time_total,
        rel_tol=0.0,
        abs_tol=1e-9,
    ):
        raise ValidationError(f"{source}: invalid ACDC mean forward-time total.")
    if int(mean_row["forward_time_num_passes"]) != expected_time_count:
        raise ValidationError(f"{source}: invalid ACDC mean forward-pass count.")


def _read_one_result(
    spec: ModelSpec,
    sparsity: Decimal,
    project_root: Path,
) -> List[Dict[str, object]]:
    source = (
        spec.testing_dir(project_root)
        / f"sparsity_{sparsity}"
        / "post_validation_results.csv"
    )
    if not source.is_file():
        raise ValidationError(f"Missing expected result file: {source}")

    with source.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValidationError(f"{source}: missing CSV header.")
        missing_fields = REQUIRED_SOURCE_FIELDS.difference(reader.fieldnames)
        if missing_fields:
            missing = ", ".join(sorted(missing_fields))
            raise ValidationError(f"{source}: missing required columns: {missing}.")
        raw_rows = list(reader)

    if len(raw_rows) != len(EXPECTED_DATASETS):
        raise ValidationError(
            f"{source}: expected exactly {len(EXPECTED_DATASETS)} rows from one run, "
            f"found {len(raw_rows)}."
        )

    observed_datasets = [_required_value(row, "dataset", source) for row in raw_rows]
    counts = Counter(observed_datasets)
    expected_counts = Counter(EXPECTED_DATASETS)
    if counts != expected_counts:
        duplicates = sorted(dataset for dataset, count in counts.items() if count > 1)
        missing = sorted(set(EXPECTED_DATASETS).difference(counts))
        unexpected = sorted(set(counts).difference(EXPECTED_DATASETS))
        raise ValidationError(
            f"{source}: invalid dataset rows; missing={missing}, duplicates={duplicates}, "
            f"unexpected={unexpected}."
        )

    expected_checkpoint = _resolve_best_checkpoint(spec, project_root)
    parsed_by_dataset: Dict[str, Dict[str, object]] = {}
    timestamps = set()

    for raw_row in raw_rows:
        dataset = _required_value(raw_row, "dataset", source)
        timestamp = _required_value(raw_row, "timestamp", source)
        timestamps.add(timestamp)

        seed = _parse_int(_required_value(raw_row, "seed", source), "seed", source)
        if seed != spec.seed:
            raise ValidationError(f"{source}: seed={seed}, expected {spec.seed}.")

        preprocessing = _required_value(raw_row, "preprocessing", source)
        if preprocessing != spec.preprocessing:
            raise ValidationError(
                f"{source}: preprocessing={preprocessing!r}, expected {spec.preprocessing!r}."
            )

        conventional_method = (raw_row.get("conventional_contrast_type") or "").strip()
        expected_method = (
            "" if spec.conventional_method == "none" else spec.conventional_method
        )
        if conventional_method != expected_method:
            raise ValidationError(
                f"{source}: conventional_contrast_type={conventional_method!r}, "
                f"expected {expected_method!r}."
            )

        depth = _parse_int(_required_value(raw_row, "depth", source), "depth", source)
        if depth != spec.depth:
            raise ValidationError(f"{source}: depth={depth}, expected {spec.depth}.")

        actual_sparsity = _parse_decimal(
            _required_value(raw_row, "sparsity", source), "sparsity", source
        )
        if actual_sparsity != sparsity:
            raise ValidationError(
                f"{source}: sparsity={actual_sparsity}, expected {sparsity}."
            )

        checkpoint_text = _required_value(raw_row, "checkpoint", source)
        checkpoint = Path(checkpoint_text).expanduser().resolve()
        if checkpoint != expected_checkpoint:
            raise ValidationError(
                f"{source}: checkpoint={checkpoint}, expected {expected_checkpoint}."
            )

        metric_name = _required_value(raw_row, "metric", source)
        if metric_name != "mIoU":
            raise ValidationError(f"{source}: metric={metric_name!r}, expected 'mIoU'.")

        num_samples = _parse_int(
            _required_value(raw_row, "num_samples", source), "num_samples", source
        )
        expected_samples = EXPECTED_NUM_SAMPLES[dataset]
        if num_samples != expected_samples:
            raise ValidationError(
                f"{source}: {dataset} has num_samples={num_samples}, expected {expected_samples}."
            )

        config = _required_value(raw_row, "config", source)
        if config != CONFIG:
            raise ValidationError(f"{source}: config={config!r}, expected {CONFIG!r}.")

        details_json = _required_value(raw_row, "details_json", source)
        try:
            details = json.loads(details_json)
        except json.JSONDecodeError as exc:
            raise ValidationError(
                f"{source}: invalid details_json for {dataset}."
            ) from exc
        if not isinstance(details, dict):
            raise ValidationError(
                f"{source}: details_json for {dataset} is not an object."
            )

        m_iou = _parse_metric(
            _required_value(raw_row, "mIoU", source), "mIoU", source
        )
        m_acc = _parse_metric(
            _required_value(raw_row, "mAcc", source), "mAcc", source
        )
        a_acc = _parse_metric(
            _required_value(raw_row, "aAcc", source), "aAcc", source
        )
        forward_time_total = _parse_positive_float(
            _required_value(raw_row, "forward_time_total_seconds", source),
            "forward_time_total_seconds",
            source,
        )
        forward_time_mean = _parse_positive_float(
            _required_value(raw_row, "forward_time_mean_seconds", source),
            "forward_time_mean_seconds",
            source,
        )
        forward_time_count = _parse_int(
            _required_value(raw_row, "forward_time_num_passes", source),
            "forward_time_num_passes",
            source,
        )
        expected_forward_count = (
            sum(EXPECTED_NUM_SAMPLES[name] for name in ACDC_SUBSETS)
            if dataset == "acdc_4_mean"
            else num_samples
        )
        if forward_time_count != expected_forward_count:
            raise ValidationError(
                f"{source}: {dataset} has {forward_time_count} timed forwards, "
                f"expected {expected_forward_count}."
            )
        if not math.isclose(
            forward_time_mean,
            forward_time_total / forward_time_count,
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise ValidationError(
                f"{source}: {dataset} forward timing mean/total/count disagree."
            )

        parsed_by_dataset[dataset] = {
            "family": spec.family,
            "preprocessing": spec.preprocessing,
            "conventional_method": spec.conventional_method,
            "depth": spec.depth,
            "seed": spec.seed,
            "sparsity": str(sparsity),
            "dataset": dataset,
            "metric": metric_name,
            "mIoU": m_iou,
            "mAcc": m_acc,
            "aAcc": a_acc,
            "num_samples": num_samples,
            "forward_time_total_seconds": forward_time_total,
            "forward_time_mean_seconds": forward_time_mean,
            "forward_time_num_passes": forward_time_count,
            "timestamp": timestamp,
            "config": config,
            "checkpoint": str(expected_checkpoint),
            "training_dir": str(spec.training_dir(project_root).resolve()),
            "source_csv": str(source.resolve()),
            "details_json": details_json,
        }

    if len(timestamps) != 1:
        raise ValidationError(
            f"{source}: expected one run timestamp across all rows, found {sorted(timestamps)}."
        )

    _validate_acdc_mean(parsed_by_dataset, source)
    return [parsed_by_dataset[dataset] for dataset in EXPECTED_DATASETS]


def build_wide_dataframe(rows: Sequence[Mapping[str, object]]) -> pd.DataFrame:
    """Build the requested one-row-per-model/sparsity pandas dataset."""
    group_fields = (
        "family",
        "preprocessing",
        "conventional_method",
        "seed",
        "sparsity",
    )
    grouped: Dict[Tuple[object, ...], Dict[str, Mapping[str, object]]] = defaultdict(dict)
    for row in rows:
        key = tuple(row[field] for field in group_fields)
        dataset = str(row["dataset"])
        if dataset in grouped[key]:
            raise ValidationError(f"Duplicate wide row for {key}, {dataset}.")
        grouped[key][dataset] = row

    if len(grouped) != len(expected_models()) * len(SPARSITIES):
        raise ValidationError(
            f"Wide table has {len(grouped)} groups, expected "
            f"{len(expected_models()) * len(SPARSITIES)}."
        )

    wide_rows: List[Dict[str, object]] = []
    for key, by_dataset in grouped.items():
        family, preprocessing, method, seed, sparsity = key
        missing = set(EXPECTED_DATASETS).difference(by_dataset)
        if missing:
            raise ValidationError(f"Wide group {key} is missing datasets {sorted(missing)}.")

        wide: Dict[str, object] = {
            "Architecture": "Mask2Former",
            "Backbone": "InternImage-H",
            "seed": int(seed),
            "preprocessing": preprocessing,
            "method": "None" if method == "none" else method,
            "sparsity": float(sparsity),
        }
        for dataset, prefix in WIDE_DATASETS:
            source_row = by_dataset[dataset]
            for metric in ("mIoU", "mAcc", "aAcc"):
                wide[f"{prefix}_{metric}"] = float(source_row[metric])

        timed_rows = (
            by_dataset["cityscapes_val"],
            by_dataset["darkzurich_val"],
            by_dataset["acdc_4_mean"],
        )
        total_time = sum(
            float(row["forward_time_total_seconds"]) for row in timed_rows
        )
        total_passes = sum(
            int(row["forward_time_num_passes"]) for row in timed_rows
        )
        expected_passes = (
            EXPECTED_NUM_SAMPLES["cityscapes_val"]
            + EXPECTED_NUM_SAMPLES["darkzurich_val"]
            + sum(EXPECTED_NUM_SAMPLES[name] for name in ACDC_SUBSETS)
        )
        if total_passes != expected_passes:
            raise ValidationError(
                f"Wide group {key} has {total_passes} timed passes, "
                f"expected {expected_passes}."
            )
        wide["average_forward_pass_time_seconds"] = total_time / total_passes
        wide_rows.append(wide)

    dataframe = pd.DataFrame(wide_rows)
    leading = [
        "Architecture",
        "Backbone",
        "seed",
        "preprocessing",
        "method",
        "sparsity",
    ]
    timing = "average_forward_pass_time_seconds"
    metric_columns = [
        column for column in dataframe.columns if column not in {*leading, timing}
    ]
    dataframe = dataframe[leading + metric_columns + [timing]]
    dataframe.sort_values(
        ["preprocessing", "method", "seed", "sparsity"],
        inplace=True,
        kind="stable",
    )
    dataframe.reset_index(drop=True, inplace=True)
    if len(dataframe) != 390:
        raise ValidationError(f"Wide dataframe has {len(dataframe)} rows, expected 390.")
    return dataframe


def _atomic_write_dataframe(destination: Path, dataframe: pd.DataFrame) -> None:
    destination = destination.resolve()
    temporary_name = ""
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            newline="",
            encoding="utf-8",
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=destination.parent,
            delete=False,
        ) as handle:
            temporary_name = handle.name
            dataframe.to_csv(handle, index=False, na_rep="NaN")
        os.replace(temporary_name, destination)
    except Exception:
        if temporary_name:
            try:
                Path(temporary_name).unlink()
            except FileNotFoundError:
                pass
        raise


def collect_results(project_root: Path) -> List[Dict[str, object]]:
    project_root = project_root.expanduser().resolve()
    rows: List[Dict[str, object]] = []
    models = expected_models()
    for spec in models:
        for sparsity in SPARSITIES:
            rows.extend(_read_one_result(spec, sparsity, project_root))

    expected_rows = len(models) * len(SPARSITIES) * len(EXPECTED_DATASETS)
    if len(rows) != expected_rows:
        raise AssertionError(f"Collected {len(rows)} rows, expected {expected_rows}.")
    return rows


def summarize_results(rows: Sequence[Mapping[str, object]]) -> List[Dict[str, object]]:
    group_fields = (
        "family",
        "preprocessing",
        "conventional_method",
        "sparsity",
        "dataset",
    )
    grouped: Dict[Tuple[object, ...], List[Mapping[str, object]]] = defaultdict(list)
    group_order: List[Tuple[object, ...]] = []

    for row in rows:
        key = tuple(row[field] for field in group_fields)
        if key not in grouped:
            group_order.append(key)
        grouped[key].append(row)

    summaries: List[Dict[str, object]] = []
    for key in group_order:
        group = grouped[key]
        seeds = {int(row["seed"]) for row in group}
        if len(group) != len(SEEDS) or seeds != set(SEEDS):
            raise ValidationError(
                f"Summary group {key} has seeds={sorted(seeds)} and {len(group)} rows; "
                f"expected exactly {list(SEEDS)}."
            )

        summary: Dict[str, object] = dict(zip(group_fields, key))
        summary["n_seeds"] = len(group)
        for metric in ("mIoU", "mAcc", "aAcc"):
            values = [float(row[metric]) for row in group]
            summary[f"{metric}_mean"] = statistics.fmean(values)
            summary[f"{metric}_std"] = statistics.stdev(values)
        summaries.append(summary)

    expected_groups = 13 * len(SPARSITIES) * len(EXPECTED_DATASETS)
    if len(summaries) != expected_groups:
        raise AssertionError(
            f"Produced {len(summaries)} summary rows, expected {expected_groups}."
        )
    return summaries


def _atomic_write_csv(
    destination: Path,
    fieldnames: Sequence[str],
    rows: Iterable[Mapping[str, object]],
) -> None:
    destination = destination.resolve()
    if not destination.parent.is_dir():
        raise ValidationError(f"Output directory does not exist: {destination.parent}")

    temporary_name = ""
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            newline="",
            encoding="utf-8",
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=destination.parent,
            delete=False,
        ) as handle:
            temporary_name = handle.name
            writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="raise")
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary_name, destination)
    except Exception:
        if temporary_name:
            try:
                Path(temporary_name).unlink()
            except FileNotFoundError:
                pass
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="InternImage segmentation project root (defaults to this script's directory).",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Validate every expected result without writing aggregate CSV files.",
    )
    parser.add_argument(
        "--campaign",
        choices=("rebuttal", "reviewer"),
        default="rebuttal",
        help="rebuttal overwrites the original 39-model table; reviewer merges the five baselines.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.campaign == "reviewer":
        from collect_reviewer_baselines import main as collect_reviewer
        return collect_reviewer(args)
    project_root = args.project_root.expanduser().resolve()
    try:
        rows = collect_results(project_root)
        summaries = summarize_results(rows)
        wide_dataframe = build_wide_dataframe(rows)
    except ValidationError as exc:
        print(f"ERROR: {exc}")
        return 1

    print(
        f"Validated {len(expected_models())} models x {len(SPARSITIES)} sparsities x "
        f"{len(EXPECTED_DATASETS)} datasets = {len(rows)} result rows."
    )
    if args.check_only:
        print("Check-only mode: no files written.")
        return 0

    testing_root = project_root / "work_dirs" / "testing_preprocessing_with_sparsity"
    results_path = testing_root / "rebuttal_results.csv"
    summary_path = testing_root / "rebuttal_summary.csv"
    wide_path = project_root / "REBUTTAL_RESULTS.csv"
    try:
        _atomic_write_csv(results_path, RESULT_FIELDS, rows)
        _atomic_write_csv(summary_path, SUMMARY_FIELDS, summaries)
        _atomic_write_dataframe(wide_path, wide_dataframe)
    except (OSError, ValidationError) as exc:
        print(f"ERROR: could not write aggregate CSV files: {exc}")
        return 1

    print(f"Wrote {results_path}")
    print(f"Wrote {summary_path}")
    print(f"Wrote {wide_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
