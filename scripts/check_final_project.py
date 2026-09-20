import csv
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS_PATH = PROJECT_ROOT / "results" / "test_metrics.csv"


def check_required_files() -> None:
    required_paths = [
        "README.md",
        "models/lung_unet.pt",
        "dataset/splits.csv",
        "dataset/uncertainty_ranking.csv",
        "dataset/user_study.csv",
        "results/model_evaluation.md",
        "results/annotation_workflow.md",
        "evaluate_model.py",
        "evaluate_annotation_workflow.py",
        "smart_annotator.py",
    ]
    missing = [name for name in required_paths if not (PROJECT_ROOT / name).is_file()]
    if missing:
        raise AssertionError("Missing required files: " + ", ".join(missing))


def check_test_metrics() -> None:
    with METRICS_PATH.open(newline="", encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))

    if len(rows) != 20:
        raise AssertionError(f"Expected 20 test results, found {len(rows)}")
    case_ids = {row["case_id"] for row in rows}
    if len(case_ids) != 20:
        raise AssertionError("Test result case IDs are not unique")

    for row in rows:
        for metric in ("dice", "iou", "precision", "sensitivity"):
            value = float(row[metric])
            if not 0.0 <= value <= 1.0:
                raise AssertionError(
                    f"Invalid {metric} value for {row['case_id']}: {value}"
                )


def check_failure_figures() -> None:
    figure_directory = PROJECT_ROOT / "outputs" / "failure_cases"
    figures = list(figure_directory.glob("*_failure.png"))
    if len(figures) < 3:
        raise AssertionError("Expected failure figures for three test cases")


def main() -> None:
    check_required_files()
    check_test_metrics()
    check_failure_figures()
    print("PASS: required project files are present")
    print("PASS: 20 held-out test results are valid")
    print("PASS: three failure-review figures are present")
    print("Final project check passed")


if __name__ == "__main__":
    main()
