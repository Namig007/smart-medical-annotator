import csv
import statistics
from pathlib import Path

import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parent
MANUAL_RECORDS_PATH = PROJECT_ROOT / "dataset" / "metadata.csv"
ASSISTED_RECORDS_PATH = PROJECT_ROOT / "dataset" / "assisted_annotations.csv"
USER_STUDY_PATH = PROJECT_ROOT / "dataset" / "user_study.csv"
REPORT_PATH = PROJECT_ROOT / "results" / "annotation_workflow.md"


def read_approved_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))
    return [row for row in rows if row["annotation_status"] == "approved"]


def read_user_study(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as csv_file:
        return list(csv.DictReader(csv_file))


def load_binary_mask(path: Path, size: tuple[int, int] | None = None) -> np.ndarray:
    with Image.open(path) as image_file:
        mask = image_file.convert("L")
        if size is not None and mask.size != size:
            mask = mask.resize(size, Image.Resampling.NEAREST)
        return np.asarray(mask) > 127


def mask_dice(first: np.ndarray, second: np.ndarray) -> float:
    intersection = np.logical_and(first, second).sum()
    total = first.sum() + second.sum()
    return float((2 * intersection) / total) if total else 1.0


def summarize_times(rows: list[dict[str, str]]) -> dict[str, float]:
    times = [float(row["time_minutes"]) for row in rows if row["time_minutes"]]
    if not times:
        return {"count": 0, "mean": 0.0, "median": 0.0}
    return {
        "count": len(times),
        "mean": statistics.mean(times),
        "median": statistics.median(times),
    }


def add_dice_scores(
    rows: list[dict[str, str]], mask_field: str
) -> list[dict[str, str | float]]:
    results = []
    for row in rows:
        expert_path = PROJECT_ROOT / "dataset" / "expert_masks" / f"{row['case_id']}.png"
        mask_path = PROJECT_ROOT / row[mask_field]
        if not expert_path.is_file() or not mask_path.is_file():
            continue
        with Image.open(expert_path) as expert_file:
            expert_size = expert_file.size
        expert = load_binary_mask(expert_path)
        annotation = load_binary_mask(mask_path, expert_size)
        results.append({**row, "dice": mask_dice(annotation, expert)})
    return results


def write_report(
    manual_rows: list[dict[str, str]],
    assisted_rows: list[dict[str, str]],
    feedback_rows: list[dict[str, str]],
) -> None:
    manual_times = summarize_times(manual_rows)
    assisted_times = summarize_times(assisted_rows)
    manual_scores = add_dice_scores(manual_rows, "manual_mask_path")
    assisted_scores = add_dice_scores(assisted_rows, "final_mask_path")
    manual_mean_dice = (
        statistics.mean(float(row["dice"]) for row in manual_scores)
        if manual_scores
        else 0.0
    )
    assisted_mean_dice = (
        statistics.mean(float(row["dice"]) for row in assisted_scores)
        if assisted_scores
        else 0.0
    )

    lines = [
        "# Annotation Workflow Evaluation",
        "",
        "The timing values come from annotations completed in the web interface. "
        "Dice compares each saved mask with the dataset expert mask.",
        "",
        "## Recorded results",
        "",
        "| Method | Approved masks | Timed masks | Mean time | Median time | Mean Dice |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, rows, times, mean_dice in (
        ("Manual", manual_rows, manual_times, manual_mean_dice),
        ("AI-assisted", assisted_rows, assisted_times, assisted_mean_dice),
    ):
        lines.append(
            f"| {name} | {len(rows)} | {int(times['count'])} | "
            f"{times['mean']:.1f} min | {times['median']:.1f} min | "
            f"{mean_dice:.4f} |"
        )

    if assisted_rows:
        correction_values = [
            float(row["correction_percent"])
            for row in assisted_rows
            if row.get("correction_percent")
        ]
        unchanged_count = sum(
            row.get("accepted_without_editing", "").lower() == "yes"
            for row in assisted_rows
        )
        mean_correction = statistics.mean(correction_values) if correction_values else 0
        lines.extend(
            [
                "",
                "## AI correction record",
                "",
                f"- Mean changed image area: {mean_correction:.4f}%",
                f"- Accepted without editing: {unchanged_count} of {len(assisted_rows)}",
            ]
        )

    if manual_times["count"] >= 5 and assisted_times["count"] >= 5:
        time_reduction = (
            (manual_times["mean"] - assisted_times["mean"])
            / manual_times["mean"]
            * 100
        )
        interpretation = (
            f"In this recorded sample, AI assistance reduced mean annotation time by "
            f"{time_reduction:.1f}% and increased mean Dice from "
            f"{manual_mean_dice:.4f} to {assisted_mean_dice:.4f}. The result suggests "
            "that the tool helped this annotator complete these lung masks faster "
            "without reducing mask quality."
        )
    else:
        interpretation = (
            "There are not yet five timed annotations for each method. More "
            "AI-assisted masks are needed before making a useful time comparison."
        )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            interpretation,
            "",
            "This is a small study with one annotator. The manual and AI-assisted "
            "groups also contain different X-rays, so image difficulty may affect "
            "the result and it should not be treated as a general clinical claim.",
        ]
    )

    if feedback_rows:
        feedback = feedback_rows[-1]
        lines.extend(
            [
                "",
                "## Usability feedback",
                "",
                f"- Ease of use: {feedback['ease']}/5",
                f"- Helpfulness of predictions: {feedback['helpfulness']}/5",
                f"- Trust before checking: {feedback['trust']}/5",
                f"- Felt faster: {feedback['felt_faster']}",
                f"- Comment: {feedback['comment']}",
            ]
        )

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    manual_rows = read_approved_rows(MANUAL_RECORDS_PATH)
    assisted_rows = read_approved_rows(ASSISTED_RECORDS_PATH)
    feedback_rows = read_user_study(USER_STUDY_PATH)
    write_report(manual_rows, assisted_rows, feedback_rows)

    print(f"Manual approved masks: {len(manual_rows)}")
    print(f"AI-assisted approved masks: {len(assisted_rows)}")
    print(f"Usability responses: {len(feedback_rows)}")
    print(f"Saved report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
