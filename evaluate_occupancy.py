"""Evaluate slot occupancy against a labelled manifest or ground-truth CSV."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import cv2

from parking.camera_stability import CameraStabilityMonitor
from parking.occupancy import OccupancyManager, SpaceState
from parking.overhead_fallback import OverheadAppearanceDetector
from parking.parking_spaces import load_parking_spaces
from parking.preprocessing import FramePreprocessor
from parking.slot_classifier import SlotOccupancyClassifier
from parking.weather import FrameQualityMonitor, WeatherCondition


def normalized_state(state: SpaceState) -> str:
    if state in (SpaceState.OCCUPIED, SpaceState.VACANT_CANDIDATE):
        return "occupied"
    if state == SpaceState.UNKNOWN:
        return "unknown"
    return "vacant"


def safe_divide(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.json")
    parser.add_argument(
        "--ground-truth",
        required=True,
        help="CSV with frame_number, slot_id and label/state columns",
    )
    parser.add_argument("--video")
    parser.add_argument("--output", default="data/evaluation_report.json")
    parser.add_argument("--predictions", default="data/evaluation_predictions.csv")
    parser.add_argument("--warmup-seconds", type=float, default=2.0)
    args = parser.parse_args()

    with Path(args.config).open("r", encoding="utf-8") as file:
        config = json.load(file)
    with Path(args.ground_truth).open("r", newline="", encoding="utf-8") as file:
        truth_rows = []
        for row in csv.DictReader(file):
            label = (row.get("label") or row.get("state") or "").lower()
            if label in {"occupied", "vacant", "unknown"}:
                truth_rows.append(
                    {
                        "frame_number": int(row["frame_number"]),
                        "slot_id": row["slot_id"],
                        "label": label,
                    }
                )
    if not truth_rows:
        raise SystemExit("No labelled occupied/vacant/unknown rows found")
    truth_by_frame: dict[int, list[dict]] = {}
    for row in truth_rows:
        truth_by_frame.setdefault(row["frame_number"], []).append(row)

    source = args.video or config["video_source"]
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise SystemExit(f"Unable to open {source}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(config.get("processing_width", capture.get(3)))
    height = int(config.get("processing_height", capture.get(4)))
    spaces = load_parking_spaces(config["parking_spaces_file"], (width, height))
    occupancy = OccupancyManager(spaces, config.get("occupancy"))
    quality_monitor = FrameQualityMonitor(config.get("weather_quality"))
    camera_monitor = CameraStabilityMonitor(config.get("camera_stability"))
    preprocessor = FramePreprocessor(config.get("preprocessing"))
    appearance = OverheadAppearanceDetector(spaces, config.get("overhead_fallback"))
    classifier = None
    classifier_config = config.get("slot_classifier", {})
    classifier_path = Path(
        classifier_config.get("model_path", "models/slot_mobilenet_v3.pt")
    )
    if classifier_config.get("enabled") and classifier_path.exists():
        classifier = SlotOccupancyClassifier(
            spaces,
            classifier_path,
            classifier_config.get("occupied_threshold", 0.75),
            classifier_config.get("input_size"),
        )
    classifier_interval = max(
        1, int(classifier_config.get("inference_interval_frames", 1))
    )
    cached_classifier_vehicles = []

    maximum_frame = max(truth_by_frame)
    warmup_frames = int(args.warmup_seconds * fps)
    results = []
    frame_number = 0
    while frame_number <= maximum_frame:
        ok, frame = capture.read()
        if not ok:
            break
        frame = cv2.resize(frame, (width, height))
        quality = quality_monitor.assess(frame)
        stability = camera_monitor.assess(frame)
        processed = preprocessor.process(frame, quality)
        if not quality.usable:
            vehicles = []
        elif classifier is not None:
            if frame_number % classifier_interval == 0:
                cached_classifier_vehicles, _predictions = classifier.detect(processed)
            vehicles = cached_classifier_vehicles
        else:
            vehicles = appearance.detect(processed)
        occupancy.update(
            vehicles,
            frame_number / fps,
            quality_usable=quality.usable and stability.stable,
            degraded_weather=quality.condition != WeatherCondition.NORMAL,
        )
        if frame_number >= warmup_frames:
            for truth in truth_by_frame.get(frame_number, []):
                runtime = occupancy.runtime.get(truth["slot_id"])
                if runtime is None:
                    continue
                results.append(
                    {
                        "frame_number": str(frame_number),
                        "slot_id": truth["slot_id"],
                        "actual": truth["label"],
                        "predicted": normalized_state(runtime.state),
                    }
                )
        frame_number += 1
    capture.release()
    if not results:
        raise SystemExit("No ground-truth rows remained after warmup")

    output_predictions = Path(args.predictions)
    output_predictions.parent.mkdir(parents=True, exist_ok=True)
    with output_predictions.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["frame_number", "slot_id", "actual", "predicted"],
        )
        writer.writeheader()
        writer.writerows(results)

    confusion = Counter((row["actual"], row["predicted"]) for row in results)
    evaluated = [row for row in results if row["actual"] in {"occupied", "vacant"}]
    true_positive = sum(
        row["actual"] == "occupied" and row["predicted"] == "occupied"
        for row in evaluated
    )
    false_positive = sum(
        row["actual"] == "vacant" and row["predicted"] == "occupied"
        for row in evaluated
    )
    false_negative = sum(
        row["actual"] == "occupied" and row["predicted"] != "occupied"
        for row in evaluated
    )
    correct = sum(row["actual"] == row["predicted"] for row in evaluated)
    precision = safe_divide(true_positive, true_positive + false_positive)
    recall = safe_divide(true_positive, true_positive + false_negative)
    report = {
        "samples": len(results),
        "evaluated_binary_samples": len(evaluated),
        "accuracy": round(safe_divide(correct, len(evaluated)), 4),
        "occupied_precision": round(precision, 4),
        "occupied_recall": round(recall, 4),
        "occupied_f1": round(
            safe_divide(2 * precision * recall, precision + recall), 4
        ),
        "unknown_predictions": sum(row["predicted"] == "unknown" for row in results),
        "confusion": {
            f"{actual}->{predicted}": count
            for (actual, predicted), count in sorted(confusion.items())
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Predictions: {output_predictions}")
    print(f"Report: {output}")


if __name__ == "__main__":
    main()
