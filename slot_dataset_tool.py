"""Extract and interactively label parking-slot crops for MobileNetV3.

Examples:
    python slot_dataset_tool.py extract --every-seconds 2
    python slot_dataset_tool.py label
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import cv2

from parking.parking_spaces import load_parking_spaces
from parking.slot_crops import crop_parking_space

FIELDS = ["image", "video", "frame_number", "slot_id", "label"]
LABEL_KEYS = {
    ord("o"): "occupied",
    ord("v"): "vacant",
    ord("u"): "unknown",
}


def write_manifest(path: Path, rows: list[dict[str, str]]) -> None:
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def extract(args) -> None:
    with Path(args.config).open("r", encoding="utf-8") as file:
        config = json.load(file)
    video = Path(args.video or config["video_source"])
    output = Path(args.output)
    manifest = output / "manifest.csv"
    if manifest.exists() and not args.overwrite:
        raise SystemExit(
            f"{manifest} already exists; use --overwrite to replace the dataset"
        )
    output.mkdir(parents=True, exist_ok=True)
    unlabelled = output / "unlabelled"
    unlabelled.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise SystemExit(f"Unable to open {video}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    spaces = load_parking_spaces(config["parking_spaces_file"], (width, height))
    interval = max(1, int(round(args.every_seconds * fps)))
    rows: list[dict[str, str]] = []
    frame_number = 0
    sampled_frames = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if frame_number % interval == 0:
            for space in spaces:
                filename = f"frame_{frame_number:07d}_{space.id}.jpg"
                relative = Path("unlabelled") / filename
                cv2.imwrite(
                    str(output / relative),
                    crop_parking_space(frame, space),
                    [cv2.IMWRITE_JPEG_QUALITY, 92],
                )
                rows.append(
                    {
                        "image": relative.as_posix(),
                        "video": str(video),
                        "frame_number": str(frame_number),
                        "slot_id": space.id,
                        "label": "",
                    }
                )
            sampled_frames += 1
            if args.max_sampled_frames and sampled_frames >= args.max_sampled_frames:
                break
        frame_number += 1
    capture.release()
    write_manifest(manifest, rows)
    print(f"Extracted {len(rows)} crops from {sampled_frames} frames into {output}")


def label(args) -> None:
    output = Path(args.output)
    manifest = output / "manifest.csv"
    if not manifest.exists():
        raise SystemExit(f"Manifest not found: {manifest}")
    with manifest.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    pending = [index for index, row in enumerate(rows) if not row["label"]]
    if not pending:
        print("All crops are already labelled")
        return
    window = "Slot Dataset Labeller"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    for position, index in enumerate(pending, start=1):
        row = rows[index]
        image = cv2.imread(str(output / row["image"]))
        if image is None:
            continue
        canvas = cv2.resize(image, (448, 448), interpolation=cv2.INTER_NEAREST)
        cv2.rectangle(canvas, (0, 0), (448, 62), (15, 15, 15), -1)
        cv2.putText(
            canvas,
            f"{row['slot_id']}  {position}/{len(pending)}",
            (12, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            canvas,
            "O occupied | V vacant | U unknown | S skip | Q quit",
            (12, 51),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (80, 210, 255),
            1,
        )
        cv2.imshow(window, canvas)
        key = cv2.waitKey(0) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break
        label_name = LABEL_KEYS.get(key) or LABEL_KEYS.get(key + 32)
        if not label_name:
            continue
        destination_dir = output / label_name
        destination_dir.mkdir(parents=True, exist_ok=True)
        source = output / row["image"]
        destination = destination_dir / source.name
        source.replace(destination)
        row["image"] = destination.relative_to(output).as_posix()
        row["label"] = label_name
        write_manifest(manifest, rows)
    cv2.destroyAllWindows()
    write_manifest(manifest, rows)
    labelled = sum(bool(row["label"]) for row in rows)
    print(f"Labelled {labelled}/{len(rows)} crops")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    extract_parser = subparsers.add_parser("extract")
    extract_parser.add_argument("--config", default="config.json")
    extract_parser.add_argument("--video")
    extract_parser.add_argument("--output", default="data/slot_dataset")
    extract_parser.add_argument("--every-seconds", type=float, default=2.0)
    extract_parser.add_argument("--max-sampled-frames", type=int)
    extract_parser.add_argument("--overwrite", action="store_true")
    extract_parser.set_defaults(function=extract)
    label_parser = subparsers.add_parser("label")
    label_parser.add_argument("--output", default="data/slot_dataset")
    label_parser.set_defaults(function=label)
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
