"""Interactive four-point polygon picker for parking spaces."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from parking.parking_spaces import (
    ParkingSpace,
    load_parking_spaces,
    save_parking_spaces,
)


class ParkingPicker:
    def __init__(self, frame: np.ndarray, output_file: str | Path):
        self.frame = frame
        self.output_file = Path(output_file)
        height, width = frame.shape[:2]
        self.frame_size = (width, height)
        self.spaces = load_parking_spaces(self.output_file, self.frame_size)
        self.current_points: list[tuple[int, int]] = []
        self.window = "Parking Space Picker"

    def mouse(self, event, x, y, _flags, _parameter) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            self.current_points.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN:
            for index in range(len(self.spaces) - 1, -1, -1):
                if self.spaces[index].contains((x, y)):
                    del self.spaces[index]
                    break

    def next_id(self) -> str:
        used = {space.id for space in self.spaces}
        number = 1
        while f"A{number:02d}" in used:
            number += 1
        return f"A{number:02d}"

    def display(self) -> np.ndarray:
        canvas = self.frame.copy()
        for space in self.spaces:
            cv2.polylines(canvas, [space.contour], True, (40, 210, 70), 2)
            cv2.putText(
                canvas,
                space.id,
                space.points[0],
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (40, 210, 70),
                2,
            )
        if self.current_points:
            points = np.asarray(self.current_points, dtype=np.int32)
            cv2.polylines(canvas, [points], False, (0, 210, 255), 2)
            for point in self.current_points:
                cv2.circle(canvas, point, 4, (0, 210, 255), -1)
        help_text = (
            "Left click: point | Enter: finish | Right click: delete | "
            "S: save | R: reset | Q/Esc: quit"
        )
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 38), (20, 20, 20), -1)
        cv2.putText(
            canvas,
            help_text,
            (12, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.53,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )
        return canvas

    def run(self) -> None:
        cv2.namedWindow(self.window)
        cv2.setMouseCallback(self.window, self.mouse)
        while True:
            cv2.imshow(self.window, self.display())
            key = cv2.waitKey(20) & 0xFF
            if key in (13, 10) and len(self.current_points) >= 3:
                self.spaces.append(
                    ParkingSpace(self.next_id(), tuple(self.current_points))
                )
                self.current_points.clear()
            elif key in (ord("s"), ord("S")):
                save_parking_spaces(self.output_file, self.spaces, self.frame_size)
                print(f"Saved {len(self.spaces)} spaces to {self.output_file}")
            elif key in (ord("r"), ord("R")):
                self.spaces.clear()
                self.current_points.clear()
            elif key in (ord("q"), ord("Q"), 27):
                break
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "video", nargs="?", help="Video path; defaults to config.json video_source"
    )
    parser.add_argument("--config", default="config.json")
    args = parser.parse_args()
    with Path(args.config).open("r", encoding="utf-8") as file:
        config = json.load(file)
    source = args.video or config.get("video_source", "data/videos/carPark.mp4")
    source = int(source) if str(source).isdigit() else source
    capture = cv2.VideoCapture(source)
    ok, frame = capture.read()
    capture.release()
    if not ok:
        raise SystemExit(f"Could not read the first frame from: {source}")
    ParkingPicker(
        frame, config.get("parking_spaces_file", "data/parking_spaces.json")
    ).run()


if __name__ == "__main__":
    main()
