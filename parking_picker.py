"""Interactive drag-and-drop picker for parking spaces."""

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

# Global variables for the mouse tracker
drawing = False
ix, iy = -1, -1
temp_img = None
clean_img = None
drawn_rects = []

def mouse_callback(event, x, y, flags, param):
    global drawing, ix, iy, temp_img, clean_img, drawn_rects

    # 1. When you click, start drawing
    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        ix, iy = x, y

    # 2. When dragging, show a BLUE box
    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            temp_img = clean_img.copy()
            cv2.rectangle(temp_img, (ix, iy), (x, y), (255, 0, 0), 2)

    # 3. When you let go, lock it in as a GREEN box
    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        x1, y1 = min(ix, x), min(iy, y)
        x2, y2 = max(ix, x), max(iy, y)
        
        # Prevent accidental tiny clicks
        if x2 - x1 > 10 and y2 - y1 > 10:
            drawn_rects.append((x1, y1, x2, y2))
            cv2.rectangle(clean_img, (x1, y1), (x2, y2), (40, 210, 70), 2)
            temp_img = clean_img.copy()

def pick_parking_slots(video_path, config_path="config.json"):
    global temp_img, clean_img, drawn_rects
    drawn_rects = [] 
    
    with Path(config_path).open("r", encoding="utf-8") as file:
        config = json.load(file)
        
    output_file = Path(config.get("parking_spaces_file", "data/parking_spaces.json"))
    
    cap = cv2.VideoCapture(video_path)
    ok, frame = cap.read()
    cap.release()
    
    if not ok:
        print(f"Error: Could not read video {video_path}")
        return

    # Resize to fit the screen
    frame = cv2.resize(frame, (1280, 720))
    clean_img = frame.copy()
    temp_img = frame.copy()
    
    window_name = "Draw Slots (Drag Mouse -> Green Box). Press S to save."
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, mouse_callback)
    
    print("\n" + "="*50)
    print("--- DRAWING MODE ---")
    print("1. Click and drag a BLUE box over a parking slot.")
    print("2. Let go of the mouse. The box will turn GREEN.")
    print("3. Press 's' to Save all boxes and start the app.")
    print("4. Press ESC to cancel without saving.")
    print("="*50 + "\n")

    while True:
        cv2.imshow(window_name, temp_img)
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('s') or key == ord('S'):
            break
        elif key == 27: # ESC key
            drawn_rects = []
            break
            
    cv2.destroyAllWindows()
    
    # Save the locked-in green boxes
    if len(drawn_rects) > 0:
        spaces = []
        for i, rect in enumerate(drawn_rects):
            x1, y1, x2, y2 = rect
            # Convert to the 4-corner format the AI requires
            points = ((x1, y1), (x2, y1), (x2, y2), (x1, y2))
            space_id = f"A{i+1:02d}"
            spaces.append(ParkingSpace(space_id, points))
            
        save_parking_spaces(output_file, spaces, (frame.shape[1], frame.shape[0]))
        print(f"[SYSTEM] Successfully saved {len(spaces)} spaces to {output_file}")
    else:
        print("[SYSTEM] No spaces saved.")

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", nargs="?", help="Video path")
    parser.add_argument("--config", default="config.json")
    args = parser.parse_args()
    
    with Path(args.config).open("r", encoding="utf-8") as file:
        config = json.load(file)
        
    source = args.video or config.get("video_source", "data/videos/test.mp4")
    pick_parking_slots(source, args.config)

if __name__ == "__main__":
    main()