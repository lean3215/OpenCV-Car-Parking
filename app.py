"""Flask dashboard for the automated parking occupancy and tracking system."""

from __future__ import annotations

import atexit
import json
import logging
import os
from pathlib import Path

from flask import Flask, Response, jsonify, render_template
from parking_picker import pick_parking_slots

# =====================================================================
# INTERACTIVE SETUP MENU (Runs before the AI and Server load)
# =====================================================================
if __name__ == "__main__":
    print("\n" + "="*50)
    print(" AUTOMATED PARKING LOT OCCUPANCY SYSTEM")
    print("="*50)
    
    # 1. Ask Sir what video he wants to test
    video_file = input("Enter the video file name (e.g., carPark.mp4): ")
    video_path = f"data/videos/{video_file}"
    
    # 2. Automatically update config.json so the AI knows what video to process
    config_path = Path("config.json")
    if config_path.exists():
        with config_path.open("r", encoding="utf-8") as f:
            config_data = json.load(f)
        
        config_data["video_source"] = video_path
        
        with config_path.open("w", encoding="utf-8") as f:
            json.dump(config_data, f, indent=4)
        print(f"[SYSTEM] Automatically updated config.json to point to {video_path}")
    
    # 3. Ask Sir if he wants to draw the slots
    draw_new = input("Do you want to draw new parking slots? (y/n): ")
    if draw_new.lower() == 'y':
        # Automatically delete the old JSON to prevent array stacking crashes
        spaces_file = Path(config_data.get("parking_spaces_file", "data/parking_spaces.json"))
        if spaces_file.exists():
            spaces_file.unlink()
            print("[SYSTEM] Cleared old parking coordinates.")
        
        # Launch our new drag-and-drop tool
        pick_parking_slots(video_path, str(config_path))
        
    print("\n[SYSTEM] Loading AI Models and Starting Flask Server...")

# =====================================================================
# ORIGINAL APP.PY FLASK SERVER CODE
# =====================================================================

from parking.video_processor import VideoProcessor

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)

app = Flask(__name__)
# The processor now loads AFTER we updated the config.json above!
processor = VideoProcessor("config.json")


@app.get("/")
def dashboard():
    return render_template("dashboard.html")


@app.get("/video_feed")
def video_feed():
    return Response(
        processor.mjpeg_stream(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/api/status")
def api_status():
    return jsonify(processor.status())


@app.get("/api/events")
def api_events():
    return jsonify(processor.logger.events(limit=50)[::-1])


@app.get("/api/sessions")
def api_sessions():
    return jsonify(processor.logger.sessions(active_only=True)[::-1])


atexit.register(processor.stop)


if __name__ == "__main__":
    with Path("config.json").open("r", encoding="utf-8") as file:
        settings = json.load(file).get("server", {})
    processor.start()
    app.run(
        host=settings.get("host", "127.0.0.1"),
        port=int(settings.get("port", 5000)),
        debug=bool(settings.get("debug", False)),
        threaded=True,
        use_reloader=False,
    )