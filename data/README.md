# Automated Parking Lot Occupancy and Tracking System

A university-level computer-vision application that monitors parking spaces in a fixed-camera video. It detects supported road vehicles with YOLOv8n, maintains temporary vehicle IDs with ByteTrack, confirms parking through dwell time, and records slot events in local CSV files.

**📹 Demo Video:** [INSERT YOUR GOOGLE DRIVE LINK HERE]

## 🚀 Features
* **Interactive Drag-and-Drop Setup:** Quickly map out parking slots on any new video feed using a custom OpenCV bounding box tool.
* **Automated Pipeline:** A single master script (`app.py`) handles video selection, coordinate saving, and server boot-up.
* **Real-Time Dashboard:** A Flask-based web interface streams annotated MJPEG video and live occupancy metrics.

## 🛠️ Installation

Python 3.10 or newer is required.
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt