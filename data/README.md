# Local Data

This directory separates reproducible configuration from local/generated data.

Committed:

- `parking_spaces.json`: polygon coordinates for the configured fixed camera.
- `.gitkeep` files: preserve empty runtime directories.

Ignored:

- `videos/`: local MP4 or camera recordings.
- `slot_dataset/`: generated and labelled training crops.
- `snapshots/`: runtime images.
- `events.csv` and `parking_sessions.csv`: runtime history.
- Evaluation predictions and reports.

Add your own video to `data/videos/` and update `video_source` in
`config.json`. Do not commit recordings unless you have permission to publish
them.

