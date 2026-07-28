# Training and Evaluation

## Important limitation

The included MobileNetV3 checkpoint was trained on one clear-weather video from
one fixed camera. Its reported metrics do not establish rain, fog, nighttime,
or cross-camera generalization.

## Extract crops

Add a video locally and configure `video_source`, then run:

```powershell
python slot_dataset_tool.py extract --every-seconds 2
```

The crop dataset is generated under `data/slot_dataset/` and is intentionally
not committed.

## Label crops

```powershell
python slot_dataset_tool.py label
```

Controls:

- `O`: occupied
- `V`: vacant
- `U`: unknown
- `S`: skip
- `Q`: save and quit

## Train MobileNetV3

CPU-friendly cached transfer learning:

```powershell
python train_slot_classifier.py --epochs 30 --batch-size 64
```

GPU fine-tuning:

```powershell
python train_slot_classifier.py --epochs 30 --freeze-backbone-epochs 5
```

The split is grouped by sampled video frame to reduce leakage between
near-identical crops. Inverse-frequency class weights and balanced-accuracy
checkpoint selection reduce bias toward the majority class.

## Evaluate sequential occupancy

```powershell
python evaluate_occupancy.py \
  --ground-truth data/slot_dataset/manifest.csv
```

PowerShell also accepts the command on one line. Evaluation processes every
video frame so dwell, confirmation, and grace behavior remain active. Generated
reports are local and ignored by Git.

## Current checkpoint

See `models/training_metrics.json` for the recorded dataset size, validation
metrics, runtime crop accuracy, speed, and limitations.

