# Pencil Sketch Error Detector

This project compares a correct reference sketch with an uploaded image or a live camera frame, aligns the drawing so zoom and rotation do not count as mistakes, and highlights only real mismatched regions in red.

## What it does

- Ignores moderate zoom, shift, and rotation by aligning the sketch to the reference first.
- Marks missing strokes, extra strokes, and shape mismatches in red.
- Supports uploaded images and real-time webcam checking.
- Includes a training script for a Siamese model that learns "same drawing under transformation" versus "drawing with real defects".

## Install

```bash
pip install -r requirements.txt
```

## Run the web app

```bash
python app.py
```

Open `http://127.0.0.1:5000`.

## Compare two images from the command line

```bash
python predict.py --reference path/to/reference.png --image path/to/sketch.png --output comparison.png
```

## Run live webcam checking

```bash
python webcam_predict.py --reference path/to/reference.png
```

Press `c` to compare the current camera frame and `q` to quit.

## Train a model

Put only correct clean sketches in a dataset folder, for example:

```text
dataset/
  circle_01.png
  face_01.png
  house_01.png
```

Then run:

```bash
python train_sketch_model.py --dataset dataset --output models/sketch_siamese.keras
```

The trainer creates positive pairs by rotating and zooming the same sketch, and negative pairs by adding synthetic defects such as erased strokes and extra pencil lines.
