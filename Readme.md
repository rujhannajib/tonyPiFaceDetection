# TonyPi Visual Face Detection Servoing

**CMPEN 497 – Humanoid Robotics, Spring 2026**
Penn State University — Instructors: Dr. Yanxi Liu, Dr. Robert Collins
Author: Muhammad Rujhan Najib Bin Fauzi Najib (mpf5654@psu.edu)

## Overview

This project programs the TonyPi humanoid robot to visually track human faces using its head-mounted camera. Faces are detected with a Haar cascade classifier, the largest detected face is selected as the tracking target, and a PID controller adjusts the robot's head (pan/tilt) to keep that face centered in frame.

## Features

- Real-time face detection via OpenCV Haar cascade classifier
- Grayscale + downscaled frame processing for reduced computational load
- Largest-face selection heuristic for target tracking
- Hysteresis zone to prevent jittery, unnecessary head movement
- Dual PID controllers (pan and tilt) for smooth head servoing
- "Last known position" hold behavior when tracking is lost

## How It Works

### 1. Face Detection and Tuning

- Each frame is converted to grayscale and downscaled to half resolution to speed up processing.
- `cv2.CascadeClassifier.detectMultiScale()` locates candidate face bounding boxes with:
  - **scaleFactor = 1.2** — chosen over a more aggressive reduction (e.g. 0.5) to reliably catch faces before they leave frame while staying fast enough for real-time use.
  - **minNeighbors = 3** — balances detection reliability against false positives.
  - **minSize = (20, 20)** — filters out tiny candidate regions, reducing wasted computation and extending effective detection range for distant faces.
- Detected bounding boxes are rescaled back to original frame resolution before being passed to the motion control function.

### 2. Motion and Movement

- `do_motion()` selects which face to track and drives the PID controllers. If no face is detected, no motion occurs.
- **Selection criteria:** largest face wins over centermost face, since size correlates with proximity — mirroring the instinct to react to the nearest presence first.
- The offset between the selected face's center and the frame center is computed.
- A **hysteresis zone of (125, 125)** suppresses head movement for small offsets, keeping the face reasonably centered without constant micro-adjustments.
- If the offset exceeds the hysteresis zone, the PID controller fires a correction.
- **Movement duration: 250ms** per correction, for smooth head motion.
- If the tracked face disappears, the head holds its last known position rather than resetting or searching.

### 3. PID Control

Two independent PID controllers run at startup — one for pan, one for tilt:

| Axis | P   | I | D    |
|------|-----|---|------|
| Pan  | 0.2 | 0 | 0.25 |
| Tilt | 0.3 | 0 | 0.25 |

- **P** was tuned by increasing it until oscillation onset, then halving that value.
- **D** was increased until head motion became smooth and stable.
- **I** was left at 0 — steady-state error correction wasn't needed for this task.
- The frame center is the PID target; the detected face's center is the feedback signal. Controller output is added to the servo's current position to compute the new commanded position.

## Known Issues

- **Abrupt initial movement:** the first head motion is noticeably jerky. Adjusting the duration in `reset_motion()` did not resolve this.
- **Detection speed vs. fast motion:** detection performance falls below the threshold needed to track fast-moving subjects; scale factor and `minNeighbors` tuning mitigates but doesn't eliminate this.
- **Lighting/angle sensitivity:** reliable detection requires a fully upright, well-lit face — minor angle or lighting changes cause detection to fail.

## Deliverables

- Project writeup
- `robot_starter.py` — Python implementation
- Video demonstration