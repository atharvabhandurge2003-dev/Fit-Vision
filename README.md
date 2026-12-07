# FitVision

FitVision counts bicep curls, squats, and push-ups from a webcam or a recorded video. It overlays body landmarks, joint angles, and descriptive form cues, then saves each workout to a local SQLite database. A Streamlit dashboard shows session history and repetition totals.

![FitVision dashboard showing 15 repetitions from three sample workouts](docs/dashboard.png)

## Installation

Tested with Python 3.12 on Ubuntu using MediaPipe Pose Landmarker Lite on CPU. Run these commands from this repository.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt

mkdir -p models
curl -fL https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task \
  -o models/pose_landmarker_lite.task
```

If OpenCV reports that `libGL.so.1` is missing, install Ubuntu's `libgl1` package. Use one OpenCV wheel per environment. The requirements already include the contrib build.

## Run a workout

Position the camera to show one person from the side. Choose the anatomical side facing the camera. Start in the extended position and press **Q** or **Esc** in the preview to finish and save the session.

```bash
python main.py --camera 0 --exercise curl --side left
```

Analyze a constant-frame-rate recording without opening a window. The example opts in to writing an annotated MP4.

```bash
python main.py --video input/squats.mp4 --exercise squat --side right \
  --headless --output output/squats-annotated.mp4
```

Run `python main.py --help` for threshold, smoothing, model, and visibility options. Adjust the thresholds on a short calibration clip when a visible joint consistently falls short of the defaults. Pose inference caps the image's long edge at 640 pixels by default while the overlay uses the original frame size.

| Exercise | Tracked joint | Extended | Flexed | Secondary cue |
| --- | --- | ---: | ---: | --- |
| `curl` | Elbow | ≥160° | ≤40° | Upper arm angle relative to torso |
| `squat` | Knee | ≥160° | ≤100° | Hip height relative to knee |
| `pushup` | Elbow | ≥160° | ≤90° | Shoulder–hip–ankle alignment |

## Review sessions

```bash
python -m streamlit run dashboard.py --server.address 127.0.0.1
```

The default database is `data/workouts.db`. Set `FITVISION_DB` before starting the CLI and dashboard to use a different database. The CLI also accepts `--db` for an individual run. Sessions store the exercise, side, rep count, duration, and UTC start and end timestamps. Video export requires `--output`.

## How it works

1. `main.py` reads frames with OpenCV. Webcam timing follows a monotonic clock. Recorded videos use frame index and source FPS.
2. `pose.py` runs MediaPipe in VIDEO mode. It converts visible, in-frame landmarks to pixel coordinates so frame aspect ratio is reflected in angle calculations.
3. `workout.py` computes the included joint angle and smooths it with an exponential moving average. A state machine counts **extended → flexed → extended** once. Brief landmark loss pauses the cycle. A longer gap clears the movement state and smoother while preserving the rep total.
4. `storage.py` appends the workout summary. `dashboard.py` reads it and displays totals and a breakdown by exercise.

## Verification and limitations

```bash
python -m unittest discover -s tests -v
```

The tests cover angle geometry, full and partial cycles on all three exercise configurations, short and long landmark gaps, and multiple SQLite writes.

CPU smoke tests exercised MediaPipe inference, MP4 export, SQLite, and the dashboard. FitVision reported five reps each on a left-side curl clip (150° extended and 50° flexed), a right-side squat clip (defaults), and a left-side push-up clip (defaults). These are application counts from individual clips. [Curl and push-up footage](https://github.com/samarthify/AI-Fitness-Trainer) · [Squat footage](https://github.com/MichistaLin/mediapipe-Fitness-counter)

Side choice, lighting, clothing, and occlusion affect pose quality. The angle thresholds are camera-dependent, and the displayed cues describe estimates from a 2D image. This prototype tracks one person with a known exercise selection. Processing FPS includes per-frame work and any requested drawing and export. It varies with input resolution and hardware.

## Publish on GitHub

Create an empty GitHub repository named `FitVision`. Run these commands from this folder after replacing `YOUR_USERNAME`.

```bash
git add .
git commit -m "Build FitVision workout tracker"
git remote add origin https://github.com/YOUR_USERNAME/FitVision.git
git push -u origin main
```

Model weights, workout databases, and video files are covered by `.gitignore`.

## References

- [MediaPipe Pose Landmarker model and documentation](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker)
- [Streamlit documentation](https://docs.streamlit.io/)
