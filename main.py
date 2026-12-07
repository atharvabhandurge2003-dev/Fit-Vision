"""Run FitVision from a webcam or a local video."""

import argparse
from datetime import datetime, timezone
from math import isfinite
import os
from pathlib import Path
import sys
import time

from storage import save_workout
from workout import EXERCISES, Workout

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "models/pose_landmarker_lite.task"
DEFAULT_DB = Path(os.environ.get("FITVISION_DB", ROOT / "data/workouts.db"))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int, default=0, help="Webcam index (default 0)")
    source.add_argument("--video", type=Path, help="Path to a local video")
    parser.add_argument("--exercise", choices=EXERCISES, required=True)
    parser.add_argument("--side", choices=("left", "right"), default="left")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--extended", type=float, help="Override the extended threshold in degrees")
    parser.add_argument("--flexed", type=float, help="Override the flexed threshold in degrees")
    parser.add_argument("--alpha", type=float, default=0.35, help="EMA weight in (0, 1]")
    parser.add_argument("--visibility", type=float, default=0.6)
    parser.add_argument("--pose-size", type=int, default=640, help="Maximum long edge for pose inference")
    parser.add_argument("--max-gap", type=float, default=0.6, help="Reset after this many seconds without valid joints")
    parser.add_argument("--headless", action="store_true", help="Process without an OpenCV window")
    parser.add_argument("--output", type=Path, help="Optional annotated MP4")
    args = parser.parse_args()
    exercise = EXERCISES[args.exercise]
    args.extended = exercise.extended if args.extended is None else args.extended
    args.flexed = exercise.flexed if args.flexed is None else args.flexed
    if not 0 <= args.flexed < args.extended <= 180:
        parser.error("thresholds must satisfy 0 <= flexed < extended <= 180")
    if not 0 < args.alpha <= 1 or not 0 <= args.visibility <= 1:
        parser.error("alpha must be in (0, 1] and visibility must be in [0, 1]")
    if args.pose_size < 128:
        parser.error("pose-size must be at least 128 pixels")
    if not isfinite(args.max_gap) or args.max_gap <= 0 or args.camera < 0:
        parser.error("max-gap must be finite and positive, and camera index must be nonnegative")
    if args.output and (args.output.suffix.lower() != ".mp4" or args.output.exists()):
        parser.error("output must be a new .mp4 file")
    if args.output and args.output.resolve() == args.db.resolve():
        parser.error("output and database paths must differ")
    return args


def run(args):
    if not args.model.is_file():
        raise ValueError(f"Pose model missing at {args.model}. See the README download command.")
    if args.video and not args.video.is_file():
        raise ValueError(f"Video does not exist: {args.video}")

    import cv2
    from pose import create_landmarker, detect_points, draw, selected_side

    source = str(args.video) if args.video else args.camera
    capture = cv2.VideoCapture(source)
    writer = None
    frames = 0
    valid_frames = 0
    workout = Workout(args.exercise, args.extended, args.flexed, args.alpha, args.max_gap)
    try:
        if not capture.isOpened():
            raise RuntimeError(f"Could not open video source: {source}")
        source_fps = capture.get(cv2.CAP_PROP_FPS)
        if not isfinite(source_fps) or source_fps <= 0:
            if args.video:
                raise RuntimeError("Source video FPS is unavailable. Try a constant-frame-rate MP4.")
            source_fps = 30.0
        with create_landmarker(args.model) as detector:
            started = datetime.now(timezone.utc).isoformat(timespec="seconds")
            clock = time.monotonic()
            first_frame = None
            last_ms = -1
            duration = 0.0
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                now = time.monotonic()
                if first_frame is None:
                    first_frame = now
                source_time = frames / source_fps if args.video else now - first_frame
                timestamp_ms = max(last_ms + 1, round(source_time * 1000))
                last_ms = timestamp_ms
                points = detect_points(detector, frame, timestamp_ms, args.visibility, args.pose_size)
                observation = workout.update(selected_side(points, args.side), source_time)
                frames += 1
                valid_frames += int(observation.angle is not None)
                duration = frames / source_fps if args.video else time.monotonic() - first_frame
                if args.output or not args.headless:
                    draw(frame, points, observation, args.exercise, frames / max(time.monotonic() - clock, 1e-6))
                if args.output and writer is None:
                    args.output.parent.mkdir(parents=True, exist_ok=True)
                    height, width = frame.shape[:2]
                    writer = cv2.VideoWriter(
                        str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), source_fps, (width, height),
                    )
                    if not writer.isOpened():
                        raise RuntimeError(f"Could not write MP4: {args.output}")
                if writer is not None:
                    writer.write(frame)
                if not args.headless:
                    cv2.imshow("FitVision", frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27) or cv2.getWindowProperty("FitVision", cv2.WND_PROP_VISIBLE) < 1:
                        break
            elapsed = time.monotonic() - clock
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if not args.headless:
            cv2.destroyAllWindows()

    if not frames:
        raise RuntimeError("No readable frames. Check the file codec or webcam.")
    completed = datetime.now(timezone.utc).isoformat(timespec="seconds")
    save_workout(args.db, args.exercise, args.side, workout.reps, duration, started, completed)
    print(f"{args.exercise}: {workout.reps} reps | {duration:.2f}s | {frames} frames | {frames / max(elapsed, 1e-6):.1f} processing FPS")
    print(f"Valid exercise angle in {valid_frames}/{frames} frames")
    print(f"Workout saved to {args.db}")


def main():
    try:
        run(parse_args())
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        print(f"FitVision: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
