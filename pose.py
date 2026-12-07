"""MediaPipe Pose Landmarker and OpenCV overlays."""

from math import isfinite

import cv2
import mediapipe as mp

from workout import JOINTS, Observation

# Major body connections for the overlay.
EDGES = (
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (27, 31),
    (24, 26), (26, 28), (28, 32),
)


def create_landmarker(model_path):
    vision = mp.tasks.vision
    options = vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
    )
    return vision.PoseLandmarker.create_from_options(options)


def detect_points(detector, frame, timestamp_ms, min_visibility, pose_size):
    height, width = frame.shape[:2]
    scale = min(1.0, pose_size / max(width, height))
    model_frame = frame
    if scale < 1.0:
        model_frame = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))),
                                 interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(model_frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    poses = detector.detect_for_video(image, timestamp_ms).pose_landmarks
    if not poses:
        return {}
    return {
        index: (landmark.x * width, landmark.y * height)
        for index, landmark in enumerate(poses[0])
        if isfinite(landmark.x) and isfinite(landmark.y)
        and 0 <= landmark.x <= 1 and 0 <= landmark.y <= 1
        and landmark.visibility >= min_visibility
    }


def selected_side(points, side):
    offset = int(side == "right")
    return {
        name: points[index + offset]
        for name, index in JOINTS.items()
        if index + offset in points
    }


def draw(frame, points, observation: Observation, exercise, fps):
    pixels = {index: (round(x), round(y)) for index, (x, y) in points.items()}
    for start, end in EDGES:
        if start in pixels and end in pixels:
            cv2.line(frame, pixels[start], pixels[end], (245, 207, 83), 2, cv2.LINE_AA)
    for point in pixels.values():
        cv2.circle(frame, point, 3, (112, 241, 170), -1, cv2.LINE_AA)
    angle = "--" if observation.angle is None else f"{observation.angle:.0f} deg"
    lines = [
        f"{exercise.title()}   Reps {observation.reps}   {angle}   {fps:.1f} FPS",
        observation.feedback or observation.phase.name.title(),
    ]
    for row, line in enumerate(lines):
        position = (12, 26 + row * 25)
        cv2.putText(frame, line, position, cv2.FONT_HERSHEY_SIMPLEX, 0.58, (10, 16, 22), 4, cv2.LINE_AA)
        cv2.putText(frame, line, position, cv2.FONT_HERSHEY_SIMPLEX, 0.58, (245, 249, 252), 1, cv2.LINE_AA)
