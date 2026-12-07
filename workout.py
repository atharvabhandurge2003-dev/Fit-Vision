"""Geometry, exercise rules, and repetition tracking without video dependencies."""

from dataclasses import dataclass
from enum import Enum, auto
from math import acos, degrees, hypot, isfinite

Point = tuple[float, float]

# MediaPipe's left-side indices. The matching right-side joints follow each index.
JOINTS = {"shoulder": 11, "elbow": 13, "wrist": 15, "hip": 23, "knee": 25, "ankle": 27}


@dataclass(frozen=True)
class Exercise:
    joints: tuple[str, str, str]
    extended: float
    flexed: float


EXERCISES = {
    "curl": Exercise(("shoulder", "elbow", "wrist"), 160, 40),
    "squat": Exercise(("hip", "knee", "ankle"), 160, 100),
    "pushup": Exercise(("shoulder", "elbow", "wrist"), 160, 90),
}


def joint_angle(a: Point, b: Point, c: Point) -> float | None:
    """Return the angle at b in pixel coordinates."""
    ux, uy = a[0] - b[0], a[1] - b[1]
    vx, vy = c[0] - b[0], c[1] - b[1]
    denominator = hypot(ux, uy) * hypot(vx, vy)
    if not isfinite(denominator) or denominator < 1e-8:
        return None
    cosine = (ux * vx + uy * vy) / denominator
    return degrees(acos(max(-1.0, min(1.0, cosine))))


class Phase(Enum):
    UNKNOWN = auto()
    EXTENDED = auto()
    FLEXED = auto()


@dataclass(frozen=True)
class Observation:
    reps: int
    angle: float | None
    phase: Phase
    feedback: str


class Workout:
    def __init__(self, exercise: str, extended: float, flexed: float, alpha: float, max_gap: float):
        self.exercise = exercise
        self.extended = extended
        self.flexed = flexed
        self.alpha = alpha
        self.max_gap = max_gap
        self.reps = 0
        self.phase = Phase.UNKNOWN
        self.smoothed = None
        self.last_valid = None

    def update(self, points: dict[str, Point], time_s: float) -> Observation:
        required = EXERCISES[self.exercise].joints
        angle = joint_angle(*(points[name] for name in required)) if all(
            name in points for name in required
        ) else None
        if self.last_valid is not None and time_s - self.last_valid > self.max_gap:
            self.phase = Phase.UNKNOWN
            self.smoothed = None
        if angle is None:
            return Observation(self.reps, None, self.phase, "Keep the selected joints in view")

        self.last_valid = time_s
        if self.smoothed is None:
            self.smoothed = angle
        else:
            self.smoothed += self.alpha * (angle - self.smoothed)

        if self.smoothed >= self.extended:
            if self.phase is Phase.FLEXED:
                self.reps += 1
            self.phase = Phase.EXTENDED
        elif self.smoothed <= self.flexed and self.phase is Phase.EXTENDED:
            self.phase = Phase.FLEXED

        return Observation(self.reps, self.smoothed, self.phase, self.feedback(points))

    def feedback(self, points: dict[str, Point]) -> str:
        if self.exercise == "curl" and all(name in points for name in ("elbow", "shoulder", "hip")):
            upper_arm = joint_angle(points["elbow"], points["shoulder"], points["hip"])
            if upper_arm is not None and upper_arm > 35:
                return "Upper arm is angled away from torso"
        elif self.exercise == "squat" and self.phase is Phase.FLEXED:
            if points["hip"][1] < points["knee"][1]:
                return "Hip is above knee in this view"
        elif self.exercise == "pushup" and all(name in points for name in ("shoulder", "hip", "ankle")):
            body = joint_angle(points["shoulder"], points["hip"], points["ankle"])
            if body is not None and body < 155:
                return "Shoulder, hip and ankle are bent"
        return ""
