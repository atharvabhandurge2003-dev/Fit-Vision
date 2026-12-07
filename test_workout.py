import math
from pathlib import Path
import sqlite3
import tempfile
import unittest

from storage import save_workout
from workout import EXERCISES, Phase, Workout, joint_angle


def points_at(exercise, angle):
    first, pivot, last = EXERCISES[exercise].joints
    radians = math.radians(angle)
    return {first: (1, 0), pivot: (0, 0), last: (math.cos(radians), math.sin(radians))}


class WorkoutTests(unittest.TestCase):
    def make_workout(self, exercise="curl", alpha=1):
        config = EXERCISES[exercise]
        return Workout(exercise, config.extended, config.flexed, alpha, max_gap=0.5)

    def test_geometry(self):
        self.assertAlmostEqual(joint_angle((0, 2), (0, 0), (3, 0)), 90)
        self.assertAlmostEqual(joint_angle((-1, 0), (0, 0), (2, 0)), 180)
        self.assertIsNone(joint_angle((0, 0), (0, 0), (0, 1)))

    def test_all_exercises_need_the_complete_cycle(self):
        for exercise in EXERCISES:
            with self.subTest(exercise=exercise):
                workout = self.make_workout(exercise)
                for index, angle in enumerate([30, 175, 120, 30, 30, 175, 175]):
                    observation = workout.update(points_at(exercise, angle), index / 10)
                self.assertEqual(observation.reps, 1)
                self.assertIs(observation.phase, Phase.EXTENDED)

    def test_partial_rep_does_not_count(self):
        workout = self.make_workout()
        for index, angle in enumerate([175, 90, 175]):
            observation = workout.update(points_at("curl", angle), index / 10)
        self.assertEqual(observation.reps, 0)

    def test_short_missing_observation_pauses_cycle(self):
        workout = self.make_workout()
        workout.update(points_at("curl", 175), 0)
        workout.update(points_at("curl", 30), 0.1)
        missing = workout.update({}, 0.2)
        self.assertIsNone(missing.angle)
        self.assertEqual(workout.update(points_at("curl", 175), 0.3).reps, 1)

    def test_long_gap_resets_cycle_and_filter(self):
        workout = Workout("curl", 160, 120, alpha=0.5, max_gap=0.5)
        workout.update(points_at("curl", 175), 0)
        self.assertIs(workout.update(points_at("curl", 30), 0.1).phase, Phase.FLEXED)
        recovered = workout.update(points_at("curl", 175), 0.8)
        self.assertEqual(recovered.reps, 0)
        self.assertAlmostEqual(recovered.angle, 175)

    def test_workout_history_appends_sessions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "workouts.db"
            for reps in (0, 2):
                save_workout(path, "curl", "left", reps, 2.5, "start", "end")
            connection = sqlite3.connect(path)
            try:
                rows = connection.execute("SELECT exercise, side, repetitions FROM workouts ORDER BY id").fetchall()
            finally:
                connection.close()
            self.assertEqual(rows, [("curl", "left", 0), ("curl", "left", 2)])


if __name__ == "__main__":
    unittest.main()
