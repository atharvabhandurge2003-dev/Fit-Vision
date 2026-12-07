"""Local workout history."""

from contextlib import closing
from pathlib import Path
import sqlite3


def save_workout(
    path: Path, exercise: str, side: str, repetitions: int, duration: float,
    started_at: str, completed_at: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS workouts (
                id INTEGER PRIMARY KEY,
                exercise TEXT NOT NULL,
                side TEXT NOT NULL,
                repetitions INTEGER NOT NULL,
                duration_seconds REAL NOT NULL,
                started_at TEXT NOT NULL,
                completed_at TEXT NOT NULL
            )
        """)
        connection.execute("""
            INSERT INTO workouts
            (exercise, side, repetitions, duration_seconds, started_at, completed_at)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (exercise, side, repetitions, duration, started_at, completed_at))
