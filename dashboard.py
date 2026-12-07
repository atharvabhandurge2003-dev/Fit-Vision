"""View saved FitVision workouts with Streamlit."""

from contextlib import closing
import sqlite3

import pandas as pd
import streamlit as st

from main import DEFAULT_DB

st.set_page_config(page_title="FitVision")
st.title("Workout history")
st.caption(f"Database · {DEFAULT_DB.name}")
if st.button("Refresh workouts"):
    st.rerun()
if not DEFAULT_DB.is_file():
    st.info("Complete a FitVision workout to see it here.")
    st.stop()

with closing(sqlite3.connect(DEFAULT_DB)) as connection:
    workouts = pd.read_sql_query("SELECT * FROM workouts ORDER BY id DESC", connection)

if workouts.empty:
    st.info("Complete a FitVision workout to see it here.")
    st.stop()

exercise = st.selectbox("Exercise", ["All", *sorted(workouts.exercise.unique())])
if exercise != "All":
    workouts = workouts[workouts.exercise == exercise]

sessions, reps, duration = st.columns(3)
sessions.metric("Sessions", len(workouts))
reps.metric("Repetitions", int(workouts.repetitions.sum()))
duration.metric("Active minutes", f"{workouts.duration_seconds.sum() / 60:.1f}")
st.bar_chart(workouts.groupby("exercise").repetitions.sum().rename("Repetitions"))
st.dataframe(workouts.drop(columns="id"), hide_index=True)
