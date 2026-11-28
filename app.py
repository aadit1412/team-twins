import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Team Twins", layout="centered")


@st.cache_data
def load():
    return pd.read_csv("fingerprints.csv")


df = load()
feats = [c for c in df.columns if c not in ["team", "season", "comp", "xgd_pm"]]

st.title("Team style twins")
st.write("Pick a team-season and find the teams, across the big five leagues "
         "since 2014/15, that played most like it.")

team = st.selectbox("Team", sorted(df.team.unique()))
season = st.selectbox("Season", sorted(df[df.team == team].season.unique()))
k = st.slider("Number of twins", 3, 15, 5)
other_clubs = st.checkbox("Exclude the same club")

X = df[feats].values
i = df.index[(df.team == team) & (df.season == season)][0]
d = np.sqrt(((X - X[i]) ** 2).sum(axis=1))

out = df.assign(distance=d, xgd_gap=df.xgd_pm - df.xgd_pm[i]).drop(i)
if other_clubs:
    out = out[out.team != team]
out = out.sort_values("distance").head(k)
out["closeness"] = np.where(out.distance < 2.5, "very close",
                    np.where(out.distance < 3.2, "close", "loose"))

st.dataframe(
    out[["team", "season", "comp", "distance", "closeness", "xgd_pm", "xgd_gap"]]
    .round(2).reset_index(drop=True)
)

st.caption("Style = 16 features (passing mix, progression, shot profile, defensive "
           "actions), standardised within each league-season. xgd_gap is the twin's "
           "xG difference per match minus the selected team's. "
           "Data: openplay (Noah Bair), CC BY 4.0.")
