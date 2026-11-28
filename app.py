import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Team Style Twins", page_icon="⚽", layout="wide")
st.markdown("<style>#MainMenu, footer {visibility: hidden;}</style>", unsafe_allow_html=True)

LABELS = {
    "pass_share": "Pass share", "passes_pm": "Passes / match", "pass_pct": "Pass accuracy",
    "long_ball_share": "Long balls", "through_per100": "Through balls", "cross_share": "Crosses",
    "prog_share": "Progressive passes", "final_third_share": "Final-third passes",
    "box_entry_share": "Box entries", "dribbles_pm": "Dribbles",
    "box_shot_share": "Box shots", "header_shot_share": "Headed shots",
    "def_actions_per100opp": "Defensive actions", "fouls_pm": "Fouls",
    "offsides_prov_pm": "Offsides provoked", "cross_conc_per100opp": "Crosses faced",
}
feats = list(LABELS)
cats = list(LABELS.values())


@st.cache_data
def load():
    return pd.read_csv("fingerprints.csv")


df = load()
df["label"] = df.team + " " + df.season
LEAGUES = {"eng": "Premier League", "esp": "La Liga", "ita": "Serie A",
           "ger": "Bundesliga", "fra": "Ligue 1"}
df["comp"] = df.comp.map(LEAGUES).fillna(df.comp)

# ---------- sidebar ----------
teams = sorted(df.team.unique())
st.sidebar.header("Choose a team")
team = st.sidebar.selectbox("Team", teams, index=teams.index("Man City") if "Man City" in teams else 0)
season = st.sidebar.selectbox("Season", sorted(df[df.team == team].season.unique()))
k = st.sidebar.slider("Number of twins", 3, 15, 5)
other_clubs = st.sidebar.checkbox("Exclude the same club")

# ---------- compute ----------
X = df[feats].values
i = df.index[(df.team == team) & (df.season == season)][0]
d = np.sqrt(((X - X[i]) ** 2).sum(axis=1))
out = df.assign(distance=d, xgd_gap=df.xgd_pm - df.xgd_pm[i]).drop(i)
if other_clubs:
    out = out[out.team != team]
out = out.sort_values("distance").head(k).copy()
out["closeness"] = np.where(out.distance < 2.5, "very close",
                    np.where(out.distance < 3.2, "close", "loose"))
out["similarity"] = (1 - out.distance / 5).clip(0, 1)
best = out.iloc[0]

# ---------- header ----------
st.title("Team Style Twins")
st.caption("Which teams, across the big five leagues since 2014/15, played most like this one?")

m1, m2, m3 = st.columns(3)
m1.metric("xG difference / match", f"{df.xgd_pm[i]:.2f}")
m2.metric("Closest twin", best.label)
m3.metric("Distance", f"{best.distance:.2f}", best.closeness, delta_color="off")

tab1, tab2, tab3, tab4 = st.tabs(["Twins", "Style profile", "Style map", "About"])

# ---------- tab 1 ----------
with tab1:
    show = out[["label", "comp", "distance", "closeness", "similarity", "xgd_pm", "xgd_gap"]].reset_index(drop=True)
    st.dataframe(
        show, use_container_width=True, hide_index=True,
        column_config={
            "label": "Twin", "comp": "League",
            "distance": st.column_config.NumberColumn("Distance", format="%.2f"),
            "closeness": "Closeness",
            "similarity": st.column_config.ProgressColumn("Similarity", min_value=0, max_value=1, format="%.2f"),
            "xgd_pm": st.column_config.NumberColumn("xG diff", format="%.2f"),
            "xgd_gap": st.column_config.NumberColumn("xG diff gap vs selected team", format="%+.2f"),
        },
    )
    st.caption("xG diff = expected goals created minus conceded, per match (higher is better). "
           "'xG diff gap vs. selected team' = the twin's xG diff minus the selected team's: "
           "positive means the twin was better, negative means it was worse. "
           "Similarity = 1 − distance / 5, where 5 is the typical distance between two random team-seasons.")

# ---------- tab 2 ----------
with tab2:
    pick = st.selectbox("Compare with", out.label.tolist())
    j = out.index[out.label == pick][0]
    vals = df.loc[[i, j], feats].astype(float)
    lim = max(3, float(np.abs(vals.values).max()))
    fig = go.Figure()
    for idx, name in [(i, f"{team} {season}"), (j, pick)]:
        v = df.loc[idx, feats].astype(float).tolist()
        fig.add_trace(go.Scatterpolar(r=v + v[:1], theta=cats + cats[:1], name=name, fill="toself", opacity=0.55))
    fig.update_layout(polar=dict(radialaxis=dict(range=[-lim, lim])), height=600, margin=dict(t=30, b=30))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Values are standard deviations above or below the league average that season. 0 = league average.")

# ---------- tab 3 ----------
with tab3:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df.S1, y=df.S2, mode="markers", name="All team-seasons",
        marker=dict(size=5, color="#4b5563", opacity=0.45),
        text=df.label, hoverinfo="text"))

    lx, ly = [], []
    for _, r in out.iterrows():
        lx += [df.S1[i], r.S1, None]
        ly += [df.S2[i], r.S2, None]
    fig.add_trace(go.Scatter(
        x=lx, y=ly, mode="lines", showlegend=False, hoverinfo="skip",
        line=dict(width=1, color="rgba(250,204,21,0.35)")))

    fig.add_trace(go.Scatter(
        x=out.S1, y=out.S2, name="Twins",
        mode="markers+text" if len(out) <= 8 else "markers",
        text=out.label, textposition="top center", hoverinfo="text",
        marker=dict(
            size=12, color=out.distance, colorscale="Turbo_r", showscale=True,
            colorbar=dict(title=dict(text="Dist.", font=dict(size=10)),
                          thickness=8, len=0.35, x=1.01, y=0.3,
                          tickfont=dict(size=9)),
            line=dict(width=1, color="white"))))

    fig.add_trace(go.Scatter(
        x=[df.S1[i]], y=[df.S2[i]], mode="markers+text", name="Selected",
        marker=dict(size=18, color="#facc15", line=dict(width=2, color="white")),
        text=[f"{team} {season}"], textposition="bottom center"))

    fig.update_layout(
        height=650, margin=dict(t=30, r=60, b=90, l=90),
        xaxis_title=("S1: direct play ← → possession build-up"
                     "<br><sup>← long balls, crosses, fouls, headed shots"
                     "  |  passes, accuracy, dribbles, through balls →</sup>"),
        yaxis_title=("S2: drive into the box (provisional)"
                     "<br><sup>↑ box entries, progressive passes, "
                     "final-third passes, box shots</sup>"))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Twins are chosen using all 16 features, so they won't all look equally close on this 2D view. "
               "Colour shows the real distance. S1 correlates about 0.77 with xG difference, "
               "so left to right partly means weaker to stronger.")

# ---------- tab 4 ----------
with tab4:
    st.markdown("""
**Method.** Each team-season gets a 16-feature style fingerprint (passing mix, progression, shot profile,
defensive actions), standardised within its league and season. Twins are the nearest fingerprints by Euclidean distance.
Results and goal-based measures are left out of the fingerprint on purpose.

**How far to trust it.**
- A team's nearest match is another season of the same club 18% of the time, against 0.7% by chance.
- A half-season of matches finds its own other half 14% of the time, against about 0.09% by chance.
- For the three clubs I tested, swapping Euclidean for cosine distance kept 7 to 9 of the top 10 twins.

**Limits.** Features are proxies: fewer defensive actions can mean a passive defence or a team that rarely needs to defend.
Managers, squads and ownership are not in the data. xG comes from openplay's own model, and the data ends with 2025/26.

Data: openplay (Noah Bair), CC BY 4.0.
""")
