import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

import physics as ph

st.set_page_config(page_title="Automobile Performance Analyzer", page_icon="🏎️", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow:wght@400;600;800&display=swap');
html, body, [class*="st-"]:not([data-testid="stIconMaterial"]) {font-family: 'Barlow', sans-serif;}
h1 {font-weight: 800; border-bottom: 6px dashed #ffb000; padding-bottom: .4rem;}
[data-testid="stMetric"] {background: #22303f; border-left: 4px solid #ffb000; padding: .7rem 1rem; border-radius: 6px;}
</style>""", unsafe_allow_html=True)
st.title("Automobile Performance Analyzer")
st.write("Enter your car from its brochure, then add another to race them on paper.")

COLS = ["name", "mass_kg", "power_kw", "power_rpm", "torque_nm", "torque_rpm", "redline",
        "engine_l", "cylinders", "gears", "final_drive", "wheel_r_m", "cd", "area_m2", "drive", "fuel"]
SAMPLES = [
    ["Hatchback", 950, 66, 6000, 113, 4200, 6500, 1.2, 4, "3.55,1.90,1.28,0.97,0.78", 4.3, 0.29, 0.32, 2.1, "FWD", "Petrol"],
    ["Turbo sedan", 1350, 110, 5500, 250, 1750, 6200, 1.5, 4, "3.62,1.95,1.28,0.97,0.78,0.65", 3.9, 0.31, 0.29, 2.2, "FWD", "Petrol"],
    ["Diesel SUV", 1900, 130, 3750, 400, 1750, 4500, 2.2, 4, "3.82,2.16,1.48,1.07,0.85,0.69", 3.6, 0.36, 0.38, 2.8, "AWD", "Diesel"],
]


# body type fills the values most owners do not know: (cd, area m2, wheel radius m, final drive, mass kg)
BODIES = {"Hatchback": (0.32, 2.1, 0.29, 4.3, 950), "Sedan": (0.29, 2.2, 0.31, 3.9, 1200),
          "SUV": (0.36, 2.7, 0.35, 4.0, 1600)}
GEARS = {5: "3.55,1.90,1.28,0.97,0.78", 6: "3.62,1.95,1.28,0.97,0.78,0.65"}
garage = st.session_state.setdefault("garage", {})

st.subheader("Your car")
c1, c2 = st.columns(2)
body = c1.radio("Body type", list(BODIES), horizontal=True)
count = c2.radio("Number of gears", list(GEARS), horizontal=True)
cd, area, radius, final, mass = BODIES[body]

with st.form("car"):
    a, b, c = st.columns(3)
    name = a.text_input("Car name", "My car")
    fuel = b.selectbox("Fuel", list(ph.FUELS))
    drive = c.selectbox("Driven wheels", list(ph.DRIVE_SHARE))
    mass_kg = a.number_input("Kerb weight + passengers (kg)", 500, 4000, mass, key=f"m{body}")
    engine = b.number_input("Engine size (litres)", 0.6, 8.0, 1.2, 0.1)
    cylinders = c.number_input("Cylinders", 2, 12, 4)
    hp = a.number_input("Max power (bhp)", 20.0, 1500.0, 88.0)
    hp_rpm = b.number_input("Power at rpm", 1500, 12000, 6000, 100)
    redline = c.number_input("Redline rpm", 2000, 13000, 6500, 100)
    nm = a.number_input("Max torque (Nm)", 40.0, 2000.0, 113.0)
    nm_rpm = b.number_input("Torque at rpm (start of range)", 1100, 10000, 4200, 100)
    with st.expander("Advanced (already filled in for you)"):
        gears = st.text_input("Gear ratios", GEARS[count], key=f"g{count}")
        final_drive = st.number_input("Final drive", 2.0, 7.0, final, key=f"f{body}")
        wheel_r = st.number_input("Wheel radius (m)", 0.2, 0.5, radius, key=f"r{body}")
        drag = st.number_input("Drag coefficient", 0.15, 0.8, cd, key=f"c{body}")
        frontal = st.number_input("Frontal area (m²)", 1.2, 5.0, area, key=f"a{body}")
    submitted = st.form_submit_button("Save car", type="primary")

if submitted:
    car = dict(zip(COLS, [name.strip() or "My car", mass_kg, hp / 1.341, hp_rpm, nm, nm_rpm, redline,
                          engine, cylinders, gears, final_drive, wheel_r, drag, frontal, drive, fuel]))
    try:
        ph.analyse(car, 80, 12000, 100)
        garage[car["name"]] = car
        st.toast(f"{car['name']} saved")
    except (ValueError, KeyError) as e:
        st.error(f"Could not save: {e}. Check these values against your brochure.")

x, y, z = st.columns(3)
if x.button("Add example cars to compare"):
    for row in SAMPLES:
        garage[row[0]] = dict(zip(COLS, row))
if garage:
    gone = y.selectbox("Saved cars", list(garage), label_visibility="collapsed")
    if z.button("Remove selected car"):
        del garage[gone]
        st.rerun()

with st.sidebar:
    st.header("How you drive")
    cruise = st.slider("Cruising speed (km/h)", 30, 140, 80)
    km_year = st.slider("Distance per year (km)", 1000, 60000, 12000, 1000)
    prices = {f: st.number_input(f"{f} price (₹/L)", 50.0, 200.0, p)
              for f, p in (("Petrol", 104.0), ("Diesel", 91.0))}

if not garage:
    st.info("Fill in the form and press Save car to see your results.")
    st.stop()
cars, results, logs = dict(garage), {}, {}
for n, v in cars.items():
    results[n], logs[n] = ph.analyse(v, cruise, km_year, prices[v["fuel"]])
summary = pd.DataFrame(results).T
t_dash, t_graph, t_ml = st.tabs(["Dashboard", "Graphs", "ML fuel economy"])

with t_dash:
    if len(cars) > 1:
        st.subheader("Winners")
        nums = summary.apply(pd.to_numeric)
        for col, (label, key, low) in zip(st.columns(4), [
                ("Quickest to 100", "0-100 km/h (s)", True), ("Fastest", "Top speed (km/h)", False),
                ("Most efficient", "Economy (km/L)", False), ("Best hill climber", "Max gradient (%)", False)]):
            s = nums[key].dropna()
            if len(s):
                col.metric(label, s.idxmin() if low else s.idxmax())
    pick = st.selectbox("Show gauges for", list(cars))
    r = results[pick]
    for col, (key, limit) in zip(st.columns(3), [("Top speed (km/h)", 320), ("Power (hp)", 500), ("Economy (km/L)", 30)]):
        fig = go.Figure(go.Indicator(mode="gauge+number", value=r[key], title={"text": key},
                                     gauge={"axis": {"range": [0, max(limit, r[key])]}, "bar": {"color": "#ffb000"}}))
        fig.update_layout(height=250, margin=dict(l=30, r=30, t=60, b=10))
        col.plotly_chart(fig, key=f"gauge{key}")
    zero = r["0-100 km/h (s)"]
    p, q, s = st.columns(3)
    p.metric("0-100 km/h", f"{zero} s" if zero else "Not reached")
    q.metric("Fuel cost per year", f"₹{r['Fuel cost/year (₹)']:,.0f}")
    s.metric("Braking from 100", f"{r['Braking 100-0 (m)']} m")
    st.dataframe(summary.T)
    st.download_button("Download report (CSV)", summary.to_csv(), "report.csv")

    if len(cars) > 1:
        better_high = {"Top speed (km/h)": True, "Power/weight (hp/tonne)": True,
                       "Economy (km/L)": True, "0-100 km/h (s)": False, "CO2 (g/km)": False}
        nums = summary[list(better_high)].apply(pd.to_numeric)
        score = pd.DataFrame({k: (nums[k] / nums[k].max() if hi else nums[k].min() / nums[k]) * 100
                              for k, hi in better_high.items()}).fillna(0)
        fig = go.Figure()
        for n, row in score.iterrows():
            fig.add_trace(go.Scatterpolar(r=list(row) + [row.iloc[0]],
                          theta=list(score.columns) + [score.columns[0]], name=n, fill="toself", opacity=0.6))
        st.subheader("Relative score (100 is the best of your cars)")
        st.plotly_chart(fig)

with t_graph:
    def chart(title, xlab, ylab, series):
        fig = go.Figure()
        for name, (x, y) in series.items():
            fig.add_trace(go.Scatter(x=x, y=y, name=name, mode="lines"))
        fig.update_layout(title=title, xaxis_title=xlab, yaxis_title=ylab)
        st.plotly_chart(fig)

    rpms = {n: np.linspace(1000, v["redline"], 150) for n, v in cars.items()}
    tq = {n: ph.torque_curve(v, rpms[n]) for n, v in cars.items()}
    chart("Torque curve", "rpm", "Nm", {n: (rpms[n], tq[n]) for n in cars})
    chart("Power curve", "rpm", "hp", {n: (rpms[n], tq[n] * rpms[n] * np.pi / 30000 * 1.341) for n in cars})
    chart("Acceleration", "time (s)", "km/h", {n: (l[:, 0], l[:, 1]) for n, l in logs.items()})
    speeds = np.arange(30, 141, 5)
    chart("Fuel economy by speed (top gear)", "km/h", "km/L",
          {n: (speeds, [100 / ph.fuel_l_per_100km(v, s) for s in speeds]) for n, v in cars.items()})
    force = {}
    for n, v in cars.items():
        x = np.arange(5, results[n]["Top speed (km/h)"] + 1, 2)
        force[n] = (x, [ph.best_gear(v, s / 3.6, False)[0] for s in x])
    chart("Maximum wheel force", "km/h", "N", force)
    st.plotly_chart(px.bar(summary.reset_index(), x="index", y="Fuel cost/year (₹)", title="Yearly fuel cost"))

URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/mpg.csv"
FEATURES = ["cylinders", "displacement", "horsepower", "weight", "model_year"]


@st.cache_resource
def train(data):
    data = data[FEATURES + ["mpg"]].apply(pd.to_numeric, errors="coerce").dropna()
    xtr, xte, ytr, yte = train_test_split(data[FEATURES], data["mpg"], test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=300, random_state=42).fit(xtr, ytr)
    pred = model.predict(xte)
    return model, r2_score(yte, pred), mean_absolute_error(yte, pred), yte, pred


with t_ml:
    st.write("A random forest learns fuel economy from real road-car data (Auto MPG, 1970-82 models). "
             "It will usually underrate modern engines. You can upload newer data with the columns: "
             + ", ".join(FEATURES + ["mpg"]) + " (US units).")
    upload = st.file_uploader("Training data (CSV, optional)", type="csv")
    try:
        model, r2, mae, actual, pred = train(pd.read_csv(upload or URL))
    except Exception as e:
        st.error(f"Could not train the model: {e}. Check your internet connection or CSV columns.")
    else:
        a, b = st.columns(2)
        a.metric("R² on unseen cars", f"{r2:.2f}")
        b.metric("Average error", f"{mae * 0.425:.1f} km/L")
        X = pd.DataFrame([[v["cylinders"], v["engine_l"] * 61.02, v["power_kw"] * 1.341,
                           v["mass_kg"] * 2.2046, 82] for v in cars.values()], columns=FEATURES)
        st.dataframe(pd.DataFrame({"Vehicle": list(cars), "ML estimate (km/L)": (model.predict(X) * 0.425).round(1),
                                   "Physics estimate (km/L)": summary["Economy (km/L)"].values}), hide_index=True)
        st.plotly_chart(px.scatter(x=actual, y=pred, title="Actual vs predicted",
                                   labels={"x": "actual mpg", "y": "predicted mpg"}))
        st.plotly_chart(px.bar(x=FEATURES, y=model.feature_importances_, title="What affects economy most"))
