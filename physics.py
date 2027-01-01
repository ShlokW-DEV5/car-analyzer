"""Vehicle physics: engine curves, acceleration simulation, fuel use."""
import numpy as np

G, RHO = 9.81, 1.225
FUELS = {"Petrol": (32.0e6, 2.31, 0.38), "Diesel": (35.8e6, 2.68, 0.43)}  # J/L, kg CO2/L, efficiency
DRIVE_SHARE = {"FWD": 0.52, "RWD": 0.60, "AWD": 1.0}


def parse_gears(text):
    gears = [float(x) for x in str(text).split(",") if x.strip()]
    if not gears or min(gears) <= 0:
        raise ValueError("gear ratios must be positive numbers, e.g. 3.5,2.0,1.4")
    return gears


def torque_curve(v, rpm):
    """Torque (Nm) estimated from the peak torque and peak power points."""
    t_at_power = v["power_kw"] * 1000 / (v["power_rpm"] * np.pi / 30)
    peak = v["torque_nm"]
    if not 1000 < v["torque_rpm"] < v["power_rpm"] <= v["redline"]:
        raise ValueError("need 1000 < torque rpm < power rpm <= redline")
    if t_at_power > peak:
        raise ValueError("peak torque is too low for this power and rpm")
    return np.interp(rpm, [1000, v["torque_rpm"], v["power_rpm"], v["redline"] + 1],
                     [0.7 * peak, peak, t_at_power, 0.85 * t_at_power])


def resistance(v, speed):
    return 0.5 * RHO * v["cd"] * v["area_m2"] * speed**2 + 0.012 * v["mass_kg"] * G


def best_gear(v, speed, launch=True):
    """Gear giving the most wheel force at this speed: (force N, gear number, rpm)."""
    best = (0.0, 0, 0.0)
    for i, ratio in enumerate(parse_gears(v["gears"]), 1):
        overall = ratio * v["final_drive"]
        rpm = speed / v["wheel_r_m"] * overall * 30 / np.pi
        if rpm > v["redline"]:
            continue
        if i == 1 and launch:
            rpm = max(rpm, 0.8 * v["torque_rpm"])  # clutch slip at launch
        force = float(torque_curve(v, rpm)) * overall * 0.88 / v["wheel_r_m"]
        if force > best[0]:
            best = (force, i, rpm)
    return best


def simulate(v, dt=0.02, t_max=90.0, shift_time=0.25):
    grip = 0.95 * v["mass_kg"] * G * DRIVE_SHARE[v["drive"]]
    t = speed = dist = shifting = 0.0
    gear, log, res = 1, [], {"0-100 km/h (s)": None, "Quarter mile (s)": None}
    while t < t_max:
        force, new_gear, rpm = best_gear(v, speed)
        if new_gear > gear:
            shifting, gear = shift_time, new_gear
        drive = 0.0 if shifting > 0 else min(force, grip)
        shifting -= dt
        speed = max(speed + (drive - resistance(v, speed)) / (1.08 * v["mass_kg"]) * dt, 0)
        dist += speed * dt
        t += dt
        log.append((t, speed * 3.6, dist, gear, rpm))
        if res["0-100 km/h (s)"] is None and speed >= 100 / 3.6:
            res["0-100 km/h (s)"] = round(t, 2)
        if res["Quarter mile (s)"] is None and dist >= 402.34:
            res["Quarter mile (s)"] = round(t, 2)
    return res, np.array(log)


def top_speed(v):
    top = 0.0
    for s in np.arange(1, 150, 0.5):
        if best_gear(v, s, False)[0] < resistance(v, s):
            break
        top = s
    return top * 3.6


def fuel_l_per_100km(v, kmh):
    """Road load plus engine friction (grows with engine size and rpm)."""
    s = kmh / 3.6
    gears = parse_gears(v["gears"])
    rpm = max(s / v["wheel_r_m"] * gears[-1] * v["final_drive"] * 30 / np.pi, 1200)
    friction_w = 1.2e5 * v["engine_l"] / 1000 * rpm / 120
    engine_w = resistance(v, s) * s / 0.88 + friction_w + 500
    energy, _, eff = FUELS[v["fuel"]]
    return engine_w / eff / energy / s * 1e5


def cruise_gear(v, kmh, min_rpm=1300):
    """Tallest gear that keeps the engine above min_rpm at this speed: (gear, rpm)."""
    gears = parse_gears(v["gears"])
    s = kmh / 3.6
    for i in range(len(gears), 0, -1):
        rpm = s / v["wheel_r_m"] * gears[i - 1] * v["final_drive"] * 30 / np.pi
        if rpm >= min_rpm or i == 1:
            return i, rpm
    return 1, 0.0


def predict(v):
    """Idle rpm and the most efficient city/highway cruise points for this car."""
    idle = 650 + 40 * v["engine_l"] + 12 * (v["cylinders"] - 4)
    out = {"Idle (rpm)": int(min(max(idle, 600), 1000) // 10 * 10)}
    for label, lo, hi in (("City", 30, 70), ("Highway", 80, 120)):
        speed = float(min(np.arange(lo, hi + 1, 2), key=lambda s: fuel_l_per_100km(v, s)))
        gear, rpm = cruise_gear(v, speed)
        out[f"{label} cruise (km/h)"] = speed
        out[f"{label} gear"] = gear
        out[f"{label} rpm"] = int(rpm // 50 * 50)
        out[f"{label} economy (km/L)"] = round(100 / fuel_l_per_100km(v, speed), 1)
    out["Response rpm"] = round((v["torque_rpm"] + v["power_rpm"]) / 2, -2)
    out["Shift rpm"] = round(min(v["power_rpm"] + 400, v["redline"]), -2)
    return out


def analyse(v, cruise_kmh, km_year, price):
    res, log = simulate(v)
    litres = fuel_l_per_100km(v, cruise_kmh)
    first = best_gear(v, 2.0)[0]
    slope = np.arcsin(np.clip((min(first, 0.95 * v["mass_kg"] * G * DRIVE_SHARE[v["drive"]])
                               - 0.012 * v["mass_kg"] * G) / (v["mass_kg"] * G), 0, 1))
    u = 100 / 3.6
    res.update({
        "Top speed (km/h)": round(top_speed(v)),
        "Power (hp)": round(v["power_kw"] * 1.341),
        "Torque (Nm)": v["torque_nm"],
        "Power/weight (hp/tonne)": round(v["power_kw"] * 1341 / v["mass_kg"], 1),
        "Economy (km/L)": round(100 / litres, 1),
        "CO2 (g/km)": round(litres * FUELS[v["fuel"]][1] * 10),
        "Fuel cost/year (₹)": round(litres * km_year / 100 * price),
        "Braking 100-0 (m)": round(u**2 / (2 * 0.95 * G), 1),
        "Stopping incl. 1 s reaction (m)": round(u + u**2 / (2 * 0.95 * G), 1),
        "Max gradient (%)": round(float(np.tan(slope)) * 100),
    })
    return res, log
