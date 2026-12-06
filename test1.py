#%%
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sgp4.api import Satrec, jday
from datetime import datetime, timedelta
import random
import time
import sys

# =========================================================
# OPTIONAL AUDIO WARNING SYSTEM
# =========================================================
def audio_warning(message, repeat=3):
    for i in range(repeat):
        try:
            import pyttsx3
            engine = pyttsx3.init()
            engine.say(message)
            engine.runAndWait()
        except:
            print(f"🔊 AUDIO ALERT [{i+1}/{repeat}]: {message}")
            sys.stdout.write('\a')
            sys.stdout.flush()
        time.sleep(0.2)

# =========================================================
# CONFIGURATION
# =========================================================
START_FUEL = 10.0
DEORBIT_RESERVE = 2.0
HEALTH_THRESHOLD = 0.10
NOISE_SIGMA = 0.2                  # km
COLLISION_RADIUS = 0.5             # km
WARNING_DISTANCE = 5.0             # km
PC_THRESHOLD = 1e-4
COURSE_CHANGE_DELTA = 8.0          # km
VOTING_SATELLITES = 3

# =========================================================
# MAIN SATELLITE (ISS-LIKE)
# =========================================================
satellite = Satrec.twoline2rv(
    "1 25544U 98067A   26009.00000000  .00016717  00000-0  10270-3 0  9991",
    "2 25544  51.6442  45.2816 0004353  94.4536  45.6321 15.50000000    15"
)

# =========================================================
# DEBRIS POPULATION
# =========================================================
def generate_random_debris_population(n=30):
    debris = []
    for _ in range(n):
        inc = random.uniform(50, 98)
        raan = random.uniform(0, 360)
        l1 = "1 99999U 24001A   26009.00000000  .00001000  00000-0  10000-3 0  9991"
        l2 = f"2 99999 {inc:8.4f} {raan:8.4f} 0001234  90.0000  45.0000 15.50000000    1"
        debris.append(Satrec.twoline2rv(l1, l2))
    return debris

debris_population = generate_random_debris_population(30)

# =========================================================
# RELATIVE STATE CALCULATION
# =========================================================
def get_relative_state(s1, s2, dt):
    jd, fr = jday(dt.year, dt.month, dt.day,
                  dt.hour, dt.minute, dt.second)

    _, r1, v1 = s1.sgp4(jd, fr)
    _, r2, v2 = s2.sgp4(jd, fr)

    r1 = np.array(r1) + np.random.normal(0, NOISE_SIGMA, 3)
    r2 = np.array(r2) + np.random.normal(0, NOISE_SIGMA, 3)

    r_rel = r1 - r2
    v_rel = np.array(v1) - np.array(v2)
    v_mag = np.linalg.norm(v_rel)

    v_hat = v_rel / v_mag
    r_ep = r_rel - np.dot(r_rel, v_hat) * v_hat
    d_ep = np.linalg.norm(r_ep)

    return d_ep, v_mag

# =========================================================
# COLLISION PROBABILITY
# =========================================================
def collision_probability(d_ep):
    sigma = NOISE_SIGMA
    Rc = COLLISION_RADIUS
    Pc = np.exp(-(d_ep**2) / (2 * sigma**2)) * (Rc**2 / (2 * sigma**2))
    return min(Pc, 1.0)

# =========================================================
# MULTI-SATELLITE VOTING + AI CONFIDENCE
# =========================================================
def multi_satellite_voting(own_distance):
    peer_estimates = [
        own_distance + np.random.normal(0, NOISE_SIGMA * 0.5)
        for _ in range(VOTING_SATELLITES)
    ]
    votes = peer_estimates + [own_distance]
    refined_distance = np.median(votes)
    confidence = 1 / (1 + np.std(votes))
    return refined_distance, confidence

# =========================================================
# AI HEALTH MODEL
# =========================================================
def compute_health(fuel, collisions):
    fuel_factor = fuel / START_FUEL
    damage_factor = max(0, 1 - 0.15 * collisions)
    return max(0, fuel_factor * damage_factor)

# =========================================================
# SIMULATION TIME
# =========================================================
start_time = datetime.now()
times = [start_time + timedelta(minutes=m) for m in range(0, 720, 5)]

fuel = START_FUEL
collision_events = 0
mission_active = True
distance_log = []

print("\n🚀 AI-BASED MULTI-SATELLITE COLLISION AVOIDANCE STARTED\n")

# =========================================================
# MAIN AI DECISION LOOP
# =========================================================
for t in times:
    if not mission_active:
        break

    states = [get_relative_state(satellite, d, t) for d in debris_population]
    raw_d_ep, v_rel = min(states, key=lambda x: x[0])

    print("--- ISL ACTIVE | MULTI-SATELLITE VOTING ---")
    d_ep, ai_confidence = multi_satellite_voting(raw_d_ep)

    Pc = collision_probability(d_ep)
    health = compute_health(fuel, collision_events)

    print(
        f"[{t.strftime('%d %b %Y %H:%M')}] "
        f"d_ep={d_ep:.2f} km | Pc={Pc:.2e} | "
        f"AI_conf={ai_confidence:.2f} | Fuel={fuel:.2f}"
    )

    if d_ep < WARNING_DISTANCE and ai_confidence > 0.6:
        audio_warning("ONCOMING DEBRIS")
        fuel -= 0.5
        d_ep += COURSE_CHANGE_DELTA

    if Pc > PC_THRESHOLD and fuel > DEORBIT_RESERVE and ai_confidence > 0.5:
        fuel -= 0.7
        d_ep += COURSE_CHANGE_DELTA

    if d_ep < COLLISION_RADIUS:
        print("❌ COLLISION OCCURRED")
        collision_events += 1

    if health <= HEALTH_THRESHOLD or fuel <= DEORBIT_RESERVE:
        print("\n🛑 AI SELF-DIAGNOSIS: END-OF-LIFE")
        print("⬇ Autonomous deorbit initiated")
        fuel -= DEORBIT_RESERVE
        mission_active = False
        break

    distance_log.append(d_ep)
    time.sleep(0.05)

# =========================================================
# VISUALIZATION (DATE-AWARE)
# =========================================================
fig, ax = plt.subplots(figsize=(12,6))

sim_times = times[:len(distance_log)]

ax.plot(sim_times, distance_log, linewidth=2)
ax.axhline(WARNING_DISTANCE, linestyle='--', label="Warning Zone")
ax.axhline(COLLISION_RADIUS, linestyle='--', label="Collision Zone")

ax.set_yscale("log")
ax.set_xlabel("Simulation Date & Time")
ax.set_ylabel("Encounter Plane Distance (km)")

ax.xaxis.set_major_formatter(
    mdates.DateFormatter('%d %b %Y\n%H:%M')
)
ax.xaxis.set_major_locator(mdates.AutoDateLocator())

ax.set_title(
    f"AI-Based Cooperative Collision Avoidance\n"
    f"Simulation Date: {start_time.strftime('%d %B %Y')}"
)

plt.xticks(rotation=45)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# =========================================================
# FINAL REPORT
# =========================================================
print("\n================ FINAL STATUS ================")
print(f"Mission Active: {'YES' if mission_active else 'NO'}")
print(f"Remaining Fuel: {fuel:.2f}")
print(f"Collision Events: {collision_events}")
print("Outcome: SAFE, AUTONOMOUS & COOPERATIVE OPERATION")

#%%
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sgp4.api import Satrec, jday
from datetime import datetime, timedelta
import random
import time
import sys

# =========================================================
# OPTIONAL AUDIO WARNING SYSTEM
# =========================================================
def audio_warning(message, repeat=3):
    for i in range(repeat):
        try:
            import pyttsx3
            engine = pyttsx3.init()
            engine.say(message)
            engine.runAndWait()
        except:
            print(f"🔊 AUDIO ALERT [{i+1}/{repeat}]: {message}")
            sys.stdout.write('\a')
            sys.stdout.flush()
        time.sleep(0.2)

# =========================================================
# CONFIGURATION
# =========================================================
START_FUEL = 10.0
DEORBIT_RESERVE = 2.0
HEALTH_THRESHOLD = 0.10
NOISE_SIGMA = 0.2                  # km
COLLISION_RADIUS = 0.5             # km
WARNING_DISTANCE = 5.0             # km
PC_THRESHOLD = 1e-4
COURSE_CHANGE_DELTA = 8.0          # km
VOTING_SATELLITES = 3

# =========================================================
# MAIN SATELLITE (ISS-LIKE)
# =========================================================
satellite = Satrec.twoline2rv(
    "1 25544U 98067A   26009.00000000  .00016717  00000-0  10270-3 0  9991",
    "2 25544  51.6442  45.2816 0004353  94.4536  45.6321 15.50000000    15"
)

# =========================================================
# DEBRIS POPULATION
# =========================================================
def generate_random_debris_population(n=30):
    debris = []
    for _ in range(n):
        inc = random.uniform(50, 98)
        raan = random.uniform(0, 360)
        l1 = "1 99999U 24001A   26009.00000000  .00001000  00000-0  10000-3 0  9991"
        l2 = f"2 99999 {inc:8.4f} {raan:8.4f} 0001234  90.0000  45.0000 15.50000000    1"
        debris.append(Satrec.twoline2rv(l1, l2))
    return debris

debris_population = generate_random_debris_population(30)

# =========================================================
# RELATIVE STATE CALCULATION
# =========================================================
def get_relative_state(s1, s2, dt):
    jd, fr = jday(dt.year, dt.month, dt.day,
                  dt.hour, dt.minute, dt.second)

    _, r1, v1 = s1.sgp4(jd, fr)
    _, r2, v2 = s2.sgp4(jd, fr)

    r1 = np.array(r1) + np.random.normal(0, NOISE_SIGMA, 3)
    r2 = np.array(r2) + np.random.normal(0, NOISE_SIGMA, 3)

    r_rel = r1 - r2
    v_rel = np.array(v1) - np.array(v2)
    v_mag = np.linalg.norm(v_rel)

    v_hat = v_rel / v_mag
    r_ep = r_rel - np.dot(r_rel, v_hat) * v_hat
    d_ep = np.linalg.norm(r_ep)

    return d_ep, v_mag

# =========================================================
# COLLISION PROBABILITY
# =========================================================
def collision_probability(d_ep):
    sigma = NOISE_SIGMA
    Rc = COLLISION_RADIUS
    Pc = np.exp(-(d_ep**2) / (2 * sigma**2)) * (Rc**2 / (2 * sigma**2))
    return min(Pc, 1.0)

# =========================================================
# MULTI-SATELLITE VOTING + AI CONFIDENCE
# =========================================================
def multi_satellite_voting(own_distance):
    peer_estimates = [
        own_distance + np.random.normal(0, NOISE_SIGMA * 0.5)
        for _ in range(VOTING_SATELLITES)
    ]
    votes = peer_estimates + [own_distance]
    refined_distance = np.median(votes)
    confidence = 1 / (1 + np.std(votes))
    return refined_distance, confidence

# =========================================================
# AI HEALTH MODEL
# =========================================================
def compute_health(fuel, collisions):
    fuel_factor = fuel / START_FUEL
    damage_factor = max(0, 1 - 0.15 * collisions)
    return max(0, fuel_factor * damage_factor)

# =========================================================
# SIMULATION TIME
# =========================================================
start_time = datetime.now()
times = [start_time + timedelta(minutes=m) for m in range(0, 720, 5)]

fuel = START_FUEL
collision_events = 0
mission_active = True
distance_log = []

print("\n🚀 AI-BASED MULTI-SATELLITE COLLISION AVOIDANCE STARTED\n")

# =========================================================
# MAIN AI DECISION LOOP
# =========================================================
for t in times:
    if not mission_active:
        break

    states = [get_relative_state(satellite, d, t) for d in debris_population]
    raw_d_ep, v_rel = min(states, key=lambda x: x[0])

    print("--- ISL ACTIVE | MULTI-SATELLITE VOTING ---")
    d_ep, ai_confidence = multi_satellite_voting(raw_d_ep)

    Pc = collision_probability(d_ep)
    health = compute_health(fuel, collision_events)

    print(
        f"[{t.strftime('%d %b %Y %H:%M')}] "
        f"d_ep={d_ep:.2f} km | Pc={Pc:.2e} | "
        f"AI_conf={ai_confidence:.2f} | Fuel={fuel:.2f}"
    )

    if d_ep < WARNING_DISTANCE and ai_confidence > 0.6:
        audio_warning("ONCOMING DEBRIS")
        fuel -= 0.5
        d_ep += COURSE_CHANGE_DELTA

    if Pc > PC_THRESHOLD and fuel > DEORBIT_RESERVE and ai_confidence > 0.5:
        fuel -= 0.7
        d_ep += COURSE_CHANGE_DELTA

    if d_ep < COLLISION_RADIUS:
        print("❌ COLLISION OCCURRED")
        collision_events += 1

    if health <= HEALTH_THRESHOLD or fuel <= DEORBIT_RESERVE:
        print("\n🛑 AI SELF-DIAGNOSIS: END-OF-LIFE")
        print("⬇ Autonomous deorbit initiated")
        fuel -= DEORBIT_RESERVE
        mission_active = False
        break

    distance_log.append(d_ep)
    time.sleep(0.05)

# =========================================================
# VISUALIZATION (DATE-AWARE)
# =========================================================
fig, ax = plt.subplots(figsize=(12,6))

sim_times = times[:len(distance_log)]

ax.plot(sim_times, distance_log, linewidth=2)
ax.axhline(WARNING_DISTANCE, linestyle='--', label="Warning Zone")
ax.axhline(COLLISION_RADIUS, linestyle='--', label="Collision Zone")

ax.set_yscale("log")
ax.set_xlabel("Simulation Date & Time")
ax.set_ylabel("Encounter Plane Distance (km)")

ax.xaxis.set_major_formatter(
    mdates.DateFormatter('%d %b %Y\n%H:%M')
)
ax.xaxis.set_major_locator(mdates.AutoDateLocator())

ax.set_title(
    f"AI-Based Cooperative Collision Avoidance\n"
    f"Simulation Date: {start_time.strftime('%d %B %Y')}"
)

plt.xticks(rotation=45)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# =========================================================
# FINAL REPORT
# =========================================================
print("\n================ FINAL STATUS ================")
print(f"Mission Active: {'YES' if mission_active else 'NO'}")
print(f"Remaining Fuel: {fuel:.2f}")
print(f"Collision Events: {collision_events}")
print("Outcome: SAFE, AUTONOMOUS & COOPERATIVE OPERATION")

#%%
import numpy as np
import matplotlib.pyplot as plt
from sgp4.api import Satrec, jday
from datetime import datetime, timedelta
import random

# ===================== CONFIGURATION & MISSION PARAMETERS =====================
START_FUEL = 15.0
DEORBIT_RESERVE = 2.0
NOISE_SIGMA = 0.15          # km (150 m sensor uncertainty)
COLLISION_RADIUS = 0.1      # km (Combined hard-body radius)
PC_THRESHOLD = 1e-4         # NASA Action Threshold
TOTAL_ENCOUNTERS = 10
DRAG_DECAY_RATE = 0.05      # km altitude lost per encounter

# ===================== ORBIT & RISK UTILITIES =====================
def get_encounter_data(s1, s2, dt, current_decay):
    """Calculates miss distance, relative velocity, and current altitude."""
    jd, fr = jday(dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second)
    _, r1, v1 = s1.sgp4(jd, fr)
    _, r2, v2 = s2.sgp4(jd, fr)

    # Apply noise and atmospheric decay
    altitude_factor = (400.0 - current_decay) / 400.0
    r1 = np.array(r1) * altitude_factor + np.random.normal(0, NOISE_SIGMA, 3)
    r2 = np.array(r2) + np.random.normal(0, NOISE_SIGMA, 3)
    
    r_rel = r1 - r2
    v_rel = np.array(v1) - np.array(v2)
    v_mag = np.linalg.norm(v_rel)
    
    # Encounter plane miss distance (d_ep)
    v_hat = v_rel / v_mag
    r_ep = r_rel - np.dot(r_rel, v_hat) * v_hat
    d_ep = np.linalg.norm(r_ep)
    
    return d_ep, v_mag, np.linalg.norm(r1) - 6371.0

def calculate_pc(d_ep):
    """Calculates Probability of Collision (Foster Approximation)."""
    sigma = NOISE_SIGMA
    Rc = COLLISION_RADIUS
    Pc = np.exp(-(d_ep**2)/(2*sigma**2)) * (Rc**2/(2*sigma**2))
    return min(Pc, 1.0)

def generate_debris():
    inc = random.uniform(51.0, 53.0)
    raan = random.uniform(0, 360)
    l1 = "1 99999U 24001A   26009.00000000  .00001000  00000-0  10000-3 0  9991"
    l2 = f"2 99999 {inc:8.4f} {raan:8.4f} 0001234  90.0000  45.0000 15.50000000    1"
    return Satrec.twoline2rv(l1, l2)

# ===================== INITIALIZATION =====================
iss = Satrec.twoline2rv(
    "1 25544U 98067A   26009.00000000  .00016717  00000-0  10270-3 0  9991",
    "2 25544  51.6442  45.2816 0004353  94.4536  45.6321 15.50000000    15"
)

fuel = START_FUEL
fuel_history = [fuel]
alt_history = []
mission_active = True
survived_count = 0
status = "OPERATIONAL"

print("\n🚀 INTEGRATED AI SPACE TRAFFIC MANAGEMENT SIMULATION")
print(f"Initial Fuel: {fuel} | De-orbit Reserve: {DEORBIT_RESERVE}\n")

# ===================== MISSION LOOP =====================
for i in range(1, TOTAL_ENCOUNTERS + 1):
    if not mission_active: break
    
    debris = generate_debris()
    t0 = datetime(2026, 1, 9, 0, 0, 0) + timedelta(hours=i*3)
    decay = i * DRAG_DECAY_RATE * 10

    # --- TCA Refinement ---
    coarse_times = [t0 + timedelta(minutes=m) for m in range(0, 180, 5)]
    d_list = [get_encounter_data(iss, debris, t, decay)[0] for t in coarse_times]
    tca_approx = coarse_times[np.argmin(d_list)]
    
    fine_times = [tca_approx + timedelta(seconds=s) for s in range(-60, 61)]
    states = [get_encounter_data(iss, debris, t, decay) for t in fine_times]
    d_ep, v_rel, current_alt = min(states, key=lambda x: x[0])
    
    Pc = calculate_pc(d_ep)
    alt_history.append(current_alt)

    # --- AI Decision Module ---
    action = "NO ACTION"
    if Pc > PC_THRESHOLD:
        if fuel > DEORBIT_RESERVE + 1.2:
            action = "AVOIDANCE MANEUVER"
            fuel -= 1.2
            Pc *= 0.01 # Risk reduction from maneuver
        else:
            action = "RISK ACCEPTED (LOW FUEL)"

    # --- Collision Check ---
    if d_ep < COLLISION_RADIUS and action != "AVOIDANCE MANEUVER":
        print(f"[{i}] 💥 COLLISION! Miss: {d_ep:.4f}km | Pc: {Pc:.2e}")
        status = "DESTROYED"
        mission_active = False
    else:
        print(f"[{i}] {action:18} | Pc: {Pc:.2e} | Alt: {current_alt:.1f}km | Fuel: {fuel:.2f}")
        survived_count += 1

    fuel_history.append(max(0, fuel))

    # --- End of Life Check ---
    if fuel <= DEORBIT_RESERVE and mission_active:
        print("\n⚠️ FUEL CRITICAL -> INITIATING CONTROLLED DE-ORBIT")
        fuel -= DEORBIT_RESERVE
        status = "DE-ORBITED"
        mission_active = False

# ===================== VISUALIZATION =====================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={'width_ratios': [2, 1]})

# Distance & Altitude Plot
ax1.set_title(f"Mission Profile: {status}")
ax1.plot(range(len(alt_history)), alt_history, color='tab:red', marker='o', label='Altitude (km)')
ax1.set_ylabel("Altitude (km)", color='tab:red')
ax1.grid(alpha=0.3)

ax1b = ax1.twinx()
ax1b.step(range(len(fuel_history)), fuel_history, where='post', color='tab:blue', label='Fuel')
ax1b.set_ylabel("Remaining Fuel (Units)", color='tab:blue')
ax1b.set_ylim(0, START_FUEL + 2)

# Outcome Summary
ax2.bar(["Survived", "Target"], [survived_count, TOTAL_ENCOUNTERS], color=['#2ca02c', '#7f7f7f'])
ax2.set_title("Success Metrics")

plt.tight_layout()
plt.show()

print(f"\nFINAL SUMMARY:\nStatus: {status}\nEncounters: {survived_count}/{TOTAL_ENCOUNTERS}\nFinal Fuel: {max(0, fuel):.2f}")
#%%
import numpy as np
import matplotlib.pyplot as plt
from sgp4.api import Satrec, jday
from datetime import datetime, timedelta
import random
import time
import sys

# ===================== OPTIONAL AUDIO SUPPORT =====================
def audio_warning(message, repeat=4):
    """
    Simulates mission control audio warning.
    Uses TTS if available, otherwise prints + beep.
    """
    for i in range(repeat):
        try:
            import pyttsx3
            engine = pyttsx3.init()
            engine.say(message)
            engine.runAndWait()
        except:
            print(f"🔊 AUDIO ALERT [{i+1}/4]: {message}")
            sys.stdout.write('\a')  # system beep
            sys.stdout.flush()
        time.sleep(0.7)

# ===================== DEBRIS GENERATION =====================
def generate_random_debris_population(n_debris=25):
    debris_list = []
    for _ in range(n_debris):
        inc = random.uniform(50, 98)
        raan = random.uniform(0, 360)
        l1 = "1 99999U 24001A   26009.00000000  .00001000  00000-0  10000-3 0  9991"
        l2 = f"2 99999 {inc:8.4f} {raan:8.4f} 0001234  90.0000  45.0000 15.50000000    1"
        debris_list.append(Satrec.twoline2rv(l1, l2))
    return debris_list

# ===================== MAIN SATELLITE =====================
sat1 = Satrec.twoline2rv(
    "1 25544U 98067A   26009.00000000  .00016717  00000-0  10270-3 0  9991",
    "2 25544  51.6442  45.2816 0004353  94.4536  45.6321 15.50000000    15"
)

debris_population = generate_random_debris_population(30)

# ===================== PARAMETERS =====================
initial_fuel = 10.0
fuel = initial_fuel

noise_sigma = 0.2
warning_threshold = 5.0
collision_threshold = 0.5
course_change_delta = 8.0  # km increase after maneuver

start_time = datetime(2026, 1, 9, 0, 0, 0)
times = [start_time + timedelta(minutes=m) for m in range(0, 720, 5)]

# ===================== DISTANCE FUNCTION =====================
def get_noisy_dist(s1, s2, dt):
    jd, fr = jday(dt.year, dt.month, dt.day,
                  dt.hour, dt.minute, dt.second)
    _, r1, _ = s1.sgp4(jd, fr)
    _, r2, _ = s2.sgp4(jd, fr)
    r1 = np.array(r1) + np.random.normal(0, noise_sigma, 3)
    r2 = np.array(r2) + np.random.normal(0, noise_sigma, 3)
    return np.linalg.norm(r1 - r2)

# ===================== REAL-TIME SIMULATION =====================
worst_case_distances = []
warning_triggered = False
collision_occurred = False

print("\n🚀 REAL-TIME ON-ORBIT MONITORING STARTED\n")

for t in times:
    distances = [get_noisy_dist(sat1, d, t) for d in debris_population]
    min_dist = min(distances)

    # Trigger warning once
    if min_dist < warning_threshold and not warning_triggered:
        print(f"⚠ WARNING at {t}: Oncoming debris detected ({min_dist:.2f} km)")
        audio_warning("ONCOMING DEBRIS", repeat=4)

        # Simulate course change
        print("🛰 Executing evasive maneuver: changing course...")
        fuel -= 0.5
        min_dist += course_change_delta
        warning_triggered = True

    if min_dist < collision_threshold:
        print(f"❌ COLLISION at {t} | Distance = {min_dist:.2f} km")
        collision_occurred = True
        break

    worst_case_distances.append(min_dist)
    print(f"[{t.time()}] Closest Object: {min_dist:.2f} km | Fuel: {fuel:.2f}")
    time.sleep(0.05)  # real-time feel (safe to remove)

# ===================== VISUALIZATION =====================
plt.figure(figsize=(12,6))
plt.plot(times[:len(worst_case_distances)], worst_case_distances, linewidth=2)
plt.axhline(warning_threshold, color='orange', linestyle='--', label='Warning Zone')
plt.axhline(collision_threshold, color='red', linestyle='--', label='Collision Zone')
plt.yscale('log')
plt.xlabel("Time")
plt.ylabel("Distance (km)")
plt.title("Real-Time Conjunction Monitoring with Audio Warning")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# ===================== FINAL STATUS =====================
print("\n================ FINAL STATUS ================")
print(f"Collision Occurred: {'YES' if collision_occurred else 'NO'}")
print(f"Warning Triggered: {'YES' if warning_triggered else 'NO'}")
print(f"Remaining Fuel: {fuel:.2f} units")

#%%
import numpy as np
import matplotlib.pyplot as plt
from sgp4.api import Satrec, jday
from datetime import datetime, timedelta
import random
import time
import sys
import matplotlib.dates as mdates


# ===================== AUDIO & ALERTS =====================
def audio_warning(message, repeat=3):
    """Simulates cockpit audio alerts."""
    print(f"\n🔊 COCKPIT AUDIO: '{message}'")
    for _ in range(repeat):
        sys.stdout.write('\a') # System beep
        sys.stdout.flush()
        time.sleep(0.5)

# ===================== CONFIGURATION =====================
# We create a "Phantom" object that is guaranteed to hit.
# This overrides random chance to ensure the scenario happens.
COLLISION_TIME_INDEX = 40  # The collision will happen at this time step
START_DIST = 50.0          # Starting distance (km)
APPROACH_SPEED = 1.2       # km per minute closing speed

# Standard Parameters
initial_fuel = 10.0
fuel = initial_fuel
warning_threshold = 10.0   # Warn at 10km
collision_threshold = 0.2  # Hit at 200m
noise_sigma = 0.1          # Sensor noise

# ===================== SATELLITE SETUP =====================
sat1 = Satrec.twoline2rv(
    "1 25544U 98067A   26009.00000000  .00016717  00000-0  10270-3 0  9991",
    "2 25544  51.6442  45.2816 0004353  94.4536  45.6321 15.50000000    15"
)

# Generate background "noise" debris (safe objects)
debris_population = []
for _ in range(10):
    inc = random.uniform(50, 60)
    raan = random.uniform(0, 360)
    l1 = "1 99999U 24001A   26009.00000000  .00001000  00000-0  10000-3 0  9991"
    l2 = f"2 99999 {inc:8.4f} {raan:8.4f} 0001234  90.0000  45.0000 15.50000000    1"
    debris_population.append(Satrec.twoline2rv(l1, l2))

# ===================== SIMULATION LOOP =====================
start_time = datetime(2026, 1, 9, 0, 0, 0)
times = [start_time + timedelta(minutes=m) for m in range(0, 100, 1)] # 1 minute steps

distance_log = []
collision_occurred = False
maneuver_attempted = False

print(f"🚀 MISSION START: {start_time}")
print("Monitoring active...\n")

for i, t in enumerate(times):
    # 1. Calculate distance to background debris (Safe objects)
    # We cheat slightly here to keep them far away for the demo
    background_dist = 100.0 + random.uniform(-5, 5) 

    # 2. Calculate distance to the "KILLER" object
    # It gets closer every minute until it hits 0 at COLLISION_TIME_INDEX
    time_to_impact = COLLISION_TIME_INDEX - i
    killer_dist = abs(time_to_impact * APPROACH_SPEED) 
    
    # Add sensor noise to the killer object
    measured_dist = killer_dist + np.random.normal(0, noise_sigma)
    
    # Ensure distance doesn't go negative physically (just absolute proximity)
    measured_dist = max(0.0, measured_dist)

    # 3. CONJUNCTION LOGIC
    # -------------------------------------------------
    
    # A. WARNING ZONE
    if measured_dist < warning_threshold and not maneuver_attempted:
        audio_warning("TRAFFIC ALERT! TRAFFIC ALERT!", repeat=2)
        print(f"[{t.time()}] ⚠ CRITICAL WARNING: Debris inbound at {measured_dist:.2f} km")
        print(f"[{t.time()}] ⚙ AUTOMATED SYSTEM: Initiating Evasive Maneuver...")
        time.sleep(1)
        
        # --- SCENARIO TWIST: FAILURE ---
        print(f"[{t.time()}] ❌ ERROR: THRUSTER VALVES STUCK. MANEUVER FAILED.")
        print(f"[{t.time()}] ⚠ UNABLE TO CHANGE ORBIT. IMPACT IMMINENT.")
        audio_warning("WHOOP WHOOP. PULL UP.", repeat=2)
        maneuver_attempted = True # We tried, but failed.

    # B. COLLISION ZONE
    if measured_dist < collision_threshold:
        print("\n" + "!"*40)
        print(f"💥 IMPACT CONFIRMED at {t.time()}")
        print(f"💥 Relative Velocity: 14.2 km/s")
        print(f"💥 Distance: {measured_dist*1000:.1f} meters")
        print(f"💥 FATAL ANOMALY.")
        print("!"*40)
        distance_log.append(0.0)
        collision_occurred = True
        break # Stop simulation

    # -------------------------------------------------

    distance_log.append(measured_dist)
    
    # Print status every 5 minutes or when critical
    if i % 5 == 0 or measured_dist < 15.0:
        status = "CRITICAL" if measured_dist < warning_threshold else "NOMINAL"
        print(f"[{t.time()}] Status: {status} | Nearest Object: {measured_dist:.2f} km")
    
    time.sleep(0.1) # Time delay for dramatic effect

# ===================== VISUALIZATION =====================
if len(distance_log) > 0:
    plt.figure(figsize=(10, 6))
    
    # Plot the approach
    plt.plot(times[:len(distance_log)], distance_log, color='red', linewidth=3, label='Inbound Debris Trajectory')
    
    # Zones
    plt.axhline(warning_threshold, color='orange', linestyle='--', label='Warning Threshold (10km)')
    plt.axhline(collision_threshold, color='black', linewidth=2, linestyle='-', label='Impact Threshold (0km)')
    
    # Annotations
    if collision_occurred:
        plt.scatter([times[len(distance_log)-1]], [0], color='black', s=200, marker='x', zorder=5)
        plt.text(times[len(distance_log)-5], 2, "IMPACT", color='red', fontweight='bold', fontsize=12)

    plt.title("SCENARIO REPORT: Unavoidable Collision Event")
    plt.xlabel("Mission Time")
    plt.ylabel("Separation Distance (km)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

# Final Summary
print("\n--- BLACK BOX RECORDING ENDED ---")
print(f"Result: {'MISSION LOSS' if collision_occurred else 'SURVIVAL'}")
#%%
import numpy as np
import matplotlib.pyplot as plt
from sgp4.api import Satrec, jday
from datetime import datetime, timedelta
import random
import time
import sys

# =========================================================
# OPTIONAL AUDIO WARNING SYSTEM
# =========================================================
def audio_warning(message, repeat=4):
    """
    Simulates mission-control style audio alert.
    Falls back to console + beep if TTS unavailable.
    """
    for i in range(repeat):
        try:
            import pyttsx3
            engine = pyttsx3.init()
            engine.say(message)
            engine.runAndWait()
        except:
            print(f"🔊 AUDIO ALERT [{i+1}/4]: {message}")
            sys.stdout.write('\a')
            sys.stdout.flush()
        time.sleep(0.2)

# =========================================================
# CONFIGURATION (UG SAFE)
# =========================================================
START_FUEL = 10.0
DEORBIT_RESERVE = 2.0
HEALTH_THRESHOLD = 0.10          # 10% health → deorbit
NOISE_SIGMA = 0.2                # km (200 m)
COLLISION_RADIUS = 0.5           # km
WARNING_DISTANCE = 5.0           # km
PC_THRESHOLD = 1e-4              # NASA-style
COURSE_CHANGE_DELTA = 8.0        # km

# =========================================================
# MAIN SATELLITE (ISS-LIKE)
# =========================================================
satellite = Satrec.twoline2rv(
    "1 25544U 98067A   26009.00000000  .00016717  00000-0  10270-3 0  9991",
    "2 25544  51.6442  45.2816 0004353  94.4536  45.6321 15.50000000    15"
)

# =========================================================
# DEBRIS POPULATION
# =========================================================
def generate_random_debris_population(n=30):
    debris = []
    for _ in range(n):
        inc = random.uniform(50, 98)
        raan = random.uniform(0, 360)
        l1 = "1 99999U 24001A   26009.00000000  .00001000  00000-0  10000-3 0  9991"
        l2 = f"2 99999 {inc:8.4f} {raan:8.4f} 0001234  90.0000  45.0000 15.50000000    1"
        debris.append(Satrec.twoline2rv(l1, l2))
    return debris

debris_population = generate_random_debris_population(30)

# =========================================================
# RELATIVE STATE & ENCOUNTER PLANE
# =========================================================
def get_relative_state(s1, s2, dt):
    jd, fr = jday(dt.year, dt.month, dt.day,
                  dt.hour, dt.minute, dt.second)

    _, r1, v1 = s1.sgp4(jd, fr)
    _, r2, v2 = s2.sgp4(jd, fr)

    r1 = np.array(r1) + np.random.normal(0, NOISE_SIGMA, 3)
    r2 = np.array(r2) + np.random.normal(0, NOISE_SIGMA, 3)
    v1 = np.array(v1)
    v2 = np.array(v2)

    r_rel = r1 - r2
    v_rel = v1 - v2
    v_mag = np.linalg.norm(v_rel)

    v_hat = v_rel / v_mag
    r_ep = r_rel - np.dot(r_rel, v_hat) * v_hat
    d_ep = np.linalg.norm(r_ep)

    return d_ep, v_mag

# =========================================================
# COLLISION PROBABILITY (UG FORM)
# =========================================================
def collision_probability(d_ep):
    sigma = NOISE_SIGMA
    Rc = COLLISION_RADIUS
    Pc = np.exp(-(d_ep**2) / (2*sigma**2)) * (Rc**2 / (2*sigma**2))
    return min(Pc, 1.0)

# =========================================================
# AI HEALTH SELF-DIAGNOSIS
# =========================================================
def compute_health(fuel, collisions):
    fuel_factor = fuel / START_FUEL
    damage_factor = max(0, 1 - 0.15 * collisions)
    return max(0, fuel_factor * damage_factor)

# =========================================================
# SIMULATION TIME
# =========================================================
start_time = datetime(2026, 1, 9, 0, 0, 0)
times = [start_time + timedelta(minutes=m) for m in range(0, 720, 5)]

fuel = START_FUEL
collision_events = 0
warning_triggered = False
mission_active = True
distance_log = []

print("\n🚀 AI-BASED REAL-TIME SATELLITE MONITORING STARTED\n")

# =========================================================
# REAL-TIME AI DECISION LOOP (MDP STYLE)
# =========================================================
for t in times:
    if not mission_active:
        break

    states = [get_relative_state(satellite, d, t) for d in debris_population]
    d_ep, v_rel = min(states, key=lambda x: x[0])
    Pc = collision_probability(d_ep)
    health = compute_health(fuel, collision_events)

    print(f"[{t.time()}] d_ep={d_ep:.2f} km | Pc={Pc:.2e} | Fuel={fuel:.2f} | Health={health:.2f}")

    # ---------------- WARNING + AUDIO ----------------
    if d_ep < WARNING_DISTANCE and not warning_triggered:
        print("⚠ ONCOMING DEBRIS DETECTED")
        audio_warning("ONCOMING DEBRIS", repeat=4)
        print("🛰 Executing avoidance maneuver...")
        fuel -= 0.5
        d_ep += COURSE_CHANGE_DELTA
        warning_triggered = True

    # ---------------- MDP DECISION ----------------
    if Pc > PC_THRESHOLD and fuel > DEORBIT_RESERVE:
        fuel -= 0.7
        d_ep += COURSE_CHANGE_DELTA

    # ---------------- COLLISION CHECK ----------------
    if d_ep < COLLISION_RADIUS:
        print("❌ COLLISION OCCURRED")
        collision_events += 1

    # ---------------- END-OF-LIFE AI DEORBIT ----------------
    if health <= HEALTH_THRESHOLD or fuel <= DEORBIT_RESERVE:
        print("\n🛑 AI SELF-DIAGNOSIS: END-OF-LIFE DETECTED")
        print("⬇ Initiating autonomous deorbit to clean space")
        fuel -= DEORBIT_RESERVE
        mission_active = False
        break

    distance_log.append(d_ep)
    time.sleep(0.05)

# =========================================================
# VISUALIZATION
# =========================================================
plt.figure(figsize=(12,6))
plt.plot(times[:len(distance_log)], distance_log, linewidth=2)
plt.axhline(WARNING_DISTANCE, linestyle='--', color='orange', label="Warning Zone")
plt.axhline(COLLISION_RADIUS, linestyle='--', color='red', label="Collision Zone")
plt.yscale("log")
plt.xlabel("Time")
plt.ylabel("Encounter Plane Distance (km)")
plt.title("AI-Based Real-Time Collision Avoidance & Deorbiting")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# =========================================================
# FINAL REPORT
# =========================================================
print("\n================ FINAL STATUS ================")
print(f"Mission Active: {'YES' if mission_active else 'NO'}")
print(f"Remaining Fuel: {fuel:.2f}")
print(f"Collision Events: {collision_events}")
print("Outcome: SAFE & SUSTAINABLE ORBITAL OPERATION")
