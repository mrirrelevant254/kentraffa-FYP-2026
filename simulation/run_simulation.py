import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import traci
import traci.constants as tc
import pandas as pd
import json
from control.signal_controller import AdaptiveSignalController, GREEN, YELLOW, RED

# ── SUMO setup ────────────────────────────────────────────────────────────────
SUMO_HOME   = os.environ.get("SUMO_HOME", "C:/Program Files (x86)/Eclipse/Sumo")
SUMO_BINARY = os.path.join(SUMO_HOME, "bin", "sumo.exe")
CONFIG_FILE = os.path.join(os.path.dirname(__file__),
                           "network", "kentraffa.sumocfg")

# Traffic light ID in the network
TL_ID = "CENTER"

# Approach lanes for each direction
APPROACH_LANES = {
    "NORTH": ["N2C_0", "N2C_1"],
    "SOUTH": ["S2C_0", "S2C_1"],
    "EAST":  ["E2C_0", "E2C_1"],
    "WEST":  ["W2C_0", "W2C_1"],
}

# SUMO phase indices (must match the generated signal plan)
# Phase 0: NORTH-SOUTH green, Phase 2: EAST-WEST green
PHASE_MAP = {
    ("NORTH", "SOUTH"): 0,
    ("EAST",  "WEST"):  2,
}


def get_lane_vehicle_counts() -> dict:
    """Count vehicles waiting on each approach."""
    counts = {}
    for direction, lanes in APPROACH_LANES.items():
        total = sum(traci.lane.getLastStepVehicleNumber(lane)
                    for lane in lanes
                    if lane in traci.lane.getIDList())
        counts[direction] = total
    return counts


def get_average_waiting_time() -> float:
    """Get average waiting time across all vehicles."""
    vehicle_ids = traci.vehicle.getIDList()
    if not vehicle_ids:
        return 0.0
    total_wait = sum(traci.vehicle.getWaitingTime(v) for v in vehicle_ids)
    return total_wait / len(vehicle_ids)


def get_queue_lengths() -> dict:
    """Get queue length (halting vehicles) per approach."""
    queues = {}
    for direction, lanes in APPROACH_LANES.items():
        total = sum(traci.lane.getLastStepHaltingNumber(lane)
                    for lane in lanes
                    if lane in traci.lane.getIDList())
        queues[direction] = total
    return queues


def run_fixed_time(duration=3600, cycle=120, ns_green=60, ew_green=60):
    """
    Run simulation with fixed-time control (baseline).
    Returns metrics dict.
    """
    print("\n" + "="*55)
    print("  RUNNING: Fixed-Time Control (Baseline)")
    print("="*55)

    traci.start([SUMO_BINARY, "-c", CONFIG_FILE, "--no-warnings"])

    step          = 0
    total_wait    = 0.0
    total_vehicles= 0
    wait_samples  = []
    queue_samples = []
    phase_timer   = 0
    current_phase = 0   # 0=NS green, 1=NS yellow, 2=EW green, 3=EW yellow

    phase_durations = {0: ns_green, 1: 3, 2: ew_green, 3: 3}

    while step < duration:
        traci.simulationStep()

        # Fixed-time phase switching
        phase_timer += 1
        if phase_timer >= phase_durations[current_phase]:
            current_phase = (current_phase + 1) % 4
            traci.trafficlight.setPhase(TL_ID, current_phase)
            phase_timer = 0

        # Collect metrics every 10 steps
        if step % 10 == 0:
            avg_wait = get_average_waiting_time()
            queues   = get_queue_lengths()
            wait_samples.append(avg_wait)
            queue_samples.append(sum(queues.values()))

        step += 1
        if step % 300 == 0:
            print(f"  Step {step:4d}/{duration} | "
                  f"Vehicles: {len(traci.vehicle.getIDList()):3d} | "
                  f"Avg wait: {get_average_waiting_time():.1f}s")

    traci.close()

    return {
        'mode':          'Fixed-Time',
        'avg_wait':      round(sum(wait_samples) / len(wait_samples), 2),
        'max_queue':     max(queue_samples),
        'avg_queue':     round(sum(queue_samples) / len(queue_samples), 2),
        'wait_series':   wait_samples,
        'queue_series':  queue_samples,
    }


def run_adaptive(duration=3600):
    """
    Run simulation with KenTraffa adaptive control.
    Returns metrics dict.
    """
    print("\n" + "="*55)
    print("  RUNNING: KenTraffa Adaptive Control")
    print("="*55)

    traci.start([SUMO_BINARY, "-c", CONFIG_FILE, "--no-warnings"])

    controller   = AdaptiveSignalController()
    step         = 0
    wait_samples = []
    queue_samples= []
    last_phase   = None

    while step < duration:
        traci.simulationStep()

        # Get real-time counts from SUMO
        counts  = get_lane_vehicle_counts()
        signals = controller.update(counts)
        status  = controller.get_status()

        # Apply signal to SUMO traffic light
        active_dirs = set(status['active_directions'])
        if controller.in_yellow:
            sumo_phase = 1  # yellow
        elif ("NORTH" in active_dirs and "SOUTH" in active_dirs):
            sumo_phase = 0  # NS green
        else:
            sumo_phase = 2  # EW green

        if sumo_phase != last_phase:
            try:
                traci.trafficlight.setPhase(TL_ID, sumo_phase)
                last_phase = sumo_phase
            except Exception:
                pass

        # Collect metrics every 10 steps
        if step % 10 == 0:
            avg_wait = get_average_waiting_time()
            queues   = get_queue_lengths()
            wait_samples.append(avg_wait)
            queue_samples.append(sum(queues.values()))

        step += 1
        if step % 300 == 0:
            print(f"  Step {step:4d}/{duration} | "
                  f"Vehicles: {len(traci.vehicle.getIDList()):3d} | "
                  f"Avg wait: {get_average_waiting_time():.1f}s | "
                  f"Phase: {status['active_directions']}")

    traci.close()

    return {
        'mode':         'KenTraffa Adaptive',
        'avg_wait':     round(sum(wait_samples) / len(wait_samples), 2),
        'max_queue':    max(queue_samples),
        'avg_queue':    round(sum(queue_samples) / len(queue_samples), 2),
        'wait_series':  wait_samples,
        'queue_series': queue_samples,
    }


def print_comparison(fixed: dict, adaptive: dict):
    """Print a formatted comparison table."""
    print("\n" + "="*55)
    print("  RESULTS COMPARISON")
    print("="*55)

    wait_improvement  = ((fixed['avg_wait']  - adaptive['avg_wait'])
                         / fixed['avg_wait']  * 100) if fixed['avg_wait']  else 0
    queue_improvement = ((fixed['avg_queue'] - adaptive['avg_queue'])
                         / fixed['avg_queue'] * 100) if fixed['avg_queue'] else 0

    print(f"  {'Metric':<25} {'Fixed-Time':>12} {'Adaptive':>12} {'Improvement':>12}")
    print(f"  {'-'*25} {'-'*12} {'-'*12} {'-'*12}")
    print(f"  {'Avg Wait Time (s)':<25} {fixed['avg_wait']:>12.2f} "
          f"{adaptive['avg_wait']:>12.2f} {wait_improvement:>11.1f}%")
    print(f"  {'Avg Queue Length':<25} {fixed['avg_queue']:>12.2f} "
          f"{adaptive['avg_queue']:>12.2f} {queue_improvement:>11.1f}%")
    print(f"  {'Max Queue Length':<25} {fixed['max_queue']:>12} "
          f"{adaptive['max_queue']:>12}")
    print("="*55)

    return {
        'wait_improvement':  round(wait_improvement,  1),
        'queue_improvement': round(queue_improvement, 1),
    }


def save_results(fixed: dict, adaptive: dict, improvements: dict):
    """Save results to CSV and JSON."""
    os.makedirs("simulation/results", exist_ok=True)

    # Summary CSV
    summary = pd.DataFrame([
        {
            'Mode':        fixed['mode'],
            'Avg_Wait_s':  fixed['avg_wait'],
            'Avg_Queue':   fixed['avg_queue'],
            'Max_Queue':   fixed['max_queue'],
        },
        {
            'Mode':        adaptive['mode'],
            'Avg_Wait_s':  adaptive['avg_wait'],
            'Avg_Queue':   adaptive['avg_queue'],
            'Max_Queue':   adaptive['max_queue'],
        },
    ])
    summary.to_csv("simulation/results/summary.csv", index=False)

    # Time series CSV
    series = pd.DataFrame({
        'Step':              list(range(len(fixed['wait_series']))),
        'Fixed_Wait':        fixed['wait_series'],
        'Adaptive_Wait':     adaptive['wait_series'],
        'Fixed_Queue':       fixed['queue_series'],
        'Adaptive_Queue':    adaptive['queue_series'],
    })
    series.to_csv("simulation/results/timeseries.csv", index=False)

    # JSON report
    report = {
        'fixed':        {k: v for k, v in fixed.items()
                         if k not in ('wait_series', 'queue_series')},
        'adaptive':     {k: v for k, v in adaptive.items()
                         if k not in ('wait_series', 'queue_series')},
        'improvements': improvements,
    }
    with open("simulation/results/report.json", "w") as f:
        json.dump(report, f, indent=2)

    print("\n  Results saved to simulation/results/")
    print("    summary.csv    — headline metrics")
    print("    timeseries.csv — per-step wait & queue data")
    print("    report.json    — full JSON report")


if __name__ == "__main__":
    fixed    = run_fixed_time(duration=3600)
    adaptive = run_adaptive(duration=3600)
    improvements = print_comparison(fixed, adaptive)
    save_results(fixed, adaptive, improvements)