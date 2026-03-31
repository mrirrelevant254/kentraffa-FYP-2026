"""
KenTraffa — Adaptive Traffic Management System
Geofry Mwangi Burugu | SC200/0397/2022
Murang'a University of Technology | FYP 2026

Usage:
    python main.py --mode detect    # Run detection on video
    python main.py --mode dashboard # Launch Streamlit dashboard
    python main.py --mode simulate  # Run SUMO simulation
    python main.py --mode results   # Visualize simulation results
"""

import argparse
import subprocess
import sys
import os

def run_detection():
    from detection.detector import TrafficDetector
    detector = TrafficDetector(model_path='models/yolov8n.pt', confidence=0.4)
    detector.process_video(source='data/raw/nairobi_test.mp4')

def run_dashboard():
    subprocess.run([sys.executable, "-m", "streamlit",
                    "run", "dashboard/app.py"])

def run_simulation():
    from simulation.run_simulation import run_fixed_time, run_adaptive
    from simulation.run_simulation import print_comparison, save_results
    fixed       = run_fixed_time(duration=3600)
    adaptive    = run_adaptive(duration=3600)
    improvements= print_comparison(fixed, adaptive)
    save_results(fixed, adaptive, improvements)

def run_results():
    exec(open("simulation/visualize_results.py").read())

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="KenTraffa Traffic System")
    parser.add_argument("--mode", choices=["detect","dashboard","simulate","results"],
                        default="dashboard",
                        help="Which module to run (default: dashboard)")
    args = parser.parse_args()

    print(f"\n🚦 KenTraffa — Starting in '{args.mode}' mode...\n")

    if   args.mode == "detect":    run_detection()
    elif args.mode == "dashboard": run_dashboard()
    elif args.mode == "simulate":  run_simulation()
    elif args.mode == "results":   run_results()