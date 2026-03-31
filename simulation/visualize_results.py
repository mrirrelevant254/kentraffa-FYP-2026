import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import json

# ── Load results ──────────────────────────────────────────────────────────────
summary = pd.read_csv("simulation/results/summary.csv")
series  = pd.read_csv("simulation/results/timeseries.csv")

with open("simulation/results/report.json") as f:
    report = json.load(f)

improvements = report['improvements']

# ── Plot style ────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'figure.facecolor': '#0e1117',
    'axes.facecolor':   '#1e2130',
    'axes.edgecolor':   '#444',
    'axes.labelcolor':  'white',
    'xtick.color':      'white',
    'ytick.color':      'white',
    'text.color':       'white',
    'grid.color':       '#333',
    'grid.linestyle':   '--',
    'grid.alpha':       0.5,
})

FIXED_COLOR    = '#e74c3c'
ADAPTIVE_COLOR = '#2ecc71'

fig, axes = plt.subplots(2, 2, figsize=(14, 9))
fig.suptitle('KenTraffa — Simulation Results vs Fixed-Time Baseline',
             fontsize=16, fontweight='bold', color='white', y=0.98)

# ── Chart 1: Average wait time comparison (bar) ───────────────────────────────
ax1 = axes[0, 0]
bars = ax1.bar(['Fixed-Time', 'KenTraffa\nAdaptive'],
               [report['fixed']['avg_wait'], report['adaptive']['avg_wait']],
               color=[FIXED_COLOR, ADAPTIVE_COLOR], width=0.5)
ax1.set_title('Average Waiting Time (seconds)', color='white', fontweight='bold')
ax1.set_ylabel('Seconds')
ax1.grid(axis='y')
for bar, val in zip(bars, [report['fixed']['avg_wait'],
                             report['adaptive']['avg_wait']]):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
             f'{val:.2f}s', ha='center', va='bottom',
             color='white', fontweight='bold')
ax1.annotate(f"↓ {improvements['wait_improvement']}% improvement",
             xy=(0.5, 0.85), xycoords='axes fraction',
             ha='center', color=ADAPTIVE_COLOR, fontsize=11, fontweight='bold')

# ── Chart 2: Average queue length comparison (bar) ───────────────────────────
ax2 = axes[0, 1]
bars2 = ax2.bar(['Fixed-Time', 'KenTraffa\nAdaptive'],
                [report['fixed']['avg_queue'], report['adaptive']['avg_queue']],
                color=[FIXED_COLOR, ADAPTIVE_COLOR], width=0.5)
ax2.set_title('Average Queue Length (vehicles)', color='white', fontweight='bold')
ax2.set_ylabel('Vehicles')
ax2.grid(axis='y')
for bar, val in zip(bars2, [report['fixed']['avg_queue'],
                              report['adaptive']['avg_queue']]):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
             f'{val:.2f}', ha='center', va='bottom',
             color='white', fontweight='bold')
ax2.annotate(f"↓ {improvements['queue_improvement']}% improvement",
             xy=(0.5, 0.85), xycoords='axes fraction',
             ha='center', color=ADAPTIVE_COLOR, fontsize=11, fontweight='bold')

# ── Chart 3: Wait time over time (line) ───────────────────────────────────────
ax3 = axes[1, 0]
steps = series['Step'] * 10  # convert to seconds
ax3.plot(steps, series['Fixed_Wait'],    color=FIXED_COLOR,
         linewidth=1.5, label='Fixed-Time', alpha=0.8)
ax3.plot(steps, series['Adaptive_Wait'], color=ADAPTIVE_COLOR,
         linewidth=1.5, label='KenTraffa Adaptive', alpha=0.8)
ax3.set_title('Waiting Time Over Simulation (1 hour)', color='white',
              fontweight='bold')
ax3.set_xlabel('Time (seconds)')
ax3.set_ylabel('Avg Wait (s)')
ax3.legend(facecolor='#1e2130', edgecolor='#444', labelcolor='white')
ax3.grid(True)

# ── Chart 4: Queue length over time (line) ────────────────────────────────────
ax4 = axes[1, 1]
ax4.plot(steps, series['Fixed_Queue'],    color=FIXED_COLOR,
         linewidth=1.5, label='Fixed-Time', alpha=0.8)
ax4.plot(steps, series['Adaptive_Queue'], color=ADAPTIVE_COLOR,
         linewidth=1.5, label='KenTraffa Adaptive', alpha=0.8)
ax4.set_title('Queue Length Over Simulation (1 hour)', color='white',
              fontweight='bold')
ax4.set_xlabel('Time (seconds)')
ax4.set_ylabel('Total Queue (vehicles)')
ax4.legend(facecolor='#1e2130', edgecolor='#444', labelcolor='white')
ax4.grid(True)

plt.tight_layout()
plt.savefig('simulation/results/kentraffa_results.png',
            dpi=150, bbox_inches='tight',
            facecolor='#0e1117')
plt.show()
print("Chart saved to simulation/results/kentraffa_results.png")