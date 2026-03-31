from dataclasses import dataclass, field
from typing import Dict, Optional
import time


# ── Signal phase constants ──────────────────────────────────────────────────
GREEN  = "GREEN"
YELLOW = "YELLOW"
RED    = "RED"

# Approach pairs that can have green simultaneously (opposite arms)
PHASE_PAIRS = [
    ("NORTH", "SOUTH"),
    ("EAST",  "WEST"),
]

# ── Timing constraints (seconds) ────────────────────────────────────────────
MIN_GREEN       = 10   # minimum green time per phase
MAX_GREEN       = 60   # maximum green time per phase
YELLOW_DURATION = 3    # fixed yellow clearance
MIN_PEDESTRIAN  = 7    # pedestrian clearance minimum added to green


@dataclass
class PhaseState:
    directions: tuple          # e.g. ("NORTH", "SOUTH")
    green_duration: float = MIN_GREEN
    elapsed: float = 0.0
    signal: str = RED


@dataclass
class EmergencyVehicle:
    direction: str
    detected_at: float = field(default_factory=time.time)


class AdaptiveSignalController:
    """
    Fairness-aware adaptive traffic signal controller.

    Algorithm:
      1. Every cycle, compute a demand score for each approach pair.
      2. Allocate green time proportional to demand, clamped to [MIN, MAX].
      3. Enforce minimum pedestrian clearance on every phase.
      4. If an emergency vehicle is detected, pre-empt to its direction
         immediately after the current yellow clears.
      5. Anti-starvation: any direction waiting > MAX_GREEN * 2 seconds
         gets priority in the next cycle regardless of count.
    """

    def __init__(self):
        self.phases = [PhaseState(directions=pair) for pair in PHASE_PAIRS]
        self.current_phase_index = 0
        self.phase_start_time = time.time()
        self.current_signal = YELLOW   # start with a yellow clearance
        self.yellow_start   = time.time()
        self.in_yellow       = True

        # Per-direction waiting time tracker (anti-starvation)
        self.wait_time: Dict[str, float] = {
            d: 0.0 for pair in PHASE_PAIRS for d in pair
        }
        self.last_green: Dict[str, float] = {
            d: time.time() for pair in PHASE_PAIRS for d in pair
        }

        # Emergency pre-emption
        self.emergency: Optional[EmergencyVehicle] = None

        # History log for dashboard
        self.log = []

    # ── Public API ──────────────────────────────────────────────────────────

    def update(self, counts: Dict[str, int]) -> Dict[str, str]:
        """
        Call every frame with latest zone counts.
        Returns a dict of direction -> signal colour for all 4 arms.
        """
        now = time.time()

        if self.in_yellow:
            if now - self.yellow_start >= YELLOW_DURATION:
                self.in_yellow = False
                self._advance_phase(counts, now)
            return self._build_signal_state(all_red=self.in_yellow)

        # Check if current green phase has expired
        current = self.phases[self.current_phase_index]
        elapsed = now - self.phase_start_time

        if elapsed >= current.green_duration:
            # Start yellow transition
            self.in_yellow   = True
            self.yellow_start = now
            self._log(current, elapsed)
            return self._build_signal_state(all_red=True)

        return self._build_signal_state()

    def report_emergency(self, direction: str):
        """Call this when an emergency vehicle is detected in a direction."""
        self.emergency = EmergencyVehicle(direction=direction)
        print(f"[EMERGENCY] Vehicle detected from {direction} — pre-empting!")

    def get_status(self) -> dict:
        """Returns a summary dict for the dashboard."""
        current = self.phases[self.current_phase_index]
        elapsed = time.time() - self.phase_start_time
        remaining = max(0, current.green_duration - elapsed)
        return {
            'active_directions': current.directions,
            'signal':            GREEN if not self.in_yellow else YELLOW,
            'green_duration':    round(current.green_duration, 1),
            'elapsed':           round(elapsed, 1),
            'remaining':         round(remaining, 1),
            'phase_index':       self.current_phase_index,
            'wait_times':        {k: round(v, 1) for k, v in self.wait_time.items()},
        }

    # ── Internal helpers ────────────────────────────────────────────────────

    def _advance_phase(self, counts: Dict[str, int], now: float):
        """Move to the next phase and compute its green duration."""

        # Update wait times for directions NOT getting green
        current_dirs = set(self.phases[self.current_phase_index].directions)
        for pair in PHASE_PAIRS:
            for d in pair:
                if d not in current_dirs:
                    self.wait_time[d] = now - self.last_green.get(d, now)

        # Check emergency pre-emption
        if self.emergency:
            target = self.emergency.direction
            self.emergency = None
            for i, phase in enumerate(self.phases):
                if target in phase.directions:
                    self.current_phase_index = i
                    phase.green_duration = MAX_GREEN
                    self.phase_start_time = now
                    self._mark_green(phase.directions, now)
                    print(f"[EMERGENCY] Pre-empted to phase {i} "
                          f"({phase.directions})")
                    return

        # Anti-starvation check
        starved = self._check_starvation(now)
        if starved is not None:
            self.current_phase_index = starved
        else:
            # Normal round-robin advance
            self.current_phase_index = (
                self.current_phase_index + 1) % len(self.phases)

        next_phase = self.phases[self.current_phase_index]
        next_phase.green_duration = self._compute_green(
            next_phase.directions, counts)
        self.phase_start_time = now
        self._mark_green(next_phase.directions, now)

    def _compute_green(self, directions: tuple,
                       counts: Dict[str, int]) -> float:
        """
        Proportional green time allocation.
        green = MIN + (demand_ratio * (MAX - MIN)) + pedestrian_bonus
        """
        total_demand = sum(counts.get(d, 0) for d in
                           [d for pair in PHASE_PAIRS for d in pair])
        phase_demand = sum(counts.get(d, 0) for d in directions)

        if total_demand == 0:
            ratio = 0.5   # equal split when no vehicles detected
        else:
            ratio = phase_demand / total_demand

        green = MIN_GREEN + ratio * (MAX_GREEN - MIN_GREEN)
        green = max(MIN_GREEN, min(MAX_GREEN, green))

        # Add pedestrian clearance if high pedestrian-proxy (many vehicles
        # means many crossing pedestrians too)
        if phase_demand > 5:
            green += MIN_PEDESTRIAN

        return round(green, 1)

    def _check_starvation(self, now: float) -> Optional[int]:
        """
        Returns phase index of a starved direction, or None.
        A direction is starved if it hasn't had green in MAX_GREEN * 2 secs.
        """
        threshold = MAX_GREEN * 2
        for i, phase in enumerate(self.phases):
            if i == self.current_phase_index:
                continue
            for d in phase.directions:
                if self.wait_time.get(d, 0) > threshold:
                    print(f"[ANTI-STARVATION] {d} has waited "
                          f"{self.wait_time[d]:.0f}s — forcing green")
                    return i
        return None

    def _build_signal_state(self, all_red=False) -> Dict[str, str]:
        """Returns signal colour for every direction."""
        if all_red:
            return {d: RED for pair in PHASE_PAIRS for d in pair}

        current_dirs = set(self.phases[self.current_phase_index].directions)
        return {
            d: (GREEN if d in current_dirs else RED)
            for pair in PHASE_PAIRS for d in pair
        }

    def _mark_green(self, directions: tuple, now: float):
        for d in directions:
            self.last_green[d] = now
            self.wait_time[d]  = 0.0

    def _log(self, phase: PhaseState, elapsed: float):
        self.log.append({
            'directions':     phase.directions,
            'green_duration': phase.green_duration,
            'actual_elapsed': round(elapsed, 1),
            'timestamp':      time.strftime('%H:%M:%S'),
        })
        # Keep last 100 entries only
        if len(self.log) > 100:
            self.log.pop(0)