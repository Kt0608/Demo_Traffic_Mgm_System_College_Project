"""
inference_state.py — Isolated Thread-Safe State Bridge for Trained-Model Inference
==================================================================================
Completely decoupled from shared_state.py so standalone training (`python train.py`)
and CLI evaluation (`python evaluate.py`) remain 100% untouched and conflict-free.
"""

import threading
from collections import deque

# Import canonical intersection labels from shared_state.py (read-only) with safe fallback
try:
    from shared_state import INTERSECTION_NAMES as _RAW_INTERSECTION_NAMES
    INTERSECTION_NAMES = [name.strip() for name in _RAW_INTERSECTION_NAMES]
except Exception:
    INTERSECTION_NAMES = [
        "J1: Satya Sai",
        "J2: Vijay Nagar",
        "J3: Radisson",
        "J4: Bombay Hosp",
    ]

# Canonical time-of-day windows matching mock_traffic.py (_indore_demand_multiplier)
TIME_OF_DAY_PROFILES = {
    "FULL_CYCLE": {
        "label": "FULL 24H-EQUIV CYCLE (0s–3600s)",
        "short": "FULL CYCLE",
        "start_s": 0,
        "end_s": 3600,
        "base_mult": 1.0,
        "description": "Full 3600s replay across all 5 Indore traffic regimes.",
    },
    "WARMUP": {
        "label": "EARLY MORNING WARM-UP (0s–600s | 0.9x)",
        "short": "EARLY MORNING",
        "start_s": 0,
        "end_s": 600,
        "base_mult": 0.9,
        "description": "Light pre-rush arterial flow (0.9x demand).",
    },
    "MORNING_PEAK": {
        "label": "MORNING PEAK RUSH (600s–1500s | 2.1x)",
        "short": "MORNING PEAK",
        "start_s": 600,
        "end_s": 1500,
        "base_mult": 2.1,
        "description": "Heavy office & school inbound surge (2.1x demand).",
    },
    "MIDDAY": {
        "label": "MID-DAY STEADY FLOW (1500s–2300s | 1.1x)",
        "short": "MID-DAY",
        "start_s": 1500,
        "end_s": 2300,
        "base_mult": 1.1,
        "description": "Balanced commercial & cross-street flow (1.1x demand).",
    },
    "EVENING_PEAK": {
        "label": "EVENING PEAK CORRIDOR (2300s–3300s | 2.4x)",
        "short": "EVENING PEAK",
        "start_s": 2300,
        "end_s": 3300,
        "base_mult": 2.4,
        "description": "Maximum outbound arterial congestion (2.4x demand).",
    },
    "NIGHT_TAPER": {
        "label": "NIGHT / COOL-DOWN (3300s–3600s | 0.8x)",
        "short": "NIGHT TAPER",
        "start_s": 3300,
        "end_s": 3600,
        "base_mult": 0.8,
        "description": "Low-volume late-evening cool-down (0.8x demand).",
    },
}


def get_period_label_for_time(sim_time_s: float) -> str:
    """Returns the human-readable time-of-day regime for a simulation timestamp."""
    t = sim_time_s % 3600.0
    if t < 600.0:
        return "EARLY MORNING (0.9x)"
    if t < 1500.0:
        return "MORNING PEAK (2.1x)"
    if t < 2300.0:
        return "MID-DAY STEADY (1.1x)"
    if t < 3300.0:
        return "EVENING PEAK (2.4x)"
    return "NIGHT TAPER (0.8x)"


# Isolated lock for inference thread <-> Dash callbacks
inference_lock = threading.RLock()

MAX_HISTORY_LEN = 360  # Up to 30 minutes of 5-second decision steps in live view

# Two-way steering config written by Dash UI -> read by inference_engine.py
inference_config = {
    "control_mode": "PPO",            # "PPO" (Trained PPO deterministic) or "FIXED" (Fixed Traffic Lights)
    "selected_checkpoint": "",        # Path to active .zip checkpoint
    "reload_checkpoint": False,       # Flag to trigger hot-swap in engine thread
    "time_profile": "MORNING_PEAK",   # Default to Morning Peak so differentiation is immediate
    "jump_profile": False,            # Flag to seek simulation clock to selected profile window
    "traffic_density": 1.0,           # 0.5x to 3.0x congestion/density multiplier
    "step_delay_ms": 250,             # Visual pacing per 5s decision step (50ms - 1000ms)
    "paused": False,                  # Pause/Resume inference loop
    "reset_run": False,               # Reset metrics & replay from profile start
    "trigger_surge": False,           # Inject sudden +120% peak surge for 60s (12 steps)
    "trigger_ev": False,              # Dispatch high-priority Emergency Vehicle
}


def _make_empty_eval_bucket():
    return {
        "steps": 0,
        "wait_sum": 0.0,
        "wait_max": 0.0,
        "queue_sum": 0.0,
        "queue_max": 0.0,
        "total_cleared": 0,
        "co2_kg": 0.0,
        "fuel_l": 0.0,
        "ev_wait_total_s": 0.0,
        "reward_sum": 0.0,
    }


def _make_initial_metrics():
    return {
        # Run & checkpoint status
        "run_id": 1,
        "sim_time": 600.0,
        "step_count": 0,
        "current_mode": "PPO",
        "current_period": "MORNING PEAK (2.1x)",
        "checkpoint_name": "NONE",
        "checkpoint_path": "",
        "checkpoint_timesteps": 0,
        "checkpoint_status": "INITIALIZING",
        "available_checkpoints": [],

        # Live network KPIs
        "global_queue": 0,
        "avg_wait_s": 0.0,
        "active_vehicles": 0,
        "throughput_per_min": 0.0,
        "total_cleared": 0,
        "phase_flicker_rate": 0.0,
        "last_step_reward": 0.0,
        "cum_reward": 0.0,

        # Environmental KPIs
        "co2_total_kg": 0.0,
        "co2_rate_gps": 0.0,
        "fuel_total_l": 0.0,
        "fuel_rate_mlps": 0.0,

        # Stress-test & Emergency Corridor status
        "surge_steps_remaining": 0,
        "ev_active": False,
        "ev_id": "STANDBY",
        "ev_junction": "NO ACTIVE SIREN",
        "ev_time_saved_s": 0.0,
        "ev_last_completed_id": "NONE",
        "ev_total_dispatched": 0,

        # Per-intersection breakdown
        "intersection_queues": {name: 0 for name in INTERSECTION_NAMES},
        "intersection_phases": {name: 0 for name in INTERSECTION_NAMES},
        "intersection_waits": {name: 0.0 for name in INTERSECTION_NAMES},

        # Time-series buffers for live Plotly graphs
        "history_step": deque(maxlen=MAX_HISTORY_LEN),
        "history_sim_time": deque(maxlen=MAX_HISTORY_LEN),
        "history_global_queue": deque(maxlen=MAX_HISTORY_LEN),
        "history_shadow_fixed_queue": deque(maxlen=MAX_HISTORY_LEN),
        "history_avg_wait": deque(maxlen=MAX_HISTORY_LEN),
        "history_shadow_fixed_wait": deque(maxlen=MAX_HISTORY_LEN),
        "history_mode": deque(maxlen=MAX_HISTORY_LEN),
        "history_surge": deque(maxlen=MAX_HISTORY_LEN),
        "history_step_reward": deque(maxlen=MAX_HISTORY_LEN),
        "history_cum_reward": deque(maxlen=MAX_HISTORY_LEN),
        "history_throughput": deque(maxlen=MAX_HISTORY_LEN),

        # Full exportable step log (for CSV / JSON export)
        "export_records": [],

        # Running evaluate.py-style summary accumulators:
        #   - active_ppo_eval:   loaded .zip PPO policy (tracked continuously via shadow when in FIXED mode)
        #   - shadow_fixed_eval: fixed traffic lights baseline on identical arrivals/surges
        #   - live_ppo_only:     steps where UI was actively in PPO mode
        #   - live_fixed_only:   steps where UI was actively in FIXED mode
        "eval_ppo": _make_empty_eval_bucket(),
        "eval_fixed": _make_empty_eval_bucket(),
        "live_ppo_only": _make_empty_eval_bucket(),
        "live_fixed_only": _make_empty_eval_bucket(),
    }


inference_metrics = _make_initial_metrics()


# ══════════════════════════════════════════════════════════════════════════════
# Thread-Safe Accessors & Mutators
# ══════════════════════════════════════════════════════════════════════════════

def update_inference_config(key, value):
    with inference_lock:
        inference_config[key] = value


def get_inference_config():
    with inference_lock:
        return dict(inference_config)


def consume_flag(flag_name: str) -> bool:
    with inference_lock:
        if inference_config.get(flag_name, False):
            inference_config[flag_name] = False
            return True
        return False


def reset_inference_metrics(start_time: float = 0.0):
    with inference_lock:
        prev_ckpts = list(inference_metrics["available_checkpoints"])
        prev_ckpt_name = inference_metrics["checkpoint_name"]
        prev_ckpt_path = inference_metrics["checkpoint_path"]
        prev_ckpt_steps = inference_metrics["checkpoint_timesteps"]
        prev_ckpt_status = inference_metrics["checkpoint_status"]
        prev_run_id = inference_metrics["run_id"] + 1
        prev_mode = inference_config.get("control_mode", "PPO")

        fresh = _make_initial_metrics()
        fresh["run_id"] = prev_run_id
        fresh["sim_time"] = float(start_time)
        fresh["current_mode"] = prev_mode
        fresh["current_period"] = get_period_label_for_time(start_time)
        fresh["available_checkpoints"] = prev_ckpts
        fresh["checkpoint_name"] = prev_ckpt_name
        fresh["checkpoint_path"] = prev_ckpt_path
        fresh["checkpoint_timesteps"] = prev_ckpt_steps
        fresh["checkpoint_status"] = prev_ckpt_status

        inference_metrics.clear()
        inference_metrics.update(fresh)


def _summarize_bucket(b: dict) -> dict:
    steps = max(1, b["steps"])
    return {
        "steps": b["steps"],
        "avg_wait_mean": round(b["wait_sum"] / steps, 2),
        "avg_wait_max": round(b["wait_max"], 2),
        "avg_queue_mean": round(b["queue_sum"] / steps, 2),
        "avg_queue_max": round(b["queue_max"], 2),
        "total_cleared": int(b["total_cleared"]),
        "co2_kg": round(b["co2_kg"], 3),
        "fuel_l": round(b["fuel_l"], 3),
        "ev_wait_total_s": round(b["ev_wait_total_s"], 1),
        "mean_reward": round(b["reward_sum"] / steps, 3),
    }


def get_inference_metrics_snapshot() -> dict:
    with inference_lock:
        return {
            "run_id": inference_metrics["run_id"],
            "sim_time": inference_metrics["sim_time"],
            "step_count": inference_metrics["step_count"],
            "current_mode": inference_metrics["current_mode"],
            "current_period": inference_metrics["current_period"],
            "checkpoint_name": inference_metrics["checkpoint_name"],
            "checkpoint_path": inference_metrics["checkpoint_path"],
            "checkpoint_timesteps": inference_metrics["checkpoint_timesteps"],
            "checkpoint_status": inference_metrics["checkpoint_status"],
            "available_checkpoints": list(inference_metrics["available_checkpoints"]),
            "global_queue": inference_metrics["global_queue"],
            "avg_wait_s": inference_metrics["avg_wait_s"],
            "active_vehicles": inference_metrics["active_vehicles"],
            "throughput_per_min": inference_metrics["throughput_per_min"],
            "total_cleared": inference_metrics["total_cleared"],
            "phase_flicker_rate": inference_metrics["phase_flicker_rate"],
            "last_step_reward": inference_metrics["last_step_reward"],
            "cum_reward": inference_metrics["cum_reward"],
            "co2_total_kg": inference_metrics["co2_total_kg"],
            "co2_rate_gps": inference_metrics["co2_rate_gps"],
            "fuel_total_l": inference_metrics["fuel_total_l"],
            "fuel_rate_mlps": inference_metrics["fuel_rate_mlps"],
            "surge_steps_remaining": inference_metrics["surge_steps_remaining"],
            "ev_active": inference_metrics["ev_active"],
            "ev_id": inference_metrics["ev_id"],
            "ev_junction": inference_metrics["ev_junction"],
            "ev_time_saved_s": inference_metrics["ev_time_saved_s"],
            "ev_last_completed_id": inference_metrics["ev_last_completed_id"],
            "ev_total_dispatched": inference_metrics["ev_total_dispatched"],
            "intersection_queues": dict(inference_metrics["intersection_queues"]),
            "intersection_phases": dict(inference_metrics["intersection_phases"]),
            "intersection_waits": dict(inference_metrics["intersection_waits"]),
            "history_step": list(inference_metrics["history_step"]),
            "history_sim_time": list(inference_metrics["history_sim_time"]),
            "history_global_queue": list(inference_metrics["history_global_queue"]),
            "history_shadow_fixed_queue": list(inference_metrics["history_shadow_fixed_queue"]),
            "history_avg_wait": list(inference_metrics["history_avg_wait"]),
            "history_shadow_fixed_wait": list(inference_metrics["history_shadow_fixed_wait"]),
            "history_mode": list(inference_metrics["history_mode"]),
            "history_surge": list(inference_metrics["history_surge"]),
            "history_step_reward": list(inference_metrics["history_step_reward"]),
            "history_cum_reward": list(inference_metrics["history_cum_reward"]),
            "history_throughput": list(inference_metrics["history_throughput"]),
            "eval_ppo_summary": _summarize_bucket(inference_metrics["eval_ppo"]),
            "eval_fixed_summary": _summarize_bucket(inference_metrics["eval_fixed"]),
            "live_ppo_summary": _summarize_bucket(inference_metrics["live_ppo_only"]),
            "live_fixed_summary": _summarize_bucket(inference_metrics["live_fixed_only"]),
        }


def get_export_payload() -> dict:
    """Returns full step records + summary dictionaries for CSV/JSON export."""
    with inference_lock:
        return {
            "run_id": inference_metrics["run_id"],
            "checkpoint_name": inference_metrics["checkpoint_name"],
            "checkpoint_path": inference_metrics["checkpoint_path"],
            "checkpoint_timesteps": inference_metrics["checkpoint_timesteps"],
            "time_profile": inference_config.get("time_profile", "FULL_CYCLE"),
            "traffic_density": inference_config.get("traffic_density", 1.0),
            "eval_ppo_summary": _summarize_bucket(inference_metrics["eval_ppo"]),
            "eval_fixed_summary": _summarize_bucket(inference_metrics["eval_fixed"]),
            "records": list(inference_metrics["export_records"]),
        }