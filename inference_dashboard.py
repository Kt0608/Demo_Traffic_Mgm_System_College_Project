"""
inference_dashboard.py — Neo Brutalist Trained-Model Inference & Evaluation Frontend
====================================================================================
Standalone Plotly Dash frontend for evaluating trained PPO `.zip` checkpoints
(`100k`, `200k`, `300k`, ...) against Fixed Traffic Lights on your mock real-world
Indore traffic dataset (`indore_traffic.rou.xml`) — with ZERO SUMO dependency and
ZERO modifications to `train.py`, `evaluate.py`, `env.py`, or `shared_state.py`.

Launch:
    python inference_dashboard.py
    python inference_dashboard.py --model models/indore_ppo_100k.zip --port 8051
"""

import argparse
import csv
import io
import json
import os
import threading
import datetime

import dash
from dash import dcc, html, Input, Output, State, ctx
import plotly.graph_objects as go

from inference_state import (
    INTERSECTION_NAMES,
    TIME_OF_DAY_PROFILES,
    get_export_payload,
    get_inference_config,
    get_inference_metrics_snapshot,
    update_inference_config,
)
from inference_engine import TrainedInferenceEngine, discover_checkpoints


# ══════════════════════════════════════════════════════════════════════════════
# Neo Brutalism Visual Design Tokens (Exact Match to dashboard.py)
# ══════════════════════════════════════════════════════════════════════════════
BG_PAPER = "#F4F4F0"
ACCENT_YELLOW = "#FFDE59"
ACCENT_PINK = "#FF3366"
ACCENT_CYAN = "#00E5FF"
ACCENT_LIME = "#76FF03"
PURE_BLACK = "#000000"
PURE_WHITE = "#FFFFFF"

BRUTAL_CARD_STYLE = {
    "border": f"3px solid {PURE_BLACK}",
    "borderRadius": "0px",
    "boxShadow": f"6px 6px 0px {PURE_BLACK}",
    "padding": "14px",
    "fontFamily": "'Courier New', Courier, monospace",
    "color": PURE_BLACK,
}

# Global engine handle initialized in __main__ (or lazily for tests)
ENGINE: TrainedInferenceEngine = None


# ══════════════════════════════════════════════════════════════════════════════
# Initialize Dash App & Neo Brutalism Stylesheet
# ══════════════════════════════════════════════════════════════════════════════
app = dash.Dash(__name__, title="INDORE TRAFFIC RL // TRAINED PPO EVALUATION LAB")

app.index_string = """
<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>{%title%}</title>
        {%favicon%}
        {%css%}
        <style>
            * {
                box-sizing: border-box;
                border-radius: 0px !important;
                font-family: 'Courier New', Courier, monospace !important;
            }
            body {
                background-color: #F4F4F0;
                color: #000000;
                margin: 0;
                padding: 18px;
            }
            .brutal-btn {
                border: 3px solid #000000;
                box-shadow: 6px 6px 0px #000000;
                padding: 12px 14px;
                font-weight: 900;
                font-size: 13px;
                cursor: pointer;
                width: 100%;
                text-transform: uppercase;
                transition: transform 0.05s ease, box-shadow 0.05s ease;
            }
            .brutal-btn:active {
                transform: translate(4px, 4px);
                box-shadow: 2px 2px 0px #000000;
            }
            .brutal-btn-pink { background-color: #FF3366; color: #FFFFFF; }
            .brutal-btn-pink:hover { background-color: #E6003D; }
            .brutal-btn-yellow { background-color: #FFDE59; color: #000000; }
            .brutal-btn-yellow:hover { background-color: #F5CE33; }
            .brutal-btn-cyan { background-color: #00E5FF; color: #000000; }
            .brutal-btn-cyan:hover { background-color: #00C8E0; }
            .brutal-btn-lime { background-color: #76FF03; color: #000000; }
            .brutal-btn-lime:hover { background-color: #64DD17; }
            .brutal-btn-white { background-color: #FFFFFF; color: #000000; }
            .brutal-btn-white:hover { background-color: #EAEAE4; }

            .Select-control, .dash-dropdown {
                border: 3px solid #000000 !important;
                box-shadow: 4px 4px 0px #000000 !important;
                background-color: #FFFFFF !important;
                font-weight: 900 !important;
                color: #000000 !important;
            }
            .rc-slider-rail {
                background-color: #FFFFFF !important;
                border: 2px solid #000000 !important;
                height: 10px !important;
            }
            .rc-slider-track {
                background-color: #000000 !important;
                height: 10px !important;
            }
            .rc-slider-handle {
                background-color: #FFDE59 !important;
                border: 3px solid #000000 !important;
                width: 20px !important;
                height: 20px !important;
                margin-top: -6px !important;
                opacity: 1 !important;
                box-shadow: 2px 2px 0px #000000 !important;
            }
            .rc-slider-mark-text {
                color: #000000 !important;
                font-weight: 800 !important;
                font-size: 11px !important;
            }
        </style>
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
        </footer>
    </body>
</html>
"""


# ══════════════════════════════════════════════════════════════════════════════
# Layout Builder
# ══════════════════════════════════════════════════════════════════════════════

def _checkpoint_dropdown_options(ckpts):
    if not ckpts:
        return [{"label": "NO .ZIP CHECKPOINTS FOUND (DROP IN models/)", "value": ""}]
    return [{"label": c["label"], "value": c["path"]} for c in ckpts]


def serve_layout():
    cfg = get_inference_config()
    m = get_inference_metrics_snapshot()
    ckpts = m["available_checkpoints"] or discover_checkpoints()
    selected_ckpt = cfg["selected_checkpoint"] or (ckpts[-1]["path"] if ckpts else "")

    profile_options = [
        {"label": meta["label"], "value": key}
        for key, meta in TIME_OF_DAY_PROFILES.items()
    ]

    return html.Div([
        dcc.Interval(id="inf-telemetry-interval", interval=700, n_intervals=0),
        dcc.Download(id="download-metrics-file"),

        # ── TOP HEADER BAR ──
        html.Div([
            html.Div([
                html.H1(
                    "INDORE ARTERIAL GRID // TRAINED PPO EVALUATION & INFERENCE LAB",
                    style={"margin": "0", "fontSize": "21px", "fontWeight": "900", "letterSpacing": "-0.5px"},
                ),
                html.Div(
                    "DETERMINISTIC SB3 PPO CHECKPOINT BENCHMARKING ON MOCK REAL-WORLD TRAFFIC (NON-SUMO)",
                    style={"fontSize": "12px", "fontWeight": "800", "marginTop": "4px"},
                ),
            ]),
            html.Div(
                id="inf-header-status",
                style={
                    "backgroundColor": PURE_WHITE,
                    "border": f"3px solid {PURE_BLACK}",
                    "boxShadow": f"4px 4px 0px {PURE_BLACK}",
                    "padding": "8px 14px",
                    "fontWeight": "900",
                    "fontSize": "12px",
                    "textAlign": "right",
                },
            ),
        ], style={
            **BRUTAL_CARD_STYLE,
            "backgroundColor": ACCENT_YELLOW,
            "display": "flex",
            "justifyContent": "space-between",
            "alignItems": "center",
            "marginBottom": "18px",
        }),

        # ── MAIN 2-COLUMN WORKSPACE ──
        html.Div([
            # ── LEFT CONTROL SIDEBAR ──
            html.Div([
                html.Div(
                    "INFERENCE & STRESS-TEST CONTROLS",
                    style={
                        "fontSize": "15px",
                        "fontWeight": "900",
                        "borderBottom": f"3px solid {PURE_BLACK}",
                        "paddingBottom": "8px",
                        "marginBottom": "14px",
                    },
                ),

                # 1. Prominent Mode Switch (TRAINED PPO vs FIXED TRAFFIC LIGHTS)
                html.Div([
                    html.Label("1. SIGNAL CONTROL MODE:", style={"fontWeight": "900", "fontSize": "12px"}),
                    dcc.RadioItems(
                        id="inf-mode-toggle",
                        options=[
                            {"label": " TRAINED PPO (DETERMINISTIC)", "value": "PPO"},
                            {"label": " FIXED TRAFFIC LIGHTS", "value": "FIXED"},
                        ],
                        value=cfg["control_mode"],
                        labelStyle={"display": "block", "marginTop": "8px", "fontWeight": "900", "fontSize": "13px", "cursor": "pointer"},
                        inputStyle={"marginRight": "8px", "transform": "scale(1.35)"},
                    ),
                    html.Div(
                        id="inf-mode-badge",
                        style={
                            "marginTop": "10px",
                            "padding": "10px 8px",
                            "border": f"3px solid {PURE_BLACK}",
                            "boxShadow": f"4px 4px 0px {PURE_BLACK}",
                            "fontWeight": "900",
                            "textAlign": "center",
                            "fontSize": "13px",
                        },
                    ),
                ], style={"marginBottom": "18px"}),

                # 2. Checkpoint Selector / Hot-Swapper (100k, 200k, 300k, ...)
                html.Div([
                    html.Label("2. TRAINED PPO CHECKPOINT (.ZIP):", style={"fontWeight": "900", "fontSize": "12px", "display": "block", "marginBottom": "6px"}),
                    dcc.Dropdown(
                        id="inf-checkpoint-dropdown",
                        options=_checkpoint_dropdown_options(ckpts),
                        value=selected_ckpt,
                        clearable=False,
                        style={"fontSize": "12px", "fontWeight": "900"},
                    ),
                    html.Div([
                        html.Button(
                            "RESCAN .ZIP FOLDER",
                            id="inf-rescan-btn",
                            n_clicks=0,
                            className="brutal-btn brutal-btn-white",
                            style={"marginTop": "8px", "padding": "8px 10px", "fontSize": "11px"},
                        ),
                    ]),
                    html.Div(
                        id="inf-checkpoint-feedback",
                        style={"fontSize": "11px", "fontWeight": "800", "marginTop": "6px"},
                    ),
                ], style={"marginBottom": "18px"}),

                # 3. Time-of-Day Real-World Traffic Profile Selector
                html.Div([
                    html.Label("3. TIME-OF-DAY TRAFFIC PROFILE:", style={"fontWeight": "900", "fontSize": "12px", "display": "block", "marginBottom": "6px"}),
                    dcc.Dropdown(
                        id="inf-profile-dropdown",
                        options=profile_options,
                        value=cfg["time_profile"],
                        clearable=False,
                        style={"fontSize": "12px", "fontWeight": "900"},
                    ),
                ], style={"marginBottom": "18px"}),

                # 4. Traffic Congestion / Density Multiplier
                html.Div([
                    html.Label(
                        id="inf-density-label",
                        children=f"4. CONGESTION MULTIPLIER: {cfg['traffic_density']:.2f}x",
                        style={"fontWeight": "900", "fontSize": "12px", "display": "block", "marginBottom": "8px"},
                    ),
                    dcc.Slider(
                        id="inf-density-slider",
                        min=0.5,
                        max=3.0,
                        step=0.25,
                        value=cfg["traffic_density"],
                        marks={0.5: "0.5x", 1.0: "1x", 2.0: "2x", 3.0: "3x"},
                    ),
                ], style={"marginBottom": "22px"}),

                # 5. Playback Speed / Step Delay Slider
                html.Div([
                    html.Label(
                        id="inf-delay-label",
                        children=f"5. STEP PACING: {cfg['step_delay_ms']} ms",
                        style={"fontWeight": "900", "fontSize": "12px", "display": "block", "marginBottom": "8px"},
                    ),
                    dcc.Slider(
                        id="inf-delay-slider",
                        min=50,
                        max=800,
                        step=50,
                        value=cfg["step_delay_ms"],
                        marks={50: "FAST", 250: "250ms", 500: "500ms", 800: "SLOW"},
                    ),
                ], style={"marginBottom": "22px"}),

                # 6. Sudden Traffic Stress-Test Buttons
                html.Div([
                    html.Label("6. ON-DEMAND STRESS TESTS:", style={"fontWeight": "900", "fontSize": "12px", "display": "block", "marginBottom": "8px"}),
                    html.Button(
                        "TRIGGER SUDDEN PEAK SURGE (+120%)",
                        id="inf-surge-btn",
                        n_clicks=0,
                        className="brutal-btn brutal-btn-yellow",
                        style={"marginBottom": "10px"},
                    ),
                    html.Button(
                        "DISPATCH EMERGENCY CORRIDOR (EV)",
                        id="inf-ev-btn",
                        n_clicks=0,
                        className="brutal-btn brutal-btn-pink",
                        style={"marginBottom": "10px"},
                    ),
                    html.Div(
                        id="inf-stress-feedback",
                        style={"fontSize": "11px", "fontWeight": "900", "textAlign": "center", "minHeight": "16px"},
                    ),
                ], style={"marginBottom": "16px"}),

                # 7. Playback & Export Controls
                html.Div([
                    html.Label("7. RUN CONTROL & EXPORT:", style={"fontWeight": "900", "fontSize": "12px", "display": "block", "marginBottom": "8px"}),
                    html.Div([
                        html.Button(
                            "PAUSE / RESUME",
                            id="inf-pause-btn",
                            n_clicks=0,
                            className="brutal-btn brutal-btn-cyan",
                            style={"flex": "1", "padding": "10px 6px", "fontSize": "11px"},
                        ),
                        html.Button(
                            "RESET RUN",
                            id="inf-reset-btn",
                            n_clicks=0,
                            className="brutal-btn brutal-btn-white",
                            style={"flex": "1", "padding": "10px 6px", "fontSize": "11px"},
                        ),
                    ], style={"display": "flex", "gap": "8px", "marginBottom": "10px"}),
                    html.Div([
                        html.Button(
                            "EXPORT CSV",
                            id="inf-export-csv-btn",
                            n_clicks=0,
                            className="brutal-btn brutal-btn-lime",
                            style={"flex": "1", "padding": "10px 6px", "fontSize": "11px"},
                        ),
                        html.Button(
                            "EXPORT JSON",
                            id="inf-export-json-btn",
                            n_clicks=0,
                            className="brutal-btn brutal-btn-yellow",
                            style={"flex": "1", "padding": "10px 6px", "fontSize": "11px"},
                        ),
                    ], style={"display": "flex", "gap": "8px"}),
                ]),
            ], style={
                **BRUTAL_CARD_STYLE,
                "backgroundColor": PURE_WHITE,
                "width": "325px",
                "flexShrink": "0",
            }),

            # ── RIGHT CONTENT AREA (TOP KPI BANNER + CHARTS + BOTTOM EVAL SUMMARY) ──
            html.Div([
                # TOP KPI BANNER (5 Neo Brutalist Metric Cards)
                html.Div([
                    # Card 1: Active Mode & Checkpoint
                    html.Div([
                        html.Div("ACTIVE MODE // CHECKPOINT", style={"fontSize": "10px", "fontWeight": "900"}),
                        html.Div(id="kpi-active-mode", style={"fontSize": "17px", "fontWeight": "900", "marginTop": "4px"}),
                        html.Div(id="kpi-checkpoint-name", style={"fontSize": "11px", "fontWeight": "900", "marginTop": "4px", "wordBreak": "break-all"}),
                        html.Div(id="kpi-period-badge", style={"fontSize": "11px", "fontWeight": "800", "marginTop": "4px"}),
                    ], id="kpi-card-mode", style={**BRUTAL_CARD_STYLE, "backgroundColor": ACCENT_LIME, "flex": "1"}),

                    # Card 2: Congestion & Queue Status
                    html.Div([
                        html.Div("CONGESTION // QUEUE STATUS", style={"fontSize": "10px", "fontWeight": "900"}),
                        html.Div(id="kpi-global-queue", style={"fontSize": "22px", "fontWeight": "900", "marginTop": "4px"}),
                        html.Div(id="kpi-avg-wait", style={"fontSize": "12px", "fontWeight": "900", "marginTop": "4px"}),
                        html.Div(id="kpi-surge-status", style={"fontSize": "11px", "fontWeight": "900", "marginTop": "4px"}),
                    ], style={**BRUTAL_CARD_STYLE, "backgroundColor": PURE_WHITE, "flex": "1"}),

                    # Card 3: Throughput / Vehicles Cleared
                    html.Div([
                        html.Div("NETWORK THROUGHPUT", style={"fontSize": "10px", "fontWeight": "900"}),
                        html.Div(id="kpi-throughput", style={"fontSize": "22px", "fontWeight": "900", "marginTop": "4px"}),
                        html.Div(id="kpi-total-cleared", style={"fontSize": "12px", "fontWeight": "900", "marginTop": "4px"}),
                        html.Div(id="kpi-active-veh", style={"fontSize": "11px", "fontWeight": "800", "marginTop": "4px"}),
                    ], style={**BRUTAL_CARD_STYLE, "backgroundColor": ACCENT_CYAN, "flex": "1"}),

                    # Card 4: Environmental / Emissions
                    html.Div([
                        html.Div("EMISSIONS // FUEL TELEMETRY", style={"fontSize": "10px", "fontWeight": "900"}),
                        html.Div(id="kpi-co2-total", style={"fontSize": "18px", "fontWeight": "900", "marginTop": "4px"}),
                        html.Div(id="kpi-co2-rate", style={"fontSize": "11px", "fontWeight": "800", "marginTop": "4px"}),
                        html.Div(id="kpi-fuel-total", style={"fontSize": "11px", "fontWeight": "900", "marginTop": "4px"}),
                    ], style={**BRUTAL_CARD_STYLE, "backgroundColor": ACCENT_YELLOW, "flex": "1"}),

                    # Card 5: Emergency Priority / Time Saved
                    html.Div([
                        html.Div("EMERGENCY PRIORITY CORRIDOR", style={"fontSize": "10px", "fontWeight": "900"}),
                        html.Div(id="kpi-ev-status", style={"fontSize": "16px", "fontWeight": "900", "marginTop": "4px"}),
                        html.Div(id="kpi-ev-junction", style={"fontSize": "11px", "fontWeight": "800", "marginTop": "4px"}),
                        html.Div(
                            id="kpi-ev-saved",
                            style={
                                "marginTop": "6px",
                                "padding": "3px 6px",
                                "backgroundColor": PURE_WHITE,
                                "border": f"2px solid {PURE_BLACK}",
                                "fontWeight": "900",
                                "fontSize": "11px",
                            },
                        ),
                    ], style={**BRUTAL_CARD_STYLE, "backgroundColor": ACCENT_PINK, "flex": "1"}),
                ], style={"display": "flex", "gap": "14px", "marginBottom": "18px"}),

                # CHART 1: Full-Width Queue / Congestion Over Time (PPO vs FIXED Shading + Shadow Baseline)
                html.Div([
                    html.Div(
                        "CHART 1 // LIVE QUEUE & CONGESTION DIFFERENTIATION (GREEN SHADING = TRAINED PPO | PINK SHADING = FIXED LIGHTS)",
                        style={"fontWeight": "900", "fontSize": "13px", "marginBottom": "6px"},
                    ),
                    dcc.Graph(id="inf-chart-queue", config={"displayModeBar": False}, style={"height": "265px"}),
                ], style={**BRUTAL_CARD_STYLE, "backgroundColor": PURE_WHITE, "marginBottom": "18px"}),

                # ROW 2: Chart 2 (4-Intersection Breakdown) & Chart 3 (Reward Progression)
                html.Div([
                    html.Div([
                        html.Div(
                            "CHART 2 // PER-INTERSECTION QUEUE & SIGNAL PHASE BREAKDOWN",
                            style={"fontWeight": "900", "fontSize": "13px", "marginBottom": "6px"},
                        ),
                        dcc.Graph(id="inf-chart-intersections", config={"displayModeBar": False}, style={"height": "255px"}),
                    ], style={**BRUTAL_CARD_STYLE, "backgroundColor": PURE_WHITE, "flex": "1"}),

                    html.Div([
                        html.Div(
                            "CHART 3 // STEP & CUMULATIVE POLICY REWARD PROGRESSION",
                            style={"fontWeight": "900", "fontSize": "13px", "marginBottom": "6px"},
                        ),
                        dcc.Graph(id="inf-chart-reward", config={"displayModeBar": False}, style={"height": "255px"}),
                    ], style={**BRUTAL_CARD_STYLE, "backgroundColor": PURE_WHITE, "flex": "1"}),
                ], style={"display": "flex", "gap": "16px", "marginBottom": "18px"}),

                # BOTTOM EVALUATION SUMMARY CHART (Inspired by evaluate.py End-of-Run Results)
                html.Div([
                    html.Div([
                        html.Div(
                            "EVALUATION SUMMARY (EVALUATE.PY BENCHMARK) // LOADED PPO CHECKPOINT VS. FIXED TRAFFIC LIGHTS SO FAR",
                            style={"fontWeight": "900", "fontSize": "13px"},
                        ),
                        html.Div(
                            id="inf-eval-delta-banner",
                            style={
                                "backgroundColor": ACCENT_LIME,
                                "border": f"2px solid {PURE_BLACK}",
                                "padding": "4px 10px",
                                "fontWeight": "900",
                                "fontSize": "11px",
                            },
                        ),
                    ], style={"display": "flex", "justifyContent": "space-between", "alignItems": "center", "marginBottom": "8px"}),
                    dcc.Graph(id="inf-chart-eval-summary", config={"displayModeBar": False}, style={"height": "260px"}),
                    html.Div(
                        id="inf-eval-scorecard-row",
                        style={"display": "flex", "gap": "10px", "marginTop": "10px"},
                    ),
                ], style={**BRUTAL_CARD_STYLE, "backgroundColor": PURE_WHITE}),
            ], style={"flex": "1", "display": "flex", "flexDirection": "column", "minWidth": "0"}),
        ], style={"display": "flex", "gap": "18px", "alignItems": "flex-start"}),
    ])


app.layout = serve_layout


# ══════════════════════════════════════════════════════════════════════════════
# Steering & Control Callbacks
# ══════════════════════════════════════════════════════════════════════════════

@app.callback(
    Output("inf-mode-badge", "children"),
    Output("inf-mode-badge", "style"),
    Input("inf-mode-toggle", "value"),
)
def cb_mode_switch(mode):
    update_inference_config("control_mode", mode)
    style = {
        "marginTop": "10px",
        "padding": "10px 8px",
        "border": f"3px solid {PURE_BLACK}",
        "boxShadow": f"4px 4px 0px {PURE_BLACK}",
        "fontWeight": "900",
        "textAlign": "center",
        "fontSize": "13px",
    }
    if mode == "PPO":
        style["backgroundColor"] = ACCENT_LIME
        style["color"] = PURE_BLACK
        return "ACTIVE: TRAINED PPO (DETERMINISTIC)", style
    style["backgroundColor"] = ACCENT_PINK
    style["color"] = PURE_WHITE
    return "ACTIVE: FIXED TRAFFIC LIGHTS", style


@app.callback(
    Output("inf-checkpoint-dropdown", "options"),
    Output("inf-checkpoint-feedback", "children"),
    Input("inf-checkpoint-dropdown", "value"),
    Input("inf-rescan-btn", "n_clicks"),
    prevent_initial_call=True,
)
def cb_checkpoint_control(selected_path, _rescan_clicks):
    trigger = ctx.triggered_id
    ckpts = discover_checkpoints()
    options = _checkpoint_dropdown_options(ckpts)

    if trigger == "inf-rescan-btn":
        if ENGINE is not None:
            ENGINE.refresh_checkpoints()
        return options, f"SCANNED: {len(ckpts)} COMPATIBLE .ZIP CHECKPOINT(S) FOUND"

    if selected_path:
        update_inference_config("selected_checkpoint", selected_path)
        update_inference_config("reload_checkpoint", True)
        return options, f"HOT-SWAPPING -> {os.path.basename(selected_path)}"
    return options, "NO CHECKPOINT SELECTED"


@app.callback(
    Output("inf-density-label", "children"),
    Input("inf-density-slider", "value"),
)
def cb_density(val):
    update_inference_config("traffic_density", float(val))
    return f"4. CONGESTION MULTIPLIER: {val:.2f}x"


@app.callback(
    Output("inf-delay-label", "children"),
    Input("inf-delay-slider", "value"),
)
def cb_delay(val):
    update_inference_config("step_delay_ms", int(val))
    return f"5. STEP PACING: {int(val)} ms"


@app.callback(
    Output("inf-stress-feedback", "children"),
    Input("inf-profile-dropdown", "value"),
    Input("inf-surge-btn", "n_clicks"),
    Input("inf-ev-btn", "n_clicks"),
    Input("inf-pause-btn", "n_clicks"),
    Input("inf-reset-btn", "n_clicks"),
    prevent_initial_call=True,
)
def cb_scenario_and_run_controls(profile_key, _surge, _ev, _pause, _reset):
    trigger = ctx.triggered_id
    if trigger == "inf-profile-dropdown" and profile_key:
        update_inference_config("time_profile", profile_key)
        update_inference_config("jump_profile", True)
        short = TIME_OF_DAY_PROFILES[profile_key]["short"]
        return f"SWITCHED TRAFFIC WINDOW -> {short}"
    if trigger == "inf-surge-btn":
        update_inference_config("trigger_surge", True)
        return "PEAK SURGE INJECTED (+120% FOR 60s)!"
    if trigger == "inf-ev-btn":
        update_inference_config("trigger_ev", True)
        return "EMERGENCY VEHICLE DISPATCHED ON ARTERIAL!"
    if trigger == "inf-pause-btn":
        cur = get_inference_config().get("paused", False)
        update_inference_config("paused", not cur)
        return "PLAYBACK PAUSED" if not cur else "PLAYBACK RESUMED"
    if trigger == "inf-reset-btn":
        update_inference_config("reset_run", True)
        return "RUN METRICS RESET"
    return ""


@app.callback(
    Output("download-metrics-file", "data"),
    Input("inf-export-csv-btn", "n_clicks"),
    Input("inf-export-json-btn", "n_clicks"),
    prevent_initial_call=True,
)
def cb_export_metrics(_csv_clicks, _json_clicks):
    trigger = ctx.triggered_id
    payload = get_export_payload()
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_ckpt = os.path.splitext(payload["checkpoint_name"])[0] or "run"

    if trigger == "inf-export-csv-btn":
        buf = io.StringIO()
        records = payload["records"]
        if records:
            writer = csv.DictWriter(buf, fieldnames=list(records[0].keys()))
            writer.writeheader()
            writer.writerows(records)
        else:
            buf.write("step,sim_time_s,control_mode,global_queue,avg_wait_s\n")
        return dcc.send_string(buf.getvalue(), f"indore_eval_{safe_ckpt}_{ts}.csv")

    if trigger == "inf-export-json-btn":
        return dcc.send_string(
            json.dumps(payload, indent=2),
            f"indore_eval_{safe_ckpt}_{ts}.json",
        )
    return dash.no_update


# ══════════════════════════════════════════════════════════════════════════════
# Telemetry & Chart Update Callback
# ══════════════════════════════════════════════════════════════════════════════

def _brutal_layout(fig, yaxis_title, xaxis_title="STEP (5s INTERVALS)"):
    fig.update_layout(
        template="none",
        paper_bgcolor=PURE_WHITE,
        plot_bgcolor=BG_PAPER,
        font=dict(family="Courier New, monospace", color=PURE_BLACK, size=11),
        margin=dict(l=52, r=18, t=14, b=38),
        xaxis=dict(
            title=dict(text=xaxis_title, font=dict(weight="bold")),
            showgrid=True,
            gridcolor="#D0D0CC",
            linecolor=PURE_BLACK,
            linewidth=2,
            mirror=True,
        ),
        yaxis=dict(
            title=dict(text=yaxis_title, font=dict(weight="bold")),
            showgrid=True,
            gridcolor="#D0D0CC",
            linecolor=PURE_BLACK,
            linewidth=2,
            mirror=True,
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor=ACCENT_YELLOW,
            bordercolor=PURE_BLACK,
            borderwidth=2,
        ),
    )
    return fig


def _pct_delta(ppo_val: float, fixed_val: float, lower_better: bool = True) -> str:
    if abs(fixed_val) < 1e-6:
        return "0.0%"
    diff = ppo_val - fixed_val
    pct = (diff / abs(fixed_val)) * 100.0
    better = (diff < 0) if lower_better else (diff > 0)
    tag = "BETTER" if better else ("WORSE" if abs(diff) > 1e-6 else "SAME")
    return f"{pct:+.1f}% ({tag})"


@app.callback(
    Output("inf-header-status", "children"),
    Output("kpi-card-mode", "style"),
    Output("kpi-active-mode", "children"),
    Output("kpi-checkpoint-name", "children"),
    Output("kpi-period-badge", "children"),
    Output("kpi-global-queue", "children"),
    Output("kpi-avg-wait", "children"),
    Output("kpi-surge-status", "children"),
    Output("kpi-throughput", "children"),
    Output("kpi-total-cleared", "children"),
    Output("kpi-active-veh", "children"),
    Output("kpi-co2-total", "children"),
    Output("kpi-co2-rate", "children"),
    Output("kpi-fuel-total", "children"),
    Output("kpi-ev-status", "children"),
    Output("kpi-ev-junction", "children"),
    Output("kpi-ev-saved", "children"),
    Output("inf-chart-queue", "figure"),
    Output("inf-chart-intersections", "figure"),
    Output("inf-chart-reward", "figure"),
    Output("inf-chart-eval-summary", "figure"),
    Output("inf-eval-delta-banner", "children"),
    Output("inf-eval-scorecard-row", "children"),
    Input("inf-telemetry-interval", "n_intervals"),
)
def cb_update_dashboard(_):
    m = get_inference_metrics_snapshot()
    cfg = get_inference_config()

    mode_str = "TRAINED PPO" if m["current_mode"] == "PPO" else "FIXED LIGHTS"
    pause_tag = " [PAUSED]" if cfg.get("paused") else ""
    header_txt = (
        f"RUN #{m['run_id']} | STEP: {m['step_count']} | "
        f"SIM CLOCK: {int(m['sim_time'])}s | {m['current_period']} | {mode_str}{pause_tag}"
    )

    # KPI 1: Mode & Checkpoint
    mode_card_style = {
        **BRUTAL_CARD_STYLE,
        "backgroundColor": ACCENT_LIME if m["current_mode"] == "PPO" else ACCENT_PINK,
        "color": PURE_BLACK if m["current_mode"] == "PPO" else PURE_WHITE,
        "flex": "1",
    }
    ckpt_txt = f"{m['checkpoint_name']} ({m['checkpoint_timesteps']:,} steps)"
    period_txt = f"WINDOW: {m['current_period']}"

    # KPI 2: Congestion & Queue
    q_txt = f"{m['global_queue']} VEH"
    wait_txt = f"AVG WAIT: {m['avg_wait_s']:.1f}s"
    surge_txt = (
        f"SURGE ACTIVE ({m['surge_steps_remaining'] * 5}s LEFT!)"
        if m["surge_steps_remaining"] > 0
        else f"DENSITY: {cfg['traffic_density']:.2f}x | NORMAL"
    )

    # KPI 3: Throughput
    tp_txt = f"{m['throughput_per_min']:.1f}/min"
    cleared_txt = f"CLEARED: {m['total_cleared']:,} VEH"
    active_txt = f"ACTIVE IN GRID: {m['active_vehicles']} | FLICKER: {m['phase_flicker_rate']:.1f}/m"

    # KPI 4: Emissions
    co2_tot_txt = f"CO2: {m['co2_total_kg']:.2f} kg"
    co2_rate_txt = f"RATE: {m['co2_rate_gps']:.1f} g/s"
    fuel_txt = f"FUEL: {m['fuel_total_l']:.2f} L ({m['fuel_rate_mlps']:.1f} mL/s)"

    # KPI 5: Emergency Corridor
    ev_status_txt = f"ACTIVE: {m['ev_id']}" if m["ev_active"] else f"STANDBY (TOTAL: {m['ev_total_dispatched']})"
    ev_junc_txt = m["ev_junction"]
    ev_saved_txt = f"EV TIME SAVED VS FIXED: {m['ev_time_saved_s']:.1f}s"

    # ── CHART 1: Live Queue / Congestion Over Time with Mode Shading ──
    fig_queue = go.Figure()
    steps = m["history_step"]
    qs = m["history_global_queue"]
    fx_qs = m["history_shadow_fixed_queue"]
    modes = m["history_mode"]
    surges = m["history_surge"]

    if steps:
        # Shade contiguous PPO vs FIXED regions so switching modes stands out immediately
        seg_start = 0
        for idx in range(1, len(steps) + 1):
            if idx == len(steps) or modes[idx] != modes[seg_start]:
                x0 = steps[seg_start]
                x1 = steps[idx - 1]
                fill = "rgba(118, 255, 3, 0.18)" if modes[seg_start] == "PPO" else "rgba(255, 51, 102, 0.18)"
                fig_queue.add_vrect(x0=x0 - 0.5, x1=x1 + 0.5, fillcolor=fill, line_width=0, layer="below")
                seg_start = idx

        # Shadow Fixed-Time reference curve (dashed)
        fig_queue.add_trace(go.Scatter(
            x=steps, y=fx_qs, mode="lines",
            line=dict(color=ACCENT_PINK, width=2, dash="dash"),
            name="Fixed Lights Benchmark (Shadow)",
        ))
        # Active controller queue curve
        fig_queue.add_trace(go.Scatter(
            x=steps, y=qs, mode="lines",
            line=dict(color=PURE_BLACK, width=3),
            name="Active Control Queue",
        ))
        # Mode markers
        ppo_x = [s for s, md in zip(steps, modes) if md == "PPO"]
        ppo_y = [q for q, md in zip(qs, modes) if md == "PPO"]
        fx_x = [s for s, md in zip(steps, modes) if md == "FIXED"]
        fx_y = [q for q, md in zip(qs, modes) if md == "FIXED"]
        if ppo_x:
            fig_queue.add_trace(go.Scatter(
                x=ppo_x, y=ppo_y, mode="markers",
                marker=dict(color=ACCENT_LIME, size=7, line=dict(color=PURE_BLACK, width=1.5)),
                name="Trained PPO Active",
            ))
        if fx_x:
            fig_queue.add_trace(go.Scatter(
                x=fx_x, y=fx_y, mode="markers",
                marker=dict(color=ACCENT_PINK, size=7, symbol="square", line=dict(color=PURE_BLACK, width=1.5)),
                name="Fixed Lights Active",
            ))
        # Highlight surge steps with yellow diamond markers
        sg_x = [s for s, sg in zip(steps, surges) if sg]
        sg_y = [q for q, sg in zip(qs, surges) if sg]
        if sg_x:
            fig_queue.add_trace(go.Scatter(
                x=sg_x, y=sg_y, mode="markers",
                marker=dict(color=ACCENT_YELLOW, size=10, symbol="diamond", line=dict(color=PURE_BLACK, width=2)),
                name="Sudden Surge Event",
            ))
    _brutal_layout(fig_queue, yaxis_title="STOPPED VEHICLES", xaxis_title="DECISION STEP (5s)")

    # ── CHART 2: Per-Intersection Queue & Phase Breakdown ──
    int_labels = []
    int_counts = []
    bar_colors = []
    for name in INTERSECTION_NAMES:
        q_val = m["intersection_queues"].get(name, 0)
        ph_val = m["intersection_phases"].get(name, 0)
        int_labels.append(f"{name}<br>[P{ph_val}]")
        int_counts.append(q_val)
        if q_val < 12:
            bar_colors.append(ACCENT_LIME)
        elif q_val < 28:
            bar_colors.append(ACCENT_YELLOW)
        else:
            bar_colors.append(ACCENT_PINK)

    fig_int = go.Figure(go.Bar(
        x=int_labels,
        y=int_counts,
        text=[f"{c} veh" for c in int_counts],
        textposition="auto",
        marker=dict(color=bar_colors, line=dict(color=PURE_BLACK, width=3)),
    ))
    _brutal_layout(fig_int, yaxis_title="HALTING QUEUE", xaxis_title="4 INDORE SIGNALIZED INTERSECTIONS")

    # ── CHART 3: Step & Cumulative Reward Progression ──
    fig_rew = go.Figure()
    if steps:
        fig_rew.add_trace(go.Scatter(
            x=steps,
            y=m["history_cum_reward"],
            mode="lines",
            fill="tozeroy",
            fillcolor="rgba(0, 229, 255, 0.28)",
            line=dict(color=PURE_BLACK, width=3),
            name="Cumulative Reward",
        ))
        fig_rew.add_trace(go.Scatter(
            x=steps,
            y=m["history_step_reward"],
            mode="lines",
            line=dict(color=ACCENT_PINK, width=2, dash="dot"),
            name="Step Reward",
        ))
    _brutal_layout(fig_rew, yaxis_title="REWARD", xaxis_title="DECISION STEP (5s)")

    # ── BOTTOM CHART: evaluate.py-Style Cumulative Benchmark Summary ──
    p_sum = m["eval_ppo_summary"]
    f_sum = m["eval_fixed_summary"]

    categories = [
        "Mean Wait (s)",
        "Peak Wait (s)",
        "Mean Queue (veh)",
        "Peak Queue (veh)",
        "CO2 Emitted (kg)",
    ]
    ppo_vals = [
        p_sum["avg_wait_mean"],
        p_sum["avg_wait_max"],
        p_sum["avg_queue_mean"],
        p_sum["avg_queue_max"],
        p_sum["co2_kg"],
    ]
    fixed_vals = [
        f_sum["avg_wait_mean"],
        f_sum["avg_wait_max"],
        f_sum["avg_queue_mean"],
        f_sum["avg_queue_max"],
        f_sum["co2_kg"],
    ]

    fig_eval = go.Figure()
    fig_eval.add_trace(go.Bar(
        name=f"Trained PPO ({m['checkpoint_name']})",
        x=categories,
        y=ppo_vals,
        text=[f"{v:.1f}" for v in ppo_vals],
        textposition="outside",
        marker=dict(color=ACCENT_LIME, line=dict(color=PURE_BLACK, width=3)),
    ))
    fig_eval.add_trace(go.Bar(
        name="Fixed Traffic Lights (Baseline)",
        x=categories,
        y=fixed_vals,
        text=[f"{v:.1f}" for v in fixed_vals],
        textposition="outside",
        marker=dict(color=ACCENT_PINK, line=dict(color=PURE_BLACK, width=3)),
    ))
    fig_eval.update_layout(barmode="group")
    _brutal_layout(fig_eval, yaxis_title="METRIC VALUE (LOWER = BETTER)", xaxis_title="CUMULATIVE EVALUATION METRICS SO FAR")

    wait_delta = _pct_delta(p_sum["avg_wait_mean"], f_sum["avg_wait_mean"], lower_better=True)
    queue_delta = _pct_delta(p_sum["avg_queue_mean"], f_sum["avg_queue_mean"], lower_better=True)
    tp_delta = _pct_delta(p_sum["total_cleared"], f_sum["total_cleared"], lower_better=False)
    co2_delta = _pct_delta(p_sum["co2_kg"], f_sum["co2_kg"], lower_better=True)

    delta_banner = f"WAIT: {wait_delta} | QUEUE: {queue_delta} | THROUGHPUT: {tp_delta}"

    def _mini_box(title, ppo_s, fix_s, delta_s, bg):
        return html.Div([
            html.Div(title, style={"fontSize": "10px", "fontWeight": "900"}),
            html.Div(f"PPO: {ppo_s} | FIXED: {fix_s}", style={"fontSize": "11px", "fontWeight": "900", "marginTop": "3px"}),
            html.Div(delta_s, style={"fontSize": "11px", "fontWeight": "900", "marginTop": "2px"}),
        ], style={
            "flex": "1",
            "backgroundColor": bg,
            "border": f"2px solid {PURE_BLACK}",
            "boxShadow": f"3px 3px 0px {PURE_BLACK}",
            "padding": "8px",
        })

    scorecards = [
        _mini_box("MEAN WAIT TIME", f"{p_sum['avg_wait_mean']:.1f}s", f"{f_sum['avg_wait_mean']:.1f}s", wait_delta, ACCENT_LIME),
        _mini_box("MEAN QUEUE", f"{p_sum['avg_queue_mean']:.1f}", f"{f_sum['avg_queue_mean']:.1f}", queue_delta, ACCENT_CYAN),
        _mini_box("VEHICLES CLEARED", f"{p_sum['total_cleared']:,}", f"{f_sum['total_cleared']:,}", tp_delta, ACCENT_YELLOW),
        _mini_box("CO2 EMISSIONS", f"{p_sum['co2_kg']:.2f}kg", f"{f_sum['co2_kg']:.2f}kg", co2_delta, BG_PAPER),
    ]

    return (
        header_txt,
        mode_card_style,
        mode_str,
        ckpt_txt,
        period_txt,
        q_txt,
        wait_txt,
        surge_txt,
        tp_txt,
        cleared_txt,
        active_txt,
        co2_tot_txt,
        co2_rate_txt,
        fuel_txt,
        ev_status_txt,
        ev_junc_txt,
        ev_saved_txt,
        fig_queue,
        fig_int,
        fig_rew,
        fig_eval,
        delta_banner,
        scorecards,
    )


# ══════════════════════════════════════════════════════════════════════════════
# Entry Point
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Launch Neo Brutalist Trained PPO Inference & Evaluation Frontend")
    parser.add_argument("--model", default=None, help="Optional path to initial trained PPO .zip checkpoint")
    parser.add_argument("--routes", default="indore_traffic.rou.xml", help="Path to mock real-world traffic route XML")
    parser.add_argument("--port", type=int, default=8051, help="Port for Plotly Dash server (default: 8051)")
    args = parser.parse_args()

    ENGINE = TrainedInferenceEngine(
        route_file=args.routes,
        initial_checkpoint=args.model,
    )
    engine_thread = threading.Thread(target=ENGINE.run_forever, daemon=True)
    engine_thread.start()

    print("\n" + "=" * 78)
    print(f"  INDORE TRAINED PPO EVALUATION LAB RUNNING AT: http://127.0.0.1:{args.port}")
    print(f"  ACTIVE CHECKPOINT: {ENGINE.model_path or 'NONE FOUND (place .zip in models/)'}")
    print("=" * 78 + "\n")

    app.run(host="127.0.0.1", port=args.port, debug=False, use_reloader=False)