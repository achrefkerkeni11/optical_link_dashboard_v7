import math
from dataclasses import dataclass
from typing import Dict

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

C = 299_792_458

FIBER_PRESETS: Dict[str, Dict[str, float]] = {
    "Monomode standard SMF": {
        "na": 0.14,
        "alpha_db_km": 0.20,
        "chromatic_dispersion_ps_nm_km": 17.0,
        "modal_dispersion_ns_km": 0.0,
        "n_core": 1.468,
    },
    "Multimode gradient 50/125": {
        "na": 0.20,
        "alpha_db_km": 2.5,
        "chromatic_dispersion_ps_nm_km": 85.0,
        "modal_dispersion_ns_km": 0.50,
        "n_core": 1.480,
    },
    "Multimode à saut d'indice": {
        "na": 0.22,
        "alpha_db_km": 3.0,
        "chromatic_dispersion_ps_nm_km": 100.0,
        "modal_dispersion_ns_km": 25.0,
        "n_core": 1.480,
    },
}


@dataclass
class OpticalLinkInputs:
    p_tx_dbm: float
    wavelength_nm: float
    delta_lambda_nm: float
    fiber_type: str
    na: float
    n_core: float
    alpha_db_km: float
    chromatic_dispersion_ps_nm_km: float
    modal_dispersion_ns_km: float
    connector_loss_db_each: float
    number_connectors: int
    splice_loss_db_each: float
    number_splices: int
    additional_loss_db: float
    receiver_sensitivity_dbm: float
    margin_db: float
    target_bitrate_mbps: float
    selected_length_km: float
    max_plot_length_km: float


@dataclass
class OpticalLinkResults:
    fixed_losses_db: float
    required_power_dbm: float
    max_distance_power_km: float
    dispersion_per_km_ns: float
    max_distance_dispersion_km: float
    max_functional_distance_km: float
    p_rx_selected_dbm: float
    margin_selected_db: float
    pulse_spreading_selected_ns: float
    max_bitrate_selected_mbps: float
    is_functional_selected: bool
    limiting_factor: str


def mw_to_dbm(p_mw: float) -> float:
    if p_mw <= 0:
        raise ValueError("La puissance en mW doit être strictement positive.")
    return 10.0 * math.log10(p_mw)


def dbm_to_mw(p_dbm: float) -> float:
    return 10.0 ** (p_dbm / 10.0)


def calculate_fixed_losses(inputs: OpticalLinkInputs) -> float:
    return (
        inputs.connector_loss_db_each * inputs.number_connectors
        + inputs.splice_loss_db_each * inputs.number_splices
        + inputs.additional_loss_db
    )


def received_power_dbm(inputs: OpticalLinkInputs, length_km) -> float:
    fixed_losses = calculate_fixed_losses(inputs)
    return inputs.p_tx_dbm - fixed_losses - inputs.alpha_db_km * length_km


def modal_dispersion_from_na_ns_per_km(na: float, n_core: float) -> float:
    if na <= 0 or n_core <= 0:
        return 0.0
    delta = (na ** 2) / (2.0 * n_core ** 2)
    delay_s_per_km = n_core * delta * 1000.0 / C
    return delay_s_per_km * 1e9


def dispersion_per_km_ns(inputs: OpticalLinkInputs, use_na_formula: bool) -> float:
    chromatic_ns_km = abs(inputs.chromatic_dispersion_ps_nm_km) * inputs.delta_lambda_nm / 1000.0
    if use_na_formula and "saut" in inputs.fiber_type.lower():
        modal_ns_km = modal_dispersion_from_na_ns_per_km(inputs.na, inputs.n_core)
    else:
        modal_ns_km = max(inputs.modal_dispersion_ns_km, 0.0)
    return math.sqrt(chromatic_ns_km**2 + modal_ns_km**2)


def pulse_spreading_ns(length_km, disp_per_km_ns: float):
    return disp_per_km_ns * length_km


def max_bitrate_mbps_from_spreading(spreading_ns):
    spreading = np.asarray(spreading_ns, dtype=float)
    result = np.full_like(spreading, np.inf, dtype=float)
    mask = spreading > 1e-12
    result[mask] = 700.0 / spreading[mask]
    if np.isscalar(spreading_ns):
        return float(result)
    return result


def max_distance_power_km(inputs: OpticalLinkInputs) -> float:
    fixed_losses = calculate_fixed_losses(inputs)
    required = inputs.receiver_sensitivity_dbm + inputs.margin_db
    if inputs.alpha_db_km <= 0:
        return math.inf if inputs.p_tx_dbm - fixed_losses >= required else 0.0
    distance = (inputs.p_tx_dbm - fixed_losses - required) / inputs.alpha_db_km
    return max(0.0, distance)


def max_distance_dispersion_km(inputs: OpticalLinkInputs, disp_per_km_ns: float) -> float:
    if inputs.target_bitrate_mbps <= 0:
        return math.inf
    allowed_spreading_ns = 700.0 / inputs.target_bitrate_mbps
    if disp_per_km_ns <= 0:
        return math.inf
    return max(0.0, allowed_spreading_ns / disp_per_km_ns)


def run_simulation(inputs: OpticalLinkInputs, use_na_formula: bool) -> OpticalLinkResults:
    fixed_losses = calculate_fixed_losses(inputs)
    required_power = inputs.receiver_sensitivity_dbm + inputs.margin_db
    l_power = max_distance_power_km(inputs)
    disp_km = dispersion_per_km_ns(inputs, use_na_formula)
    l_disp = max_distance_dispersion_km(inputs, disp_km)
    l_functional = min(l_power, l_disp)
    p_selected = float(received_power_dbm(inputs, inputs.selected_length_km))
    margin_selected = p_selected - required_power
    spreading_selected = float(pulse_spreading_ns(inputs.selected_length_km, disp_km))
    rmax_selected = float(max_bitrate_mbps_from_spreading(spreading_selected))
    is_functional = (p_selected >= required_power) and (rmax_selected >= inputs.target_bitrate_mbps)

    if math.isclose(l_power, l_disp, rel_tol=1e-6, abs_tol=1e-9):
        limiting = "Puissance et dispersion"
    elif l_power < l_disp:
        limiting = "Budget de puissance"
    else:
        limiting = "Dispersion / bande passante"

    return OpticalLinkResults(
        fixed_losses_db=fixed_losses,
        required_power_dbm=required_power,
        max_distance_power_km=l_power,
        dispersion_per_km_ns=disp_km,
        max_distance_dispersion_km=l_disp,
        max_functional_distance_km=l_functional,
        p_rx_selected_dbm=p_selected,
        margin_selected_db=margin_selected,
        pulse_spreading_selected_ns=spreading_selected,
        max_bitrate_selected_mbps=rmax_selected,
        is_functional_selected=is_functional,
        limiting_factor=limiting,
    )


def safe_display_distance(x: float) -> str:
    if math.isinf(x):
        return "∞ km"
    return f"{x:.3f} km"


def display_bitrate(x: float) -> str:
    if math.isinf(x):
        return "∞ Mbit/s"
    return f"{x:.2f} Mbit/s"


def inject_css() -> None:
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Exo+2:wght@300;500;700;900&display=swap');

*, *::before, *::after { box-sizing: border-box; }
.block-container {
    padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1500px;
    font-family: 'Exo 2', sans-serif;
}
.small-muted {opacity: 0.82; font-size: 0.92rem;}
.status-box-ok, .status-box-bad {
    border-radius: 16px; padding: 18px 22px; margin: 16px 0 18px 0;
    border: 1px solid rgba(255,255,255,0.15); backdrop-filter: blur(10px);
}
.status-box-ok {background: linear-gradient(135deg, rgba(12, 95, 44, 0.35), rgba(19, 29, 45, 0.35)); border-color: rgba(46, 204, 113, 0.35);}
.status-box-bad {background: linear-gradient(135deg, rgba(110, 25, 25, 0.35), rgba(32, 26, 42, 0.35)); border-color: rgba(255, 99, 99, 0.35);}
.status-title {font-size: 1.55rem; font-weight: 800; margin-bottom: 4px;}
.metric-grid {display: grid; grid-template-columns: repeat(5, minmax(150px, 1fr)); gap: 12px; margin: 12px 0 18px 0;}
.metric-card {
    padding: 14px 14px 16px 14px; border-radius: 14px; min-height: 92px;
    background: linear-gradient(180deg, rgba(255,255,255,0.06), rgba(255,255,255,0.03));
    border: 1px solid rgba(255,255,255,0.14); box-shadow: 0 12px 24px rgba(0,0,0,0.15);
}
.metric-label {font-size: 0.84rem; opacity: 0.82; margin-bottom: 6px;}
.metric-value {font-size: 1.35rem; font-weight: 780; line-height: 1.15; overflow-wrap:anywhere; font-family: 'Space Mono', monospace;}
.highlight-card {background: linear-gradient(180deg, rgba(26,53,87,0.36), rgba(78,25,82,0.22)); border: 1px solid rgba(92, 171, 255, 0.26);}
.summary-box {border: 1px solid rgba(255,255,255,0.14); border-radius: 14px; padding: 14px 16px; background: rgba(255,255,255,0.04); margin-top: 14px;}
@media (max-width: 1200px) {.metric-grid {grid-template-columns: repeat(3, minmax(150px, 1fr));}}
@media (max-width: 760px) {.metric-grid {grid-template-columns: repeat(2, minmax(140px, 1fr));}}
</style>
""",
        unsafe_allow_html=True,
    )


def render_animated_schema(inputs: OpticalLinkInputs, results: OpticalLinkResults) -> None:
    length_ratio = 0.0
    if inputs.max_plot_length_km > 0:
        length_ratio = min(1.0, inputs.selected_length_km / inputs.max_plot_length_km)

    coil_count = max(1, min(4, int(inputs.selected_length_km // 15) + 1))
    amplitude = int(15 + 30 * min(max(inputs.na, 0.0), 0.5) / 0.5)
    y_mid = 75
    y_top = y_mid - amplitude
    y_bottom = y_mid + amplitude

    segments = 14
    points = []
    for i in range(segments + 1):
        x = int(1000 * i / segments)
        if i == 0 or i == segments:
            y = y_mid
        elif i % 2 == 1:
            y = y_top
        else:
            y = y_bottom
        points.append(f"{x},{y}")
    ray_points = " ".join(points)

    flow_opacity = 0.30 + 0.70 * min(1.0, max(0.0, (results.margin_selected_db + 8.0) / 30.0))
    ray_speed = 1.8 + 1.8 * length_ratio

    if coil_count == 1:
        coil_positions = [50.0]
    elif coil_count == 2:
        coil_positions = [33.0, 67.0]
    elif coil_count == 3:
        coil_positions = [25.0, 50.0, 75.0]
    else:
        coil_positions = [20.0, 40.0, 60.0, 80.0]

    coils_html = ""
    for i, pos in enumerate(coil_positions):
        size = 80 + 8 * (i % 2)
        top_offset = 10 + (i % 2) * 8
        opacity = max(0.55, 0.95 - i * 0.07)
        coils_html += (
            f'<div style="position:absolute; left:{pos:.1f}%; top:{top_offset}px; '
            f'width:{size}px; height:{size}px; '
            f'border:6px solid rgba(255,112,128,{opacity:.2f}); border-radius:50%; '
            f'box-shadow:0 0 14px rgba(255,97,97,0.55), inset 0 0 8px rgba(255,255,255,0.10); '
            f'transform:translateX(-50%); z-index:2; pointer-events:none;"></div>'
        )

    ok = results.is_functional_selected
    status_color = "rgba(46,204,113,0.85)" if ok else "rgba(255,80,80,0.85)"
    status_icon = "✅" if ok else "❌"
    status_text = "Fonctionnelle" if ok else "Non fonctionnelle"

    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<style>
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
body {{
    font-family: 'Exo 2', 'Segoe UI', system-ui, sans-serif;
    background: transparent; color: white;
    overflow: hidden;
}}
.wrapper {{
    background: radial-gradient(ellipse at 50% 0%, rgba(10,40,80,0.97) 0%, rgba(3,10,25,0.99) 100%);
    border: 1px solid rgba(92,171,255,0.22);
    border-radius: 20px;
    padding: 14px 16px 16px 16px;
    box-shadow: inset 0 0 60px rgba(50,140,255,0.06), 0 20px 50px rgba(0,0,0,0.35);
    width: 100%;
}}
.top-badge {{
    text-align: center; margin-bottom: 10px;
    font-size: 0.78rem; letter-spacing: 0.12em; color: rgba(160,210,255,0.65);
    text-transform: uppercase;
}}
.schema-row {{
    display: flex;
    flex-direction: row;
    align-items: stretch;
    gap: 0;
    width: 100%;
    min-height: 200px;
}}
.side-panel {{
    flex: 0 0 170px;
    width: 170px;
    border-radius: 16px;
    background: linear-gradient(180deg, rgba(16,38,82,0.96), rgba(6,20,52,0.90));
    border: 1.5px solid rgba(100,170,255,0.30);
    box-shadow: inset 0 0 30px rgba(80,155,255,0.07);
    padding: 12px 10px;
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    gap: 4px;
    z-index: 1;
}}
.side-title {{
    font-size: 0.92rem; font-weight: 800; color: #e8f4ff;
    text-align: center; letter-spacing: 0.03em;
}}
.side-sub {{
    font-size: 0.75rem; color: #5cc4ff; font-weight: 700;
    text-align: center; margin-bottom: 6px;
}}
.side-info {{
    font-size: 0.75rem; color: rgba(170,220,255,0.75);
    text-align: center; margin-top: 4px; line-height: 1.6;
}}
.fiber-zone {{
    flex: 1 1 0;
    min-width: 0;
    position: relative;
    display: flex;
    align-items: center;
    justify-content: center;
    background: linear-gradient(180deg, rgba(5,18,45,0.95), rgba(2,10,28,0.98));
    border-top: 1.5px solid rgba(100,170,255,0.20);
    border-bottom: 1.5px solid rgba(100,170,255,0.20);
    overflow: hidden;
    min-height: 200px;
}}
.length-badge {{
    position: absolute;
    top: 8px; left: 50%; transform: translateX(-50%);
    padding: 4px 12px; border-radius: 999px;
    font-weight: 700; font-size: 0.82rem; color: #e8f5ff;
    background: rgba(0,18,42,0.85);
    border: 1px solid rgba(99,194,255,0.35);
    white-space: nowrap;
    z-index: 8;
}}
.core-line {{
    position: absolute; left: 0; right: 0; height: 1px;
    background: rgba(130,200,255,0.30);
    box-shadow: 0 0 6px rgba(80,170,255,0.30);
    z-index: 1;
}}
.core-top {{ top: 38%; }}
.core-bottom {{ top: 62%; }}
.fiber-bar {{
    position: absolute; left: 0; right: 0; top: 50%;
    height: 12px; transform: translateY(-50%);
    background: linear-gradient(90deg,
        rgba(255,85,85,0.10) 0%,
        rgba(255,110,110,0.88) 20%,
        rgba(255,130,130,0.95) 50%,
        rgba(255,110,110,0.88) 80%,
        rgba(255,85,85,0.10) 100%
    );
    border-radius: 999px;
    box-shadow: 0 0 20px rgba(255,70,70,0.65), 0 0 50px rgba(255,60,60,0.25);
    overflow: hidden;
    z-index: 1;
}}
.fiber-glow {{
    position: absolute; inset: -4px 0;
    background: linear-gradient(90deg, transparent 0%, rgba(255,255,255,0.35) 50%, transparent 100%);
    filter: blur(4px);
    animation: sweep 3.0s linear infinite;
}}
.particle {{
    position: absolute; top: 50%; margin-top: -5px;
    width: 10px; height: 10px; border-radius: 50%;
    background: radial-gradient(circle, #fffae0 0%, #ffd0b8 45%, #ff8b74 70%, transparent 100%);
    box-shadow: 0 0 10px rgba(255,210,170,1), 0 0 20px rgba(255,110,110,0.90);
    animation: moveFlow 4.2s linear infinite;
    z-index: 3;
}}
.ray-svg {{
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    z-index: 4;
    pointer-events: none;
    overflow: visible;
}}
.fiber-label {{
    position: absolute; bottom: 8px; left: 50%; transform: translateX(-50%);
    font-size: 0.90rem; font-weight: 800; color: rgba(255,255,255,0.85);
    letter-spacing: 0.06em; z-index: 7; white-space: nowrap;
}}
.coils-layer {{
    position: absolute;
    inset: 0;
    z-index: 2;
    pointer-events: none;
}}
.output-arrow {{
    flex: 0 0 64px;
    width: 64px;
    display: flex; flex-direction: column;
    align-items: center; justify-content: center;
    gap: 4px; color: #68d7ff; font-weight: 700;
    font-size: 0.78rem; text-align: center;
    border-radius: 0 12px 12px 0;
    background: linear-gradient(180deg, rgba(8,24,58,0.90), rgba(3,12,32,0.95));
    border: 1.5px solid rgba(100,170,255,0.20);
    border-left: none;
}}
.status-row {{
    margin-top: 10px;
    display: flex; align-items: center; justify-content: center; gap: 10px;
    padding: 7px 14px; border-radius: 10px;
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.10);
    font-size: 0.83rem; flex-wrap: wrap;
}}
.dot {{
    width: 9px; height: 9px; border-radius: 50%;
    background: {status_color};
    box-shadow: 0 0 8px {status_color};
    flex-shrink: 0;
}}
@keyframes rayMarch {{ to {{ stroke-dashoffset: -160; }} }}
@keyframes moveFlow {{
    0%   {{ left: -2%;  opacity: 0.15; transform: scale(0.65); }}
    10%  {{ opacity: 1; }}
    90%  {{ opacity: 1; }}
    100% {{ left: 102%; opacity: 0.12; transform: scale(1.05); }}
}}
@keyframes sweep {{
    0%   {{ transform: translateX(-130%); }}
    100% {{ transform: translateX(130%); }}
}}
</style>
</head>
<body>
<div class="wrapper">
    <div class="top-badge">Simulation liaison optique — {inputs.fiber_type}</div>
    <div class="schema-row">
        <div class="side-panel" style="border-radius:16px 0 0 16px; border-right:none;">
            <div class="side-title">Émetteur optique</div>
            <div class="side-sub">LED / LASER</div>
            <svg viewBox="0 0 100 140" width="68" height="96" xmlns="http://www.w3.org/2000/svg">
                <line x1="50" y1="10" x2="50" y2="130" stroke="#3ec1ff" stroke-width="6" stroke-linecap="round"/>
                <polygon points="25,58 75,58 50,94" fill="none" stroke="#3ec1ff" stroke-width="6" stroke-linejoin="round"/>
                <line x1="50" y1="94" x2="50" y2="115" stroke="#3ec1ff" stroke-width="6"/>
                <line x1="82" y1="46" x2="62" y2="64" stroke="#49c6ff" stroke-width="5" stroke-linecap="round"/>
                <line x1="82" y1="76" x2="62" y2="94" stroke="#49c6ff" stroke-width="5" stroke-linecap="round"/>
            </svg>
            <div class="side-info">
                Ptx = <b style="color:#a0e8ff; font-family:monospace;">{inputs.p_tx_dbm:.2f} dBm</b><br>
                λ = <b style="color:#a0e8ff; font-family:monospace;">{inputs.wavelength_nm:.0f} nm</b>
            </div>
        </div>
        <div class="fiber-zone">
            <div class="length-badge">L = {inputs.selected_length_km:.2f} km</div>
            <div class="coils-layer">{coils_html}</div>
            <div class="core-line core-top"></div>
            <div class="core-line core-bottom"></div>
            <div class="fiber-bar">
                <div class="fiber-glow"></div>
                <span class="particle" style="animation-delay:0s"></span>
                <span class="particle" style="animation-delay:0.52s"></span>
                <span class="particle" style="animation-delay:1.05s"></span>
                <span class="particle" style="animation-delay:1.57s"></span>
                <span class="particle" style="animation-delay:2.10s"></span>
                <span class="particle" style="animation-delay:2.62s"></span>
                <span class="particle" style="animation-delay:3.15s"></span>
                <span class="particle" style="animation-delay:3.67s"></span>
            </div>
            <svg class="ray-svg" viewBox="0 0 1000 200" preserveAspectRatio="xMidYMid meet">
                <defs>
                    <filter id="blur4"><feGaussianBlur stdDeviation="5"/></filter>
                    <linearGradient id="rayGrad" x1="0%" y1="0%" x2="100%" y2="0%">
                        <stop offset="0%" style="stop-color:rgba(255,200,100,0);stop-opacity:0"/>
                        <stop offset="15%" style="stop-color:rgba(255,220,150,0.9);stop-opacity:1"/>
                        <stop offset="85%" style="stop-color:rgba(255,220,150,0.9);stop-opacity:1"/>
                        <stop offset="100%" style="stop-color:rgba(255,200,100,0);stop-opacity:0"/>
                    </linearGradient>
                </defs>
                <polyline
                    points="{ray_points}"
                    fill="none"
                    stroke="rgba(255,70,70,{flow_opacity:.2f})"
                    stroke-width="16"
                    stroke-linejoin="round"
                    stroke-linecap="round"
                    filter="url(#blur4)"
                />
                <polyline
                    points="{ray_points}"
                    fill="none"
                    stroke="rgba(255,248,195,0.92)"
                    stroke-width="4"
                    stroke-linejoin="round"
                    stroke-linecap="round"
                    stroke-dasharray="50 35"
                    style="animation: rayMarch {ray_speed:.2f}s linear infinite;
                           filter: drop-shadow(0 0 8px rgba(255,140,80,0.95)) drop-shadow(0 0 18px rgba(255,60,60,0.50));"
                />
            </svg>
            <div class="fiber-label">Fibre optique</div>
        </div>
        <div class="side-panel" style="border-radius:0 16px 16px 0; border-left:none;">
            <div class="side-title">Récepteur optique</div>
            <div class="side-sub">Photodiode PIN / APD</div>
            <svg viewBox="0 0 100 140" width="68" height="96" xmlns="http://www.w3.org/2000/svg">
                <line x1="50" y1="10" x2="50" y2="130" stroke="#3ec1ff" stroke-width="6" stroke-linecap="round"/>
                <polygon points="25,58 75,58 50,94" fill="none" stroke="#3ec1ff" stroke-width="6" stroke-linejoin="round"/>
                <line x1="50" y1="94" x2="50" y2="115" stroke="#3ec1ff" stroke-width="6"/>
                <line x1="16" y1="46" x2="36" y2="64" stroke="#ff7090" stroke-width="5" stroke-linecap="round"/>
                <line x1="16" y1="76" x2="36" y2="94" stroke="#ff7090" stroke-width="5" stroke-linecap="round"/>
            </svg>
            <div class="side-info">
                Pr = <b style="color:#a0e8ff; font-family:monospace;">{results.p_rx_selected_dbm:.2f} dBm</b><br>
                Seuil : <b style="color:#a0e8ff; font-family:monospace;">{results.required_power_dbm:.2f} dBm</b>
            </div>
        </div>
        <div class="output-arrow">
            <div style="font-size:1.6rem;">⟶</div>
            <div style="font-size:0.72rem; line-height:1.4; color:rgba(140,220,255,0.90);">Signal<br>électrique</div>
            <div style="font-size:1.3rem;">∿</div>
        </div>
    </div>
    <div class="status-row">
        <div class="dot"></div>
        <span>{status_icon} Liaison <b>{status_text}</b> &nbsp;|&nbsp;
        α = {inputs.alpha_db_km:.3f} dB/km &nbsp;|&nbsp;
        NA = {inputs.na:.3f} &nbsp;|&nbsp;
        Marge : <b style="font-family:monospace;">{results.margin_selected_db:+.2f} dB</b> &nbsp;|&nbsp;
        Débit max : <b style="font-family:monospace;">{display_bitrate(results.max_bitrate_selected_mbps)}</b>
        </span>
    </div>
</div>
</body>
</html>
"""
    components.html(html, height=360, scrolling=False)


def render_status(results: OpticalLinkResults, inputs: OpticalLinkInputs) -> None:
    ok = results.is_functional_selected
    box_class = "status-box-ok" if ok else "status-box-bad"
    title = "✅ Liaison fonctionnelle" if ok else "❌ Liaison non fonctionnelle"
    conditions = []
    if results.p_rx_selected_dbm >= results.required_power_dbm:
        conditions.append(f"Pr(L) = {results.p_rx_selected_dbm:.2f} dBm ≥ seuil = {results.required_power_dbm:.2f} dBm")
    else:
        conditions.append(f"Pr(L) = {results.p_rx_selected_dbm:.2f} dBm < seuil = {results.required_power_dbm:.2f} dBm")
    if results.max_bitrate_selected_mbps >= inputs.target_bitrate_mbps:
        conditions.append(f"Débit max = {display_bitrate(results.max_bitrate_selected_mbps)} ≥ cible = {inputs.target_bitrate_mbps:.2f} Mbit/s")
    else:
        conditions.append(f"Débit max = {display_bitrate(results.max_bitrate_selected_mbps)} < cible = {inputs.target_bitrate_mbps:.2f} Mbit/s")
    st.markdown(
        f'<div class="{box_class}"><div class="status-title">{title}</div>'
        f'<div class="small-muted">Critères : {" ; ".join(conditions)}</div></div>',
        unsafe_allow_html=True,
    )


def render_metrics(inputs: OpticalLinkInputs, results: OpticalLinkResults) -> None:
    cards = [
        (f"Puissance reçue à {inputs.selected_length_km:.1f} km", f"{results.p_rx_selected_dbm:.2f} dBm", True),
        ("Seuil minimal requis", f"{results.required_power_dbm:.2f} dBm", True),
        ("Marge disponible", f"{results.margin_selected_db:+.2f} dB", False),
        ("Débit cible", f"{inputs.target_bitrate_mbps:.2f} Mbit/s", False),
        ("Débit maximal estimé", display_bitrate(results.max_bitrate_selected_mbps), True),
        ("Distance max (puissance)", safe_display_distance(results.max_distance_power_km), False),
        ("Distance max (dispersion)", safe_display_distance(results.max_distance_dispersion_km), False),
        ("Distance max fonctionnelle", safe_display_distance(results.max_functional_distance_km), True),
        ("Facteur limitant", results.limiting_factor, False),
        ("Puissance émise Ptx", f"{inputs.p_tx_dbm:.2f} dBm", False),
    ]
    html = '<div class="metric-grid">'
    for label, value, high in cards:
        extra = " highlight-card" if high else ""
        html += f'<div class="metric-card{extra}"><div class="metric-label">{label}</div><div class="metric-value">{value}</div></div>'
    html += '</div>'
    st.markdown(html, unsafe_allow_html=True)


def distributed_loss_events(inputs: OpticalLinkInputs, plot_max: float) -> list[tuple[float, float, str]]:
    link_len = max(inputs.selected_length_km, 1e-9)
    events: list[tuple[float, float, str]] = []

    if inputs.number_connectors == 1:
        events.append((0.0, inputs.connector_loss_db_each, "Connecteur"))
    elif inputs.number_connectors >= 2:
        events.append((0.0, inputs.connector_loss_db_each, "Connecteur émission"))
        events.append((min(link_len, plot_max), inputs.connector_loss_db_each, "Connecteur réception"))
        extra = inputs.number_connectors - 2
        for i in range(extra):
            pos = link_len * (i + 1) / (extra + 1)
            events.append((min(pos, plot_max), inputs.connector_loss_db_each, "Connecteur intermédiaire"))

    for i in range(inputs.number_splices):
        pos = link_len * (i + 1) / (inputs.number_splices + 1)
        events.append((min(pos, plot_max), inputs.splice_loss_db_each, "Épissure"))

    if inputs.additional_loss_db > 0:
        events.append((min(link_len / 2.0, plot_max), inputs.additional_loss_db, "Autres pertes"))

    events = [(x, loss, label) for x, loss, label in events if 0.0 <= x <= plot_max and loss > 0]
    return sorted(events, key=lambda e: e[0])


def build_power_profile_xy(
    inputs: OpticalLinkInputs,
    events: list[tuple[float, float, str]],
    x_end: float,
) -> tuple[list[float], list[float]]:
    result_x: list[float] = []
    result_y: list[float] = []
    cumulative_loss = 0.0
    prev_x = 0.0

    sorted_events = sorted(events, key=lambda e: e[0])

    def y_at(x: float) -> float:
        return inputs.p_tx_dbm - inputs.alpha_db_km * x - cumulative_loss

    for pos, loss, _label in sorted_events:
        n_pts = max(3, int((pos - prev_x) * 25 + 1))
        xs = np.linspace(prev_x, pos, n_pts)
        for xi in xs:
            result_x.append(float(xi))
            result_y.append(y_at(float(xi)))
        result_x.append(pos)
        result_y.append(y_at(pos))
        cumulative_loss += loss
        result_x.append(pos)
        result_y.append(y_at(pos))
        prev_x = pos

    n_pts = max(3, int((x_end - prev_x) * 25 + 1))
    xs = np.linspace(prev_x, x_end, n_pts)
    for xi in xs:
        result_x.append(float(xi))
        result_y.append(y_at(float(xi)))

    return result_x, result_y


def get_power_at(inputs: OpticalLinkInputs, events: list[tuple[float, float, str]], x: float) -> float:
    cumulative = sum(loss for pos, loss, _ in events if pos <= x)
    return inputs.p_tx_dbm - inputs.alpha_db_km * x - cumulative


def make_power_plot(inputs: OpticalLinkInputs, results: OpticalLinkResults) -> plt.Figure:
    plot_max = inputs.selected_length_km * 1.05 if inputs.selected_length_km > 0 else 0.1

    events = distributed_loss_events(inputs, plot_max)

    px, py = build_power_profile_xy(inputs, events, inputs.selected_length_km)
    p_at_selected = get_power_at(inputs, events, inputs.selected_length_km)

    plt.rcParams.update({
        "figure.facecolor":    "#07111f",
        "axes.facecolor":      "#0b1628",
        "axes.edgecolor":      "#1e3050",
        "axes.labelcolor":     "#9ec4e8",
        "xtick.color":         "#607898",
        "ytick.color":         "#607898",
        "grid.color":          "#142035",
        "grid.linestyle":      "--",
        "text.color":          "#9ec4e8",
        "legend.facecolor":    "#0b1628",
        "legend.edgecolor":    "#1e3050",
        "legend.labelcolor":   "#9ec4e8",
        "font.family":         "DejaVu Sans",
    })

    fig, ax = plt.subplots(figsize=(12, 6.2))
    fig.patch.set_facecolor("#07111f")

    # ---- Calcul des limites Y ----
    all_y_values = list(py) + [
        results.required_power_dbm,
        inputs.receiver_sensitivity_dbm,
        p_at_selected,
        inputs.p_tx_dbm,
    ]
    y_data_min = min(all_y_values)
    y_data_max = max(all_y_values)
    y_range = max(y_data_max - y_data_min, 5.0)
    y_margin = y_range * 0.12
    y_min = y_data_min - y_margin
    y_max = y_data_max + y_margin

    # Dégradé de fond
    gradient = np.linspace(0, 1, 256).reshape(-1, 1)
    ax.imshow(
        gradient, aspect="auto", extent=[0, plot_max, y_min, y_max],
        origin="lower", alpha=0.06,
        cmap=plt.cm.Blues, zorder=0,
    )

    # ---- Zone OK ----
    ax.axhspan(results.required_power_dbm, y_max, alpha=0.035, color="#00cc66", zorder=1)

    # ---- Zone INTERDITE ----
    ax.axhspan(y_min, results.required_power_dbm, alpha=0.07, color="#ff2244", zorder=1)

    # ---- Courbe principale ----
    ax.plot(px, [y - 0.25 for y in py],
            linewidth=5, color="#001a3a", alpha=0.6, zorder=2, solid_capstyle='round')
    ax.plot(px, py, linewidth=7, color="#1a5fa0", alpha=0.35, zorder=3, solid_capstyle='round')
    ax.plot(px, py, linewidth=2.5, color="#58aaff",
            label="Profil de puissance Pr(L)", zorder=4, solid_capstyle='round')

    # ---- Fill sous la courbe ----
    ax.fill_between(px, py, y_min,
                    alpha=0.12, color="#3a88ee",
                    where=[True] * len(px), zorder=2)

    # ---- Marqueurs des événements ponctuels ----
    # On garde une trace des catégories déjà ajoutées à la légende
    legend_added = set()   # contiendra : "Connecteur", "Épissure", "Autres pertes"

    for pos, loss, label in events:
        cum_before = sum(l for p, l, lb in events if p < pos)
        y_top = inputs.p_tx_dbm - inputs.alpha_db_km * pos - cum_before
        y_bot = y_top - loss

        is_connector = "Connecteur" in label
        is_splice    = "Épissure" in label

        # Couleur selon le type
        if is_connector:
            color_evt = "#ff9940"
            lw_evt    = 3.0
            cat_key   = "Connecteur"
        elif is_splice:
            color_evt = "#ffdd44"
            lw_evt    = 2.5
            cat_key   = "Épissure"
        else:
            color_evt = "#ff5566"
            lw_evt    = 2.5
            cat_key   = "Autres pertes"

        # Label de légende : uniquement la première occurrence de chaque catégorie
        if cat_key not in legend_added:
            legend_lbl = cat_key
            legend_added.add(cat_key)
        else:
            legend_lbl = "_nolegend_"

        ax.plot([pos, pos], [y_top, y_bot],
                linewidth=6, color=color_evt, alpha=0.25, zorder=5)
        ax.plot([pos, pos], [y_top, y_bot],
                linewidth=lw_evt, color=color_evt, alpha=0.92, zorder=6,
                label=legend_lbl, solid_capstyle='round')

        ax.scatter([pos], [y_top], s=55, color=color_evt, marker='v', zorder=7, alpha=0.85)
        ax.scatter([pos], [y_bot], s=55, color=color_evt, marker='^', zorder=7, alpha=0.85)

        mid_y = (y_top + y_bot) / 2
        offset_x = plot_max * 0.015
        ax.annotate(
            f"−{loss:.2f} dB",
            xy=(pos, mid_y),
            xytext=(pos + offset_x, mid_y + y_range * 0.03),
            fontsize=8, color=color_evt, alpha=0.90, fontweight='bold',
            arrowprops=dict(arrowstyle="-", color=color_evt, alpha=0.45, lw=0.9),
            zorder=8,
        )

    # ---- Seuil minimal requis ----
    ax.axhline(
        results.required_power_dbm,
        linestyle="--", linewidth=2.2, color="#ff3355", alpha=0.85, zorder=5,
        label=f"Seuil minimal requis = {results.required_power_dbm:.2f} dBm",
    )
    ax.text(
        plot_max * 0.01, results.required_power_dbm + y_range * 0.015,
        f"  Seuil = {results.required_power_dbm:.1f} dBm",
        fontsize=8.5, color="#ff3355", alpha=0.90, fontweight='bold', zorder=9,
        va='bottom',
    )

    # ---- Sensibilité récepteur ----
    ax.axhline(
        inputs.receiver_sensitivity_dbm,
        linestyle=":", linewidth=1.5, color="#ff8888", alpha=0.65, zorder=4,
        label=f"Sensibilité récepteur = {inputs.receiver_sensitivity_dbm:.2f} dBm",
    )
    ax.text(
        plot_max * 0.01, inputs.receiver_sensitivity_dbm + y_range * 0.015,
        f"  Sensibilité = {inputs.receiver_sensitivity_dbm:.1f} dBm",
        fontsize=8.0, color="#ff8888", alpha=0.80, fontweight='bold', zorder=9,
        va='bottom',
    )

    # ---- Distance max puissance (uniquement si dans la plage affichée) ----
    if not math.isinf(results.max_distance_power_km) and results.max_distance_power_km <= plot_max * 1.02:
        ax.axvline(
            results.max_distance_power_km,
            linestyle="--", linewidth=1.8, color="#ffaa40", alpha=0.85, zorder=5,
            label=f"L_max puissance = {results.max_distance_power_km:.2f} km",
        )
        ax.text(
            results.max_distance_power_km + plot_max * 0.008,
            y_max - y_range * 0.08,
            f"L_max\n{results.max_distance_power_km:.1f} km",
            fontsize=7.5, color="#ffaa40", alpha=0.85, fontweight='bold',
            ha='left', va='top', zorder=9,
        )

    # ---- Distance max fonctionnelle (uniquement si dans la plage affichée) ----
    if (not math.isinf(results.max_functional_distance_km)
            and results.max_functional_distance_km <= plot_max * 1.02
            and not math.isclose(results.max_functional_distance_km, results.max_distance_power_km, rel_tol=1e-4)):
        ax.axvline(
            results.max_functional_distance_km,
            linestyle="-.", linewidth=1.8, color="#44ffcc", alpha=0.85, zorder=5,
            label=f"L_max fonctionnelle = {results.max_functional_distance_km:.2f} km",
        )

    # ---- Point simulé ----
    color_dot = "#44ff88" if results.is_functional_selected else "#ff4444"
    glow_color = "#00cc44" if results.is_functional_selected else "#cc2222"

    ax.scatter([inputs.selected_length_km], [p_at_selected],
               s=280, color=glow_color, alpha=0.25, zorder=7)
    ax.scatter([inputs.selected_length_km], [p_at_selected],
               s=90, color=color_dot, zorder=8,
               edgecolors="white", linewidths=1.5,
               label=f"Point simulé : Pr = {p_at_selected:.2f} dBm")

    ax.axvline(inputs.selected_length_km, linestyle=":",
               linewidth=1.4, color=color_dot, alpha=0.50, zorder=4)

    ax.annotate(
        f" L={inputs.selected_length_km:.1f} km\n Pr={p_at_selected:.2f} dBm",
        xy=(inputs.selected_length_km, p_at_selected),
        xytext=(inputs.selected_length_km - plot_max * 0.15, p_at_selected + y_range * 0.10),
        fontsize=8.5, color=color_dot, fontweight='bold',
        arrowprops=dict(arrowstyle="->", color=color_dot, alpha=0.60, lw=1.2),
        zorder=9, alpha=0.95,
    )

    # ---- Axes et labels ----
    ax.set_xlabel("Longueur de la liaison L (km)", fontsize=11, labelpad=8)
    ax.set_ylabel("Puissance optique Pr (dBm)", fontsize=11, labelpad=8)
    ax.set_title(
        f"Profil de puissance — {inputs.fiber_type}  |  α = {inputs.alpha_db_km:.3f} dB/km  |  "
        f"L simulée = {inputs.selected_length_km:.2f} km  |  "
        f"L_max = {safe_display_distance(results.max_functional_distance_km)}",
        fontsize=11.5, fontweight="bold", pad=12, color="#c8e0f8",
    )
    ax.set_xlim(0, plot_max)
    ax.set_ylim(y_min, y_max)

    ax.grid(True, alpha=0.30, zorder=0, linewidth=0.8)
    ax.tick_params(axis='both', which='major', labelsize=9)

    leg = ax.legend(
        loc="best", fontsize=8.5, framealpha=0.75,
        fancybox=True, shadow=True,
        borderpad=0.8, labelspacing=0.55,
    )
    for line in leg.get_lines():
        line.set_linewidth(2.0)

    fig.tight_layout(pad=1.5)
    plt.rcdefaults()
    return fig


def build_export_table(inputs: OpticalLinkInputs, results: OpticalLinkResults) -> pd.DataFrame:
    rows = [
        ("État de la liaison", "Fonctionnelle" if results.is_functional_selected else "Non fonctionnelle", "recalcul automatique"),
        ("Puissance émise", f"{inputs.p_tx_dbm:.2f} dBm", f"{dbm_to_mw(inputs.p_tx_dbm):.4f} mW"),
        ("Longueur d'onde", f"{inputs.wavelength_nm:.2f} nm", ""),
        ("Largeur spectrale Δλ", f"{inputs.delta_lambda_nm:.4f} nm", ""),
        ("Type de fibre", inputs.fiber_type, ""),
        ("Ouverture numérique", f"{inputs.na:.3f}", ""),
        ("Indice du cœur n1", f"{inputs.n_core:.4f}", ""),
        ("Atténuation α", f"{inputs.alpha_db_km:.3f} dB/km", ""),
        ("Dispersion chromatique D", f"{inputs.chromatic_dispersion_ps_nm_km:.3f} ps/(nm·km)", ""),
        ("Dispersion modale", f"{inputs.modal_dispersion_ns_km:.6f} ns/km", ""),
        ("Dispersion totale utilisée", f"{results.dispersion_per_km_ns:.6f} ns/km", "chromatique + modale"),
        ("Pertes fixes totales", f"{results.fixed_losses_db:.2f} dB", "connecteurs + épissures + autres pertes"),
        ("Sensibilité du récepteur", f"{inputs.receiver_sensitivity_dbm:.2f} dBm", ""),
        ("Marge de sécurité", f"{inputs.margin_db:.2f} dB", ""),
        ("Seuil minimal requis", f"{results.required_power_dbm:.2f} dBm", "sensibilité + marge"),
        ("Distance testée", f"{inputs.selected_length_km:.3f} km", ""),
        ("Puissance reçue", f"{results.p_rx_selected_dbm:.2f} dBm", ""),
        ("Marge disponible", f"{results.margin_selected_db:.2f} dB", "Pr(L) - seuil minimal"),
        ("Élargissement temporel à L", f"{results.pulse_spreading_selected_ns:.6f} ns", ""),
        ("Débit cible", f"{inputs.target_bitrate_mbps:.3f} Mbit/s", ""),
        ("Débit maximal estimé", display_bitrate(results.max_bitrate_selected_mbps), ""),
        ("Distance maximale par puissance", safe_display_distance(results.max_distance_power_km), ""),
        ("Distance maximale par dispersion", safe_display_distance(results.max_distance_dispersion_km), ""),
        ("Distance maximale fonctionnelle", safe_display_distance(results.max_functional_distance_km), "min(puissance, dispersion)"),
        ("Facteur limitant", results.limiting_factor, ""),
    ]
    return pd.DataFrame(rows, columns=["Grandeur", "Valeur", "Commentaire"])


def main() -> None:
    st.set_page_config(page_title="Simulation liaison optique", page_icon="🔦", layout="wide")
    inject_css()
    st.title("Dashboard de simulation d'une liaison optique")
    st.markdown(
        "Ce dashboard simule une liaison optique à partir de l'émetteur, de la fibre et du récepteur. "
        "Il calcule automatiquement la décision fonctionnelle, le seuil minimal, le débit maximal, "
        "la distance maximale et le profil de puissance."
    )

    with st.sidebar:
        st.header("Paramètres de simulation")
        st.caption("Tous les résultats sont mis à jour automatiquement à chaque modification.")
        with st.expander("1. Émetteur optique", expanded=True):
            power_mode = st.radio("Unité de puissance émise", ["dBm", "mW"], horizontal=True)
            if power_mode == "dBm":
                p_tx_dbm = st.number_input("Puissance émise Ptx (dBm)", value=0.0, step=0.1, format="%.2f")
            else:
                p_tx_mw = st.number_input("Puissance émise Ptx (mW)", value=1.0, min_value=0.000001, step=0.1, format="%.6f")
                p_tx_dbm = mw_to_dbm(p_tx_mw)
                st.caption(f"Équivalent : {p_tx_dbm:.2f} dBm")
            wavelength_nm = st.number_input("Longueur d'onde λ (nm)", value=1550.0, min_value=300.0, step=1.0, format="%.2f")
            delta_lambda_nm = st.number_input("Largeur spectrale Δλ (nm)", value=0.10, min_value=0.0, step=0.001, format="%.4f")
        with st.expander("2. Fibre optique", expanded=True):
            fiber_type = st.selectbox("Type de fibre", list(FIBER_PRESETS.keys()))
            preset = FIBER_PRESETS[fiber_type]
            na = st.number_input("Ouverture numérique NA", value=float(preset["na"]), min_value=0.0, max_value=1.0, step=0.001, format="%.3f")
            n_core = st.number_input("Indice du cœur n1", value=float(preset["n_core"]), min_value=1.0, max_value=2.0, step=0.0005, format="%.4f")
            alpha_db_km = st.number_input("Perte linéique α (dB/km)", value=float(preset["alpha_db_km"]), min_value=0.0, step=0.01, format="%.3f")
            chromatic_dispersion_ps_nm_km = st.number_input("Dispersion chromatique D (ps/(nm·km))", value=float(preset["chromatic_dispersion_ps_nm_km"]), step=0.5, format="%.3f")
            modal_dispersion_ns_km = st.number_input("Dispersion modale (ns/km)", value=float(preset["modal_dispersion_ns_km"]), min_value=0.0, step=0.01, format="%.4f")
            use_na_formula = st.checkbox("Calculer dispersion modale via NA (saut d'indice)", value=("saut" in fiber_type.lower()))
        with st.expander("3. Pertes fixes", expanded=True):
            c1, c2 = st.columns(2)
            with c1:
                connector_loss_db_each = st.number_input("Perte/connecteur (dB)", value=0.50, min_value=0.0, step=0.01, format="%.2f")
            with c2:
                number_connectors = st.number_input("Nb connecteurs", value=2, min_value=0, step=1)
            c3, c4 = st.columns(2)
            with c3:
                splice_loss_db_each = st.number_input("Perte/épissure (dB)", value=0.10, min_value=0.0, step=0.01, format="%.2f")
            with c4:
                number_splices = st.number_input("Nb épissures", value=0, min_value=0, step=1)
            additional_loss_db = st.number_input("Autres pertes (dB)", value=0.00, min_value=0.0, step=0.01, format="%.2f")
        with st.expander("4. Récepteur et objectif", expanded=True):
            receiver_sensitivity_dbm = st.number_input("Sensibilité récepteur (dBm)", value=-28.0, step=0.1, format="%.2f")
            margin_db = st.number_input("Marge de sécurité (dB)", value=3.0, min_value=0.0, step=0.1, format="%.2f")
            target_bitrate_mbps = st.number_input("Débit cible (Mbit/s)", value=100.0, min_value=0.001, step=1.0, format="%.3f")
        with st.expander("5. Distance", expanded=True):
            selected_length_km = st.number_input("Distance à tester L (km)", value=10.0, min_value=0.0, step=0.1, format="%.3f")
            max_plot_length_km = selected_length_km

    inputs = OpticalLinkInputs(
        p_tx_dbm=float(p_tx_dbm), wavelength_nm=float(wavelength_nm), delta_lambda_nm=float(delta_lambda_nm),
        fiber_type=fiber_type, na=float(na), n_core=float(n_core), alpha_db_km=float(alpha_db_km),
        chromatic_dispersion_ps_nm_km=float(chromatic_dispersion_ps_nm_km), modal_dispersion_ns_km=float(modal_dispersion_ns_km),
        connector_loss_db_each=float(connector_loss_db_each), number_connectors=int(number_connectors),
        splice_loss_db_each=float(splice_loss_db_each), number_splices=int(number_splices),
        additional_loss_db=float(additional_loss_db),
        receiver_sensitivity_dbm=float(receiver_sensitivity_dbm), margin_db=float(margin_db),
        target_bitrate_mbps=float(target_bitrate_mbps), selected_length_km=float(selected_length_km),
        max_plot_length_km=float(max_plot_length_km),
    )
    results = run_simulation(inputs, use_na_formula)

    render_animated_schema(inputs, results)
    render_status(results, inputs)
    render_metrics(inputs, results)

    st.markdown("---")
    tab_curve, tab_results, tab_equations, tab_interpretation = st.tabs([
        "Courbe Pr=f(L)", "Résultats détaillés", "Équations", "Interprétation"
    ])

    with tab_curve:
        st.pyplot(make_power_plot(inputs, results), use_container_width=True)
        st.markdown(
            f"""<div class="summary-box">
<b>Résumé de la simulation</b><br><br>
Distance testée : <b>{inputs.selected_length_km:.3f} km</b> &nbsp;|&nbsp;
Puissance reçue : <b>{results.p_rx_selected_dbm:.2f} dBm</b> &nbsp;|&nbsp;
Seuil minimal : <b>{results.required_power_dbm:.2f} dBm</b><br>
Marge disponible : <b>{results.margin_selected_db:+.2f} dB</b> &nbsp;|&nbsp;
Débit cible : <b>{inputs.target_bitrate_mbps:.2f} Mbit/s</b> &nbsp;|&nbsp;
Débit max estimé : <b>{display_bitrate(results.max_bitrate_selected_mbps)}</b><br>
Distance max puissance : <b>{safe_display_distance(results.max_distance_power_km)}</b> &nbsp;|&nbsp;
Distance max dispersion : <b>{safe_display_distance(results.max_distance_dispersion_km)}</b> &nbsp;|&nbsp;
Distance max fonctionnelle : <b>{safe_display_distance(results.max_functional_distance_km)}</b><br>
Facteur limitant : <b>{results.limiting_factor}</b>
</div>""",
            unsafe_allow_html=True,
        )

    with tab_results:
        table = build_export_table(inputs, results)
        st.dataframe(table, use_container_width=True)
        csv = table.to_csv(index=False).encode("utf-8")
        st.download_button("Télécharger les résultats en CSV", data=csv, file_name="resultats_liaison_optique.csv", mime="text/csv")

    with tab_equations:
        st.markdown(r"""
### 1. Puissance en dBm
$$P(\text{dBm})=10\log_{10}(P(\text{mW}))$$

### 2. Atténuation linéique
$$P(L)_{\text{dBm}}=P(0)_{\text{dBm}}-\alpha \cdot L$$

### 3. Bilan de liaison avec pertes ponctuelles
$$A_{\text{fixes}}=N_c A_c + N_e A_e + A_{\text{autres}}$$
$$P_r(L)=P_e - \alpha L - A_{\text{fixes}}$$

### 4. Seuil minimal requis
$$P_{\min}=S_{rx}+M \qquad \text{condition : } P_r(L)\geq P_{\min}$$

### 5. Distance maximale par puissance
$$L_{\max,\text{power}}=\frac{P_e - A_{\text{fixes}} - S_{rx} - M}{\alpha}$$

### 6. Dispersion chromatique
$$t_{\text{chrom/km}}=|D|\,\Delta\lambda \quad [\text{ps/km} \to \text{ns/km}]$$

### 7. Dispersion modale (saut d'indice)
$$\Delta\simeq\frac{NA^2}{2n_1^2}, \qquad t_{\text{modal/km}}=\frac{n_1\,\Delta\cdot 1000}{c}$$

### 8. Dispersion totale et débit maximal
$$t_{\text{disp/km}}=\sqrt{t_{\text{chrom}}^2+t_{\text{modal}}^2}$$
$$R_{b,\max}(\text{Mbit/s})\approx\frac{700}{t_{\text{disp}}(\text{ns})}$$

### 9. Décision finale
$$P_r(L)\geq S_{rx}+M \quad \text{ET} \quad R_{b,\max}\geq R_{b,\text{cible}}$$
""")

    with tab_interpretation:
        if results.is_functional_selected:
            st.success("✅ La liaison est fonctionnelle : le budget de puissance est respecté et le débit maximal estimé dépasse le débit cible.")
        else:
            if results.p_rx_selected_dbm < results.required_power_dbm:
                st.error(f"❌ Puissance insuffisante : Pr = {results.p_rx_selected_dbm:.2f} dBm < seuil = {results.required_power_dbm:.2f} dBm")
            if results.max_bitrate_selected_mbps < inputs.target_bitrate_mbps:
                st.error(f"❌ Débit insuffisant : Rmax = {display_bitrate(results.max_bitrate_selected_mbps)} < cible = {inputs.target_bitrate_mbps:.2f} Mbit/s")
        st.info(
            f"Seuil minimal : **{results.required_power_dbm:.2f} dBm** | "
            f"Distance max fonctionnelle : **{safe_display_distance(results.max_functional_distance_km)}** | "
            f"Facteur limitant : **{results.limiting_factor}**"
        )


if __name__ == "__main__":
    main()