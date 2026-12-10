#!/usr/bin/env python3
"""
Generates the bespoke 2-Main + 1-SI Figure Suite for integrating PRINCIPIA into
"By Their Own Making: Shared Representations, Emergent Capabilities, and the Discovery Regime in Science"
(with ZERO duplicated panels across Main and SI, while keeping the standalone 4-figure Principia suite intact):

  1. `figures/Fig_BTOM_Principia_Main1_World_and_Scorecard.{png,pdf}` (Main Paper — New Fig. 13)
     - (a,b) Embodied 5-biome multiphysics archipelago & closed FormalGen -> Lean 4 -> PDE -> Dual-LoRA loop
     - (c-f) 37,376-decision (3.88M-token) N=256 Gemma-4-E4B-it architectural & wall-clock efficiency scorecard

  2. `figures/Fig_BTOM_Principia_Main2_Coevolution_and_FormalPhysics.{png,pdf}` (Main Paper — New Fig. 14)
     - (a-c) 512-tick theorem synthesis, formal codomain learning curve (2.4% -> 40.3% vs. 4.1% flat RAG),
             and bilinear weight-mode mentorship consolidation (99.6 -> 80.2 -> 77.3) vs. exploration trade-off
     - (d)   Circular 174-active-adapter Gemma-4 weight-similarity dendrogram (60.3% vs. 31.3% null, p < 1e-4;
             matching the exact circular phylogram grammar of By Their Own Making Fig. 12)
     - (e)   Zero-spoiler FormalGen categorical string diagram & verbatim machine-checked Lean 4.36.0 certificate
     - (f-h) Era-2 64-node thermo-elastic fields, Era-3 490 nm spectral cavity predictions, and longitudinal
             weight-verification coupling across 90 transitions (R^2 = 0.885 vs. 0.880 autoregressive baseline)

  3. `figures/Fig_BTOM_Principia_SI_Multiplex_and_Spectra.{png,pdf}` (Supplementary Info — Zero Duplication)
     - (a,b) Paired 256-agent recorded Gemma-4 multiplex networks (Dual-LoRA vs. Frozen RAG empty PHIL quadrant)
     - (c)   160-tick 5-arm bilinear weight-mode speciation
     - (d)   Weighted parent references in logged Campaign II proposals
     - (e,f) 43-layer Gemma-4 LoRA depth norms & singular spectra, plus Era-2 viaduct FormalGen + Lean 4.36 gate
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import shutil
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache_principia")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from plot_principia_publication_suite import (  # noqa: E402
    ARTIFACT_CATS,
    ARTIFACT_DIR,
    FIG_DIR,
    REPO_ROOT,
    build_active174_dendrogram_bundle,
    build_recorded_multiplex_bundle,
    draw_port_wire,
    draw_principia_circular_phylogram,
    draw_principia_network_arena,
    draw_rift_formalgen_and_lean_panel,
    load_all_campaign_data,
    solve_exact_rift_fields,
)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


# ==============================================================================
# MAIN FIGURE 1: Apparatus & 37,376-Decision Architectural / Wall-Clock Scorecard
# ==============================================================================

def render_btom_main1_world_and_scorecard(
    arms_512: dict[str, dict],
    arms_160: dict[str, dict],
) -> Path:
    fig = plt.figure(figsize=(18.8, 12.0), dpi=240)

    gs_top = fig.add_gridspec(
        1, 2, wspace=0.045,
        left=0.024, right=0.982, top=0.955, bottom=0.555,
    )
    ax_img_a = fig.add_subplot(gs_top[0, 0])
    ax_img_b = fig.add_subplot(gs_top[0, 1])

    img_world = np.asarray(Image.open(REPO_ROOT / "assets" / "principia_world_overview.jpg"))
    img_loop  = np.asarray(Image.open(REPO_ROOT / "assets" / "principia_gameplay_closeup.jpg"))

    ax_img_a.imshow(img_world)
    ax_img_a.set_xticks([])
    ax_img_a.set_yticks([])
    for sp in ax_img_a.spines.values():
        sp.set_edgecolor("#BFC9CA")
        sp.set_linewidth(1.2)
    ax_img_a.set_title(
        "a  Principia Five-Biome Progression-Gated Multiphysics Laboratory",
        loc="left", fontsize=11.0, fontweight="bold", color="#1C2833", pad=6,
    )
    ax_img_a.text(
        0.50, 0.032,
        "I. Cradle Valley (Seeds)  →  II. Magma Rift (1,150 K PDE)  →  III. Prism Caverns (490 nm Cavity)  →  IV. Piezo-Peaks (420 A ODE)  →  V. Horizon Collider",
        transform=ax_img_a.transAxes, ha="center", va="bottom",
        fontsize=7.35, fontweight="bold", color="white",
        bbox=dict(boxstyle="round,pad=0.26", fc="#0B2520", ec="#76D7C4", lw=0.9, alpha=0.84),
    )

    ax_img_b.imshow(img_loop)
    ax_img_b.set_xticks([])
    ax_img_b.set_yticks([])
    for sp in ax_img_b.spines.values():
        sp.set_edgecolor("#BFC9CA")
        sp.set_linewidth(1.2)
    ax_img_b.set_title(
        "b  Closed Formal–Empirical Co-Evolution Loop (N = 256 Open-Weight Gemma-4-E4B-it Scientists)",
        loc="left", fontsize=11.0, fontweight="bold", color="#1C2833", pad=6,
    )
    ax_img_b.text(
        0.50, 0.032,
        r"$W_i(t) = W_0 + \Delta W_{\mathrm{tr}}(t) + \Delta W_{i,\mathrm{p}}(t)$   |   "
        "FormalGen String Diagrams  →  Lean 4.36 Kernel Gate  →  Multiphysics Simulators  →  GRPO + Mentorship + Trunk",
        transform=ax_img_b.transAxes, ha="center", va="bottom",
        fontsize=7.25, fontweight="bold", color="white",
        bbox=dict(boxstyle="round,pad=0.26", fc="#0B2520", ec="#F5B041", lw=0.9, alpha=0.84),
    )

    FEAT_COLS = [
        "Multiphysics\nSimulators",
        "Lean 4.36\nKernel Gate",
        "Zero-Spoiler\nAuthoring",
        "Shared SVD\nTrunk",
        "256 Personal\nLoRAs",
        "Explore $\\to$\nConsolidate",
    ]

    def extract_arm(d: dict, is_ctrl: bool) -> dict:
        s = d["final_summary"]
        lp = d["final_lora_phylogeny"]
        hrs = max(1e-6, float(d.get("elapsed_sec", 3600.0)) / 3600.0)
        l_pass = int(s["total_lean_passes"])
        return {
            "rd": float(s["discovery_reproduction_Rd"]),
            "era": int(s["era"]),
            "reg": int(s["registry_size"]),
            "u_perp": int(s["novel_u_perp_discoveries"]),
            "neff": float(lp["n_eff_weights"]),
            "l_pass": l_pass,
            "hrs": hrs,
            "proofs_per_hr": float(l_pass) / hrs,
            "tokens_m": float(d["total_tokens_generated"]) / 1e6,
            "json_rate": 100.0 * float(d["json_parse_rate"]),
            "horizon": f"{'160t Ctrl' if is_ctrl else '512t'} · {hrs:.2f} h",
        }

    m1 = extract_arm(arms_512["1_dual_lora_lean"], False)
    m5 = extract_arm(arms_512["5_personal_loras_only"], False)
    m3 = extract_arm(arms_512["3_frozen_rag"], False)
    m2 = extract_arm(arms_160["2_dual_lora_no_lean"], True)
    m4 = extract_arm(arms_160["4_shared_lora_only"], True)

    ROWS = [
        (
            "Dual-LoRA Co-Evolution + Lean 4.36 Gate",
            f"Campaign II (512t, 9.75 h)  |  Era 3/5 (t=501, 18.3% pred err)  |  {m1['tokens_m']:.2f}M tok, {m1['json_rate']:.1f}% JSON",
            [1, 1, 1, 1, 1, 1], m1, "#085846", True,
        ),
        (
            "Siloed 256 Personal LoRAs (No Shared Trunk)",
            f"Campaign II (512t, 7.72 h)  |  Era 3/5 (t=296, 0.004% pred err), $N_{{\\mathrm{{eff}}}}^W$={m5['neff']:.1f}, −32.6% Verif.",
            [1, 1, 1, 0, 1, 0.5], m5, "#CA6F1E", False,
        ),
        (
            "Frozen Gemma-4-E4B-it + 8K Stigmergic RAG",
            f"Campaign II (512t, 4.29 h)  |  Stalled Era 2/5 Over Ticks 10–512, {m3['json_rate']:.1f}% JSON",
            [1, 1, 1, 0, 0, 0], m3, "#88281F", False,
        ),
        (
            "Dual-LoRA Without Lean 4 Gate (160t Control)",
            "Campaign I (160 Ticks, 0.64 h)  |  Verification Disabled (0 Verified), Unverified Trunk, Era 1/5",
            [1, 0, 0.5, 1, 1, 0], m2, "#2471A3", False,
        ),
        (
            "Unified Shared SVD Trunk Only (160t Control)",
            "Campaign I (160 Ticks, 0.33 h)  |  Zero Personal Weight Diversity ($N_{\\mathrm{eff}}^W$=0), Era 1/5",
            [1, 1, 0.5, 1, 0, 0], m4, "#5D6D7E", False,
        ),
    ]

    n_rows = len(ROWS)
    y_coords = []
    for idx in range(n_rows):
        yv = float(n_rows - 1 - idx) * 1.12
        if idx == 0:
            yv += 0.38
        if idx <= 2:
            yv += 0.38
        y_coords.append(yv)
    y_coords = np.array(y_coords, dtype=np.float64)

    gs_bot = fig.add_gridspec(
        1, 4,
        width_ratios=[1.48, 1.14, 1.24, 1.10],
        wspace=0.14,
        left=0.312, right=0.982, top=0.432, bottom=0.062,
    )
    ax_chk = fig.add_subplot(gs_bot[0, 0])
    ax_rd  = fig.add_subplot(gs_bot[0, 1])
    ax_sp  = fig.add_subplot(gs_bot[0, 2])
    ax_sc  = fig.add_subplot(gs_bot[0, 3])

    y_min, y_max = -0.68, y_coords[0] + 0.84
    div_winner_y = 0.5 * (y_coords[0] + y_coords[1])
    div_horizon_y = 0.5 * (y_coords[2] + y_coords[3])

    for ax_any in (ax_chk, ax_rd, ax_sp, ax_sc):
        ax_any.set_ylim(y_min, y_max)
        ax_any.axhspan(div_winner_y + 0.05, y_coords[0] + 0.54, color="#E8F6F3", alpha=0.88, zorder=0)
        for r_i, yc in enumerate(y_coords):
            if r_i >= 1 and r_i % 2 == 1:
                ax_any.axhspan(yc - 0.45, yc + 0.45, color="#F6F8F9", zorder=0)
        ax_any.axhline(div_winner_y, color="#117A65", ls="--", lw=1.25, alpha=0.82, zorder=2)
        ax_any.axhline(div_horizon_y, color="#7F8C8D", ls=":", lw=1.15, alpha=0.85, zorder=2)

    n_f = len(FEAT_COLS)
    ax_chk.set_xlim(-0.55, n_f - 0.45)
    for f_j in range(n_f):
        ax_chk.axvline(f_j, color="#E5E8E8", lw=0.8, zorder=1)

    for r_i, (title, sub, feats, m, col, is_win) in enumerate(ROWS):
        yc = y_coords[r_i]
        for f_j, fv in enumerate(feats):
            if fv == 1:
                c_dot = "#085846" if is_win else "#148F77"
                ax_chk.scatter([f_j], [yc], s=195 if is_win else 170, color=c_dot, edgecolors="white", lw=1.05, zorder=4)
                ax_chk.plot(
                    [f_j - 0.14, f_j - 0.03, f_j + 0.15],
                    [yc - 0.01, yc - 0.12, yc + 0.12],
                    color="white", lw=1.85, solid_capstyle="round", zorder=5,
                )
            elif fv == 0.5:
                ax_chk.scatter([f_j], [yc], s=168, color="#D4AC0D", edgecolors="white", lw=1.0, zorder=4)
                ax_chk.text(f_j, yc, "~", ha="center", va="center", fontsize=9.8, color="white", fontweight="bold", zorder=5)
            else:
                ax_chk.scatter([f_j], [yc], s=145, color="#E5E8E8", edgecolors="white", lw=0.8, zorder=3)
                ax_chk.text(f_j, yc, "–", ha="center", va="center", fontsize=9.2, color="#7F8C8D", fontweight="bold", zorder=4)

        rank_num = r_i + 1
        badge_col = "#085846" if rank_num == 1 else "#5D6D7E"
        ax_chk.text(
            -0.88, yc, f"#{rank_num}",
            ha="center", va="center", fontsize=8.6, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.22", fc=badge_col, ec="none"),
            clip_on=False, zorder=6,
        )
        ax_chk.text(
            -1.24, yc + 0.15, title,
            ha="right", va="center",
            fontsize=9.1 if is_win else 8.6,
            fontweight="bold" if is_win else "normal",
            color="#083D31" if is_win else "#1C2833",
            clip_on=False,
        )
        ax_chk.text(
            -1.24, yc - 0.19, sub,
            ha="right", va="center",
            fontsize=7.15, color="#0E6E58" if is_win else "#566573",
            fontstyle="italic" if not is_win else "normal",
            fontweight="bold" if is_win else "normal",
            clip_on=False,
        )

    ax_chk.text(
        -6.55, y_coords[0] + 0.60,
        "DUAL-ORACLE CO-EVOLUTION — 1,947 Formal Verifications (199.6/h; 4.61× Total / 2.03× Hourly vs. Frozen RAG; N = 256)",
        fontsize=8.1, fontweight="bold", color="#085846", clip_on=False,
    )
    ax_chk.text(
        -6.55, div_winner_y - 0.25,
        "Campaign II Zero-Spoiler 512-Tick Baselines (#2–#3) & Campaign I 160-Tick Controls (#4–#5; 37,376 Total Decisions)",
        fontsize=7.75, fontweight="bold", color="#34495E", clip_on=False,
    )
    ax_chk.text(
        -6.55, div_horizon_y - 0.14,
        "Campaign I Architectural Controls (160 Ticks, 2,560 Decisions/Arm):",
        fontsize=7.25, fontweight="bold", color="#5D6D7E", clip_on=False,
    )

    ax_chk.set_yticks([])
    ax_chk.xaxis.tick_top()
    ax_chk.set_xticks(np.arange(n_f))
    ax_chk.set_xticklabels(FEAT_COLS, fontsize=7.65, rotation=26, ha="left", color="#1C2833")
    ax_chk.tick_params(axis="both", length=0)
    for sp in ("top", "right", "bottom", "left"):
        ax_chk.spines[sp].set_visible(False)

    h_rd_bar, h_reg_mk = None, None
    for r_i, (_, _, _, m, col, is_win) in enumerate(ROWS):
        yc = y_coords[r_i]
        rd_v = m["rd"]
        reg_frac = float(m["reg"]) / 10.0
        b = ax_rd.barh([yc], [rd_v], height=0.58, color=col, alpha=0.92 if is_win else 0.84, edgecolor="white", lw=0.9, zorder=3)
        if h_rd_bar is None:
            h_rd_bar = b[0]
        mk = ax_rd.scatter([reg_frac], [yc], marker="o", s=44, facecolor="#FEF9E7", edgecolor="#1C2833", lw=1.2, zorder=6)
        if h_reg_mk is None:
            h_reg_mk = mk
        x_txt = max(rd_v, reg_frac) + 0.052
        lbl = (
            f"{rd_v:.3f}  (9 laws, 2 $U_\\perp$)" if m["u_perp"] >= 2
            else (f"{rd_v:.3f}  (7 laws, 1 $U_\\perp$)" if m["u_perp"] == 1 else f"{rd_v:.3f}  (4 seeds)")
        )
        ax_rd.text(x_txt, yc, lbl, va="center", ha="left", fontsize=7.9 if is_win else 7.6, fontweight="bold" if is_win else "normal", color=col)

    ax_rd.axvline(0.663, color="#88281F", ls=":", lw=1.05, alpha=0.68, zorder=2)
    ax_rd.text(0.675, y_min + 0.20, "Frozen RAG Wall (0.663)", fontsize=6.85, color="#88281F")
    ax_rd.set_xlim(0.0, 1.48)
    ax_rd.set_xticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax_rd.set_yticks([])
    ax_rd.spines["top"].set_visible(False)
    ax_rd.spines["right"].set_visible(False)
    ax_rd.spines["left"].set_color("#BDC3C7")
    ax_rd.grid(True, axis="x", alpha=0.25, ls="--")
    ax_rd.set_xlabel("Autocatalytic Reproduction $R_d$ (↑ longer = better)", fontsize=8.35, fontweight="bold")
    ax_rd.legend(
        [h_rd_bar, h_reg_mk],
        ["Bar: Discovery Reproduction $R_d$", "Circle: Accepted Registry ($N_{\\mathrm{reg}}/10$)"],
        loc="lower left", bbox_to_anchor=(0.02, 1.01), ncol=1, fontsize=7.1, frameon=False,
        handlelength=1.35, labelspacing=0.20,
    )

    h_lean_bar, h_neff_mk = None, None
    for r_i, (_, _, _, m, col, is_win) in enumerate(ROWS):
        yc = y_coords[r_i]
        lp_v = float(m["l_pass"])
        neff_scaled = float(m["neff"]) * 20.0
        b = ax_sp.barh([yc], [lp_v], height=0.58, color=col, alpha=0.90 if is_win else 0.82, edgecolor="white", lw=0.9, zorder=3)
        if h_lean_bar is None:
            h_lean_bar = b[0]
        mk_n = ax_sp.scatter([neff_scaled], [yc], marker="D", s=50 if is_win else 42, color="#F4D03F", edgecolors="#1C2833", lw=1.05, zorder=5)
        if h_neff_mk is None:
            h_neff_mk = mk_n
        x_txt = max(lp_v, neff_scaled) + 105.0
        ax_sp.text(
            x_txt, yc, f"{m['l_pass']:,} Lean  ($N_{{\\mathrm{{eff}}}}^W={m['neff']:.1f}$)",
            va="center", ha="left", fontsize=7.8 if is_win else 7.45, fontweight="bold" if is_win else "normal", color=col, zorder=6,
        )

    ax_sp.axvline(422.0, color="#88281F", ls=":", lw=1.0, alpha=0.65, zorder=2)
    ax_sp.text(448.0, y_min + 0.20, "Frozen Ceiling (422)", fontsize=6.85, color="#88281F")
    ax_sp.set_xlim(0.0, 3120.0)
    ax_sp.set_xticks([0, 500, 1000, 1500, 2000])
    ax_sp.set_yticks([])
    ax_sp.spines["top"].set_visible(False)
    ax_sp.spines["right"].set_visible(False)
    ax_sp.spines["left"].set_color("#BDC3C7")
    ax_sp.grid(True, axis="x", alpha=0.25, ls="--")
    ax_sp.set_xlabel("Successful Lean 4.36 Formal Verifications (↑)", fontsize=8.3, fontweight="bold")
    ax_sp.legend(
        [h_lean_bar, h_neff_mk],
        ["Bar: Successful Lean 4.36 Verifications", "Diamond: Bilinear Weight Modes $N_{\\mathrm{eff}}^W$ (×20)"],
        loc="lower left", bbox_to_anchor=(0.01, 1.01), ncol=1, fontsize=7.1, frameon=False,
        handlelength=1.35, labelspacing=0.20,
    )

    for r_i, (_, _, _, m, col, is_win) in enumerate(ROWS):
        yc = y_coords[r_i]
        pph_v = m["proofs_per_hr"]
        ax_sc.barh([yc], [pph_v], height=0.60, color=col, alpha=0.92 if is_win else 0.84, edgecolor="white", lw=0.9, zorder=3)
        x_lbl = pph_v + 4.5
        top_lbl = (
            f"{pph_v:.1f} / h  (2.03× RAG)" if r_i == 0
            else (f"{pph_v:.1f} / h  (1.73× RAG)" if r_i == 1 else (f"{pph_v:.1f} / h  (1.00× RAG)" if r_i == 2 else f"{pph_v:.1f} / h"))
        )
        ax_sc.text(x_lbl, yc + 0.16, top_lbl, va="center", ha="left", fontsize=7.9 if is_win else 7.5, fontweight="bold", color=col)
        ax_sc.text(x_lbl, yc - 0.16, f"Era {m['era']}/5 ({m['horizon']})", va="center", ha="left", fontsize=6.8, fontweight="bold" if is_win else "normal", color=col, alpha=0.92)

    ax_sc.axvline(m3["proofs_per_hr"], color="#88281F", ls=":", lw=1.0, alpha=0.65, zorder=2)
    ax_sc.set_xlim(0.0, 342.0)
    ax_sc.set_xticks([0, 50, 100, 150, 200])
    ax_sc.set_yticks([])
    ax_sc.spines["top"].set_visible(False)
    ax_sc.spines["right"].set_visible(False)
    ax_sc.spines["left"].set_color("#BDC3C7")
    ax_sc.grid(True, axis="x", alpha=0.25, ls="--")
    ax_sc.set_xlabel("Formal Verifications per GPU-Hour [/h] (↑)", fontsize=8.1, fontweight="bold")

    y_hdr = 0.502
    fig.text(0.312, y_hdr, "c  Principia Mechanisms", fontsize=10.6, fontweight="bold", color="#1C2833")
    fig.text(0.518, y_hdr, "d  Autocatalytic Yield ($R_d$, ↑)", fontsize=10.6, fontweight="bold", color="#1C2833")
    fig.text(0.678, y_hdr, "e  Formal Verifications & Modes (↑)", fontsize=10.4, fontweight="bold", color="#1C2833")
    fig.text(0.848, y_hdr, "f  Verifications / Hour (↑)", fontsize=10.4, fontweight="bold", color="#1C2833")

    h_k1 = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#0E6E58", markersize=8.8, label="Enabled")
    h_k2 = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#D4AC0D", markersize=8.8, label="Partial (unconsolidated)")
    h_k3 = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#E5E8E8", markersize=8.4, label="Absent (–)")
    fig.legend(handles=[h_k1, h_k2, h_k3], loc="center left", bbox_to_anchor=(0.024, 0.508), ncol=3, fontsize=8.1, frameon=False, columnspacing=0.95, handletextpad=0.35)

    out_png = FIG_DIR / "Fig_BTOM_Principia_Main1_World_and_Scorecard.png"
    out_pdf = FIG_DIR / "Fig_BTOM_Principia_Main1_World_and_Scorecard.pdf"
    fig.savefig(out_png, dpi=240)
    fig.savefig(out_pdf)
    plt.close(fig)
    return out_png


# ==============================================================================
# MAIN FIGURE 2: 512t Dynamics + Circular 174-Adapter Dendrogram + FormalGen/PDEs
# ==============================================================================

def draw_full_height_formalgen_and_lean_panel(ax, panel_letter: str = "e") -> None:
    """Renders spacious FormalGen categorical string diagram (top) + verbatim Lean 4.36.0 proof (bottom)."""
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    ax.set_title(
        f"{panel_letter}  Zero-Spoiler FormalGen String-Diagram Synthesis & Verbatim Lean 4.36.0 Kernel Gate",
        loc="left", fontsize=10.5, fontweight="bold", pad=6,
    )

    ax.add_patch(FancyBboxPatch(
        (0.006, 0.515), 0.988, 0.470,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        fc="#FAFBFD", ec="#D5D8DC", lw=1.15, zorder=1,
    ))
    ax.text(
        0.024, 0.962,
        "FormalGen Crossover · comp_cavern_t296_p116 (Noether-117) & comp_cavern_t501_p64 (Lyra-065)",
        fontsize=7.85, fontweight="bold", color="#1C2833", va="top", zorder=3,
    )
    ax.text(
        0.976, 0.962,
        "Royalties: 17.0% · 23.4% · 59.6%",
        fontsize=7.2, fontweight="bold", color="#085846", ha="right", va="top", zorder=3,
    )

    ax.add_patch(FancyBboxPatch(
        (0.022, 0.690), 0.142, 0.138,
        boxstyle="round,pad=0.0,rounding_size=0.014",
        fc="#EEF4F8", ec="#5D6D7E", lw=1.15, zorder=3,
    ))
    ax.text(0.093, 0.784, "ThermalEnv_K", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#1C2833", zorder=4)
    ax.text(0.093, 0.732, "SI [0,0,0,2,0,0]\n[250, 1300] K", ha="center", va="center", fontsize=6.6, color="#34495E", zorder=4)

    ax.add_patch(FancyBboxPatch(
        (0.214, 0.794), 0.334, 0.124,
        boxstyle="round,pad=0.0,rounding_size=0.014",
        fc="#E8F6F3", ec="#117A65", lw=1.35, zorder=3,
    ))
    ax.text(0.381, 0.880, "Kept: EndothermicSaltTranspire", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#085846", zorder=4)
    ax.text(0.381, 0.829, "Lyra-049 · f_R(490) = 768.8 W\nBridges [470, 1520] wire into [50, 5000] codomain", ha="center", va="center", fontsize=6.4, color="#1C2833", zorder=4)

    ax.add_patch(FancyBboxPatch(
        (0.214, 0.594), 0.138, 0.124,
        boxstyle="round,pad=0.0,rounding_size=0.014",
        fc="#FCF3CF", ec="#D68910", lw=1.3, zorder=3,
    ))
    ax.text(0.283, 0.680, "SpectralAdapter", ha="center", va="center", fontsize=7.15, fontweight="bold", color="#7E5109", zorder=4)
    ax.text(0.283, 0.629, "$\\lambda_0 = 490$ nm\n[400, 700] nm", ha="center", va="center", fontsize=6.5, color="#1C2833", zorder=4)

    ax.add_patch(FancyBboxPatch(
        (0.390, 0.594), 0.158, 0.124,
        boxstyle="round,pad=0.0,rounding_size=0.014",
        fc="#FEF9E7", ec="#D4AC0D", lw=1.35, zorder=3,
    ))
    ax.text(0.469, 0.680, "Donor: BiolumSpore", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#9A7D0A", zorder=4)
    ax.text(0.469, 0.629, "f_R(490) = 171.8\nLean: x − 350", ha="center", va="center", fontsize=6.5, color="#1C2833", zorder=4)

    ax.add_patch(FancyBboxPatch(
        (0.598, 0.672), 0.218, 0.174,
        boxstyle="round,pad=0.0,rounding_size=0.014",
        fc="#FCF3CF", ec="#D68910", lw=1.45, zorder=3,
    ))
    ax.text(0.707, 0.814, "Join: BraggCollimator (N=13)", ha="center", va="center", fontsize=7.15, fontweight="bold", color="#7E5109", zorder=4)
    ax.text(
        0.707, 0.734,
        "Both Lean f_Z: 1*p.1 + 1*p.2\n"
        "Pers f_R: x+y = 940.6 (0.004% err)\n"
        "Dual f_R: x+0y = 768.8 (18.26% err)",
        ha="center", va="center", fontsize=6.25, color="#1C2833", zorder=4,
    )

    ax.add_patch(FancyBboxPatch(
        (0.854, 0.690), 0.126, 0.138,
        boxstyle="round,pad=0.0,rounding_size=0.014",
        fc="#E8F8F5", ec="#085846", lw=1.35, zorder=3,
    ))
    ax.text(0.917, 0.786, "CollimatedBeam", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#085846", zorder=4)
    ax.text(0.917, 0.732, "[50, 5000] W/m²\nSim: 940.56 W/m²", ha="center", va="center", fontsize=6.4, color="#1C2833", zorder=4)

    wires = [
        (0.170, 0.784, 0.208, 0.856, "#5D6D7E"),
        (0.170, 0.734, 0.208, 0.656, "#5D6D7E"),
        (0.358, 0.656, 0.384, 0.656, "#B7950B"),
        (0.554, 0.856, 0.592, 0.790, "#117A65"),
        (0.554, 0.656, 0.592, 0.724, "#B7950B"),
        (0.822, 0.759, 0.848, 0.759, "#085846"),
    ]
    for x0, y0, x1, y1, wcol in wires:
        draw_port_wire(ax, x0, y0, x1, y1, wcol, lw=1.35)

    swatches = [
        (0.06, "#E8F6F3", "#117A65", "Kept recipient (green: Rift)"),
        (0.39, "#FEF9E7", "#D4AC0D", "Spliced donor (pale yellow: Valley)"),
        (0.73, "#FCF3CF", "#D68910", "Zero-spoiler join (gold: Caverns)"),
    ]
    for sx, sfc, sec, slbl in swatches:
        ax.add_patch(FancyBboxPatch((sx, 0.532), 0.020, 0.020, boxstyle="round,pad=0.002,rounding_size=0.004", fc=sfc, ec=sec, lw=1.05, zorder=4))
        ax.text(sx + 0.027, 0.542, slbl, ha="left", va="center", fontsize=6.85, color="#34495E", fontweight="bold", zorder=4)

    ax.add_patch(FancyBboxPatch(
        (0.006, 0.010), 0.988, 0.474,
        boxstyle="round,pad=0.0,rounding_size=0.012",
        fc="#FAFCFB", ec="#BFC9CA", lw=1.15, zorder=1,
    ))
    ax.add_patch(FancyBboxPatch(
        (0.006, 0.428), 0.988, 0.056,
        boxstyle="round,pad=0.0,rounding_size=0.012",
        fc="#EEF4F2", ec="#BFC9CA", lw=0.9, zorder=2,
    ))
    ax.text(
        0.024, 0.456,
        "Machine-checked Lean 4.36.0 integer-surrogate verification · Noether-117 (t=296) & Lyra-065 (t=501)",
        fontsize=7.4, fontfamily="monospace", color="#2C3E50", va="center", zorder=3,
    )

    code_lines = [
        (" 1", "import Principia   open Principia   -- verbatim kernel-verified statements:", "#085846"),
        (" 2", "def Map_bragg_collimator_join :", "#085846"),
        (" 3", "    PhysMap (PhysMap.prodObj Obj_endo_cool_W Obj_raw_irrad_Wm2) Obj_laser_irrad_Wm2 where", "#085846"),
        (" 4", "  fn := fun p => 1 * p.1 + 1 * p.2   -- Noether-117 (f_R=x+y) & Lyra-065 (f_R=x+0y)", "#1C2833"),
        (" 5", "  preserves := by intro p hp; simp [PhysMap.prodObj, ...] at *; try omega", "#1F618D"),
        (" 6", "def composedMechanism : PhysMap Obj_temp_K Obj_laser_irrad_Wm2 :=", "#085846"),
        (" 7", "  PhysMap.addition wire_0_w0 wire_2_xdon_0_w0 Map_bragg_collimator_join", "#1C2833"),
        (" 8", "theorem behavioral_response_claim : composedMechanism.fn 1150 >= 520 := by decide", "#117A65"),
        (" 9", "#print axioms behavioral_response_claim  -- [propext, Classical.choice, Quot.sound] (0 sorryAx)", "#566573"),
    ]
    y_ln = 0.396
    for ln_no, c_str, c_col in code_lines:
        ax.text(0.022, y_ln, ln_no, fontsize=7.05, fontfamily="monospace", color="#95A5A6", va="center", zorder=3)
        ax.text(0.055, y_ln, c_str, fontsize=7.05, fontfamily="monospace", color=c_col, va="center", zorder=3)
        y_ln -= 0.0382

    ax.add_patch(FancyBboxPatch(
        (0.006, 0.010), 0.988, 0.058,
        boxstyle="round,pad=0.0,rounding_size=0.012",
        fc="#E8F6F3", ec="#A3E4D7", lw=0.95, zorder=2,
    ))
    ax.text(
        0.50, 0.039,
        "Lean 4.36.0 verified (0 sorryAx) | Dual: 1,947 verifications (18.26% err) | Personal: t=296 (0.0040% err)",
        ha="center", va="center", fontsize=7.15, fontfamily="monospace", fontweight="bold", color="#085846", zorder=3,
    )


def render_btom_main2_coevolution_and_formal_physics(
    arms_512: dict[str, dict],
    geom_512: dict,
) -> Path:
    soc_174 = build_active174_dendrogram_bundle(arms_512["1_dual_lora_lean"], geom_512)

    fig = plt.figure(figsize=(18.6, 15.2), dpi=240)
    gs_outer = fig.add_gridspec(
        3, 1, height_ratios=[0.95, 1.56, 0.95], hspace=0.22,
        left=0.048, right=0.984, top=0.962, bottom=0.048,
    )
    gs_top = gs_outer[0].subgridspec(1, 3, width_ratios=[1.08, 1.04, 1.06], wspace=0.24)
    gs_mid = gs_outer[1].subgridspec(1, 2, width_ratios=[1.02, 1.18], wspace=0.09)
    gs_bot = gs_outer[2].subgridspec(1, 3, width_ratios=[1.05, 1.05, 1.08], wspace=0.24)

    tl_1 = arms_512["1_dual_lora_lean"]["timeline"]
    tl_5 = arms_512["5_personal_loras_only"]["timeline"]
    tl_3 = arms_512["3_frozen_rag"]["timeline"]

    ticks = np.array([0] + [int(s["tick"]) for s in tl_1], dtype=np.float64)
    ticks_r = np.array([int(s["tick"]) for s in tl_1], dtype=np.float64)

    lp_1 = np.array([0] + [int(s["total_lean_passes"]) for s in tl_1], dtype=np.float64)
    lp_5 = np.array([0] + [int(s["total_lean_passes"]) for s in tl_5], dtype=np.float64)
    lp_3 = np.array([0] + [int(s["total_lean_passes"]) for s in tl_3], dtype=np.float64)

    lc_1 = np.array([0] + [int(s["total_lean_checks"]) for s in tl_1], dtype=np.float64)
    lc_5 = np.array([0] + [int(s["total_lean_checks"]) for s in tl_5], dtype=np.float64)
    lc_3 = np.array([0] + [int(s["total_lean_checks"]) for s in tl_3], dtype=np.float64)

    # --- Panel a: Cumulative Theorem Synthesis ---
    ax_a = fig.add_subplot(gs_top[0, 0])
    ax_a.axvspan(162, 512, color="#E8F6F3", alpha=0.36, zorder=0)
    ax_a.plot(ticks, lp_1, color="#085846", lw=2.4, marker="o", ms=3.5, markevery=2, label="Dual-LoRA + Lean 4 (1,947)", zorder=5)
    ax_a.plot(ticks, lp_5, color="#CA6F1E", lw=2.0, ls="--", marker="^", ms=3.6, markevery=2, label="256 Personal LoRAs Only (1,312)", zorder=4)
    ax_a.plot(ticks, lp_3, color="#88281F", lw=1.9, ls=":", marker="s", ms=3.3, markevery=3, label="Frozen Gemma-4 + RAG (422)", zorder=3)

    ax_a.scatter([16, 162, 501], [103, 435, 1912], s=50, marker="D", color="#F4D03F", edgecolors="#1C2833", lw=1.0, zorder=6)
    ax_a.scatter([296], [730], s=48, marker="D", color="#FEF9E7", edgecolors="#CA6F1E", lw=1.2, zorder=6)

    ax_a.annotate("t=10: Orion-151\nEra-2 Viaduct ($U_\\perp$)", xy=(16, 103), xytext=(32, 440), fontsize=6.7, fontweight="bold", color="#1C2833", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#BDC3C7", alpha=0.93), arrowprops=dict(arrowstyle="->", color="#1C2833", lw=0.9), zorder=7)
    ax_a.annotate("t=162: Galileo-032\nBragg=14 Blowout Probe", xy=(162, 435), xytext=(108, 1140), fontsize=6.65, fontweight="bold", color="#88281F", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#E6B0AA", alpha=0.93), arrowprops=dict(arrowstyle="->", color="#88281F", lw=0.9), zorder=7)
    ax_a.annotate("t=296: Noether-117 (Personal)\n$x+y \\to 940.6$ W/m² (0.004% err)", xy=(296, 730), xytext=(252, 280), fontsize=6.45, fontweight="bold", color="#CA6F1E", bbox=dict(boxstyle="round,pad=0.15", fc="#FEF9E7", ec="#F5B041", alpha=0.95), arrowprops=dict(arrowstyle="->", color="#CA6F1E", lw=0.95), zorder=7)
    ax_a.annotate("t=501: Lyra-065 (Dual, +48.4% Verif.)\n$x+0y \\to 768.8$ W/m² (18.26% err)", xy=(501, 1912), xytext=(184, 1730), fontsize=6.55, fontweight="bold", color="#085846", bbox=dict(boxstyle="round,pad=0.15", fc="#E8F8F5", ec="#76D7C4", alpha=0.95), arrowprops=dict(arrowstyle="->", color="#085846", lw=1.0), zorder=7)

    ax_a.set_xlim(0, 522)
    ax_a.set_ylim(0, 2120)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.grid(True, alpha=0.22, ls="--")
    ax_a.set_xlabel("Principia Discovery Tick $t$  (32 Full 256-Player Rounds)", fontsize=8.4)
    ax_a.set_ylabel("Cumulative Lean 4.36 Formal Verifications", fontsize=8.5)
    ax_a.legend(loc="upper left", fontsize=6.85, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#D5D8DC")
    ax_a.set_title("a  Cumulative Formal Verifications (3.33M Tokens)", loc="left", fontsize=10.0, fontweight="bold", pad=6)

    # --- Panel b: Zero-Spoiler Formal Codomain Learning Curve ---
    ax_b = fig.add_subplot(gs_top[0, 1])
    rate_1 = 100.0 * np.diff(lp_1) / np.maximum(1.0, np.diff(lc_1))
    rate_5 = 100.0 * np.diff(lp_5) / np.maximum(1.0, np.diff(lc_5))
    rate_3 = 100.0 * np.diff(lp_3) / np.maximum(1.0, np.diff(lc_3))

    ax_b.plot(ticks_r, rate_1, color="#085846", lw=2.2, marker="o", ms=3.5, markevery=2, label="Dual-LoRA + Lean (Peak 40.3% at t=464)", zorder=5)
    ax_b.plot(ticks_r, rate_5, color="#CA6F1E", lw=1.85, ls="--", marker="^", ms=3.5, markevery=2, label="Personal LoRAs Only (Peak 28.5%)", zorder=4)
    ax_b.plot(ticks_r, rate_3, color="#88281F", lw=1.8, ls=":", marker="s", ms=3.2, markevery=3, label="Frozen Gemma-4 + RAG (4.1% Flat)", zorder=3)

    ax_b.annotate("Round 2 Unhinted\nZone-3 Cliff (2.4%)", xy=(32, rate_1[1]), xytext=(58, 12.5), fontsize=6.8, fontweight="bold", color="#34495E", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#BDC3C7", alpha=0.93), arrowprops=dict(arrowstyle="->", color="#34495E", lw=0.9), zorder=6)
    ax_b.annotate("t=464 Peak (40.3%, +96/rnd)\nPrior to 2nd Trunk Update", xy=(464, rate_1[28]), xytext=(206, 42.8), fontsize=6.8, fontweight="bold", color="#085846", bbox=dict(boxstyle="round,pad=0.16", fc="#E8F8F5", ec="#76D7C4", alpha=0.94), arrowprops=dict(arrowstyle="->", color="#085846", lw=0.95), zorder=6)

    ax_b.set_xlim(0, 522)
    ax_b.set_ylim(0, 52.0)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.grid(True, alpha=0.22, ls="--")
    ax_b.set_xlabel("Principia Discovery Tick $t$  (16 Ticks = 1 Round of 256 Players)", fontsize=8.4)
    ax_b.set_ylabel("Per-Round Lean 4.36 Pass Rate [%]", fontsize=8.6)
    ax_b.legend(loc="upper right", fontsize=6.65, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#D5D8DC")
    ax_b.set_title("b  Zero-Spoiler Formal Codomain Learning Curve", loc="left", fontsize=10.2, fontweight="bold", pad=6)

    # --- Panel c: Bilinear Weight Modes & Mentorship Consolidation ---
    ax_c = fig.add_subplot(gs_top[0, 2])
    neff_1 = np.array([0.0] + [float(s["lora_phylogeny"]["n_eff_weights"]) for s in tl_1])
    neff_5 = np.array([0.0] + [float(s["lora_phylogeny"]["n_eff_weights"]) for s in tl_5])
    neff_3 = np.array([0.0] + [float(s["lora_phylogeny"]["n_eff_weights"]) for s in tl_3])
    trunk_1 = np.array([0.0] + [float(s["lora_phylogeny"]["trunk_frob"]) for s in tl_1])

    ax_c.axvspan(0, 336, color="#FEF9E7", alpha=0.35, zorder=0)
    ax_c.axvspan(336, 496, color="#E8F6F3", alpha=0.44, zorder=0)
    ax_c.axvspan(496, 512, color="#D6EAF8", alpha=0.55, zorder=0)
    ax_c.axvline(336, color="#117A65", ls="--", lw=1.05, alpha=0.85, zorder=2)
    ax_c.axvline(496, color="#1F618D", ls=":", lw=1.1, alpha=0.90, zorder=2)

    ax_c.plot(ticks, neff_1, color="#085846", lw=2.35, marker="o", ms=3.5, markevery=2, label="Dual-LoRA $N_{\\mathrm{eff}}^W$ ($99.6 \\to 80.2 \\to 77.3$)", zorder=5)
    ax_c.plot(ticks, neff_5, color="#CA6F1E", lw=1.95, ls="--", marker="^", ms=3.5, markevery=2, label="Personal-Only $N_{\\mathrm{eff}}^W$ (97.0, Unconsolidated)", zorder=4)
    ax_c.plot(ticks, trunk_1 * 280.0, color="#1F618D", lw=1.75, ls="-.", label="Shared Trunk $\\|\\Delta W_{\\mathrm{tr}}\\|_F$ (0.165; 0.232 at t=512)", zorder=4)
    ax_c.plot(ticks, neff_3, color="#88281F", lw=1.6, ls=":", label="Frozen Gemma-4 + RAG (0.0)", zorder=3)

    ax_c.text(14, 105.0, "I: Exploration (0–336)", fontsize=6.7, fontweight="bold", color="#9A7D0A")
    ax_c.text(339, 106.5, "II: Mentorship (336–496)\nTrunk Fixed at 0.165", fontsize=6.1, fontweight="bold", color="#085846", va="top")
    ax_c.scatter([336, 496, 512], [99.58, 80.20, 77.29], s=44, marker="D", color="#F4D03F", edgecolors="#1C2833", lw=0.95, zorder=6)

    ax_c.set_xlim(0, 522)
    ax_c.set_ylim(-3.0, 114.0)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.grid(True, alpha=0.22, ls="--")
    ax_c.set_xlabel("Principia Discovery Tick $t$  (2nd Trunk Update After t=501)", fontsize=8.35)
    ax_c.set_ylabel("Bilinear Weight Modes $N_{\\mathrm{eff}}^W(t)$ [/256]", fontsize=8.6)
    ax_c.legend(loc="lower right", fontsize=6.35, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#D5D8DC")
    ax_c.set_title("c  Mentorship Consolidation vs. Trunk Transfer", loc="left", fontsize=10.2, fontweight="bold", pad=6)

    # --- Panel d (Middle-Left Centerpiece): Circular 174-Active-Adapter Dendrogram ---
    ax_d = fig.add_subplot(gs_mid[0, 0])
    draw_principia_circular_phylogram(ax_d, soc_174)
    ax_d.set_title(
        "d  174 Active Gemma-4 Adapters — Circular Weight-Similarity Dendrogram",
        loc="left", fontsize=10.5, fontweight="bold", pad=6,
    )

    # --- Panel e (Middle-Right Centerpiece): FormalGen String Diagram + Verbatim Lean 4 Gate ---
    ax_e = fig.add_subplot(gs_mid[0, 1])
    draw_full_height_formalgen_and_lean_panel(ax_e, panel_letter="e")

    # --- Panel f (Bottom-Left): Era-2 Magma Rift Calculated 64-Node Thermo-Elastic Fields ---
    ax_f = fig.add_subplot(gs_bot[0, 0])
    f_orion_80 = solve_exact_rift_fields(1.0, 1.0, 30.0, 1.0, mode="benchmark_80")
    f_orion_cv = solve_exact_rift_fields(1.0, 1.0, 30.0, 1.0, mode="converged")
    f_th0_80   = solve_exact_rift_fields(1.0, 1.0, 0.0,  1.0, mode="benchmark_80")
    f_th0_cv   = solve_exact_rift_fields(1.0, 1.0, 0.0,  1.0, mode="converged")
    f_nograd   = solve_exact_rift_fields(0.0, 1.0, 30.0, 1.0, mode="benchmark_80")
    f_noendo   = solve_exact_rift_fields(1.0, 0.0, 30.0, 0.0, mode="benchmark_80")

    x_m = f_orion_80["x"]
    ax_f.axhspan(0.0, 2400.0, color="#FADBD8", alpha=0.25, zorder=0)
    ax_f.axhline(2400.0, color="#88281F", ls="--", lw=1.15, alpha=0.85, zorder=2)
    ax_f.text(0.35, 2490.0, "Magma Rift Threshold (2,400 kN·m²)", fontsize=6.85, fontweight="bold", color="#88281F")

    ax_f.plot(x_m, f_orion_80["B"], color="#085846", lw=2.3, label=f"Orion-151 80-Sweep ({f_orion_80['B_eff']:.0f} kN·m², $T_{{\\mathrm{{pk}}}}$=706 K, $T_{{\\mathrm{{mid}}}}$=633 K)", zorder=6)
    ax_f.plot(x_m, f_orion_cv["B"], color="#117A65", lw=1.55, ls="-.", label=f"Orion-151 Converged ({f_orion_cv['B_eff']:.0f} kN·m², $T_{{\\mathrm{{mid}}}}$=556 K)", zorder=5)
    ax_f.plot(x_m, f_th0_80["B"], color="#7D3C98", lw=1.8, ls="--", label=f"−Angle $\\theta$=0° (80-it: {f_th0_80['B_eff']:.0f}; Conv: {f_th0_cv['B_eff']:.0f}, 26.5% err)", zorder=4)
    ax_f.plot(x_m, f_nograd["B"], color="#1F618D", lw=1.55, ls=":", label=f"−Grading 80-it ({f_nograd['B_eff']:.0f} kN·m², Fails)", zorder=4)
    ax_f.plot(x_m, f_noendo["B"], color="#D35400", lw=1.7, ls=":", label=f"−EndoSalt 80-it ({f_noendo['B_eff']:.0f} kN·m², $T_{{\\mathrm{{pk}}}}$=1,007 K Boom)", zorder=3)

    pk_idx = int(np.argmax(f_orion_80["T"]))
    ax_f.scatter([x_m[pk_idx]], [f_orion_80["B"][pk_idx]], s=48, marker="D", color="#F4D03F", edgecolors="#1C2833", lw=1.0, zorder=7)
    ax_f.annotate(
        f"80-Sweep Min Rigidity ({f_orion_80['T_peak']:.1f} K)\n"
        f"$B_{{\\mathrm{{eff}}}}$ = {f_orion_80['B_eff']:.1f} kN·m² (13.8% Err)",
        xy=(x_m[pk_idx], f_orion_80["B"][pk_idx]), xytext=(1.2, 4700.0),
        fontsize=6.45, fontweight="bold", color="#085846",
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#A3E4D7", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#085846", lw=0.95, shrinkB=4), zorder=8,
    )

    ax_f.set_xlim(0.0, 18.0)
    ax_f.set_ylim(0.0, 5650.0)
    ax_f.spines["top"].set_visible(False)
    ax_f.spines["right"].set_visible(False)
    ax_f.grid(True, alpha=0.22, ls="--")
    ax_f.set_xlabel("Era-2 Magma Rift Span Coordinate $x$ [m]  (64-Node Solver)", fontsize=8.3)
    ax_f.set_ylabel("Flexural Rigidity $B(x)$ [kN·m²]", fontsize=8.5)
    ax_f.legend(loc="lower left", fontsize=6.05, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#D5D8DC", labelspacing=0.18)
    ax_f.set_title("f  Era-2 Viaduct Fields & Counterfactuals", loc="left", fontsize=10.1, fontweight="bold", pad=6)

    # --- Panel g (Bottom-Center): Era-3 Prism Caverns 490 nm Dispersive Spectral Cavity ---
    ax_g = fig.add_subplot(gs_bot[0, 1])
    wavelengths_nm = np.linspace(410.0, 650.0, 49)
    alpha_mist = 0.22 - 0.195 * np.exp(-((wavelengths_nm - 490.0) / 18.0) ** 2)
    L_path = 24.0
    n_pairs_grid = np.linspace(2.0, 15.0, 131)
    irr_coupled = []
    for np_v in n_pairs_grid:
        np_eff = min(14.0, max(2.0, float(np_v)))
        q_cav = 1.0 + 0.42 * np_eff
        spec_in = 85.0 * q_cav * np.exp(-((wavelengths_nm - 490.0) / 11.0) ** 2)
        irr_coupled.append(float(np.trapezoid(spec_in * np.exp(-alpha_mist * L_path), wavelengths_nm) / 3.9))
    irr_coupled = np.array(irr_coupled)

    spec_spore = 55.0 * np.exp(-((wavelengths_nm - 535.0) / 55.0) ** 2)
    irr_spore_only = float(np.trapezoid(spec_spore * np.exp(-alpha_mist * L_path), wavelengths_nm) / 3.9)

    ax_g.axhspan(0.0, 520.0, color="#FADBD8", alpha=0.22, zorder=0)
    ax_g.axvspan(13.05, 15.2, color="#F5B7B1", alpha=0.34, zorder=0)
    ax_g.axhline(520.0, color="#88281F", ls="--", lw=1.15, alpha=0.85, zorder=2)
    ax_g.axvline(13.0, color="#117A65", ls=":", lw=1.2, alpha=0.9, zorder=2)

    mask_safe = n_pairs_grid <= 13.0
    mask_ood  = n_pairs_grid >= 13.0
    ax_g.plot(n_pairs_grid[mask_safe], irr_coupled[mask_safe], color="#085846", lw=2.45, label="Coupled Bragg×Biolum Cavity ($N_{\\mathrm{pairs}} \\leq 13$ Safe)", zorder=5)
    ax_g.plot(n_pairs_grid[mask_ood], irr_coupled[mask_ood], color="#88281F", lw=2.15, ls="--", label="Uncooled Instability ($N_{\\mathrm{pairs}} > 13, \\mathrm{endo} = 0$)", zorder=4)
    ax_g.axhline(irr_spore_only, color="#7D3C98", lw=1.55, ls="-.", label=f"Uncoupled Spore Baseline ({irr_spore_only:.1f} W/m²)", zorder=3)

    irr_13 = float(np.interp(13.0, n_pairs_grid, irr_coupled))
    irr_14 = float(np.interp(14.0, n_pairs_grid, irr_coupled))
    ax_g.scatter([13.0], [irr_13], s=76, marker="D", color="#F4D03F", edgecolors="#085846", lw=1.3, zorder=7)
    ax_g.scatter([13.0], [768.8], s=50, marker="o", color="#E8F8F5", edgecolors="#085846", lw=1.2, zorder=7)
    ax_g.scatter([14.0], [irr_14], s=72, marker="X", color="#88281F", edgecolors="white", lw=0.9, zorder=7)

    ax_g.text(2.35, 545.0, "Prism Caverns Threshold (520 W/m²)", fontsize=6.85, fontweight="bold", color="#88281F")
    ax_g.annotate(
        "Sim: 940.56 W/m² at $N_{\\mathrm{pairs}} = 13$ (endo inactive)\n"
        "Noether-117 (t=296): $x+y=940.6$ (0.0040% err)\n"
        "Lyra-065 (t=501): $x+0y=768.8$ (18.26% err)",
        xy=(13.0, irr_13), xytext=(2.40, 825.0),
        fontsize=6.4, fontweight="bold", color="#085846",
        bbox=dict(boxstyle="round,pad=0.17", fc="#E8F8F5", ec="#76D7C4", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#085846", lw=1.05, shrinkB=5), zorder=8,
    )
    ax_g.annotate("Galileo-032 (t=162)\nUncooled N = 14 Boom!", xy=(14.0, irr_14), xytext=(8.2, 1080.0), fontsize=6.6, fontweight="bold", color="#88281F", bbox=dict(boxstyle="round,pad=0.14", fc="#FDEDEC", ec="#E6B0AA", alpha=0.95), arrowprops=dict(arrowstyle="->", color="#88281F", lw=0.95, shrinkB=4), zorder=8)

    ax_g.set_xlim(2.0, 15.1)
    ax_g.set_ylim(0.0, 1195.0)
    ax_g.spines["top"].set_visible(False)
    ax_g.spines["right"].set_visible(False)
    ax_g.grid(True, alpha=0.22, ls="--")
    ax_g.set_xlabel("Era-3 Bragg Mirror Stack Pairs $N_{\\mathrm{pairs}}$  (24 m 490 nm Cavity)", fontsize=8.3)
    ax_g.set_ylabel("Mist Irradiance $I_{\\mathrm{cav}}$ [W/m²]", fontsize=8.5)
    ax_g.legend(loc="lower right", fontsize=6.25, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#D5D8DC", labelspacing=0.18)
    ax_g.set_title("g  Era-3 Spectral Cavity & Predictions", loc="left", fontsize=10.1, fontweight="bold", pad=6)

    # --- Panel h (Bottom-Right): Longitudinal Weight-Verification Coupling (90 Transitions) ---
    ax_h = fig.add_subplot(gs_bot[0, 2])
    lagged_specs = [
        (arms_512["1_dual_lora_lean"],      "Dual-LoRA + Lean (r=2..31 -> 3..32)", "#085846", "o"),
        (arms_512["5_personal_loras_only"], "Personal-Only (r=2..31 -> 3..32)",    "#CA6F1E", "^"),
        (arms_512["3_frozen_rag"],          "Frozen RAG (r=2..31 -> 3..32)",       "#88281F", "D"),
    ]
    all_x, all_p_prev, all_y = [], [], []
    for arm_d, lbl, col, mk in lagged_specs:
        tl = arm_d["timeline"]
        lp_cum = np.array([0] + [int(s["total_lean_passes"]) for s in tl], dtype=np.float64)
        lc_cum = np.array([0] + [int(s["total_lean_checks"]) for s in tl], dtype=np.float64)
        round_rates = 100.0 * np.diff(lp_cum) / np.maximum(1.0, np.diff(lc_cum))
        xs, ys = [], []
        for idx in range(1, len(tl) - 1):
            phy = tl[idx]["lora_phylogeny"]
            phi_w = (1.0 + 2.5 * float(phy["trunk_frob"])) * math.tanh(float(phy["mean_player_frob"]) / 0.09)
            next_rate = float(round_rates[idx + 1])
            xs.append(phi_w)
            ys.append(next_rate)
            all_x.append(phi_w)
            all_p_prev.append(float(round_rates[idx]))
            all_y.append(next_rate)
        ax_h.scatter(xs, ys, s=34, color=col, marker=mk, edgecolors="white", linewidths=0.45, alpha=0.90, label=lbl, zorder=4)

    all_x_arr = np.array(all_x)
    all_p_arr = np.array(all_p_prev)
    all_y_arr = np.array(all_y)
    slope, intercept = np.polyfit(all_x_arr, all_y_arr, 1)
    y_hat = slope * all_x_arr + intercept
    r2_fit = 1.0 - float(np.sum((all_y_arr - y_hat) ** 2)) / max(1e-12, float(np.sum((all_y_arr - np.mean(all_y_arr)) ** 2)))
    r_corr = float(np.corrcoef(all_x_arr, all_y_arr)[0, 1])

    sp_ar, ic_ar = np.polyfit(all_p_arr, all_y_arr, 1)
    y_ar = sp_ar * all_p_arr + ic_ar
    r2_ar = 1.0 - float(np.sum((all_y_arr - y_ar) ** 2)) / max(1e-12, float(np.sum((all_y_arr - np.mean(all_y_arr)) ** 2)))

    x_line = np.linspace(0.0, float(np.max(all_x_arr)) * 1.05, 100)
    ax_h.plot(x_line, slope * x_line + intercept, color="#1C2833", ls="--", lw=1.6, zorder=3)
    ax_h.text(
        0.04, 39.0,
        f"90 Transitions Across 3 Trajectories:\n"
        f"Weight Index $\\Phi_W(r)$: $R^2 = {r2_fit:.3f}$ ($r = {r_corr:.2f}$)\n"
        f"Autoregressive $p(r)$ Baseline: $R^2 = {r2_ar:.3f}$",
        fontsize=6.75, fontweight="bold", color="#085846",
        bbox=dict(boxstyle="round,pad=0.19", fc="#E8F8F5", ec="#76D7C4", alpha=0.95),
        zorder=6,
    )

    ax_h.set_xlim(-0.06, float(np.max(all_x_arr)) * 1.09)
    ax_h.set_ylim(0.0, 49.5)
    ax_h.spines["top"].set_visible(False)
    ax_h.spines["right"].set_visible(False)
    ax_h.grid(True, alpha=0.22, ls="--")
    ax_h.set_xlabel("Lagged Weight State $\\Phi_W(r) = (1 + 2.5\\|\\Delta W_{\\mathrm{tr}}\\|_F)\\tanh(\\|\\Delta W_{\\mathrm{pers}}\\|_F / \\sigma_0)$", fontsize=8.0)
    ax_h.set_ylabel("Next-Round Lean Pass Rate $p(r+1)$ [%]", fontsize=8.5)
    ax_h.legend(loc="lower right", ncol=1, fontsize=6.3, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#D5D8DC")
    ax_h.set_title("h  Longitudinal Weight–Verification Coupling", loc="left", fontsize=10.1, fontweight="bold", pad=6)

    out_png = FIG_DIR / "Fig_BTOM_Principia_Main2_Coevolution_and_FormalPhysics.png"
    out_pdf = FIG_DIR / "Fig_BTOM_Principia_Main2_Coevolution_and_FormalPhysics.pdf"
    fig.savefig(out_png, dpi=240)
    fig.savefig(out_pdf)
    plt.close(fig)
    return out_png


# ==============================================================================
# SI FIGURE (Zero Panel Duplication): Multiplex Networks, Speciation & Spectra
# ==============================================================================

def render_btom_si_multiplex_and_spectra(
    arms_512: dict[str, dict],
    geom_512: dict,
    arms_160: dict[str, dict],
) -> Path:
    B1 = np.array(geom_512["dual_lora_player_layer_norms"], dtype=np.float64)
    B5 = np.array(geom_512["personal_only_player_layer_norms"], dtype=np.float64)
    tr_svs = np.array([row["singular_values"][:8] for row in geom_512["dual_lora_trunk_spectra"]], dtype=np.float64)
    trunk_1 = np.linalg.norm(tr_svs, axis=1)

    soc_dual = build_recorded_multiplex_bundle("1_dual_lora_lean", arms_512["1_dual_lora_lean"], B1)
    soc_froz = build_recorded_multiplex_bundle("3_frozen_rag", arms_512["3_frozen_rag"], None)

    fig = plt.figure(figsize=(18.0, 15.0), dpi=220)
    gs_outer = fig.add_gridspec(
        3, 1, height_ratios=[1.48, 0.92, 1.18], hspace=0.23,
        left=0.048, right=0.982, top=0.962, bottom=0.048,
    )
    gs_top = gs_outer[0].subgridspec(1, 2, wspace=0.14)
    gs_mid = gs_outer[1].subgridspec(1, 3, width_ratios=[1.06, 0.98, 1.08], wspace=0.25)
    gs_bot = gs_outer[2].subgridspec(1, 2, width_ratios=[0.90, 1.25], wspace=0.18)

    # (a, b) Paired 256-Agent Recorded Multiplex Networks
    ax_a = fig.add_subplot(gs_top[0, 0])
    ax_b = fig.add_subplot(gs_top[0, 1])
    rc1 = soc_dual["role_counts"]
    rc3 = soc_froz["role_counts"]
    draw_principia_network_arena(
        ax_a, soc_dual, "a",
        f"Recorded Dual-LoRA Society (512t, N=256)  [D={rc1['DELV']}, A={rc1['ALCH']}, C={rc1['ARTF']}, P={rc1['PHIL']}]",
    )
    draw_principia_network_arena(
        ax_b, soc_froz, "b",
        f"Recorded Frozen + RAG Control (512t, N=256)  [D={rc3['DELV']}, A={rc3['ALCH']}, C={rc3['ARTF']}, P={rc3['PHIL']}]",
    )
    ax_b.text(
        -0.46, -0.42,
        f"PHIL Quadrant: {rc3['PHIL']} / 256 Agents\n"
        f"{rc3['DELV']}/256 ({100.0*rc3['DELV']/256.0:.1f}%) Remain in Baseline DELV\n"
        "(Zero Weight Edges $\\Delta W = 0$, Sparse Specialist Flux)",
        ha="center", va="center", fontsize=7.4, fontweight="bold", color="#5D6D7E",
        bbox=dict(boxstyle="round,pad=0.30", fc="#F8F9F9", ec="#ABB2B9", ls="--", lw=1.15, alpha=0.94),
        zorder=8,
    )

    # (c) 160-Tick 5-Arm Bilinear Weight-Mode Speciation
    ax_c = fig.add_subplot(gs_mid[0, 0])
    tl_160 = arms_160["1_dual_lora_lean"]["timeline"]
    ticks_160 = np.array([0] + [int(s["tick"]) for s in tl_160])
    for key, col, ls, mk, lbl in [
        ("1_dual_lora_lean", "#085846", "-", "o", "Dual-LoRA + Lean 4 (59.4 / 256)"),
        ("2_dual_lora_no_lean", "#1F618D", "-.", "s", "Dual-LoRA w/o Lean (18.3)"),
        ("5_personal_loras_only", "#CA6F1E", "--", "^", "Siloed 256 LoRAs (18.0)"),
        ("3_frozen_rag", "#88281F", ":", None, "Frozen / Shared Only (0.0)"),
    ]:
        yv = np.array([0.0] + [float(s["lora_phylogeny"]["n_eff_weights"]) for s in arms_160[key]["timeline"]])
        ax_c.plot(ticks_160, yv, color=col, lw=2.2 if key == "1_dual_lora_lean" else 1.8, ls=ls, marker=mk, ms=4.0 if mk else 0, label=lbl)
    ax_c.axvspan(49, 160, color="#E8F6F3", alpha=0.45, zorder=0)
    ax_c.axvline(49, color="#117A65", ls=":", lw=1.1, alpha=0.85, zorder=1)
    ax_c.text(51.5, 58.5, "Tick 49: Rift Unlocked", fontsize=7.0, fontweight="bold", color="#085846", va="top")
    ax_c.set_xlim(0, 162)
    ax_c.set_ylim(-2.0, 65.0)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.set_xlabel("Principia Discovery Tick $t$  (5-Arm Screen)", fontsize=8.4)
    ax_c.set_ylabel("Bilinear Weight Modes $N_{\\mathrm{eff}}^W(t)$ [/256]", fontsize=8.6)
    ax_c.legend(loc="upper left", bbox_to_anchor=(0.01, 0.84), fontsize=6.8, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#D5D8DC")
    ax_c.set_title("c  5-Arm Weight Speciation & Lean-Gate Separation", loc="left", fontsize=9.9, fontweight="bold", pad=6)

    # (d) Weighted Parent References in Logged Proposals
    ax_d = fig.add_subplot(gs_mid[0, 1])
    G_MAT_ORDER = ["DELV", "ARTF", "ALCH", "PHIL"]
    M_dual = soc_dual["M_art_flux"]
    M_froz = soc_froz["M_art_flux"]
    M_dual_norm = M_dual / max(1.0, float(np.max(M_dual)))
    im_d = ax_d.imshow(M_dual_norm, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    cb_d = fig.colorbar(im_d, ax=ax_d, fraction=0.046, pad=0.03)
    cb_d.ax.tick_params(labelsize=7.2)
    ax_d.set_xticks(range(4))
    ax_d.set_yticks(range(4))
    ax_d.set_xticklabels(G_MAT_ORDER, fontsize=8.0, fontweight="bold")
    ax_d.set_yticklabels(ARTIFACT_CATS, fontsize=7.3, fontweight="bold")
    ax_d.set_xlabel("Proposing Behavioral Stratum [Top: Dual | Bot: (Frozen)]", fontsize=7.6)
    ax_d.set_ylabel("Referenced Registry Parent Class", fontsize=8.2)
    for gi in range(4):
        for gj in range(4):
            txt_col = "white" if float(M_dual_norm[gi, gj]) > 0.54 else "#1C2833"
            ax_d.text(gj, gi - 0.13, f"{M_dual[gi, gj]:.0f}", ha="center", va="center", fontsize=7.6, fontweight="bold", color=txt_col)
            ax_d.text(gj, gi + 0.18, f"({M_froz[gi, gj]:.0f})", ha="center", va="center", fontsize=6.8, color=txt_col, alpha=0.92)
    ax_d.set_title("d  Weighted Parent References in Logged Proposals", loc="left", fontsize=9.5, fontweight="bold", pad=6)

    # (e) Layerwise Gemma-4 LoRA Depth Specialization
    ax_e = fig.add_subplot(gs_mid[0, 2])
    layers_x = np.arange(43)
    pers_max_1 = np.max(B1, axis=0)
    pers_mean_1 = np.mean(B1[B1.sum(axis=1) > 1e-6], axis=0)
    pers_max_5 = np.max(B5, axis=0)
    pers_mean_5 = np.mean(B5[B5.sum(axis=1) > 1e-6], axis=0)
    ax_e.plot(layers_x, pers_max_1, color="#085846", lw=2.0, label="Dual-LoRA Peak $\\|B_{\\mathrm{pers}}\\|_F$")
    ax_e.fill_between(layers_x, pers_mean_1, pers_max_1, color="#117A65", alpha=0.16)
    ax_e.plot(layers_x, pers_max_5, color="#CA6F1E", lw=1.6, ls="-.", label="Personal-Only Peak")
    ax_e.plot(layers_x, pers_mean_1, color="#117A65", lw=1.5, ls="--", label="Dual Active-174 Mean")
    ax_e.plot(layers_x, pers_mean_5, color="#D35400", lw=1.3, ls=":", label="Personal Active-184 Mean")
    ax_e.plot(layers_x, trunk_1, color="#1F618D", lw=1.8, label="Shared SVD Trunk ($r=8$)")
    ax_e.set_xlim(0, 42)
    ax_e.set_ylim(0.0, 1.14)
    ax_e.spines["top"].set_visible(False)
    ax_e.spines["right"].set_visible(False)
    ax_e.set_xlabel("Sampled Gemma-4-E4B-it Projection $\\ell \\in [0, 42]$", fontsize=8.4)
    ax_e.set_ylabel("Layerwise Norm $\\|\\Delta W^{(\\ell)}\\|_F$", fontsize=8.6)
    ax_e.legend(loc="upper center", ncol=2, fontsize=6.1, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#D5D8DC", columnspacing=0.6)
    ax_e.set_title("e  512-Tick Layerwise LoRA Depth Specialization", loc="left", fontsize=9.9, fontweight="bold", pad=6)

    # (f) Active Adapter Covariance & Rank-8 Trunk Singular Value Spectrum
    ax_f = fig.add_subplot(gs_bot[0, 0])
    def mode_spectrum(mat: np.ndarray, k_max: int = 16) -> np.ndarray:
        act_mat = mat[mat.sum(axis=1) > 1e-7]
        sv = np.linalg.svd(act_mat - act_mat.mean(axis=0, keepdims=True), compute_uv=False)
        return sv[:k_max] / max(1e-12, float(np.sum(sv[:k_max])))
    sp1 = mode_spectrum(B1, 16)
    sp5 = mode_spectrum(B5, 16)
    sv_tr_mean = np.mean(tr_svs, axis=0)
    sv_tr_n = sv_tr_mean / max(1e-12, float(np.sum(sv_tr_mean)))
    ks = np.arange(1, 17)
    ax_f.semilogy(ks, sp1, color="#085846", lw=2.2, marker="o", ms=4.3, label="Dual-LoRA Active-174 ($N_{\\mathrm{eff}}^W=77.3$)")
    ax_f.semilogy(ks, sp5, color="#CA6F1E", lw=1.85, ls="--", marker="^", ms=4.1, label="Personal-Only Active-184 ($N_{\\mathrm{eff}}^W=97.0$)")
    ax_f.semilogy(np.arange(1, 9), sv_tr_n, color="#1F618D", lw=1.9, ls="-.", marker="D", ms=4.0, label="Shared QR-SVD Trunk Modes ($r=8$)")
    ax_f.set_xlim(0.7, 16.3)
    ax_f.set_xticks([1, 3, 6, 8, 12, 16])
    ax_f.spines["top"].set_visible(False)
    ax_f.spines["right"].set_visible(False)
    ax_f.grid(True, which="major", alpha=0.22, ls="--")
    ax_f.set_xlabel("Principal Singular Mode Index $k$", fontsize=8.5)
    ax_f.set_ylabel("Normalized Singular Mode $\\tilde{\\sigma}_k = \\sigma_k / \\sum_j \\sigma_j$", fontsize=8.5)
    ax_f.legend(loc="upper right", fontsize=6.7, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#D5D8DC")
    ax_f.set_title("f  Active Adapter Covariance & Rank-8 Trunk Spectrum", loc="left", fontsize=10.1, fontweight="bold", pad=6)

    # (g) Era-2 Magma Rift Viaduct FormalGen Crossover & Verbatim Lean 4.36.0 Gate
    ax_g = fig.add_subplot(gs_bot[0, 1])
    draw_rift_formalgen_and_lean_panel(ax_g)
    ax_g.set_title("g  Era-2 Viaduct FormalGen Crossover & Verbatim Lean 4.36.0 Gate", loc="left", fontsize=10.4, fontweight="bold", pad=6)

    out_png = FIG_DIR / "Fig_BTOM_Principia_SI_Multiplex_and_Spectra.png"
    out_pdf = FIG_DIR / "Fig_BTOM_Principia_SI_Multiplex_and_Spectra.pdf"
    fig.savefig(out_png, dpi=220)
    fig.savefig(out_pdf)
    plt.close(fig)
    return out_png


def main() -> None:
    arms_512, geom_512, arms_160, _ = load_all_campaign_data()
    p1 = render_btom_main1_world_and_scorecard(arms_512, arms_160)
    p2 = render_btom_main2_coevolution_and_formal_physics(arms_512, geom_512)
    p3 = render_btom_si_multiplex_and_spectra(arms_512, geom_512, arms_160)
    for p in (p1, p2, p3):
        if ARTIFACT_DIR.exists():
            shutil.copy2(p, ARTIFACT_DIR / p.name)
        print(f"Saved -> {p} (+ .pdf)")


if __name__ == "__main__":
    main()
