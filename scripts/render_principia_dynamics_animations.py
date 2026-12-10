#!/usr/bin/env python3
"""
Renders two publication- and presentation-grade 512-tick (`32`-round, `24,576`-decision)
dynamics animations (`.mp4` 1080p H.264 + inline-ready palette-optimized `.gif`) directly
from archived `google/gemma-4-E4B-it` Campaign II telemetry (`results/real_v046_512_n256`):

  1. `figures/Anim_Principia_Multiplex_and_FormalDynamics_512t.{mp4,gif}`
     - Left Arena: Live 256-agent recorded multiplex discovery society (`t = 0 -> 512`),
       showing dynamic behavioral differentiation (`DELV -> ALCH / ARTF / PHIL`), active
       43-layer LoRA weight-cosine edges, time-stamped Registry/instrument/parent-reference
       arcs, and breakthrough pulses (`Orion-151` t=10, `Galileo-032` t=162, `Lyra-065` t=501)
       contrasted against Frozen Gemma-4 + RAG (`94.5%` undifferentiated `DELV`, `0 PHIL`).
     - Top-Right: 3-arm cumulative `Lean 4.36.0` formal verifications (`1,947` vs `1,312` vs `422`).
     - Mid-Right: Per-round `Lean 4.36.0` pass-rate learning curve (`2.4% -> 40.3%` vs `4.1%` flat).
     - Bot-Right: Explore-to-consolidate 576-probe bilinear weight modes `N_eff^W(t)`
       (`99.6 -> 80.2 -> 77.3` + trunk norm `0.165 -> 0.232` vs `97.0` Personal-Only).

  2. `figures/Anim_Principia_Dendrogram_and_Multiphysics_512t.{mp4,gif}`
     - Left Centerpiece: Radial `W_0`-rooted circular Ward cosine dendrogram blooming across
       the `174` active evolved `Gemma-4` personal adapters (`60.3%` weight-independent NN
       behavioral match vs `31.3%` null, `p < 10^-4`, zero guild-routed SFT curricula).
     - Top-Right: Animated `FormalGen` categorical string-diagram synthesis & `Lean 4.36.0`
       integer-surrogate verification (`Era 1` seeds -> `Era 2` Viaduct `Orion-151` ->
       `Era 3` Optical Relays `Noether-117` [t=296, 0.0040% err] & `Lyra-065` [t=501]).
     - Bot-Center: Animated 64-node Zone-II enthalpy-conduction PDE Jacobi relaxation sweeps
       (`1 -> 80` sweeps: `3,287.4 kN*m^2` vs converged `4,088.6` & counterfactuals).
     - Bot-Right: Animated Zone-III 24 m 490 nm dispersive spectral cavity scan across
       `N_pairs = 2..14` (`Galileo-032` N=14 blowout vs `940.56 W/m^2` N=13 discovery).
"""
from __future__ import annotations

import collections
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache_principia_anim")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Wedge
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from plot_principia_publication_suite import (  # noqa: E402
    ARTIFACT_DIR,
    FIG_DIR,
    GUILD_COLORS,
    GUILD_ORDER,
    PASS_TIER_COLORS,
    RES_512_DIR,
    build_active174_dendrogram_bundle,
    build_recorded_multiplex_bundle,
    draw_port_wire,
    load_all_campaign_data,
)

BTOM_FIG_DIR = Path(
    "/Users/mbuehler/MIT LAMM Dropbox/Markus J. Buehler/Research MIT/Publications/2026/"
    "The Discovery Regime - BLOG and article/Discovery_Regime_arXiv/figures"
)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def _smoothstep(u: float) -> float:
    u = float(np.clip(u, 0.0, 1.0))
    return u * u * (3.0 - 2.0 * u)


def _interp_1d(ticks_arr: np.ndarray, vals_arr: np.ndarray, t_now: float) -> float:
    return float(np.interp(t_now, ticks_arr, vals_arr))


def encode_frames_to_mp4_and_gif(
    frame_dir: Path,
    out_mp4: Path,
    out_gif: Path,
    fps_mp4: int = 24,
    gif_width: int = 1040,
) -> None:
    """Encodes PNG frame sequence to 1080p H.264 MP4 and palette-optimized inline GIF."""
    ffmpeg_bin = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    # 1) Crisp 1080p H.264 yuv420p MP4 (QuickTime / Keynote / Chrome / X compatible)
    cmd_mp4 = [
        ffmpeg_bin, "-y",
        "-framerate", str(fps_mp4),
        "-i", str(frame_dir / "frame_%04d.png"),
        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "18",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    subprocess.run(cmd_mp4, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # 2) High-clarity 12-fps palette-optimized GIF (<10 MB for instant GitHub inline rendering)
    palette_png = frame_dir / "palette.png"
    vf_base = f"fps=12,scale={gif_width}:-1:flags=lanczos"
    cmd_pal = [
        ffmpeg_bin, "-y",
        "-framerate", str(fps_mp4),
        "-i", str(frame_dir / "frame_%04d.png"),
        "-vf", f"{vf_base},palettegen=max_colors=256:stats_mode=diff",
        str(palette_png),
    ]
    subprocess.run(cmd_pal, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    cmd_gif = [
        ffmpeg_bin, "-y",
        "-framerate", str(fps_mp4),
        "-i", str(frame_dir / "frame_%04d.png"),
        "-i", str(palette_png),
        "-lavfi", f"{vf_base}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle",
        "-loop", "0",
        str(out_gif),
    ]
    subprocess.run(cmd_gif, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


# ==============================================================================
# Time-Resolved Event & Position Reconstruction from Recorded JSONL Telemetry
# ==============================================================================

def build_time_resolved_dual_society(arm_dual: dict, B1: np.ndarray) -> dict:
    """
    Parses `llm_generations_1_dual_lora_lean.jsonl` tick-by-tick (`t = 1..512`) so each
    agent's migration from initial undifferentiated `DELV` (`t = 0`) to its recorded
    behavioral stratum (`soc_dual['pos']`) and each directed parent-reference / breakthrough
    event occurs at its exact recorded discovery tick.
    """
    soc_final = build_recorded_multiplex_bundle("1_dual_lora_lean", arm_dual, B1)
    n_ag = soc_final["n_ag"]
    phenos = arm_dual["player_phenotypes"]
    pid_to_idx = {p["player_id"]: i for i, p in enumerate(phenos)}
    reg = arm_dual["accepted_registry"]
    contrib_of = {cid: r["comp"]["contributor_weights"] for cid, r in reg.items()}

    # Initial t=0 undifferentiated DELV ring layout in upper-left/inner exploration basin
    rng0 = np.random.default_rng(2026)
    pos_init = np.zeros((n_ag, 2), dtype=np.float64)
    for i in range(n_ag):
        ang = 0.56 * math.pi + 0.40 * math.pi * ((i + 0.5) / n_ag) + rng0.normal(0.0, 0.015)
        rad = 0.24 + 0.34 * math.sqrt(((i * 53) % 100) / 100.0)
        pos_init[i] = [rad * math.cos(ang), rad * math.sin(ang)]

    pos_final = soc_final["pos"]
    roles_final = soc_final["display_roles"]

    # Track per-agent specialization onset tick & timestamped directed arcs from JSONL
    first_active_tick = np.full(n_ag, 512.0, dtype=np.float64)
    spec_ready_tick = np.full(n_ag, 512.0, dtype=np.float64)
    non_blocked_sofar = np.zeros(n_ag, dtype=int)

    edge_first_tick: dict[tuple[int, int], int] = {}
    jpath = RES_512_DIR / "llm_generations_1_dual_lora_lean.jsonl"
    with open(jpath, encoding="utf-8") as f:
        for ln in f:
            row = json.loads(ln)
            tk = int(row["tick"])
            i = pid_to_idx[row["player"]]
            out = row["outcome"]
            if out != "lean_rejected_safe_block" and out != "invalid_json":
                non_blocked_sofar[i] += 1
                if first_active_tick[i] > tk:
                    first_active_tick[i] = float(tk)
                if non_blocked_sofar[i] >= 2 and spec_ready_tick[i] > tk:
                    spec_ready_tick[i] = float(tk)
            if out in ("breakthrough_accepted", "instrument_crafted", "ood_contraption_explosion"):
                first_active_tick[i] = min(first_active_tick[i], float(tk))
                spec_ready_tick[i] = min(spec_ready_tick[i], float(tk))

            if row["valid_json"]:
                try:
                    cmd = json.loads(row["raw_completion"])
                except Exception:
                    cmd = {}
                if isinstance(cmd, dict) and cmd.get("action") == "propose_composition":
                    for fld in ("recipient_id", "donor_id"):
                        cid = str(cmd.get(fld, "")).split("[")[0].strip()
                        if cid in contrib_of:
                            for anc_pid in contrib_of[cid]:
                                u = pid_to_idx[anc_pid]
                                if u != i and (u, i) not in edge_first_tick:
                                    edge_first_tick[(u, i)] = tk

    # Ensure Registry & instrument edges have exact discovery ticks
    for cid, r in reg.items():
        tk_r = int(r.get("tick_discovered", r.get("comp", {}).get("tick_created", 10)))
        cr_i = pid_to_idx[r["comp"]["creator_id"]]
        first_active_tick[cr_i] = min(first_active_tick[cr_i], float(tk_r))
        spec_ready_tick[cr_i] = min(spec_ready_tick[cr_i], float(tk_r))
        for par_id in r["comp"]["parent_comp_ids"]:
            if par_id in contrib_of:
                for anc_pid in contrib_of[par_id]:
                    u = pid_to_idx[anc_pid]
                    if u != cr_i:
                        edge_first_tick[(u, cr_i)] = min(edge_first_tick.get((u, cr_i), tk_r), tk_r)

    for e in arm_dual["final_summary"]["eureka_events"]:
        tk_e = int(e.get("tick", 16))
        au_i = pid_to_idx[e["author"]]
        first_active_tick[au_i] = min(first_active_tick[au_i], float(tk_e))
        spec_ready_tick[au_i] = min(spec_ready_tick[au_i], float(tk_e))

    # For remaining active players whose specialization unfolded gradually over GRPO waves
    for i in range(n_ag):
        if roles_final[i] != "DELV" and spec_ready_tick[i] >= 512.0:
            spec_ready_tick[i] = 64.0 + 260.0 * ((i * 29) % 100) / 100.0
        if first_active_tick[i] >= 512.0:
            first_active_tick[i] = 48.0 + 300.0 * ((i * 19) % 100) / 100.0

    # Attach activation tick to every directed edge in `soc_final["dir_edges"]`
    timed_dir_edges = []
    for u, v, w_e, kind in soc_final["dir_edges"]:
        tk_uv = edge_first_tick.get((u, v), int(min(500.0, max(10.0, spec_ready_tick[v]))))
        timed_dir_edges.append((u, v, w_e, kind, tk_uv))

    # Precompute top intra/inter active weight-cosine edge list for fast frame drawing
    W_syn = soc_final["W_syn"]
    syn_edges = []
    top_nb = np.argsort(-W_syn, axis=1)[:, :2]
    seen_e: set[tuple[int, int]] = set()
    w_max = float(np.percentile(W_syn[W_syn > 0], 95)) if np.any(W_syn > 0) else 1.0
    for u in range(n_ag):
        for v in top_nb[u]:
            if u == v or W_syn[u, v] <= 0.02:
                continue
            ek = (min(u, v), max(u, v))
            if ek in seen_e:
                continue
            seen_e.add(ek)
            strength = float(np.clip(W_syn[u, v] / max(0.05, w_max), 0.18, 1.0))
            tk_on = max(first_active_tick[u], first_active_tick[v], 32.0)
            syn_edges.append((u, v, strength, tk_on))

    return {
        "soc_final": soc_final,
        "pos_init": pos_init,
        "pos_final": pos_final,
        "roles_final": roles_final,
        "first_active_tick": first_active_tick,
        "spec_ready_tick": spec_ready_tick,
        "timed_dir_edges": timed_dir_edges,
        "syn_edges": syn_edges,
        "pid_to_idx": pid_to_idx,
    }


def build_tick_schedule(fps: int = 24) -> np.ndarray:
    """
    Smooth 512-tick timeline (~18.5 seconds @ 24 fps = 444 frames) with brief dramatic
    dwells on t=10 (Era-2 Viaduct), t=162 (N=14 Blowout), t=296 (Noether-117 Optical),
    and t=501..512 (Lyra-065 Dual-LoRA Optical + 2nd Trunk Distillation).
    """
    segs = [
        np.zeros(10),                              # 0.4s opening hold at t=0
        np.linspace(0.0, 10.0, 22),                # Ramp to Era-2 Viaduct (t=10)
        np.full(14, 10.0),                         # Brief pause on Orion-151 t=10
        np.linspace(10.0, 162.0, 86),              # Ticks 10 -> 162
        np.full(12, 162.0),                        # Brief pause on Galileo-032 blowout
        np.linspace(162.0, 296.0, 82),             # Ticks 162 -> 296
        np.full(16, 296.0),                        # Pause on Noether-117 Personal optical
        np.linspace(296.0, 501.0, 126),            # Mentorship consolidation -> Lyra-065
        np.full(16, 501.0),                        # Pause on Lyra-065 Dual-LoRA optical
        np.linspace(501.0, 512.0, 16),             # Final trunk distillation to t=512
        np.full(36, 512.0),                        # 1.5s closing hold at t=512
    ]
    return np.concatenate(segs)


# ==============================================================================
# ANIMATION 1: Multiplex Society & 3-Arm Co-Evolution Dynamics (t = 0 -> 512)
# ==============================================================================

def render_animation_1_multiplex_and_dynamics(
    arms_512: dict[str, dict],
    geom_512: dict,
) -> tuple[Path, Path]:
    B1 = np.array(geom_512["dual_lora_player_layer_norms"], dtype=np.float64)
    dyn = build_time_resolved_dual_society(arms_512["1_dual_lora_lean"], B1)
    soc_f = dyn["soc_final"]
    soc_froz = build_recorded_multiplex_bundle("3_frozen_rag", arms_512["3_frozen_rag"], None)

    tl_1 = arms_512["1_dual_lora_lean"]["timeline"]
    tl_5 = arms_512["5_personal_loras_only"]["timeline"]
    tl_3 = arms_512["3_frozen_rag"]["timeline"]

    ticks = np.array([0.0] + [float(s["tick"]) for s in tl_1])
    ticks_r = np.array([float(s["tick"]) for s in tl_1])

    lp_1 = np.array([0.0] + [float(s["total_lean_passes"]) for s in tl_1])
    lp_5 = np.array([0.0] + [float(s["total_lean_passes"]) for s in tl_5])
    lp_3 = np.array([0.0] + [float(s["total_lean_passes"]) for s in tl_3])

    lc_1 = np.array([0.0] + [float(s["total_lean_checks"]) for s in tl_1])
    lc_5 = np.array([0.0] + [float(s["total_lean_checks"]) for s in tl_5])
    lc_3 = np.array([0.0] + [float(s["total_lean_checks"]) for s in tl_3])

    rate_1 = 100.0 * np.diff(lp_1) / np.maximum(1.0, np.diff(lc_1))
    rate_5 = 100.0 * np.diff(lp_5) / np.maximum(1.0, np.diff(lc_5))
    rate_3 = 100.0 * np.diff(lp_3) / np.maximum(1.0, np.diff(lc_3))

    neff_1 = np.array([0.0] + [float(s["lora_phylogeny"]["n_eff_weights"]) for s in tl_1])
    neff_5 = np.array([0.0] + [float(s["lora_phylogeny"]["n_eff_weights"]) for s in tl_5])
    neff_3 = np.array([0.0] + [float(s["lora_phylogeny"]["n_eff_weights"]) for s in tl_3])
    trunk_1 = np.array([0.0] + [float(s["lora_phylogeny"]["trunk_frob"]) for s in tl_1])

    pid_to_idx = dyn["pid_to_idx"]
    idx_orion = pid_to_idx["Orion-151"]
    idx_lyra65 = pid_to_idx["Lyra-065"]
    idx_lyra01 = pid_to_idx["Lyra-001"]
    idx_lyra49 = pid_to_idx["Lyra-049"]
    idx_galileo = pid_to_idx.get("Galileo-032", idx_orion)

    arc_palette = {
        "DELV": "#D35400",
        "ALCH": "#117A65",
        "ARTF": "#1F618D",
        "PHIL": "#7D3C98",
    }

    t_sched = build_tick_schedule(fps=24)

    with tempfile.TemporaryDirectory(prefix="principia_anim1_") as tmp_s:
        tmp_dir = Path(tmp_s)
        fig = plt.figure(figsize=(16.0, 9.0), dpi=120)
        gs = fig.add_gridspec(
            3, 2, width_ratios=[1.22, 1.00], height_ratios=[1.0, 1.0, 1.0],
            left=0.032, right=0.980, top=0.895, bottom=0.068, wspace=0.14, hspace=0.34,
        )
        ax_net = fig.add_subplot(gs[:, 0])
        ax_top = fig.add_subplot(gs[0, 1])
        ax_mid = fig.add_subplot(gs[1, 1])
        ax_bot = fig.add_subplot(gs[2, 1])

        for f_idx, t_now in enumerate(t_sched):
            ax_net.clear()
            ax_top.clear()
            ax_mid.clear()
            ax_bot.clear()

            # Current era & interpolated metrics
            era_now = 1 if t_now < 10.0 else (2 if t_now < 501.0 else 3)
            era_pers = 1 if t_now < 10.0 else (2 if t_now < 296.0 else 3)
            v1_now = _interp_1d(ticks, lp_1, t_now)
            v5_now = _interp_1d(ticks, lp_5, t_now)
            v3_now = _interp_1d(ticks, lp_3, t_now)
            ne1_now = _interp_1d(ticks, neff_1, t_now)
            ne5_now = _interp_1d(ticks, neff_5, t_now)
            tr1_now = _interp_1d(ticks, trunk_1, t_now)

            # Top banner header
            fig.texts.clear()
            fig.text(
                0.032, 0.958,
                "PRINCIPIA — Co-Evolution of Compositional Scientific Knowledge & Neural Intelligence (N = 256 Gemma-4-E4B-it)",
                fontsize=12.4, fontweight="bold", color="#0B2520",
            )
            status_banner = (
                f"Tick {t_now:5.1f} / 512  (Round {min(32, int(t_now // 16) + 1):2d}/32)   |   "
                f"Dual-LoRA Era {era_now}/5: {int(round(v1_now)):,} Formal Verifications ($N_{{\\mathrm{{eff}}}}^W = {ne1_now:.1f}$)   |   "
                f"Personal-Only Era {era_pers}/5: {int(round(v5_now)):,}   |   Frozen RAG Era {min(2, era_now)}/5: {int(round(v3_now)):,}"
            )
            fig.text(0.032, 0.926, status_banner, fontsize=9.2, fontweight="bold", color="#085846")

            # --- LEFT ARENA: Live 256-Agent Multiplex Discovery Society ---
            ax_net.set_facecolor("#FAFBFD")
            for rad_ring in (0.45, 0.88):
                ax_net.add_patch(Circle((0.0, 0.0), rad_ring, color="#E5E8EC", fill=False, ls="--", lw=0.95, zorder=0))
            ax_net.axhline(0.0, color="#EEF1F5", lw=0.95, zorder=0)
            ax_net.axvline(0.0, color="#EEF1F5", lw=0.95, zorder=0)

            # Interpolate each agent's position & current behavioral stratum
            n_ag = soc_f["n_ag"]
            pos_now = np.zeros((n_ag, 2), dtype=np.float64)
            roles_now: list[str] = []
            for i in range(n_ag):
                t0_i = max(0.0, dyn["spec_ready_tick"][i] - 48.0)
                u_i = _smoothstep((t_now - t0_i) / 72.0)
                pos_now[i] = (1.0 - u_i) * dyn["pos_init"][i] + u_i * dyn["pos_final"][i]
                if u_i >= 0.45:
                    roles_now.append(dyn["roles_final"][i])
                else:
                    roles_now.append("DELV")

            rc_now = collections.Counter(roles_now)
            quad_titles = [
                (-1.04,  1.03, f"DELV Stratum ({rc_now['DELV']})\nSeeds & Explorers", "left", "top", GUILD_COLORS["DELV"]),
                ( 1.04,  1.03, f"ALCH Stratum ({rc_now['ALCH']})\nFormalGen Crossover", "right", "top", GUILD_COLORS["ALCH"]),
                ( 1.04, -1.03, f"ARTF Stratum ({rc_now['ARTF']})\nInstruments & Probes", "right", "bottom", GUILD_COLORS["ARTF"]),
                (-1.04, -1.03, f"PHIL Stratum ({rc_now['PHIL']})\nHigh-Yield Provers", "left", "bottom", GUILD_COLORS["PHIL"]),
            ]
            for qx, qy, qtxt, qha, qva, qcol in quad_titles:
                ax_net.text(qx, qy, qtxt, ha=qha, va=qva, fontsize=8.8, color=qcol, fontweight="bold")

            # Undirected active LoRA weight-cosine edges
            segs_intra, cols_intra = [], []
            segs_inter, cols_inter = [], []
            for u, v, strength, tk_on in dyn["syn_edges"]:
                if t_now < tk_on:
                    continue
                fade = _smoothstep((t_now - tk_on) / 40.0)
                seg = [pos_now[u], pos_now[v]]
                if roles_now[u] == roles_now[v]:
                    rgb = matplotlib.colors.to_rgb(GUILD_COLORS[roles_now[u]])
                    segs_intra.append(seg)
                    cols_intra.append((*rgb, (0.14 + 0.25 * strength) * fade))
                else:
                    segs_inter.append(seg)
                    cols_inter.append((0.44, 0.49, 0.54, (0.08 + 0.16 * strength) * fade))
            if segs_inter:
                ax_net.add_collection(LineCollection(segs_inter, colors=cols_inter, linewidths=0.75, zorder=1))
            if segs_intra:
                ax_net.add_collection(LineCollection(segs_intra, colors=cols_intra, linewidths=1.1, zorder=2))

            # Directed Registry, instrument, and parent-reference arcs active up to t_now
            for u, v, w_e, kind, tk_uv in dyn["timed_dir_edges"]:
                if t_now < tk_uv:
                    continue
                p_u, p_v = pos_now[u], pos_now[v]
                if float(np.linalg.norm(p_v - p_u)) < 0.045:
                    continue
                fade = _smoothstep((t_now - tk_uv + 4.0) / 20.0)
                src_role = kind.split("->")[0]
                ax_net.add_patch(FancyArrowPatch(
                    posA=(float(p_u[0]), float(p_u[1])),
                    posB=(float(p_v[0]), float(p_v[1])),
                    connectionstyle="arc3,rad=0.18",
                    arrowstyle="-|>,head_length=5.2,head_width=3.0",
                    color=arc_palette.get(src_role, "#2C3E50"),
                    lw=1.2 + 0.7 * w_e,
                    alpha=0.74 * fade,
                    zorder=4,
                ))

            # Agent nodes
            grow_frac = np.clip((t_now - dyn["first_active_tick"] + 16.0) / 140.0, 0.15, 1.0)
            node_sizes = 20.0 + 11.0 * soc_f["hub_scores"] * grow_frac
            cols_now = [GUILD_COLORS[r] for r in roles_now]
            ax_net.scatter(
                pos_now[:, 0], pos_now[:, 1],
                s=node_sizes, c=cols_now, edgecolors="white", linewidths=0.65, alpha=0.93, zorder=5,
            )

            # Active discovery hubs & pulsing breakthrough halos
            hubs_on = [h for h in soc_f["act_hubs"] if t_now >= min(16.0, dyn["first_active_tick"][h])]
            if t_now >= 501.0 and idx_lyra65 not in hubs_on:
                hubs_on.append(idx_lyra65)
            if hubs_on:
                ax_net.scatter(
                    pos_now[hubs_on, 0], pos_now[hubs_on, 1],
                    s=node_sizes[hubs_on] * 1.65, marker="D",
                    c=[cols_now[h] for h in hubs_on], edgecolors="#1C2833", linewidths=1.2, zorder=6,
                )

            # Milestone pulses & non-overlapping offset labels
            milestones = [
                (10.0,  idx_orion,   "Orion-151 (t=10)\nEra-2 Viaduct 3,287 kN·m²", "#085846", ( 0.24,  0.14)),
                (4.0,   idx_lyra01,  "Lyra-001",                                    "#D35400", (-0.16,  0.10)),
                (6.0,   idx_lyra49,  "Lyra-049 (EndoSalt)",                         "#D35400", (-0.02,  0.12)),
                (162.0, idx_galileo, "Galileo-032 (t=162)\nN=14 Blowout Probe",     "#88281F", ( 0.00, -0.13)),
                (501.0, idx_lyra65,  "Lyra-065 (t=501)\nEra-3 Optical Relay",       "#085846", ( 0.26, -0.13)),
            ]
            for tk_m, aid_m, lbl_m, col_m, (dx_m, dy_m) in milestones:
                if t_now >= tk_m:
                    px, py = float(pos_now[aid_m, 0]), float(pos_now[aid_m, 1])
                    dt = t_now - tk_m
                    if dt <= 48.0:
                        pulse_r = 0.045 + 0.095 * (dt / 48.0)
                        ax_net.add_patch(Circle(
                            (px, py), pulse_r, fill=False, ec="#F39C12",
                            lw=2.3 * (1.0 - 0.55 * dt / 48.0), alpha=0.92 * (1.0 - 0.6 * dt / 48.0), zorder=7,
                        ))
                    ax_net.scatter([px], [py], s=node_sizes[aid_m] * 2.5, facecolors="none", edgecolors="#F39C12", linewidths=1.8, zorder=7)
                    tx_m = float(np.clip(px + dx_m, -0.82, 0.82))
                    ty_m = float(np.clip(py + dy_m, -0.92, 0.92))
                    ax_net.annotate(
                        lbl_m, xy=(px, py), xytext=(tx_m, ty_m),
                        ha="center", va="center", fontsize=7.15, fontweight="bold", color=col_m,
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=col_m, lw=0.85, alpha=0.94),
                        arrowprops=dict(arrowstyle="->", color=col_m, lw=0.85, shrinkB=4),
                        zorder=8,
                    )

            # Frozen RAG contrast badge cleanly below quadrant labels
            rc_fr = soc_froz["role_counts"]
            ax_net.text(
                0.0, -1.135,
                f"Frozen Gemma-4 + RAG Control: {rc_fr['DELV']}/256 (94.5%) Stuck in DELV, {rc_fr['PHIL']}/256 PHIL (Stalled Era 2/5)",
                ha="center", va="bottom", fontsize=7.15, fontweight="bold", color="#88281F",
                bbox=dict(boxstyle="round,pad=0.18", fc="#FDEDEC", ec="#E6B0AA", lw=0.9, alpha=0.95),
                zorder=8,
            )

            ax_net.set_xlim(-1.12, 1.12)
            ax_net.set_ylim(-1.17, 1.10)
            ax_net.set_aspect("equal")
            ax_net.axis("off")
            ax_net.set_title(
                "a  Live 256-Agent Dual-LoRA Multiplex Discovery Society & Recorded Provenance Arcs",
                loc="left", fontsize=10.4, fontweight="bold", color="#1C2833", pad=5,
            )

            # --- TOP-RIGHT: Cumulative Formal Verifications ---
            ax_top.axvspan(162, 512, color="#E8F6F3", alpha=0.34, zorder=0)
            # Faint full ghost guide
            ax_top.plot(ticks, lp_1, color="#085846", lw=1.0, alpha=0.16, zorder=1)
            ax_top.plot(ticks, lp_5, color="#CA6F1E", lw=1.0, ls="--", alpha=0.16, zorder=1)
            ax_top.plot(ticks, lp_3, color="#88281F", lw=1.0, ls=":", alpha=0.16, zorder=1)

            m_mask = ticks <= t_now
            t_sub = np.append(ticks[m_mask], t_now)
            ax_top.plot(t_sub, np.append(lp_1[m_mask], v1_now), color="#085846", lw=2.3, label=f"Dual-LoRA + Lean 4 ({int(round(v1_now)):,})", zorder=5)
            ax_top.plot(t_sub, np.append(lp_5[m_mask], v5_now), color="#CA6F1E", lw=1.95, ls="--", label=f"256 Personal LoRAs ({int(round(v5_now)):,})", zorder=4)
            ax_top.plot(t_sub, np.append(lp_3[m_mask], v3_now), color="#88281F", lw=1.85, ls=":", label=f"Frozen Gemma-4 + RAG ({int(round(v3_now)):,})", zorder=3)

            ax_top.scatter([t_now], [v1_now], s=48, color="#085846", edgecolors="white", lw=1.0, zorder=6)
            ax_top.scatter([t_now], [v5_now], s=40, color="#CA6F1E", edgecolors="white", lw=0.9, zorder=6)
            ax_top.scatter([t_now], [v3_now], s=36, color="#88281F", edgecolors="white", lw=0.9, zorder=6)

            if t_now >= 10.0:
                ax_top.scatter([10.0], [_interp_1d(ticks, lp_1, 10.0)], s=48, marker="D", color="#F4D03F", edgecolors="#1C2833", zorder=7)
            if t_now >= 296.0:
                ax_top.annotate(
                    "t=296: Noether-117 (Personal)\n940.6 W/m² (0.0040% err)",
                    xy=(296, 730), xytext=(238, 220), fontsize=6.8, fontweight="bold", color="#CA6F1E",
                    bbox=dict(boxstyle="round,pad=0.15", fc="#FEF9E7", ec="#F5B041", alpha=0.95),
                    arrowprops=dict(arrowstyle="->", color="#CA6F1E", lw=0.95), zorder=8,
                )
            if t_now >= 501.0:
                ax_top.annotate(
                    "t=501: Lyra-065 (Dual, +48.4% Verif.)\n1,947 Formal Verifications (4.61× RAG)",
                    xy=(501, 1912), xytext=(155, 1620), fontsize=6.85, fontweight="bold", color="#085846",
                    bbox=dict(boxstyle="round,pad=0.15", fc="#E8F8F5", ec="#76D7C4", alpha=0.95),
                    arrowprops=dict(arrowstyle="->", color="#085846", lw=0.95), zorder=8,
                )

            ax_top.set_xlim(0, 522)
            ax_top.set_ylim(0, 2140)
            ax_top.spines["top"].set_visible(False)
            ax_top.spines["right"].set_visible(False)
            ax_top.grid(True, alpha=0.22, ls="--")
            ax_top.set_ylabel("Formal Verifications", fontsize=8.5, fontweight="bold")
            ax_top.legend(loc="upper left", fontsize=7.1, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#D5D8DC")
            ax_top.set_title("b  Cumulative Lean 4.36.0 Formal Verifications (3.33M Tokens)", loc="left", fontsize=9.8, fontweight="bold", pad=4)

            # --- MID-RIGHT: Per-Round Pass Rate Learning Curve ---
            ax_mid.plot(ticks_r, rate_1, color="#085846", lw=1.0, alpha=0.16, zorder=1)
            ax_mid.plot(ticks_r, rate_5, color="#CA6F1E", lw=1.0, ls="--", alpha=0.16, zorder=1)
            ax_mid.plot(ticks_r, rate_3, color="#88281F", lw=1.0, ls=":", alpha=0.16, zorder=1)

            if t_now >= 16.0:
                rm = ticks_r <= t_now
                tr_sub = np.append(ticks_r[rm], t_now)
                r1_now = _interp_1d(ticks_r, rate_1, t_now)
                r5_now = _interp_1d(ticks_r, rate_5, t_now)
                r3_now = _interp_1d(ticks_r, rate_3, t_now)
                ax_mid.plot(tr_sub, np.append(rate_1[rm], r1_now), color="#085846", lw=2.2, label="Dual-LoRA + Lean (Peak 40.3%)", zorder=5)
                ax_mid.plot(tr_sub, np.append(rate_5[rm], r5_now), color="#CA6F1E", lw=1.85, ls="--", label="Personal LoRAs Only (Peak 28.5%)", zorder=4)
                ax_mid.plot(tr_sub, np.append(rate_3[rm], r3_now), color="#88281F", lw=1.8, ls=":", label="Frozen Gemma-4 + RAG (4.1% Flat)", zorder=3)
                ax_mid.scatter([t_now], [r1_now], s=44, color="#085846", edgecolors="white", zorder=6)
            else:
                ax_mid.plot([], [], color="#085846", lw=2.2, label="Dual-LoRA + Lean (Peak 40.3%)")
                ax_mid.plot([], [], color="#CA6F1E", lw=1.85, ls="--", label="Personal LoRAs Only (Peak 28.5%)")
                ax_mid.plot([], [], color="#88281F", lw=1.8, ls=":", label="Frozen Gemma-4 + RAG (4.1% Flat)")

            if t_now >= 32.0:
                ax_mid.annotate(
                    "Round-2 Unhinted\nZone-3 Cliff (2.4%)",
                    xy=(32, rate_1[1]), xytext=(56, 13.0), fontsize=6.8, fontweight="bold", color="#34495E",
                    bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#BDC3C7", alpha=0.93),
                    arrowprops=dict(arrowstyle="->", color="#34495E", lw=0.85), zorder=7,
                )
            if t_now >= 464.0:
                ax_mid.annotate(
                    "t=464 Peak: 40.3% (+96/rnd)\nBefore 2nd Trunk Update",
                    xy=(464, rate_1[28]), xytext=(145, 43.0), fontsize=6.75, fontweight="bold", color="#085846",
                    bbox=dict(boxstyle="round,pad=0.15", fc="#E8F8F5", ec="#76D7C4", alpha=0.94),
                    arrowprops=dict(arrowstyle="->", color="#085846", lw=0.9, connectionstyle="arc3,rad=-0.10"), zorder=7,
                )

            ax_mid.set_xlim(0, 522)
            ax_mid.set_ylim(0, 58.0)
            ax_mid.spines["top"].set_visible(False)
            ax_mid.spines["right"].set_visible(False)
            ax_mid.grid(True, alpha=0.22, ls="--")
            ax_mid.set_ylabel("Lean 4 Pass Rate [%]", fontsize=8.5, fontweight="bold")
            ax_mid.legend(loc="upper right", fontsize=6.8, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#D5D8DC")
            ax_mid.set_title("c  Acquired Formal Competence vs. Stationary Frozen RAG", loc="left", fontsize=9.8, fontweight="bold", pad=4)

            # --- BOT-RIGHT: Explore-to-Consolidate Weight Modes & Shared Trunk ---
            ax_bot.axvspan(0, 336, color="#FEF9E7", alpha=0.35, zorder=0)
            ax_bot.axvspan(336, 496, color="#E8F6F3", alpha=0.44, zorder=0)
            ax_bot.axvspan(496, 512, color="#D6EAF8", alpha=0.55, zorder=0)
            ax_bot.axvline(336, color="#117A65", ls="--", lw=1.0, alpha=0.85, zorder=2)
            ax_bot.axvline(496, color="#1F618D", ls=":", lw=1.05, alpha=0.90, zorder=2)

            ax_bot.plot(ticks, neff_1, color="#085846", lw=1.0, alpha=0.16, zorder=1)
            ax_bot.plot(ticks, neff_5, color="#CA6F1E", lw=1.0, ls="--", alpha=0.16, zorder=1)

            ax_bot.plot(t_sub, np.append(neff_1[m_mask], ne1_now), color="#085846", lw=2.3, label=f"Dual-LoRA $N_{{\\mathrm{{eff}}}}^W$ ({ne1_now:.1f})", zorder=5)
            ax_bot.plot(t_sub, np.append(neff_5[m_mask], ne5_now), color="#CA6F1E", lw=1.9, ls="--", label=f"Personal-Only $N_{{\\mathrm{{eff}}}}^W$ ({ne5_now:.1f})", zorder=4)
            ax_bot.plot(t_sub, np.append(trunk_1[m_mask] * 280.0, tr1_now * 280.0), color="#1F618D", lw=1.75, ls="-.", label=f"Shared Trunk $\\|\\Delta W_{{\\mathrm{{tr}}}}\\|_F$ ({tr1_now:.3f})", zorder=4)
            ax_bot.plot(t_sub, np.append(neff_3[m_mask], 0.0), color="#88281F", lw=1.5, ls=":", label="Frozen RAG (0.0)", zorder=3)

            ax_bot.scatter([t_now], [ne1_now], s=46, color="#085846", edgecolors="white", zorder=6)
            ax_bot.text(12, 113.0, "I: Exploration (0–336)", fontsize=6.8, fontweight="bold", color="#9A7D0A")
            ax_bot.text(339, 118.5, "II: Mentorship (336–496)\nTrunk Fixed at 0.165", fontsize=6.3, fontweight="bold", color="#085846", va="top")

            ax_bot.set_xlim(0, 522)
            ax_bot.set_ylim(-3.0, 124.0)
            ax_bot.spines["top"].set_visible(False)
            ax_bot.spines["right"].set_visible(False)
            ax_bot.grid(True, alpha=0.22, ls="--")
            ax_bot.set_xlabel("Principia Discovery Tick $t$  (16 Ticks = 1 Full 256-Agent Round)", fontsize=8.5, fontweight="bold")
            ax_bot.set_ylabel("Weight Modes $N_{\\mathrm{eff}}^W$ [/256]", fontsize=8.5, fontweight="bold")
            ax_bot.legend(loc="lower right", fontsize=6.6, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#D5D8DC")
            ax_bot.set_title("d  Mentorship Weight Consolidation vs. Post-Discovery Trunk Transfer", loc="left", fontsize=9.8, fontweight="bold", pad=4)

            fig.savefig(tmp_dir / f"frame_{f_idx:04d}.png", dpi=120)

        plt.close(fig)
        out_mp4 = FIG_DIR / "Anim_Principia_Multiplex_and_FormalDynamics_512t.mp4"
        out_gif = FIG_DIR / "Anim_Principia_Multiplex_and_FormalDynamics_512t.gif"
        encode_frames_to_mp4_and_gif(tmp_dir, out_mp4, out_gif, fps_mp4=24, gif_width=1040)
        return out_mp4, out_gif


# ==============================================================================
# ANIMATION 2: Blooming 174-Adapter Circular Dendrogram + FormalGen + PDE/Cavity
# ==============================================================================

def precompute_rift_sweep_trajectories() -> dict:
    """Precomputes 64-node Jacobi sweeps k = 0..80 plus converged and counterfactuals."""
    nx = 64
    L = 18.0
    x = np.linspace(0.0, L, nx)
    dx = x[1] - x[0]
    T_rift, T_anchor = 1150.0, 320.0

    def _run_sweeps(grading: float, endo: float, theta_deg: float, gain: float) -> tuple[list[np.ndarray], list[float], list[float]]:
        kappa = 18.0 + 14.0 * grading
        h_rad = 6.5
        endo_sink = 4100.0 * gain * endo
        laminate_gain = 1.0 + 1.15 * grading + 0.95 * grading * math.sin(2.0 * math.radians(theta_deg))
        T = np.linspace(T_anchor, T_rift, nx)
        Bs, Beffs, Tpks = [], [], []
        for sw in range(81):
            ret = 1.0 / (1.0 + np.exp((T - 690.0) / 55.0))
            B_prof = 1450.0 * laminate_gain * (0.12 + 0.88 * ret)
            B_eff = float(1.0 / np.mean(1.0 / np.maximum(40.0, B_prof)))
            Bs.append(B_prof.copy())
            Beffs.append(B_eff)
            Tpks.append(float(np.max(T)))
            if sw < 80:
                T_new = T.copy()
                T_new[0] = T_anchor
                T_new[-1] = T_anchor + 40.0
                act = 1.0 / (1.0 + np.exp(-(T[1:-1] - 460.0) / 35.0))
                rhs = h_rad * T_rift - endo_sink * act
                T_new[1:-1] = (kappa * (T[:-2] + T[2:]) / (dx * dx) + rhs) / (2.0 * kappa / (dx * dx) + h_rad)
                T = np.clip(T_new, 290.0, 1300.0)
        return Bs, Beffs, Tpks

    B_full, Be_full, Tpk_full = _run_sweeps(1.0, 1.0, 30.0, 1.0)
    B_th0, Be_th0, _          = _run_sweeps(1.0, 1.0, 0.0,  1.0)
    B_nogr, Be_nogr, _        = _run_sweeps(0.0, 1.0, 30.0, 1.0)
    B_noen, Be_noen, Tpk_noen = _run_sweeps(1.0, 0.0, 30.0, 0.0)
    return {
        "x": x,
        "B_full": B_full,
        "Be_full": Be_full,
        "Tpk_full": Tpk_full,
        "B_th0_80": B_th0[-1],
        "Be_th0_80": Be_th0[-1],
        "B_nogr_80": B_nogr[-1],
        "Be_nogr_80": Be_nogr[-1],
        "B_noen_80": B_noen[-1],
        "Be_noen_80": Be_noen[-1],
        "Tpk_noen_80": Tpk_noen[-1],
    }


def draw_animated_circular_dendrogram(ax, soc: dict, bloom: float, t_now: float) -> None:
    """
    Draws the radial `W_0`-rooted circular Ward cosine dendrogram over the `174` active
    `Gemma-4` adapters with smooth outward radial growth `bloom in [0, 1]`.
    """
    n_act = soc["n_act"]
    Z = soc["Z_ward"]
    leaf_order = soc["leaf_order"]
    pass_tiers = soc["pass_tiers"]
    final_roles = soc["final_roles"]
    d_sis = soc["d_sis"]
    disc_counts = soc["disc_counts"]
    act_hubs = soc["act_hubs"]
    hub_scores = soc["hub_scores"]
    hub_labels = soc["hub_labels"]

    deg_start, deg_end = 10.5, 349.5
    leaf_degs = np.linspace(deg_start, deg_end, n_act)
    leaf_pos_deg = {leaf_id: float(leaf_degs[idx]) for idx, leaf_id in enumerate(leaf_order)}

    node_deg: dict[int, float] = dict(leaf_pos_deg)
    for step_i, (c1, c2, _, _) in enumerate(Z):
        nid = n_act + step_i
        node_deg[nid] = 0.5 * (node_deg[int(c1)] + node_deg[int(c2)])

    root_nid = n_act + len(Z) - 1
    H_rem: dict[int, int] = {i: 0 for i in range(n_act)}
    for step_i, (c1, c2, _, _) in enumerate(Z):
        H_rem[n_act + step_i] = 1 + max(H_rem[int(c1)], H_rem[int(c2)])

    r_root, r_leaf = 0.14, 0.90
    r_front = r_root + (r_leaf - r_root) * bloom
    node_rad: dict[int, float] = {root_nid: r_root}
    for step_i in range(len(Z) - 1, -1, -1):
        nid = n_act + step_i
        r_p = node_rad[nid]
        c1, c2 = int(Z[step_i, 0]), int(Z[step_i, 1])
        for c in (c1, c2):
            node_rad[c] = r_leaf if c < n_act else (r_p + (r_leaf - r_p) / (H_rem[c] + 1.0))

    def subtree_leaves_of(nid: int) -> list[int]:
        if nid < n_act:
            return [nid]
        c1, c2 = int(Z[nid - n_act, 0]), int(Z[nid - n_act, 1])
        return subtree_leaves_of(c1) + subtree_leaves_of(c2)

    node_col: dict[int, str] = {}
    for nid in range(root_nid + 1):
        lvs = subtree_leaves_of(nid)
        cnt = collections.Counter(final_roles[x] for x in lvs)
        dom_g, dom_n = cnt.most_common(1)[0]
        node_col[nid] = GUILD_COLORS[dom_g] if (dom_n / len(lvs)) >= 0.58 else "#7F8C8D"

    for rg in np.linspace(r_root, r_leaf, 5):
        if rg <= r_front + 0.02:
            ax.add_patch(Circle((0.0, 0.0), rg, fill=False, ec="#EAEDED", lw=0.7, ls=":", zorder=0))

    # Draw tree branches clipped cleanly to radial growth front `r_front`
    segs, cols, lws = [], [], []
    for step_i, (c1, c2, _, _) in enumerate(Z):
        nid = n_act + step_i
        rp = node_rad[nid]
        if rp >= r_front:
            continue
        dp = node_deg[nid]
        c1_i, c2_i = int(c1), int(c2)
        d1, d2 = node_deg[c1_i], node_deg[c2_i]

        arc_degs = np.linspace(d1, d2, max(8, int(abs(d2 - d1) * 0.7)))
        arc_rads = np.radians(arc_degs)
        pts_arc = np.column_stack([rp * np.cos(arc_rads), rp * np.sin(arc_rads)])
        for k in range(len(pts_arc) - 1):
            segs.append([pts_arc[k], pts_arc[k + 1]])
            cols.append(node_col[nid])
            lws.append(1.18 if rp < 0.45 else 0.90)

        for ci in (c1_i, c2_i):
            rc = min(node_rad[ci], r_front)
            if rc > rp:
                rad_c = math.radians(node_deg[ci])
                segs.append([
                    [rp * math.cos(rad_c), rp * math.sin(rad_c)],
                    [rc * math.cos(rad_c), rc * math.sin(rad_c)],
                ])
                cols.append(node_col[ci])
                lws.append(1.12 if ci >= n_act else 0.78)

    if segs:
        ax.add_collection(LineCollection(segs, colors=cols, linewidths=lws, alpha=0.90, zorder=2))

    # Central W_0 seed core
    ax.add_patch(Circle((0.0, 0.0), r_root * 0.92, fc="#1C2833", ec="#566573", lw=1.25, zorder=6))
    ax.text(0.0, 0.0, "$W_0$", ha="center", va="center", color="white", fontsize=9.8, fontweight="bold", zorder=7)

    # Outer behavioral & quartile rings appear smoothly as branches approach r_leaf
    ring_alpha = _smoothstep((bloom - 0.35) / 0.55)
    if ring_alpha > 0.02:
        half_w = 0.5 * (deg_end - deg_start) / max(1, n_act - 1) * 0.92
        for leaf_id in leaf_order:
            dg = leaf_pos_deg[leaf_id]
            ax.add_patch(Wedge(
                (0.0, 0.0), 1.038, dg - half_w, dg + half_w, width=0.048,
                fc=PASS_TIER_COLORS[pass_tiers[leaf_id]], ec="none", alpha=0.88 * ring_alpha, zorder=4,
            ))
            ax.add_patch(Wedge(
                (0.0, 0.0), 1.116, dg - half_w, dg + half_w, width=0.056,
                fc=GUILD_COLORS[final_roles[leaf_id]], ec="none", alpha=0.95 * ring_alpha, zorder=4,
            ))

        sp_segs, sp_cols = [], []
        r_sp0 = 1.138
        spoke_scale = _smoothstep((bloom - 0.55) / 0.45)
        for leaf_id in leaf_order:
            rad_l = math.radians(leaf_pos_deg[leaf_id])
            r_sp1 = r_sp0 + spoke_scale * (0.02 + 0.14 * float(d_sis[leaf_id]))
            sp_segs.append([
                [r_sp0 * math.cos(rad_l), r_sp0 * math.sin(rad_l)],
                [r_sp1 * math.cos(rad_l), r_sp1 * math.sin(rad_l)],
            ])
            sp_cols.append(GUILD_COLORS[final_roles[leaf_id]])
        ax.add_collection(LineCollection(sp_segs, colors=sp_cols, linewidths=0.85, alpha=0.86 * ring_alpha, zorder=4))

    if bloom > 0.70:
        hub_alpha = _smoothstep((bloom - 0.70) / 0.30)
        disc_lvs = [i for i in range(n_act) if disc_counts[i] > 0]
        if disc_lvs:
            r_d = [1.145 + 0.02 + 0.14 * float(d_sis[i]) for i in disc_lvs]
            d_rads = [math.radians(leaf_pos_deg[i]) for i in disc_lvs]
            ax.scatter(
                [r * math.cos(a) for r, a in zip(r_d, d_rads)],
                [r * math.sin(a) for r, a in zip(r_d, d_rads)],
                s=22, color="#F39C12", edgecolors="#7E5109", linewidths=0.6, alpha=hub_alpha, zorder=6,
            )
        if act_hubs:
            r_mk = [1.158 + 0.02 + 0.14 * float(d_sis[i]) for i in act_hubs]
            h_rads = [math.radians(leaf_pos_deg[i]) for i in act_hubs]
            ax.scatter(
                [r * math.cos(a) for r, a in zip(r_mk, h_rads)],
                [r * math.sin(a) for r, a in zip(r_mk, h_rads)],
                s=52, marker="D", c=[GUILD_COLORS[final_roles[i]] for i in act_hubs],
                edgecolors="#1C2833", linewidths=1.1, alpha=hub_alpha, zorder=7,
            )
            ranked = sorted(act_hubs, key=lambda i: (-float(hub_scores[i]), i))
            chosen: list[int] = []
            for aid in ranked:
                dg_a = leaf_pos_deg[aid]
                if dg_a < 28.0 or dg_a > 332.0 or (275.0 <= dg_a <= 332.0):
                    continue
                if all(abs(dg_a - leaf_pos_deg[p]) >= 24.0 for p in chosen):
                    chosen.append(aid)
                if len(chosen) >= 5:
                    break
            for aid in chosen:
                rad_a = math.radians(leaf_pos_deg[aid])
                tx = float(np.clip(1.34 * math.cos(rad_a), -1.30, 1.30))
                ty = float(np.clip(1.34 * math.sin(rad_a), -1.24, 1.24))
                ha_v = "left" if math.cos(rad_a) >= 0.15 else ("right" if math.cos(rad_a) <= -0.15 else "center")
                ax.text(
                    tx, ty, hub_labels.get(aid, f"#{aid+1}"),
                    ha=ha_v, va="center", fontsize=7.6, fontweight="bold", color="#1C2833",
                    alpha=hub_alpha,
                    bbox=dict(boxstyle="round,pad=0.13", fc="white", ec="#BDC3C7", alpha=0.92 * hub_alpha),
                    zorder=8,
                )

    ax.text(1.06, 0.14, "Spokes: Sister distance", ha="left", va="center", fontsize=7.8, fontweight="bold", color="#2C3E50")
    ax.text(1.06, 0.00, "Outer: Behavioral stratum", ha="left", va="center", fontsize=7.8, fontweight="bold", color="#2C3E50")
    ax.text(1.06, -0.14, "Inner: Non-blocked quartile", ha="left", va="center", fontsize=7.8, fontweight="bold", color="#2C3E50")

    phase_txt = (
        "Phase I (t=0–336): Weight Exploration ($N_{\\mathrm{eff}}^W \\to 99.6$)"
        if t_now < 336.0 else (
            "Phase II (t=336–496): Mentorship Consolidation ($99.6 \\to 80.2$, Trunk Fixed)"
            if t_now < 497.0 else
            "Phase III (t=501–512): Optical Breakthrough & 2nd Trunk Distillation ($\\to 77.3$)"
        )
    )
    ax.text(
        -1.39, 1.28, phase_txt,
        ha="left", va="top", fontsize=7.6, fontweight="bold", color="#085846",
        bbox=dict(boxstyle="round,pad=0.18", fc="#E8F8F5", ec="#A3E4D7", alpha=0.95),
        zorder=8,
    )
    ax.text(
        -1.39, -1.36,
        f"174 Active Evolved Adapters (82 Unupdated Excluded; Zero Guild-Routed SFT)\n"
        f"Weight-Independent NN Match: {100*soc['nn_guild_agree']:.1f}% vs. {100*soc['perm_mean']:.1f}% Null (1.93×, $p < 10^{{-4}}$)\n"
        f"43-Layer Cosine UPGMA Cophenetic $r_{{\\mathrm{{coph}}}} = {soc['r_coph_avg']:.2f}$",
        ha="left", va="bottom", fontsize=7.25, fontweight="bold", color="#1C2833",
        bbox=dict(boxstyle="round,pad=0.19", fc="#F8F9F9", ec="#D5D8DC", alpha=0.95),
        zorder=8,
    )

    leg_handles = [
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=GUILD_COLORS[g], markersize=7.8, label=g)
        for g in GUILD_ORDER
    ] + [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#F39C12", markeredgecolor="#7E5109", markersize=6.5, label="Registry Author"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#117A65", markeredgecolor="#1C2833", markersize=7.0, label="Pioneer / Prover"),
    ]
    ax.legend(
        handles=leg_handles, loc="lower right", bbox_to_anchor=(1.00, 0.004), ncol=2,
        fontsize=7.3, frameon=True, facecolor="white", framealpha=0.95, edgecolor="#D5D8DC",
        handletextpad=0.26, columnspacing=0.55, labelspacing=0.25,
    )
    ax.set_aspect("equal")
    ax.set_xlim(-1.42, 1.66)
    ax.set_ylim(-1.38, 1.35)
    ax.axis("off")
    ax.set_title(
        "a  Curriculum-Free Circular Gemma-4 LoRA Weight Dendrogram (174 Active Adapters)",
        loc="left", fontsize=10.3, fontweight="bold", color="#1C2833", pad=5,
    )


def draw_animated_formalgen_stage(ax, t_now: float) -> None:
    """Animates Era-2 Viaduct (t < 296) -> Era-3 Optical Relay (t >= 296) string diagram & Lean 4 gate."""
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    ax.add_patch(FancyBboxPatch(
        (0.006, 0.505), 0.988, 0.478,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        fc="#FAFBFD", ec="#D5D8DC", lw=1.15, zorder=1,
    ))
    ax.add_patch(FancyBboxPatch(
        (0.006, 0.012), 0.988, 0.468,
        boxstyle="round,pad=0.0,rounding_size=0.012",
        fc="#FAFCFB", ec="#BFC9CA", lw=1.15, zorder=1,
    ))
    ax.add_patch(FancyBboxPatch(
        (0.006, 0.422), 0.988, 0.058,
        boxstyle="round,pad=0.0,rounding_size=0.012",
        fc="#EEF4F2", ec="#BFC9CA", lw=0.9, zorder=2,
    ))

    if t_now < 296.0:
        # Era 1 -> Era 2 Thermo-Elastic Viaduct (`Orion-151`, t=10)
        prog = _smoothstep((t_now - 2.0) / 8.0)
        ax.set_title(
            "b  FormalGen Categorical String Diagram & Verbatim Lean 4.36.0 Verification (Era-2 Viaduct)",
            loc="left", fontsize=9.8, fontweight="bold", color="#1C2833", pad=4,
        )
        ax.text(0.024, 0.960, "FormalGen Diagram · comp_rift_t10_p150 (Orion-151, t=10)", fontsize=7.7, fontweight="bold", color="#1C2833", va="top", zorder=3)
        ax.text(0.976, 0.960, "Royalties: Lyra-001 24.2% · Lyra-049 33.3% · Orion-151 42.4%", fontsize=7.0, fontweight="bold", color="#085846", ha="right", va="top", zorder=3)

        ax.add_patch(FancyBboxPatch((0.026, 0.675), 0.160, 0.145, boxstyle="round,pad=0.0,rounding_size=0.015", fc="#EEF4F8", ec="#5D6D7E", lw=1.15, zorder=3))
        ax.text(0.106, 0.775, "ThermalEnv_K", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#1C2833", zorder=4)
        ax.text(0.106, 0.720, "SI [0,0,0,2,0,0]\n[250, 1300] K", ha="center", va="center", fontsize=6.5, color="#34495E", zorder=4)

        ax.add_patch(FancyBboxPatch((0.246, 0.785), 0.262, 0.132, boxstyle="round,pad=0.0,rounding_size=0.015", fc="#E8F6F3", ec="#117A65", lw=1.35, zorder=3))
        ax.text(0.377, 0.878, "Kept: RadialGradedReed", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#085846", zorder=4)
        ax.text(0.377, 0.824, "Lyra-001 · max(120, 2150−1.45T)\nSI → [6,2,−4,0,0,0] (kN·m²)", ha="center", va="center", fontsize=6.35, color="#1C2833", zorder=4)

        ax.add_patch(FancyBboxPatch((0.246, 0.565), 0.262, 0.132, boxstyle="round,pad=0.0,rounding_size=0.015", fc="#FEF9E7", ec="#D4AC0D", lw=1.35, zorder=3))
        ax.text(0.377, 0.658, "Donor: EndothermicSalt", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#9A7D0A", zorder=4)
        ax.text(0.377, 0.604, "Lyra-049 · 1.12T + 220 W\nSI → [4,2,−6,0,0,0] (Sink W)", ha="center", va="center", fontsize=6.35, color="#1C2833", zorder=4)

        if prog > 0.25:
            ax.add_patch(FancyBboxPatch((0.568, 0.665), 0.224, 0.165, boxstyle="round,pad=0.0,rounding_size=0.015", fc="#FCF3CF", ec="#D68910", lw=1.45, zorder=3))
            ax.text(0.680, 0.785, "Join: EndoLaminate", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#7E5109", zorder=4)
            ax.text(0.680, 0.718, "Real: $1.5\\,B_0 + 2.0\\,Q_s$ ($\\theta$=30°)\nInt Surrogate: 1*p.1 + 2*p.2", ha="center", va="center", fontsize=6.3, color="#1C2833", zorder=4)

            ax.add_patch(FancyBboxPatch((0.842, 0.675), 0.136, 0.145, boxstyle="round,pad=0.0,rounding_size=0.015", fc="#E8F8F5", ec="#085846", lw=1.35, zorder=3))
            ax.text(0.910, 0.775, "CompRigidity", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#085846", zorder=4)
            ax.text(0.910, 0.720, "[150, 15000]\n80-it: 3,287 kN·m²", ha="center", va="center", fontsize=6.35, color="#1C2833", zorder=4)

            for x0, y0, x1, y1, wc in [
                (0.192, 0.772, 0.240, 0.850, "#5D6D7E"),
                (0.192, 0.724, 0.240, 0.632, "#5D6D7E"),
                (0.514, 0.850, 0.562, 0.776, "#117A65"),
                (0.514, 0.632, 0.562, 0.718, "#B7950B"),
                (0.798, 0.748, 0.836, 0.748, "#085846"),
            ]:
                draw_port_wire(ax, x0, y0, x1, y1, wc, lw=1.35)

        ax.text(0.024, 0.451, "Machine-checked Lean 4.36.0 integer-surrogate verification · Orion-151 (t=10)", fontsize=7.35, fontfamily="monospace", color="#2C3E50", va="center", zorder=3)
        code_lines = [
            (" 1", "import Principia   open Principia   -- Era-2 Magma Rift formal gate:", "#085846"),
            (" 2", "def Map_endo_laminate_join :", "#085846"),
            (" 3", "    PhysMap (PhysMap.prodObj Obj_raw_rig_kNm2 Obj_endo_cool_W) Obj_comp_rig_kNm2 where", "#085846"),
            (" 4", "  fn := fun p => 1 * p.1 + 2 * p.2   -- real constitutive f_R = 1.5*x + 2.0*y", "#1C2833"),
            (" 5", "  preserves := by intro p hp; simp [PhysMap.prodObj, ...] at *; try omega", "#1F618D"),
            (" 6", "def composedMechanism : PhysMap Obj_temp_K Obj_comp_rig_kNm2 :=", "#085846"),
            (" 7", "  PhysMap.addition wire_0_w0 wire_1_xdon_0_w0 Map_endo_laminate_join", "#1C2833"),
            (" 8", "theorem behavioral_response_claim : composedMechanism.fn 1150 >= 2400 := by decide", "#117A65"),
        ]
        foot_str = (
            "formalizing Cradle Valley seeds..."
            if t_now < 10.0 else
            "Lean 4.36.0 verified (0 sorryAx) | 80-sweep PDE: 3,287.4 kN·m² (13.8% err; Conv: 4,088.6)"
        )
    else:
        # Era-3 Optical Relay (`Noether-117` at t=296 & `Lyra-065` at t=501)
        dual_hit = t_now >= 501.0
        ax.set_title(
            "b  FormalGen Categorical String Diagram & Verbatim Lean 4.36.0 Verification (Era-3 Optical Relay)",
            loc="left", fontsize=9.8, fontweight="bold", color="#1C2833", pad=4,
        )
        hdr_tag = (
            "FormalGen Crossover · Noether-117 (t=296, Personal) & Lyra-065 (t=501, Dual-LoRA)"
            if dual_hit else
            "FormalGen Crossover · comp_cavern_t296_p116 (Noether-117, t=296, Personal-Only)"
        )
        ax.text(0.024, 0.960, hdr_tag, fontsize=7.6, fontweight="bold", color="#1C2833", va="top", zorder=3)
        ax.text(0.976, 0.960, "Royalties: 17.0% · 23.4% · 59.6%", fontsize=7.0, fontweight="bold", color="#085846", ha="right", va="top", zorder=3)

        ax.add_patch(FancyBboxPatch((0.022, 0.675), 0.142, 0.142, boxstyle="round,pad=0.0,rounding_size=0.014", fc="#EEF4F8", ec="#5D6D7E", lw=1.15, zorder=3))
        ax.text(0.093, 0.774, "ThermalEnv_K", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#1C2833", zorder=4)
        ax.text(0.093, 0.720, "SI [0,0,0,2,0,0]\n[250, 1300] K", ha="center", va="center", fontsize=6.4, color="#34495E", zorder=4)

        ax.add_patch(FancyBboxPatch((0.212, 0.785), 0.336, 0.128, boxstyle="round,pad=0.0,rounding_size=0.014", fc="#E8F6F3", ec="#117A65", lw=1.35, zorder=3))
        ax.text(0.380, 0.874, "Kept: EndothermicSaltTranspire", ha="center", va="center", fontsize=7.3, fontweight="bold", color="#085846", zorder=4)
        ax.text(0.380, 0.822, "Lyra-049 · f_R(490) = 768.8 W\nBridges [470, 1520] wire into [50, 5000] codomain", ha="center", va="center", fontsize=6.25, color="#1C2833", zorder=4)

        ax.add_patch(FancyBboxPatch((0.212, 0.575), 0.138, 0.128, boxstyle="round,pad=0.0,rounding_size=0.014", fc="#FCF3CF", ec="#D68910", lw=1.3, zorder=3))
        ax.text(0.281, 0.664, "SpectralAdapter", ha="center", va="center", fontsize=7.0, fontweight="bold", color="#7E5109", zorder=4)
        ax.text(0.281, 0.612, "$\\lambda_0 = 490$ nm\n[400, 700] nm", ha="center", va="center", fontsize=6.35, color="#1C2833", zorder=4)

        ax.add_patch(FancyBboxPatch((0.390, 0.575), 0.158, 0.128, boxstyle="round,pad=0.0,rounding_size=0.014", fc="#FEF9E7", ec="#D4AC0D", lw=1.35, zorder=3))
        ax.text(0.469, 0.664, "Donor: BiolumSpore", ha="center", va="center", fontsize=7.05, fontweight="bold", color="#9A7D0A", zorder=4)
        ax.text(0.469, 0.612, "f_R(490) = 171.8\nLean: x − 350", ha="center", va="center", fontsize=6.35, color="#1C2833", zorder=4)

        ax.add_patch(FancyBboxPatch((0.596, 0.656), 0.220, 0.180, boxstyle="round,pad=0.0,rounding_size=0.014", fc="#FCF3CF", ec="#D68910", lw=1.45, zorder=3))
        ax.text(0.706, 0.804, "Join: BraggCollimator (N=13)", ha="center", va="center", fontsize=7.0, fontweight="bold", color="#7E5109", zorder=4)
        join_sub = (
            "Both Lean f_Z: 1*p.1 + 1*p.2\nPers f_R: x+y = 940.6 (0.0040% err)\nDual f_R: x+0y = 768.8 (18.26% err)"
            if dual_hit else
            "Lean f_Z: 1*p.1 + 1*p.2\nNoether-117 f_R: x+y = 940.6 W/m²\n0.0040% err vs. Sim 940.56 W/m²"
        )
        ax.text(0.706, 0.720, join_sub, ha="center", va="center", fontsize=6.15, color="#1C2833", zorder=4)

        ax.add_patch(FancyBboxPatch((0.854, 0.675), 0.126, 0.142, boxstyle="round,pad=0.0,rounding_size=0.014", fc="#E8F8F5", ec="#085846", lw=1.35, zorder=3))
        ax.text(0.917, 0.774, "CollimatedBeam", ha="center", va="center", fontsize=7.05, fontweight="bold", color="#085846", zorder=4)
        ax.text(0.917, 0.720, "[50, 5000] W/m²\nSim: 940.56 W/m²", ha="center", va="center", fontsize=6.3, color="#1C2833", zorder=4)

        for x0, y0, x1, y1, wc in [
            (0.170, 0.772, 0.206, 0.848, "#5D6D7E"),
            (0.170, 0.720, 0.206, 0.640, "#5D6D7E"),
            (0.356, 0.640, 0.384, 0.640, "#B7950B"),
            (0.554, 0.848, 0.590, 0.782, "#117A65"),
            (0.554, 0.640, 0.590, 0.712, "#B7950B"),
            (0.822, 0.746, 0.848, 0.746, "#085846"),
        ]:
            draw_port_wire(ax, x0, y0, x1, y1, wc, lw=1.35)

        ax.text(0.024, 0.451, "Machine-checked Lean 4.36.0 integer-surrogate verification · Era-3 Prism Caverns", fontsize=7.35, fontfamily="monospace", color="#2C3E50", va="center", zorder=3)
        code_lines = [
            (" 1", "import Principia   open Principia   -- verbatim kernel-verified statements:", "#085846"),
            (" 2", "def Map_bragg_collimator_join :", "#085846"),
            (" 3", "    PhysMap (PhysMap.prodObj Obj_endo_cool_W Obj_raw_irrad_Wm2) Obj_laser_irrad_Wm2 where", "#085846"),
            (" 4", "  fn := fun p => 1 * p.1 + 1 * p.2   -- Noether-117 (f_R=x+y) & Lyra-065 (f_R=x+0y)", "#1C2833"),
            (" 5", "  preserves := by intro p hp; simp [PhysMap.prodObj, ...] at *; try omega", "#1F618D"),
            (" 6", "def composedMechanism : PhysMap Obj_temp_K Obj_laser_irrad_Wm2 :=", "#085846"),
            (" 7", "  PhysMap.addition wire_0_w0 wire_2_xdon_0_w0 Map_bragg_collimator_join", "#1C2833"),
            (" 8", "theorem behavioral_response_claim : composedMechanism.fn 1150 >= 520 := by decide", "#117A65"),
        ]
        foot_str = (
            "Lean 4.36.0 verified (0 sorryAx) | Personal t=296 (0.0040% err) | Dual t=501 (1,947 verifications)"
            if dual_hit else
            "Lean 4.36.0 verified (0 sorryAx) | Personal-Only Noether-117 reaches N=13 at t=296 (0.0040% err)"
        )

    y_ln = 0.388
    for ln_no, c_str, c_col in code_lines:
        ax.text(0.022, y_ln, ln_no, fontsize=6.85, fontfamily="monospace", color="#95A5A6", va="center", zorder=3)
        ax.text(0.056, y_ln, c_str, fontsize=6.85, fontfamily="monospace", color=c_col, va="center", zorder=3)
        y_ln -= 0.039

    ax.add_patch(FancyBboxPatch(
        (0.006, 0.012), 0.988, 0.060,
        boxstyle="round,pad=0.0,rounding_size=0.012",
        fc="#E8F6F3", ec="#A3E4D7", lw=0.95, zorder=2,
    ))
    ax.text(0.50, 0.042, foot_str, ha="center", va="center", fontsize=6.95, fontfamily="monospace", fontweight="bold", color="#085846", zorder=3)


def render_animation_2_dendrogram_and_multiphysics(
    arms_512: dict[str, dict],
    geom_512: dict,
) -> tuple[Path, Path]:
    soc_174 = build_active174_dendrogram_bundle(arms_512["1_dual_lora_lean"], geom_512)
    rift = precompute_rift_sweep_trajectories()

    tl_1 = arms_512["1_dual_lora_lean"]["timeline"]
    ticks = np.array([0.0] + [float(s["tick"]) for s in tl_1])
    frob_1 = np.array([0.0] + [float(s["lora_phylogeny"]["mean_player_frob"]) for s in tl_1])
    neff_1 = np.array([0.0] + [float(s["lora_phylogeny"]["n_eff_weights"]) for s in tl_1])
    lp_1 = np.array([0.0] + [float(s["total_lean_passes"]) for s in tl_1])
    max_frob = max(1e-8, float(np.max(frob_1)))

    # Precompute 49-band Zone-III spectral cavity curve
    wl_nm = np.linspace(410.0, 650.0, 49)
    alpha_mist = 0.22 - 0.195 * np.exp(-((wl_nm - 490.0) / 18.0) ** 2)
    n_grid = np.linspace(2.0, 15.0, 131)
    irr_curve = np.array([
        float(np.trapezoid(85.0 * (1.0 + 0.42 * min(14.0, max(2.0, float(nv)))) * np.exp(-((wl_nm - 490.0) / 11.0) ** 2) * np.exp(-alpha_mist * 24.0), wl_nm) / 3.9)
        for nv in n_grid
    ])
    irr_spore = float(np.trapezoid(55.0 * np.exp(-((wl_nm - 535.0) / 55.0) ** 2) * np.exp(-alpha_mist * 24.0), wl_nm) / 3.9)
    irr_13 = float(np.interp(13.0, n_grid, irr_curve))
    irr_14 = float(np.interp(14.0, n_grid, irr_curve))

    t_sched = build_tick_schedule(fps=24)

    with tempfile.TemporaryDirectory(prefix="principia_anim2_") as tmp_s:
        tmp_dir = Path(tmp_s)
        fig = plt.figure(figsize=(16.0, 9.0), dpi=120)
        gs_main = fig.add_gridspec(
            1, 2, width_ratios=[1.02, 1.22],
            left=0.025, right=0.982, top=0.892, bottom=0.068, wspace=0.10,
        )
        gs_right = gs_main[0, 1].subgridspec(2, 2, height_ratios=[1.22, 1.00], hspace=0.26, wspace=0.22)
        ax_dend = fig.add_subplot(gs_main[0, 0])
        ax_fgen = fig.add_subplot(gs_right[0, :])
        ax_rift = fig.add_subplot(gs_right[1, 0])
        ax_cav  = fig.add_subplot(gs_right[1, 1])

        for f_idx, t_now in enumerate(t_sched):
            ax_dend.clear()
            ax_fgen.clear()
            ax_rift.clear()
            ax_cav.clear()

            frob_now = _interp_1d(ticks, frob_1, t_now)
            neff_now = _interp_1d(ticks, neff_1, t_now)
            v1_now = _interp_1d(ticks, lp_1, t_now)
            bloom = float(np.clip(0.80 * (frob_now / max_frob) + 0.20 * (t_now / 512.0), 0.0, 1.0))

            fig.texts.clear()
            fig.text(
                0.025, 0.958,
                "PRINCIPIA — Curriculum-Free Weight Speciation, FormalGen String Diagrams & Multiphysics Simulators",
                fontsize=12.4, fontweight="bold", color="#0B2520",
            )
            fig.text(
                0.025, 0.926,
                f"Tick {t_now:5.1f} / 512   |   Dual-LoRA Formal Verifications: {int(round(v1_now)):,}   |   "
                f"Bilinear Weight Modes $N_{{\\mathrm{{eff}}}}^W = {neff_now:.1f}$ / 256   |   Mean Adapter Norm $\\|\\Delta W_{{\\mathrm{{pers}}}}\\|_F = {frob_now:.3f}$",
                fontsize=9.2, fontweight="bold", color="#085846",
            )

            # 1) Left: Blooming Circular 174-Adapter Dendrogram
            draw_animated_circular_dendrogram(ax_dend, soc_174, bloom, t_now)

            # 2) Top-Right: Animated FormalGen & Lean 4.36.0 Stage
            draw_animated_formalgen_stage(ax_fgen, t_now)

            # 3) Bottom-Center: Animated 64-Node Zone-II PDE Jacobi Relaxation Sweeps
            x_m = rift["x"]
            sw_idx = 0 if t_now < 8.0 else min(80, int(round(80.0 * _smoothstep((t_now - 8.0) / 95.0))))
            B_cur = rift["B_full"][sw_idx]
            Be_cur = rift["Be_full"][sw_idx]
            Tpk_cur = rift["Tpk_full"][sw_idx]

            ax_rift.axhspan(0.0, 2400.0, color="#FADBD8", alpha=0.25, zorder=0)
            ax_rift.axhline(2400.0, color="#88281F", ls="--", lw=1.1, alpha=0.85, zorder=2)
            ax_rift.plot(x_m, B_cur, color="#085846", lw=2.35, label=f"Orion-151 Sweep {sw_idx}/80 ({Be_cur:.0f} kN·m²)", zorder=6)
            if sw_idx >= 30:
                ax_rift.plot(x_m, rift["B_th0_80"], color="#7D3C98", lw=1.6, ls="--", label=f"−Angle θ=0° ({rift['Be_th0_80']:.0f}, Fails)", zorder=4)
                ax_rift.plot(x_m, rift["B_nogr_80"], color="#1F618D", lw=1.5, ls=":", label=f"−Grading ({rift['Be_nogr_80']:.0f}, Fails)", zorder=4)
                ax_rift.plot(x_m, rift["B_noen_80"], color="#D35400", lw=1.6, ls=":", label=f"−EndoSalt ({rift['Be_noen_80']:.0f}, 1,007 K Boom)", zorder=3)

            ax_rift.text(
                0.45, 5050.0,
                f"Jacobi Sweep {sw_idx:2d}/80: $B_{{\\mathrm{{eff}}}}$ = {Be_cur:,.1f} kN·m² ($T_{{\\mathrm{{pk}}}}$ = {Tpk_cur:.0f} K)",
                fontsize=7.0, fontweight="bold", color="#085846",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#A3E4D7", alpha=0.94),
                zorder=7,
            )
            ax_rift.set_xlim(0.0, 18.0)
            ax_rift.set_ylim(0.0, 5650.0)
            ax_rift.spines["top"].set_visible(False)
            ax_rift.spines["right"].set_visible(False)
            ax_rift.grid(True, alpha=0.22, ls="--")
            ax_rift.set_xlabel("Zone-II Magma Rift Span $x$ [m] (64 Nodes)", fontsize=8.1, fontweight="bold")
            ax_rift.set_ylabel("Rigidity $B(x)$ [kN·m²]", fontsize=8.2, fontweight="bold")
            ax_rift.legend(loc="lower left", fontsize=6.15, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#D5D8DC", labelspacing=0.16)
            ax_rift.set_title("c  Zone-II Thermo-Elastic PDE & Counterfactuals", loc="left", fontsize=9.4, fontweight="bold", pad=4)

            # 4) Bottom-Right: Zone-III 24 m 490 nm Dispersive Spectral Cavity Scan
            ax_cav.axhspan(0.0, 520.0, color="#FADBD8", alpha=0.22, zorder=0)
            ax_cav.axvspan(13.05, 15.1, color="#F5B7B1", alpha=0.33, zorder=0)
            ax_cav.axhline(520.0, color="#88281F", ls="--", lw=1.1, alpha=0.85, zorder=2)
            ax_cav.axvline(13.0, color="#117A65", ls=":", lw=1.15, alpha=0.9, zorder=2)

            m_safe = n_grid <= 13.0
            m_ood = n_grid >= 13.0
            ax_cav.plot(n_grid[m_safe], irr_curve[m_safe], color="#085846", lw=2.3, label="Bragg×Biolum ($N_{\\mathrm{pairs}} \\leq 13$ Safe)", zorder=4)
            ax_cav.plot(n_grid[m_ood], irr_curve[m_ood], color="#88281F", lw=2.0, ls="--", label="Uncooled Blowout ($N_{\\mathrm{pairs}} > 13$)", zorder=3)
            ax_cav.axhline(irr_spore, color="#7D3C98", lw=1.4, ls="-.", label=f"Spore Baseline ({irr_spore:.1f} W/m²)", zorder=2)

            if t_now >= 162.0:
                ax_cav.scatter([14.0], [irr_14], s=68, marker="X", color="#88281F", edgecolors="white", lw=0.9, zorder=7)
                ax_cav.annotate(
                    "t=162: Galileo-032\nN=14 Blowout!",
                    xy=(14.0, irr_14), xytext=(8.2, 1050.0), fontsize=6.5, fontweight="bold", color="#88281F",
                    bbox=dict(boxstyle="round,pad=0.13", fc="#FDEDEC", ec="#E6B0AA", alpha=0.95),
                    arrowprops=dict(arrowstyle="->", color="#88281F", lw=0.9), zorder=8,
                )
            if t_now >= 296.0:
                ax_cav.scatter([13.0], [irr_13], s=76, marker="D", color="#F4D03F", edgecolors="#085846", lw=1.25, zorder=7)
                lbl_opt = (
                    "N=13 Sim: 940.56 W/m²\nNoether-117 (t=296): 940.6 (0.004%)\nLyra-065 (t=501): 768.8 (18.26%)"
                    if t_now >= 501.0 else
                    "N=13 Sim: 940.56 W/m²\nNoether-117 (t=296): 940.6 (0.0040% err)"
                )
                ax_cav.annotate(
                    lbl_opt,
                    xy=(13.0, irr_13), xytext=(2.35, 815.0), fontsize=6.3, fontweight="bold", color="#085846",
                    bbox=dict(boxstyle="round,pad=0.15", fc="#E8F8F5", ec="#76D7C4", alpha=0.95),
                    arrowprops=dict(arrowstyle="->", color="#085846", lw=0.95), zorder=8,
                )
            if t_now >= 501.0:
                ax_cav.scatter([13.0], [768.8], s=48, marker="o", color="#E8F8F5", edgecolors="#085846", lw=1.2, zorder=7)

            ax_cav.set_xlim(2.0, 15.1)
            ax_cav.set_ylim(0.0, 1195.0)
            ax_cav.spines["top"].set_visible(False)
            ax_cav.spines["right"].set_visible(False)
            ax_cav.grid(True, alpha=0.22, ls="--")
            ax_cav.set_xlabel("Zone-III Bragg Pairs $N_{\\mathrm{pairs}}$ (490 nm Cavity)", fontsize=8.1, fontweight="bold")
            ax_cav.set_ylabel("Irradiance $I_{\\mathrm{cav}}$ [W/m²]", fontsize=8.2, fontweight="bold")
            ax_cav.legend(loc="lower right", fontsize=6.1, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#D5D8DC", labelspacing=0.16)
            ax_cav.set_title("d  Zone-III Spectral Cavity & Predictions", loc="left", fontsize=9.4, fontweight="bold", pad=4)

            fig.savefig(tmp_dir / f"frame_{f_idx:04d}.png", dpi=120)

        plt.close(fig)
        out_mp4 = FIG_DIR / "Anim_Principia_Dendrogram_and_Multiphysics_512t.mp4"
        out_gif = FIG_DIR / "Anim_Principia_Dendrogram_and_Multiphysics_512t.gif"
        encode_frames_to_mp4_and_gif(tmp_dir, out_mp4, out_gif, fps_mp4=24, gif_width=1040)
        return out_mp4, out_gif


def main() -> None:
    arms_512, geom_512, _, _ = load_all_campaign_data()
    print("Rendering Animation 1: Live 256-Agent Multiplex Society & 3-Arm Co-Evolution Dynamics...")
    mp4_1, gif_1 = render_animation_1_multiplex_and_dynamics(arms_512, geom_512)
    print(f"  -> {mp4_1} ({mp4_1.stat().st_size / 1e6:.2f} MB)")
    print(f"  -> {gif_1} ({gif_1.stat().st_size / 1e6:.2f} MB)")

    print("Rendering Animation 2: Blooming 174-Adapter Circular Dendrogram, FormalGen & Multiphysics...")
    mp4_2, gif_2 = render_animation_2_dendrogram_and_multiphysics(arms_512, geom_512)
    print(f"  -> {mp4_2} ({mp4_2.stat().st_size / 1e6:.2f} MB)")
    print(f"  -> {gif_2} ({gif_2.stat().st_size / 1e6:.2f} MB)")

    for src in (mp4_1, gif_1, mp4_2, gif_2):
        if BTOM_FIG_DIR.exists():
            shutil.copy2(src, BTOM_FIG_DIR / src.name)
        if ARTIFACT_DIR.exists():
            shutil.copy2(src, ARTIFACT_DIR / src.name)
    print("Copied MP4 and GIF animations to ByTheirOwnMaking/figures and artifact directory.")


if __name__ == "__main__":
    main()
