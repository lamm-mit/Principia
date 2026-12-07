"""
principia.world.seed_phenomena
==============================
Wild natural phenomena scattered across the 5 biomes of PRINCIPIA, plus the open-ended
compositional synthesis generator that constructs genuinely novel `FormalGen` mutations
(`Addition`, `Substitution`, `Crossover`) with exact typed codomains verified in `Lean 4`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from principia.formal.diagrams import (
    DIM_1,
    DIM_CURRENT,
    DIM_FLEXURAL_RIG,
    DIM_IRRADIANCE,
    DIM_POWER,
    DIM_PRESSURE,
    DIM_TEMP,
    CompositionDiagram,
    TypedMap,
    TypedObject,
    WiringStep,
)
from principia.formal.mutations import apply_crossover

# Input & Seed Physical State Spaces (6D SI dimensions + exact integer domain bounds for Lean 4)
OBJ_TEMP = TypedObject("temp_K", "ThermalEnv_K", DIM_TEMP, 250, 1300, 1150, 1.0)
OBJ_RAW_RIGIDITY = TypedObject("raw_rig_kNm2", "NaturalReedRigidity_kNm2", DIM_FLEXURAL_RIG, 50, 4000, 700, 1.0)
OBJ_TILT_WORK = TypedObject("tilt_work_W", "PhototropicSwellingWork_W", DIM_POWER, 50, 3000, 1270, 1.0)
OBJ_COOL_FLUX = TypedObject("endo_cool_W", "EndothermicLatentSink_W", DIM_POWER, 50, 3000, 1370, 1.0)
OBJ_COMP_RIGIDITY = TypedObject("comp_rig_kNm2", "EngineeredSpanRigidity_kNm2", DIM_FLEXURAL_RIG, 150, 15000, 3440, 1.0)

OBJ_WAVE_NM = TypedObject("wavelength_nm", "OpticalBand_nm", DIM_1, 400, 700, 490, 1.0)
OBJ_RAW_IRRAD = TypedObject("raw_irrad_Wm2", "SporeIrradiance_Wm2", DIM_IRRADIANCE, 10, 600, 140, 1.0)
OBJ_GAIN = TypedObject("cavity_q", "BraggCavityGainIdx", DIM_1, 20, 400, 180, 0.05)
OBJ_LASER_IRRAD = TypedObject("laser_irrad_Wm2", "CollimatedBeam_Wm2", DIM_IRRADIANCE, 50, 5000, 740, 1.0)

OBJ_SURGE_A = TypedObject("surge_current_A", "StormImpulse_A", DIM_CURRENT, 50, 1000, 420, 1.0)
OBJ_RAW_PIEZO_KW = TypedObject("raw_piezo_kW", "UnshuntedPiezo_kW", DIM_POWER, 20, 2200, 840, 1.0)
OBJ_DAMP_Q = TypedObject("shunt_resonance", "InductiveShuntGainIdx", DIM_1, 60, 1200, 500, 0.01)
OBJ_GRID_KW = TypedObject("grid_power_kW", "RectifiedGridPower_kW", DIM_POWER, 200, 12000, 3180, 1.0)

OBJ_DRIVE = TypedObject("collider_drive", "ColliderBusInput", DIM_POWER, 10, 500, 100, 1.0)
OBJ_SUPER_FLUX = TypedObject("super_flux_idx", "MeissnerFluxState", DIM_PRESSURE, 20, 2000, 300, 1.0)
OBJ_LUMINOSITY = TypedObject("luminosity_idx", "ColliderLuminosity", DIM_PRESSURE, 100, 25000, 1480, 1.0)


@dataclass(frozen=True)
class WildPhenomenon:
    phenom_id: str
    name: str
    biome: str
    required_instrument: str | None
    description: str
    seed_diagram: CompositionDiagram


def build_wild_phenomena_catalog() -> dict[str, WildPhenomenon]:
    """Returns the 8 wild natural phenomena auto-formalizable across the 5 biomes."""
    area_moment_dim = DIM_FLEXURAL_RIG.div(DIM_PRESSURE)

    m_reed = TypedMap(
        map_id="graded_reed_wall",
        name="RadialGradedReed",
        src=OBJ_TEMP,
        dst=OBJ_RAW_RIGIDITY,
        expr_real="max(120.0, 2150.0 - 1.45 * x)",
        lean_expr_int="1850 - x",
        params={"fiber_angle_deg": 0.0},
        provenance_color="gold",
        origin_biome="valley",
        physics_domain="mechanics",
        dim_algebra_check=(DIM_PRESSURE, "mul", area_moment_dim, DIM_FLEXURAL_RIG),
    )
    d_reed = CompositionDiagram(
        comp_id="seed_graded_reed",
        name="Seed: Radially Graded Valley Reed",
        maps=[m_reed],
        steps=[WiringStep("unary", "graded_reed_wall", "in", "w0")],
        input_obj=OBJ_TEMP,
        output_obj=OBJ_RAW_RIGIDITY,
    )

    m_photo = TypedMap(
        map_id="phototropic_reorient",
        name="PhototropicFiberSlide",
        src=OBJ_TEMP,
        dst=OBJ_TILT_WORK,
        expr_real="0.55 * x + 120.0",
        lean_expr_int="x + 120",
        params={"fiber_angle_deg": 38.0},
        provenance_color="gold",
        origin_biome="valley",
        physics_domain="bio_mechanics",
    )
    d_photo = CompositionDiagram(
        comp_id="seed_phototropic_stalk",
        name="Seed: Phototropic Fiber-Sliding Stalk",
        maps=[m_photo],
        steps=[WiringStep("unary", "phototropic_reorient", "in", "w0")],
        input_obj=OBJ_TEMP,
        output_obj=OBJ_TILT_WORK,
    )

    m_endo = TypedMap(
        map_id="endothermic_salt_phase",
        name="EndothermicSaltTranspire",
        src=OBJ_TEMP,
        dst=OBJ_COOL_FLUX,
        expr_real="1.12 * x + 220.0",
        lean_expr_int="x + 220",
        params={"endo_flux_gain": 1.42},
        provenance_color="gold",
        origin_biome="rift",
        physics_domain="phase_chemistry",
    )
    d_endo = CompositionDiagram(
        comp_id="seed_endothermic_salt",
        name="Seed: Endothermic Salt-Hydrate Vent",
        maps=[m_endo],
        steps=[WiringStep("unary", "endothermic_salt_phase", "in", "w0")],
        input_obj=OBJ_TEMP,
        output_obj=OBJ_COOL_FLUX,
    )

    m_spore = TypedMap(
        map_id="biolum_spore_emit",
        name="BioluminescentSpore",
        src=OBJ_WAVE_NM,
        dst=OBJ_RAW_IRRAD,
        expr_real="0.32 * x + 15.0",
        lean_expr_int="x - 350",
        provenance_color="gold",
        origin_biome="valley",
        physics_domain="optics",
    )
    d_spore = CompositionDiagram(
        comp_id="seed_biolum_spore",
        name="Seed: Narrowband Bioluminescent Spore",
        maps=[m_spore],
        steps=[WiringStep("unary", "biolum_spore_emit", "in", "w0")],
        input_obj=OBJ_WAVE_NM,
        output_obj=OBJ_RAW_IRRAD,
    )

    m_bragg = TypedMap(
        map_id="bragg_quartz_stack",
        name="BirefringentBraggStack",
        src=OBJ_WAVE_NM,
        dst=OBJ_GAIN,
        expr_real="max(2.0, 12.0 - 0.01 * abs(x - 490.0))",
        lean_expr_int="180",
        params={"bragg_pairs": 9.0},
        provenance_color="gold",
        origin_biome="caverns",
        physics_domain="wave_physics",
    )
    d_bragg = CompositionDiagram(
        comp_id="seed_bragg_quartz",
        name="Seed: Birefringent Bragg Quartz Stack",
        maps=[m_bragg],
        steps=[WiringStep("unary", "bragg_quartz_stack", "in", "w0")],
        input_obj=OBJ_WAVE_NM,
        output_obj=OBJ_GAIN,
    )

    m_piezo = TypedMap(
        map_id="piezo_basalt_transduce",
        name="PiezoBasaltColumn",
        src=OBJ_SURGE_A,
        dst=OBJ_RAW_PIEZO_KW,
        expr_real="1.35 * x + 80.0",
        lean_expr_int="2 * x",
        provenance_color="gold",
        origin_biome="peaks",
        physics_domain="piezoelectrics",
    )
    d_piezo = CompositionDiagram(
        comp_id="seed_piezo_basalt",
        name="Seed: Piezoelectric Basalt Pillar",
        maps=[m_piezo],
        steps=[WiringStep("unary", "piezo_basalt_transduce", "in", "w0")],
        input_obj=OBJ_SURGE_A,
        output_obj=OBJ_RAW_PIEZO_KW,
    )

    m_induct = TypedMap(
        map_id="inductive_lode_shunt",
        name="InductiveRLShunt",
        src=OBJ_SURGE_A,
        dst=OBJ_DAMP_Q,
        expr_real="5.0",
        lean_expr_int="500",
        params={"shunt_q": 4.8},
        provenance_color="gold",
        origin_biome="peaks",
        physics_domain="electromagnetics",
    )
    d_induct = CompositionDiagram(
        comp_id="seed_inductive_shunt",
        name="Seed: Inductive Lodestone RL-Shunt",
        maps=[m_induct],
        steps=[WiringStep("unary", "inductive_lode_shunt", "in", "w0")],
        input_obj=OBJ_SURGE_A,
        output_obj=OBJ_DAMP_Q,
    )

    m_super = TypedMap(
        map_id="supercond_perovskite",
        name="CryoPerovskiteVein",
        src=OBJ_DRIVE,
        dst=OBJ_SUPER_FLUX,
        expr_real="2.4 * x + 60.0",
        lean_expr_int="3 * x",
        provenance_color="gold",
        origin_biome="collider",
        physics_domain="quantum_cond_mat",
    )
    d_super = CompositionDiagram(
        comp_id="seed_supercond_perov",
        name="Seed: Superconducting Perovskite Vein",
        maps=[m_super],
        steps=[WiringStep("unary", "supercond_perovskite", "in", "w0")],
        input_obj=OBJ_DRIVE,
        output_obj=OBJ_SUPER_FLUX,
    )

    items = [
        WildPhenomenon("wild_reed", "Radially Graded Valley Reeds", "valley", None, "Natural hollow stalks with radial density gradient.", d_reed),
        WildPhenomenon("wild_phototrop", "Phototropic Sun-Stalks", "valley", None, "Differential swelling that reorients wall fibers.", d_photo),
        WildPhenomenon("wild_endo_salt", "Endothermic Salt-Hydrate Vent", "valley", "calorimeter", "Absorbs latent enthalpy above 460 K without melting.", d_endo),
        WildPhenomenon("wild_spore", "Bioluminescent Creek Spores", "valley", None, "Weak green-cyan narrowband chemoluminescence.", d_spore),
        WildPhenomenon("wild_bragg_quartz", "Birefringent Quartz Geode", "rift", "spectrometer", "Periodic refractive lamellae with 490 nm Bragg stopband.", d_bragg),
        WildPhenomenon("wild_piezo_basalt", "Piezoelectric Basalt Pillar", "rift", None, "Generates high voltage under acoustic/wind shock.", d_piezo),
        WildPhenomenon("wild_inductive_lode", "Inductive Lodestone Vein", "caverns", "oscilloscope", "Natural ferromagnetic coil core damping high-dV/dt spikes.", d_induct),
        WildPhenomenon("wild_supercond", "Cryo-Perovskite Summit Vein", "peaks", "oscilloscope", "Zero-resistance Meissner state below Tc = 118 K.", d_super),
    ]
    return {w.phenom_id: w for w in items}


def parse_strict_lean_int_expr(raw: str | None, is_binary: bool) -> str | None:
    """Strictly validates LLM-authored Lean integer arithmetic (`2x + 3y` -> `2*p.1 + 3*p.2`).
    Returns `None` on missing, non-integer, division `/`, inequality `>=`, or unparseable syntax
    (NEVER substitutes a passing default expression)."""
    if not raw or not isinstance(raw, str):
        return None
    import re
    s = raw.strip()
    if len(s) > 90 or not s:
        return None
    # Reject inequalities, assignments, division, or decimals immediately
    if any(tok in s for tok in (">=", "<=", "=", "/", "<", ">")) or re.search(r"\d+\.\d+", s):
        return None
    s = s.replace("p_1", "p.1").replace("p_2", "p.2").replace("P.1", "p.1").replace("P.2", "p.2")
    s = re.sub(r"(\d)\s*(p\.1|p\.2|[xXyY])\b", r"\1 * \2", s)
    if is_binary:
        s = re.sub(r"\b[xX]\b", "p.1", s)
        s = re.sub(r"\b[yY]\b", "p.2", s)
    allowed = re.compile(r"^[0-9xXpP\.\s\+\-\*\(\)]+$")
    if not allowed.match(s):
        return None
    if is_binary and ("p.1" not in s or "p.2" not in s):
        return None
    if (not is_binary) and ("p.1" in s or "p.2" in s):
        return None
    # Verify balanced parentheses and valid arithmetic AST in Python over dummy ints
    check_py = s.replace("p.1", "700").replace("p.2", "300").replace("X", "700")
    try:
        from principia.formal.diagrams import _safe_eval_expr
        val = _safe_eval_expr(check_py, {"x": 700.0})
        if not (-1e9 < val < 1e9):
            return None
    except Exception:
        return None
    return s


def parse_strict_real_expr(raw: str | None, require_input_dependence: bool = True) -> str | None:
    """Strictly validates LLM-authored real algebraic formulas in `(x, y)` with ZERO default fallback."""
    if not raw or not isinstance(raw, str):
        return None
    import re
    from principia.formal.diagrams import _safe_eval_expr
    s = raw.strip()
    if not s or len(s) > 140:
        return None
    if any(tok in s for tok in (">=", "<=", "=", "<", ">")):
        return None
    s = s.replace("^", "**").replace("p.1", "x").replace("p.2", "y").replace("p_1", "x").replace("p_2", "y")
    s = re.sub(r"(\d(?:\.\d+)?)\s*([xXyY])\b", r"\1 * \2", s)
    s = s.replace("X", "x").replace("Y", "y")
    try:
        v1 = _safe_eval_expr(s, {"x": 500.0, "y": 500.0})
        v2 = _safe_eval_expr(s, {"x": 210.0, "y": 85.0})
        if not (-1e9 < v1 < 1e9 and -1e9 < v2 < 1e9):
            return None
        if require_input_dependence and abs(v1 - v2) < 1e-6:
            return None
        return s
    except Exception:
        return None


def _sanitize_lean_int_expr(raw: str | None, default_expr: str, is_binary: bool) -> str:
    """Legacy helper used only when `strict_llm_authoring=False` (synthetic `policy_lora` unit tests)."""
    parsed = parse_strict_lean_int_expr(raw, is_binary=is_binary)
    return parsed if parsed is not None else default_expr


def _sanitize_real_expr(raw: str | None, default_expr: str) -> str:
    """Legacy helper used only when `strict_llm_authoring=False` (synthetic `policy_lora` unit tests)."""
    parsed = parse_strict_real_expr(raw, require_input_dependence=False)
    return parsed if parsed is not None else default_expr


def synthesize_compositional_candidate(
    spec: dict[str, Any],
    registry: dict[str, CompositionDiagram],
    author_id: str,
    step_uid: str,
    strict_llm_authoring: bool = False,
) -> CompositionDiagram:
    """Synthesizes a candidate `CompositionDiagram` via `FormalGen` Crossover/Addition.
    When `strict_llm_authoring=True` (all real `google/gemma-4-E4B-it` runs):
      - `expr_real` and `lean_expr_int` MUST pass strict validation (raises `ValueError` otherwise, ZERO defaults!),
      - Unspecified physical `params` default to untuned natural baselines (`0.0 / 0.35 / 2.0 / 0.8`), never pre-tuned winners."""
    rec_id = str(spec.get("recipient_id", "seed_graded_reed"))
    don_id = str(spec.get("donor_id", "seed_endothermic_salt"))
    target_zone = str(spec.get("target_challenge", "zone2_magma_rift"))
    zone_default_gain = {
        "zone2_magma_rift": 2.55,
        "zone3_prism_caverns": 1.90,
        "zone4_piezo_peaks": 1.48,
        "zone5_horizon_collider": 2.04,
    }.get(target_zone, 2.0)
    gain_coeff = float(spec.get("coupling_gain", zone_default_gain))
    deliberate_bad_guard = bool(spec.get("omit_domain_guard", False))
    raw_params = spec.get("params") if isinstance(spec.get("params"), dict) else {}

    def _pfloat(key: str, strict_base: float, synth_default: float) -> float:
        val = raw_params.get(key, spec.get(key, strict_base if strict_llm_authoring else synth_default))
        try:
            return float(val)
        except Exception:
            return strict_base if strict_llm_authoring else synth_default

    recipient = registry.get(rec_id) or next(iter(registry.values()))
    donor = registry.get(don_id) or next(iter(registry.values()))
    # Canonicalize commutative (recipient, donor) ordering when players swap parent slots
    expected_donor_prefix = {
        "zone2_magma_rift": "seed_endothermic",
        "zone3_prism_caverns": "seed_bragg",
        "zone4_piezo_peaks": "seed_inductive",
        "zone5_horizon_collider": "seed_supercond",
    }.get(target_zone, "")
    if expected_donor_prefix and rec_id.startswith(expected_donor_prefix) and not don_id.startswith(expected_donor_prefix):
        recipient, donor = donor, recipient
        rec_id, don_id = don_id, rec_id
    import hashlib
    llm_lean_raw = spec.get("lean_expr_int")
    llm_real_raw = spec.get("expr_real")
    if strict_llm_authoring:
        strict_real = parse_strict_real_expr(llm_real_raw, require_input_dependence=True)
        if strict_real is None:
            raise ValueError("invalid_formula_syntax")
        strict_lean = parse_strict_lean_int_expr(llm_lean_raw, is_binary=True)
        if strict_lean is None:
            raise ValueError("invalid_lean_syntax")
    else:
        strict_real = None
        strict_lean = None

    content_tag = hashlib.sha256(
        f"{rec_id}:{don_id}:{target_zone}:{deliberate_bad_guard}:{llm_lean_raw}:{llm_real_raw}:{sorted(raw_params.items())}".encode("utf-8")
    ).hexdigest()[:8]

    if target_zone == "zone2_magma_rift":
        default_real = f"max(150.0, 0.85 * x + {gain_coeff:.3f} * y)"
        default_lean = "p.1 - 4 * p.2" if deliberate_bad_guard else "p.1 + 2 * p.2"
        asm = TypedMap(
            map_id=f"endo_laminate_asm_{content_tag}",
            name=str(spec.get("map_name", "EndoGradedLaminateJoin"))[:36],
            src=recipient.output_obj,
            src2=donor.output_obj,
            dst=OBJ_COMP_RIGIDITY,
            expr_real=strict_real if strict_real is not None else _sanitize_real_expr(llm_real_raw, default_real),
            lean_expr_int=strict_lean if strict_lean is not None else _sanitize_lean_int_expr(llm_lean_raw, default_lean, is_binary=True),
            params={
                "fiber_angle_deg": _pfloat("fiber_angle_deg", 0.0, 36.0),
                "endo_flux_gain": _pfloat("endo_flux_gain", 0.35, 1.45),
            },
            origin_biome="rift",
            physics_domain="thermo_mechanics",
        )
        entry = None
        if recipient.input_obj.obj_id != donor.input_obj.obj_id:
            entry = TypedMap(
                map_id=f"entry_t_{content_tag}",
                name="ThermalBridgeIn",
                src=recipient.input_obj,
                dst=donor.input_obj,
                expr_real="x",
                lean_expr_int=str(donor.input_obj.witness_int),
                origin_biome="rift",
                physics_domain="thermal",
            )
        comp = apply_crossover(
            recipient=recipient,
            donor=donor,
            entry_adapter=entry,
            assembly_or_exit_map=asm,
            new_comp_id=f"comp_rift_{step_uid}",
            new_name=spec.get("name", "Endo-Cooled Graded Laminate Viaduct"),
            author_id=author_id,
            baseline_int_floor=2400,
        )
        comp.target_zone_challenge = target_zone
        return comp

    if target_zone == "zone3_prism_caverns":
        default_real = f"max(50.0, 1.35 * x + {gain_coeff * 26.5:.2f} * y)"
        default_lean = "p.1 - 900" if deliberate_bad_guard else "2 * p.1 + 2 * p.2"
        asm = TypedMap(
            map_id=f"bragg_collimator_asm_{content_tag}",
            name=str(spec.get("map_name", "CoherentBraggCollimator"))[:36],
            src=recipient.output_obj,
            src2=donor.output_obj,
            dst=OBJ_LASER_IRRAD,
            expr_real=strict_real if strict_real is not None else _sanitize_real_expr(llm_real_raw, default_real),
            lean_expr_int=strict_lean if strict_lean is not None else _sanitize_lean_int_expr(llm_lean_raw, default_lean, is_binary=True),
            params={"bragg_pairs": _pfloat("bragg_pairs", 2.0, 9.0)},
            origin_biome="caverns",
            physics_domain="wave_optics",
        )
        entry = None
        if recipient.input_obj.obj_id != donor.input_obj.obj_id:
            entry = TypedMap(
                map_id=f"entry_opt_{content_tag}",
                name="SpectralAdapter",
                src=recipient.input_obj,
                dst=donor.input_obj,
                expr_real="490.0",
                lean_expr_int=str(donor.input_obj.witness_int),
                origin_biome="caverns",
                physics_domain="optics",
            )
        comp = apply_crossover(
            recipient=recipient,
            donor=donor,
            entry_adapter=entry,
            assembly_or_exit_map=asm,
            new_comp_id=f"comp_cavern_{step_uid}",
            new_name=spec.get("name", "Bragg-Locked Bioluminescent Laser Relay"),
            author_id=author_id,
            baseline_int_floor=520,
        )
        comp.target_zone_challenge = target_zone
        return comp

    if target_zone == "zone4_piezo_peaks":
        default_real = f"max(200.0, 2.75 * x + {gain_coeff * 165.0:.2f} * y)"
        default_lean = "p.1 - 5000" if deliberate_bad_guard else "2 * p.1 + 3 * p.2"
        asm = TypedMap(
            map_id=f"piezo_rl_spire_{content_tag}",
            name=str(spec.get("map_name", "ResonantPiezoRLHarvester"))[:36],
            src=recipient.output_obj,
            src2=donor.output_obj,
            dst=OBJ_GRID_KW,
            expr_real=strict_real if strict_real is not None else _sanitize_real_expr(llm_real_raw, default_real),
            lean_expr_int=strict_lean if strict_lean is not None else _sanitize_lean_int_expr(llm_lean_raw, default_lean, is_binary=True),
            params={
                "shunt_q": _pfloat("shunt_q", 0.8, 4.8),
                "endo_flux_gain": _pfloat("endo_flux_gain", 0.5, 1.3),
            },
            origin_biome="peaks",
            physics_domain="electro_mechanics",
        )
        entry = None
        if recipient.input_obj.obj_id != donor.input_obj.obj_id:
            entry = TypedMap(
                map_id=f"entry_pz_{content_tag}",
                name="SurgeCoupler",
                src=recipient.input_obj,
                dst=donor.input_obj,
                expr_real="420.0",
                lean_expr_int=str(donor.input_obj.witness_int),
                origin_biome="peaks",
                physics_domain="electromagnetics",
            )
        comp = apply_crossover(
            recipient=recipient,
            donor=donor,
            entry_adapter=entry,
            assembly_or_exit_map=asm,
            new_comp_id=f"comp_peaks_{step_uid}",
            new_name=spec.get("name", "Auxetic Piezo-Inductive Lightning Spire"),
            author_id=author_id,
            baseline_int_floor=2500,
        )
        comp.target_zone_challenge = target_zone
        return comp

    # Zone 5: Grand 4-Field Superconducting Horizon Collider Synthesis
    bridge_mid = f"collider_bus_adapter_{content_tag}" if strict_llm_authoring else f"cryo_bragg_grad_bridge_{content_tag}"
    m_all_bridge = TypedMap(
        map_id=bridge_mid,
        name="ColliderCryoBusAdapter",
        src=recipient.input_obj,
        dst=donor.input_obj,
        expr_real=str(float(donor.input_obj.witness_int)),
        lean_expr_int=str(donor.input_obj.witness_int),
        origin_biome="collider",
        physics_domain="thermo_wave_mechanics",
    )
    default_real_5 = f"{495.0 * gain_coeff:.2f}"
    default_lean_5 = "p.1 - 9999" if deliberate_bad_guard else "p.1 + 2 * p.2 + 800"
    asm = TypedMap(
        map_id=f"horizon_4field_core_{content_tag}",
        name=str(spec.get("map_name", "SuperconductingHorizonCore"))[:36],
        src=recipient.output_obj,
        src2=donor.output_obj,
        dst=OBJ_LUMINOSITY,
        expr_real=strict_real if strict_real is not None else _sanitize_real_expr(llm_real_raw, default_real_5),
        lean_expr_int=strict_lean if strict_lean is not None else _sanitize_lean_int_expr(llm_lean_raw, default_lean_5, is_binary=True),
        params={
            "endo_flux_gain": _pfloat("endo_flux_gain", 0.55, 1.48),
            "bragg_pairs": _pfloat("bragg_pairs", 2.0, 9.0),
            "shunt_q": _pfloat("shunt_q", 0.8, 4.8),
            "fiber_angle_deg": _pfloat("fiber_angle_deg", 0.0, 36.0),
        },
        origin_biome="collider",
        physics_domain="unified_4field",
    )
    comp = apply_crossover(
        recipient=recipient,
        donor=donor,
        entry_adapter=m_all_bridge if recipient.input_obj.obj_id != donor.input_obj.obj_id else None,
        assembly_or_exit_map=asm,
        new_comp_id=f"comp_collider_{step_uid}",
        new_name=spec.get("name", "Cryo-Bragg-Piezo Superconducting Horizon Ring"),
        author_id=author_id,
        baseline_int_floor=1000,
    )
    if not strict_llm_authoring:
        for extra_id in ("seed_graded_reed", "seed_endothermic_salt", "seed_bragg_quartz", "seed_inductive_shunt"):
            if extra_id in registry and all(m.map_id not in comp.map_by_id for m in registry[extra_id].maps):
                for em in registry[extra_id].maps:
                    comp.maps.insert(0, em.clone_with_color("pale_yellow"))
    elif len(recipient.maps) >= 2 or len(donor.maps) >= 2:
        # Multi-generation synthesis: when crossing an evolved multi-domain breakthrough (`comp_*`)
        # into the Horizon Collider, integrate unary mechanism maps from previously unlocked
        # frontier breakthroughs in the Registry (preserving upstream author_id royalties),
        # inserted at index 0 so `asm.params` strictly governs the Collider's operating point.
        for reg_cid, reg_diag in registry.items():
            if reg_cid.startswith("comp_") and reg_cid not in (rec_id, don_id):
                for hm in reg_diag.maps:
                    if hm.src2 is None and hm.map_id not in comp.map_by_id:
                        comp.maps.insert(0, hm.clone_with_color("pale_yellow"))
                        if reg_cid not in comp.parent_comp_ids:
                            comp.parent_comp_ids.append(reg_cid)
    comp.target_zone_challenge = "zone5_horizon_collider"
    return comp
