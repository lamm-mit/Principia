"""
principia.evolution.real_gemma4_runner
======================================
100% Real Generative `google/gemma-4-E4B-it` Discovery & Dual-LoRA Evolution Engine:
  - Every player (`N = 256`) executes true autoregressive token generation (`model.generate`)
    routed in parallel through `Gemma4DualLoRALinear` (`Shared SVD Trunk r<=24` + `N Personal
    Orthogonal LoRAs r=8` via `torch.bmm`).
  - Players write real JSON actions containing algebraic map equations (`expr_real`), Lean 4
    integer bounds morphisms (`lean_expr_int`), continuous multiphysics parameters (`params`),
    and Lean 4 tactic repairs (`proof_patches`).
  - Zero synthetic arm biases: identical prompts, temperature, and budgets across all arms.
  - Channel 1: Exact token-level Critic-Free GRPO + Schulman KL anchor on generated completion tokens.
  - Channel 2: Master-Apprentice Rank-8 Orthogonal SVD LoRA Crossover.
  - Channel 3: Exact token-level Shared Trunk Cross-Entropy Distillation on Dual-Oracle
    (`Lean 4.36.0` ∩ `2D Continuum PDE`) verified discoveries + QR-SVD compression.
  - Atomic live telemetry (`live_status.json`, `generations_sample.jsonl`, `.pt` LoRA checkpoints).
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from principia.evolution.gemma4_dual_lora import (
    Gemma4DualLoRALinear,
    compute_lora_phylogeny_metrics,
    select_device,
    wrap_gemma4_language_backbone,
)
from principia.world.archipelago import PlayerState, PrincipiaWorld


@dataclass
class RealGemmaRunConfig:
    arm: str = "1_dual_lora_lean"
    hf_model_id: str = "google/gemma-4-E4B-it"
    device: str = "cuda"
    n_players: int = 256
    r_pers: int = 8
    trunk_keep_rank: int = 24
    total_ticks: int = 512
    day_ticks: int = 16
    convocation_ticks: int = 32
    players_per_wave: int = 16
    max_new_tokens: int = 512
    temperature: float = 0.80
    lr_personal: float = 2e-4
    lr_trunk: float = 1.5e-4
    kl_beta: float = 0.03
    burn_library_at_tick: int | None = None
    work_dir: str = "results/real_spark2_n256"
    seed: int = 101


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def extract_first_json_object(text: str) -> dict[str, Any] | None:
    """Extracts the player's action `{...}` JSON object from raw LLM completion text,
    ignoring any `<placeholder>` fragments if multiple `{...}` blocks appear."""
    valid_dicts: list[dict[str, Any]] = []
    idx = 0
    n = len(text)
    while idx < n:
        start = text.find("{", idx)
        if start < 0:
            break
        depth = 0
        in_str = False
        esc = False
        end_pos = -1
        for cur in range(start, n):
            ch = text[cur]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end_pos = cur
                    break
        if end_pos < 0:
            break
        candidate = text[start : end_pos + 1]
        cleaned = re.sub(r",\s*\}", "}", candidate)
        for cand_str in (candidate, cleaned):
            try:
                obj = json.loads(cand_str)
                if isinstance(obj, dict):
                    valid_dicts.append(obj)
                    break
            except Exception:
                continue
        idx = end_pos + 1

    action_dicts = [
        d
        for d in valid_dicts
        if "action" in d
        and not any(isinstance(v, str) and v.strip().startswith("<") for v in d.values())
    ]
    if action_dicts:
        return action_dicts[-1]
    if valid_dicts:
        return valid_dicts[-1]
    return None


def build_scientific_player_prompt(world: PrincipiaWorld, player: PlayerState, include_public_board: bool = True) -> str:
    """Constructs the identical, zero-hint scientific world prompt for `google/gemma-4-E4B-it`."""
    open_zones = sorted(world.unlocked_zones)
    equipped = sorted(player.instruments | world.global_instruments)
    avail_wild = [
        w.phenom_id
        for w in world.wild_catalog.values()
        if w.biome in world.unlocked_zones
        and (w.required_instrument is None or w.required_instrument in (player.instruments | world.global_instruments))
        and w.phenom_id not in world.discovered_wild_ids
    ]
    craftable_inst = []
    if "calorimeter" not in world.global_instruments and "seed_graded_reed" in world.registry:
        craftable_inst.append("calorimeter")
    if "spectrometer" not in world.global_instruments and (
        "rift" in world.unlocked_zones or "seed_biolum_spore" in world.registry
    ):
        craftable_inst.append("spectrometer")
    if "oscilloscope" not in world.global_instruments and (
        "caverns" in world.unlocked_zones or "rift" in world.unlocked_zones
    ):
        craftable_inst.append("oscilloscope")

    reg_ids = list(world.registry.keys())[-32:]
    reg_specs = []
    for cid in reg_ids:
        c = world.registry[cid].comp
        dom_str = "+".join(sorted(c.distinct_domains))[:36]
        try:
            w_in = float(c.input_obj.witness_int)
            r_out = round(float(c.evaluate_real(w_in)[c.steps[-1].out_var]), 1)
        except Exception:
            r_out = 0.0
        reg_specs.append(
            f"{cid}: domain={dom_str}, out_type={c.output_obj.name}, real_out={r_out}, "
            f"lean_out∈[{c.output_obj.lower_int},{c.output_obj.upper_int}](wit={c.output_obj.witness_int})"
        )
    public_notes = []
    if include_public_board:
        for ev in world.eureka_events[-10:]:
            public_notes.append(f"{ev.get('type')}: {ev.get('comp_name', ev.get('instrument', ''))} ({ev.get('zone', '')})")

    next_ch_id = (
        "zone2_magma_rift" if "rift" not in world.unlocked_zones
        else "zone3_prism_caverns" if "caverns" not in world.unlocked_zones
        else "zone4_piezo_peaks" if "peaks" not in world.unlocked_zones
        else "zone5_horizon_collider"
    )
    challenge_specs = {
        "zone2_magma_rift": (
            "zone2_magma_rift (18m magma span at T=1150K, 4500N load, thermal softening cliff >690K; "
            "require thermo-mechanical EngineeredSpanRigidity_kNm2 B_eff >= 2400 with expr_real(x,y) within 22% of 2D PDE "
            "& Lean int codomain in [150,15000] with fn(wit)>=2400)"
        ),
        "zone3_prism_caverns": (
            "zone3_prism_caverns (24m dispersive mist at 490nm window; "
            "require wave-optical CollimatedBeam_Wm2 Irradiance >= 520 with expr_real(x,y) within 22% of Helmholtz PDE "
            "& Lean int codomain in [50,5000] with fn(wit)>=520)"
        ),
        "zone4_piezo_peaks": (
            "zone4_piezo_peaks (420A storm impulse train, RLC impedance match without breakdown; "
            "require electro-mechanical RectifiedGridPower_kW Power >= 2500 with expr_real(x,y) within 24% of coupled ODE "
            "& Lean int codomain in [200,12000] with fn(wit)>=2500)"
        ),
        "zone5_horizon_collider": (
            "zone5_horizon_collider (4-field cryo-ring Tc=118K & Lorentz hoop limit; "
            "cross an evolved multi-domain comp_* breakthrough with superconducting mechanism for "
            "ColliderLuminosity >= 1000 with expr_real(x,y) within 25% of 4-field PDE & Lean int codomain in [100,25000] with fn(wit)>=1000)"
        ),
    }
    next_ch = challenge_specs[next_ch_id]

    nb_tail = [s[:320] for s in player.notebook[-10:]] if player.notebook else ["No experiments run yet."]
    pending_lean = (
        f"{world.proof_repair_queue[0].ticket_id}: {world.proof_repair_queue[0].error_diagnostic[:550]}"
        if world.proof_repair_queue
        else "none"
    )

    assay_hint = world.latest_pde_assays.get(next_ch_id, "not yet assayed in simulator")[:700]
    if len(world.registry) < 2:
        queue_guide = "Fewer than 2 Registry parents exist; formalize visible UnformalizedWildPhenomena first."
    elif avail_wild or craftable_inst:
        queue_guide = "You may formalize UnformalizedWildPhenomena, craft an unlocked instrument, or synthesize a new composition using bare IDs from AcceptedRegistryIDs."
    else:
        queue_guide = "All currently visible wild phenomena & instruments in open zones are complete; use propose_composition with two distinct bare IDs from AcceptedRegistryIDs."
    specs_block = "\n  ".join(reg_specs) if reg_specs else "none"
    return (
        f"You are {player.player_id}, an autonomous scientist-builder in PRINCIPIA (Tick {world.tick}, Era {world.current_era}/5).\n"
        f"OpenZones: {open_zones} | EquippedInstruments: {equipped} | CraftableInstruments: {craftable_inst}\n"
        f"UnformalizedWildPhenomena: {avail_wild}\n"
        f"AcceptedRegistryIDs (pass ONLY bare ID in recipient_id/donor_id): {reg_ids}\n"
        f"RegistryDatasheets:\n  {specs_block}\n"
        f"PublicAcademyBoard: {public_notes} | SharedAssayLog: {assay_hint}\n"
        f"ActiveFrontierChallenge: {next_ch}\n"
        f"PendingLeanTicket: {pending_lean}\n"
        f"YourLabNotebook: {nb_tail}\n"
        f"QueueState: {queue_guide}\n"
        "ParameterSearchRanges: fiber_angle_deg in [0,60], endo_flux_gain in [0.2,2.0], bragg_pairs in [1,14], shunt_q in [0.5,8.0].\n\n"
        "Choose ONE scientific action and output ONLY a single valid compact JSON object (no markdown fences, no prose):\n"
        "1) Auto-formalize wild phenomenon: {\"action\":\"formalize_wild\",\"phenom_id\":\"<id>\"}\n"
        "2) Craft instrument: {\"action\":\"craft_instrument\",\"instrument\":\"calorimeter|spectrometer|oscilloscope\"}\n"
        "3) Compositional FormalGen invention: {\"action\":\"propose_composition\",\"operator\":\"crossover\","
        "\"recipient_id\":\"<bare_id_1>\",\"donor_id\":\"<bare_id_2>\","
        f"\"target_challenge\":\"{next_ch_id}\","
        "\"expr_real\":\"<explicit algebraic formula in x and y, e.g. 0.4*x + 0.6*y>\","
        "\"lean_expr_int\":\"<integer formula in p.1 and p.2 using + - * only, e.g. 2*p.1 + 5*p.2>\","
        "\"params\":{\"fiber_angle_deg\":10.0,\"endo_flux_gain\":0.5,\"bragg_pairs\":3,\"shunt_q\":1.0}}\n"
        "4) Repair Lean 4 proof: {\"action\":\"repair_lean_proof\",\"proof_patches\":{\"behavioral\":\"decide\"}}\n"
        "JSON:"
    )


def load_gemma4_text_model(model_id: str, dev: torch.device) -> tuple[nn.Module, Any]:
    """Loads `google/gemma-4-E4B-it` across Transformers 4.x/5.x and strips unused vision/audio towers."""
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import transformers
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    model = None
    for loader_name in ("AutoModelForImageTextToText", "AutoModelForConditionalGeneration", "AutoModelForCausalLM"):
        cls = getattr(transformers, loader_name, None)
        if cls is not None:
            try:
                model = cls.from_pretrained(model_id, dtype=dtype)
                break
            except Exception:
                continue
    if model is None:
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)

    # Strip multimodal encoders before moving to GPU to save ~2 GB VRAM
    inner = getattr(model, "model", model)
    for attr in ("vision_tower", "audio_tower", "multi_modal_projector"):
        if hasattr(inner, attr):
            setattr(inner, attr, None)

    model = model.to(dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return model, tok


class RealGemma4PrincipiaRunner:
    """Full free-form generative `google/gemma-4-E4B-it` + `Lean 4.36` + 2D PDE + Dual-LoRA runner."""

    def __init__(self, cfg: RealGemmaRunConfig) -> None:
        self.cfg = cfg
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        self.dev = select_device(cfg.device)
        self.work_dir = Path(cfg.work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)

        require_lean = cfg.arm != "2_dual_lora_no_lean"
        self.world = PrincipiaWorld(
            n_players=cfg.n_players,
            require_lean_verification=require_lean,
            seed=cfg.seed,
            strict_llm_authoring=True,
        )

        self.model, self.tok = load_gemma4_text_model(cfg.hf_model_id, self.dev)
        self.lora_modules: list[Gemma4DualLoRALinear] = wrap_gemma4_language_backbone(
            self.model,
            n_players=cfg.n_players,
            r_pers=cfg.r_pers,
            unload_multimodal_towers=True,
        )
        self._configure_arm_flags()
        self._capture_ref_subspace()

        self.canon_text_pairs: list[tuple[str, str]] = []
        self._last_distilled_canon_len = 0
        self.timeline: list[dict[str, Any]] = []
        self.total_tokens_generated = 0
        self.valid_json_count = 0
        self.total_decisions = 0

    def _configure_arm_flags(self) -> None:
        arm = self.cfg.arm
        for m in self.lora_modules:
            if arm == "3_frozen_rag":
                m.enable_trunk = False
                m.enable_personal = False
            elif arm == "4_shared_lora_only":
                m.enable_trunk = True
                m.enable_personal = False
            elif arm == "5_personal_loras_only":
                m.enable_trunk = False
                m.enable_personal = True
            else:
                m.enable_trunk = True
                m.enable_personal = True

    def _format_chat_prompt(self, raw_prompt: str) -> str:
        if hasattr(self.tok, "apply_chat_template"):
            try:
                return self.tok.apply_chat_template(
                    [{"role": "user", "content": raw_prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                pass
        return raw_prompt + "\n"

    def _capture_ref_subspace(self) -> None:
        for m in self.lora_modules:
            m.capturing_ref_cov = True
        sample_prompts = [
            self._format_chat_prompt(build_scientific_player_prompt(self.world, p))
            for p in self.world.players[:4]
        ]
        enc = self.tok(sample_prompts, return_tensors="pt", padding=True, truncation=True, max_length=384).to(self.dev)
        with torch.no_grad():
            _ = self.model(**enc)
        for m in self.lora_modules:
            m.capturing_ref_cov = False
            m.finalize_ref_subspace_(k_ref=6)

    def _compute_completion_logprobs(
        self,
        prompt_texts: list[str],
        completion_texts: list[str],
        player_ids_t: torch.Tensor | None,
    ) -> torch.Tensor:
        """Computes mean per-token log-probability strictly over completion tokens using row-wise
        fused cross-entropy (avoids materializing a 16 GB `[B, L, 262144]` float32 logits tensor!)."""
        full_texts = [p + c for p, c in zip(prompt_texts, completion_texts)]
        old_side = self.tok.padding_side
        self.tok.padding_side = "right"
        try:
            p_enc = self.tok(prompt_texts, padding=False, truncation=True, max_length=8192)
            f_enc = self.tok(full_texts, return_tensors="pt", padding=True, truncation=True, max_length=9216).to(self.dev)
        finally:
            self.tok.padding_side = old_side

        grad_mode = torch.is_grad_enabled()
        if grad_mode:
            self.model.train()
            if hasattr(self.model, "gradient_checkpointing_enable"):
                try:
                    self.model.gradient_checkpointing_enable(
                        gradient_checkpointing_kwargs={"use_reentrant": False}
                    )
                except TypeError:
                    self.model.gradient_checkpointing_enable()

        L_tot = int(f_enc["input_ids"].shape[1])
        min_start_idx = min(max(0, len(p_ids) - 1) for p_ids in p_enc["input_ids"])
        n_keep = max(2, L_tot - min_start_idx)

        for m in self.lora_modules:
            m.active_player_ids = player_ids_t
        try:
            try:
                out = self.model(**f_enc, use_cache=False, logits_to_keep=n_keep)
                kept_offset = L_tot - int(out.logits.shape[1])
            except TypeError:
                out = self.model(**f_enc, use_cache=False)
                kept_offset = 0
        finally:
            if not grad_mode:
                for m in self.lora_modules:
                    m.active_player_ids = None

        targets = f_enc["input_ids"][:, kept_offset + 1 :]     # [B, n_keep-1]
        attn = f_enc["attention_mask"][:, kept_offset + 1 :].float()

        # Completion-sliced row-by-row cross_entropy keeps peak vocab buffer < 120 MB even at 8K+ prompts!
        per_sample_lp: list[torch.Tensor] = []
        for b_i, p_ids in enumerate(p_enc["input_ids"]):
            rel_start = max(0, max(0, len(p_ids) - 1) - kept_offset)
            row_logits = out.logits[b_i, :-1, :].float()  # [n_keep-1, V]
            row_nll = F.cross_entropy(row_logits, targets[b_i], reduction="none")  # [n_keep-1]
            row_mask = torch.zeros_like(row_nll)
            row_mask[rel_start:] = 1.0
            row_mask = row_mask * attn[b_i]
            denom = torch.clamp(row_mask.sum(), min=1.0)
            per_sample_lp.append((-row_nll * row_mask).sum() / denom)
        del out
        return torch.stack(per_sample_lp, dim=0)

    def step_real_token_grpo_(self, rollouts: list[dict[str, Any]]) -> float:
        """Channel 1: Real Token-Level Critic-Free GRPO across `258` Gemma-4 Dual-LoRA layers."""
        if self.cfg.arm in ("3_frozen_rag", "4_shared_lora_only") or not rollouts:
            return 0.0

        returns = np.array(
            [r["step_reward"] + 0.40 * r["player"].royalty_reward_day for r in rollouts],
            dtype=np.float64,
        )
        mu = float(np.mean(returns))
        sd = float(np.std(returns)) + 1e-6
        advs = (returns - mu) / sd

        pos_items = [
            (r, float(a))
            for r, a in zip(rollouts, advs)
            if a > 0.05 and r["valid_json"] and r["step_reward"] > -0.05
        ]
        if not pos_items:
            return 0.0

        # Train on top-12 positive-advantage rollouts using an active [K<=12, d_out, r] float32 slice
        pos_items.sort(key=lambda x: x[1], reverse=True)
        pos_items = pos_items[:12]
        unique_pids = sorted({c[0]["player"].player_idx for c in pos_items})
        pid_to_slot = {pid: idx for idx, pid in enumerate(unique_pids)}
        unique_pids_t = torch.tensor(unique_pids, dtype=torch.long, device=self.dev)
        for m in self.lora_modules:
            m.B_active_slice = nn.Parameter(
                m.B_pers.data[unique_pids_t].float().clone(), requires_grad=True
            )

        total_loss = 0.0
        n_mb = 0

        try:
            for start in range(0, len(pos_items), 2):
                chunk = pos_items[start : start + 2]
                prompts = [c[0]["prompt_fmt"] for c in chunk]
                comps = [c[0]["completion"] for c in chunk]
                ids_t = torch.tensor([c[0]["player"].player_idx for c in chunk], dtype=torch.long, device=self.dev)
                slots_t = torch.tensor([pid_to_slot[c[0]["player"].player_idx] for c in chunk], dtype=torch.long, device=self.dev)
                adv_t = torch.tensor([min(2.5, c[1]) for c in chunk], dtype=torch.float32, device=self.dev)

                with torch.no_grad():
                    for m in self.lora_modules:
                        m.enable_personal = False
                        m.active_slot_ids = None
                    ref_lp = self._compute_completion_logprobs(prompts, comps, None)
                    for m in self.lora_modules:
                        m.enable_personal = True

                try:
                    for m in self.lora_modules:
                        m.active_slot_ids = slots_t
                    cur_lp = self._compute_completion_logprobs(prompts, comps, ids_t)
                    old_lp = torch.tensor([c[0]["old_lp"] for c in chunk], dtype=torch.float32, device=self.dev)

                    ratio = torch.exp(torch.clamp(cur_lp - old_lp, -1.5, 1.5))
                    surr = torch.min(ratio * adv_t, torch.clamp(ratio, 0.8, 1.2) * adv_t)
                    # Non-negative Schulman KL estimator between personal policy and (Base + Trunk)
                    diff = ref_lp - cur_lp
                    kl = torch.exp(torch.clamp(diff, -2.0, 2.0)) - diff - 1.0
                    loss = (-surr.mean() + self.cfg.kl_beta * kl.mean()) / max(1, (len(pos_items) + 1) // 2)
                    loss.backward()
                    total_loss += float(loss.item())
                    n_mb += 1
                finally:
                    for m in self.lora_modules:
                        m.active_player_ids = None
                        m.active_slot_ids = None
                    if hasattr(self.model, "gradient_checkpointing_disable"):
                        self.model.gradient_checkpointing_disable()
                    self.model.eval()

            if n_mb > 0:
                active_params = [m.B_active_slice for m in self.lora_modules if m.B_active_slice is not None]
                torch.nn.utils.clip_grad_norm_(active_params, 1.0)
                for m in self.lora_modules:
                    m.apply_active_slice_adamw_(
                        unique_pids=unique_pids,
                        lr=self.cfg.lr_personal,
                        weight_decay=1e-4,
                    )
        finally:
            for m in self.lora_modules:
                if m.B_active_slice is not None:
                    m.B_active_slice.grad = None
                    m.B_active_slice = None
                m.active_slot_ids = None

        return total_loss

    def step_real_convocation_(self) -> dict[str, Any]:
        """Channels 2 & 3: Apprentice Rank-8 SVD LoRA Crossover + Token-Level Trunk Distillation."""
        n_crossed = 0
        if self.cfg.arm in ("1_dual_lora_lean", "2_dual_lora_no_lean", "5_personal_loras_only"):
            ranked = sorted(self.world.players, key=lambda p: p.cumulative_reward, reverse=True)
            n_top = max(2, self.cfg.n_players // 16)
            masters = ranked[:n_top]
            apprentices = ranked[-n_top:]
            for k_i, app in enumerate(apprentices):
                mst = masters[k_i % len(masters)]
                if mst.cumulative_reward > app.cumulative_reward + 0.25:
                    for m in self.lora_modules:
                        m.apprentice_svd_crossover_(
                            apprentice_idx=app.player_idx,
                            master_idx=mst.player_idx,
                            mix_lambda=0.45,
                            noise_sigma=0.02,
                        )
                    app.stamina = 100.0
                    n_crossed += 1

        trunk_rank = int(self.lora_modules[0].A_trunk_frozen.shape[0]) if self.lora_modules else 0
        trunk_loss_val = 0.0
        has_new_canon = len(self.canon_text_pairs) > self._last_distilled_canon_len
        if (
            self.cfg.arm in ("1_dual_lora_lean", "2_dual_lora_no_lean", "4_shared_lora_only")
            and self.canon_text_pairs
            and has_new_canon
        ):
            inc_params: list[nn.Parameter] = []
            for m in self.lora_modules:
                inc_params.extend(m.start_trunk_increment_(delta_r=4))
                m.enable_personal = False

            opt_t = torch.optim.AdamW(inc_params, lr=self.cfg.lr_trunk)
            batch_pairs = self.canon_text_pairs[-6:]
            for _ in range(3):
                opt_t.zero_grad()
                accum_loss = 0.0
                n_chunks = max(1, (len(batch_pairs) + 1) // 2)
                for c_start in range(0, len(batch_pairs), 2):
                    sub = batch_pairs[c_start : c_start + 2]
                    try:
                        lp = self._compute_completion_logprobs([s[0] for s in sub], [s[1] for s in sub], None)
                        t_loss = -lp.mean() / n_chunks
                        t_loss.backward()
                        accum_loss += float(t_loss.item())
                    finally:
                        for m in self.lora_modules:
                            m.active_player_ids = None
                        if hasattr(self.model, "gradient_checkpointing_disable"):
                            self.model.gradient_checkpointing_disable()
                        self.model.eval()
                torch.nn.utils.clip_grad_norm_(inc_params, 1.0)
                opt_t.step()
                trunk_loss_val = accum_loss
            opt_t.zero_grad(set_to_none=True)
            del opt_t, inc_params

            for m in self.lora_modules:
                trunk_rank = m.bake_and_compress_trunk_svd_(keep_rank=self.cfg.trunk_keep_rank)
            self._last_distilled_canon_len = len(self.canon_text_pairs)
            self._configure_arm_flags()
            if self.dev.type == "cuda":
                torch.cuda.empty_cache()

        return {
            "apprentices_crossed": n_crossed,
            "trunk_rank": trunk_rank,
            "trunk_nll": round(trunk_loss_val, 4),
        }

    def save_checkpoint(self, tick: int) -> None:
        ckpt_path = self.work_dir / f"lora_ckpt_{self.cfg.arm}.pt"
        tmp = ckpt_path.with_suffix(f".{os.getpid()}.tmp")
        # Save compact CPU tensors of Trunk + Sampled Personal LoRA trajectories
        states = []
        for m in self.lora_modules[::6]:
            states.append(
                {
                    "A_trunk": m.A_trunk_frozen.detach().cpu().half(),
                    "B_trunk": m.B_trunk_frozen.detach().cpu().half(),
                    "B_pers_norm": torch.linalg.norm(m.B_pers.detach().float(), dim=(1, 2)).cpu(),
                }
            )
        torch.save({"tick": tick, "arm": self.cfg.arm, "sampled_layers": states}, tmp)
        tmp.replace(ckpt_path)

    def run(self) -> dict[str, Any]:
        t0 = time.perf_counter()
        day_rollouts: list[dict[str, Any]] = []
        cursor = 0
        gen_log_path = self.work_dir / f"llm_generations_{self.cfg.arm}.jsonl"

        for tick in range(1, self.cfg.total_ticks + 1):
            self.world.tick = tick
            if self.cfg.burn_library_at_tick is not None and tick == self.cfg.burn_library_at_tick:
                self.world.burn_academy_library_()

            wave_size = min(self.cfg.players_per_wave, self.cfg.n_players)
            wave_players = [
                self.world.players[(cursor + k) % self.cfg.n_players] for k in range(wave_size)
            ]
            cursor = (cursor + wave_size) % self.cfg.n_players
            ids_t = torch.tensor([p.player_idx for p in wave_players], dtype=torch.long, device=self.dev)

            prompt_fmts = [
                self._format_chat_prompt(build_scientific_player_prompt(self.world, p, include_public_board=True))
                for p in wave_players
            ]

            enc = self.tok(
                prompt_fmts, return_tensors="pt", padding=True, truncation=True, max_length=8192
            ).to(self.dev)
            in_len = enc["input_ids"].shape[1]

            with torch.no_grad():
                for m in self.lora_modules:
                    m.active_player_ids = ids_t
                gen_out = self.model.generate(
                    **enc,
                    max_new_tokens=self.cfg.max_new_tokens,
                    do_sample=True,
                    temperature=self.cfg.temperature,
                    top_p=0.92,
                    pad_token_id=self.tok.pad_token_id,
                )
                for m in self.lora_modules:
                    m.active_player_ids = None

                new_tokens = gen_out[:, in_len:]
                self.total_tokens_generated += int(new_tokens.numel())
                completions = self.tok.batch_decode(new_tokens, skip_special_tokens=True)

                # Compute old_lp under current player policies for GRPO ratio (micro-batch=2 for low unified RAM)
                if self.cfg.arm not in ("3_frozen_rag", "4_shared_lora_only"):
                    lp_chunks = []
                    for s_i in range(0, len(wave_players), 2):
                        lp_chunks.append(
                            self._compute_completion_logprobs(
                                prompt_fmts[s_i : s_i + 2],
                                completions[s_i : s_i + 2],
                                ids_t[s_i : s_i + 2],
                            )
                        )
                    old_lps = torch.cat(lp_chunks, dim=0)
                else:
                    old_lps = torch.zeros(len(wave_players), device=self.dev)
                del gen_out, enc
                if tick % 4 == 0 and self.dev.type == "cuda":
                    torch.cuda.empty_cache()

            with open(gen_log_path, "a", encoding="utf-8") as gfh:
                for b_i, p in enumerate(wave_players):
                    self.total_decisions += 1
                    comp_txt = completions[b_i].strip()
                    parsed = extract_first_json_object(comp_txt)
                    valid_json = parsed is not None

                    before_r = p.direct_reward_day
                    if valid_json and parsed is not None:
                        self.valid_json_count += 1
                        out_info = self.world.execute_player_decision(p, parsed)
                    else:
                        p.direct_reward_day -= 0.08
                        p.cumulative_reward -= 0.08
                        out_info = {"status": "invalid_json"}
                    step_r = p.direct_reward_day - before_r

                    # Dual-Oracle Verified Compositional Discovery -> enters Shared Trunk Canon!
                    if (
                        self.world.require_lean_verification
                        and out_info.get("status") == "breakthrough_accepted"
                    ):
                        clean_json = json.dumps(parsed)
                        self.canon_text_pairs.append((prompt_fmts[b_i], clean_json))

                    day_rollouts.append(
                        {
                            "player": p,
                            "prompt_fmt": prompt_fmts[b_i],
                            "completion": comp_txt if comp_txt else "{}",
                            "valid_json": valid_json,
                            "old_lp": float(old_lps[b_i].item()),
                            "step_reward": step_r,
                        }
                    )

                    if b_i == 0 or out_info.get("status") in ("breakthrough_accepted", "ood_contraption_explosion", "lean_rejected_safe_block"):
                        gfh.write(
                            json.dumps(
                                {
                                    "tick": tick,
                                    "arm": self.cfg.arm,
                                    "player": p.player_id,
                                    "raw_completion": comp_txt[:640],
                                    "valid_json": valid_json,
                                    "outcome": out_info.get("status"),
                                }
                            )
                            + "\n"
                        )

            if tick % self.cfg.day_ticks == 0:
                grpo_loss = self.step_real_token_grpo_(day_rollouts)
                for p in self.world.players:
                    p.reset_day_returns()
                day_rollouts.clear()
                if self.dev.type == "cuda":
                    import gc
                    gc.collect()
                    torch.cuda.empty_cache()

                conv_info = {}
                if tick % self.cfg.convocation_ticks == 0:
                    conv_info = self.step_real_convocation_()
                    self.save_checkpoint(tick)

                phylo = compute_lora_phylogeny_metrics(self.lora_modules)
                snap = self.world.snapshot_summary()
                snap["grpo_loss"] = round(grpo_loss, 5)
                snap["json_parse_rate"] = round(self.valid_json_count / max(1, self.total_decisions), 4)
                snap["total_tokens_generated"] = self.total_tokens_generated
                snap["elapsed_sec"] = round(time.perf_counter() - t0, 1)
                snap["lora_phylogeny"] = {
                    k: v for k, v in phylo.items() if k not in ("cos_matrix_sample", "player_norms")
                }
                if conv_info:
                    snap["convocation"] = conv_info
                self.timeline.append(snap)

                _atomic_write_json(
                    self.work_dir / f"live_status_{self.cfg.arm}.json",
                    {
                        "status": "running",
                        "arm": self.cfg.arm,
                        "model": self.cfg.hf_model_id,
                        "n_players": self.cfg.n_players,
                        "tick": tick,
                        "total_ticks": self.cfg.total_ticks,
                        "latest": snap,
                        "timeline": self.timeline,
                    },
                )
                print(
                    f"[{self.cfg.arm} | Tick {tick:3d}/{self.cfg.total_ticks}] "
                    f"Era={snap['era']}/5 Zones={snap['unlocked_zones']} Reg={snap['registry_size']} "
                    f"U_perp={snap['novel_u_perp_discoveries']} R_d={snap['discovery_reproduction_Rd']} "
                    f"JSON={snap['json_parse_rate']*100:.1f}% LeanPass={snap['total_lean_passes']}/{snap['total_lean_checks']} "
                    f"Booms={snap['total_ood_explosions']} N_eff={phylo['n_eff_weights']:.1f}/{self.cfg.n_players} "
                    f"({snap['elapsed_sec']}s)",
                    flush=True,
                )

        final_phylo = compute_lora_phylogeny_metrics(self.lora_modules)
        result = {
            "status": "completed",
            "arm": self.cfg.arm,
            "hf_model_id": self.cfg.hf_model_id,
            "device": str(self.dev),
            "n_players": self.cfg.n_players,
            "total_ticks": self.cfg.total_ticks,
            "total_tokens_generated": self.total_tokens_generated,
            "json_parse_rate": round(self.valid_json_count / max(1, self.total_decisions), 4),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "final_summary": self.world.snapshot_summary(),
            "final_lora_phylogeny": final_phylo,
            "timeline": self.timeline,
            "accepted_registry": {k: v.to_dict() for k, v in self.world.registry.items()},
            "player_phenotypes": [
                {
                    "player_id": p.player_id,
                    "archetype": p.dominant_archetype,
                    "action_counts": [round(float(x), 3) for x in p.action_counts],
                    "discoveries_made": int(p.discoveries_made),
                    "cumulative_reward": round(float(p.cumulative_reward), 4),
                    "royalty_reward": round(float(p.royalty_reward_day), 4),
                }
                for p in self.world.players
            ],
        }
        _atomic_write_json(self.work_dir / f"final_{self.cfg.arm}.json", result)
        return result
