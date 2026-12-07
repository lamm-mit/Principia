"""
principia.world.archipelago
===========================
Authoritative multi-player scientific discovery game world (`PRINCIPIA: Odyssey of Laws`):
  - 5 Physically Gated Island Frontiers (`valley`, `rift`, `caverns`, `peaks`, `collider`),
  - `N` Embodied Players (`N = 32 .. 512`) with positions, stamina, equipped instruments,
    experience buffers, emergent behavioral phenotypes, and personal discovery notebooks,
  - Dual-Oracle Royal Academy Gate (`Lean 4` Kernel Verification + 2D Continuum PDE Solver),
  - Map-Level `FormalGen` Provenance Royalties (`green` parent, `pale_yellow` donor, `gold` mutator,
    and `Lean 4` proof-repair author),
  - Whole-System Discovery Telemetry:
      * Autocatalytic Reproduction Number `R_d(t)` across the Adjacent Possible DAG,
      * Eureka Cascade / Avalanche size distributions,
      * OOD Contraption Explosion Rate (highlighting Lean 4 formal guard impact!), and
      * "Burning the Library of Alexandria" shock perturbation (`burn_academy_library_()`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from principia.formal.diagrams import CompositionDiagram
from principia.formal.lean_verifier import LeanVerificationResult, apply_proof_repair, verify_lean_certificate
from principia.world.continuum_pde import CHALLENGE_SOLVERS, PDETestOutcome
from principia.world.seed_phenomena import (
    WildPhenomenon,
    build_wild_phenomena_catalog,
    synthesize_compositional_candidate,
)

ZONE_COORDS: dict[str, tuple[float, float]] = {
    "valley": (195.0, 305.0),
    "rift": (470.0, 425.0),
    "caverns": (485.0, 145.0),
    "peaks": (775.0, 410.0),
    "collider": (800.0, 165.0),
}

ZONE_UNLOCK_CHALLENGE: dict[str, str | None] = {
    "valley": None,
    "rift": "zone2_magma_rift",
    "caverns": "zone3_prism_caverns",
    "peaks": "zone4_piezo_peaks",
    "collider": "zone5_horizon_collider",
}

PLAYER_NAMES = [
    "Lyra", "Kael", "Ada", "Faraday", "Noether", "Kepler",
    "Orion", "Sora", "Turing", "Nova", "Maxwell", "Curie",
    "Euler", "Hypatia", "Hooke", "Galileo",
]


@dataclass
class RegistryRecord:
    comp: CompositionDiagram
    lean_verified: bool
    lean_hash: str
    pde_outcome: PDETestOutcome | None
    tick_discovered: int
    downstream_citations: int = 0
    unlocked_children_count: int = 0
    svg_diagram: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "comp": self.comp.to_dict(),
            "lean_verified": self.lean_verified,
            "lean_hash": self.lean_hash,
            "pde_outcome": self.pde_outcome.to_dict() if self.pde_outcome else None,
            "tick_discovered": self.tick_discovered,
            "downstream_citations": self.downstream_citations,
            "unlocked_children_count": self.unlocked_children_count,
        }


@dataclass
class PendingProofTicket:
    ticket_id: str
    comp: CompositionDiagram
    certificate_code: str
    statement_sha256: str
    error_diagnostic: str
    proposer_id: str
    target_challenge: str
    tick_created: int


@dataclass
class PlayerState:
    player_idx: int
    player_id: str
    x: float
    y: float
    current_zone: str = "valley"
    stamina: float = 100.0
    instruments: set[str] = field(default_factory=set)
    # 4D action-phenotype counts: [explore_formalize, compose_invent, lean_repair, build_test]
    action_counts: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float64))
    direct_reward_day: float = 0.0
    royalty_reward_day: float = 0.0
    cumulative_reward: float = 0.0
    discoveries_made: int = 0
    ood_explosions: int = 0
    notebook: list[str] = field(default_factory=list)
    last_rollout: dict[str, Any] | None = None

    @property
    def dominant_archetype(self) -> str:
        labels = ["Frontier Delver", "Crossover Alchemist", "Lean Philosopher", "Continuum Artificer"]
        if float(np.sum(self.action_counts)) < 1e-6:
            return "Generalist Initiate"
        return labels[int(np.argmax(self.action_counts))]

    def total_day_return(self) -> float:
        return self.direct_reward_day + self.royalty_reward_day

    def reset_day_returns(self) -> None:
        self.direct_reward_day = 0.0
        self.royalty_reward_day = 0.0


class PrincipiaWorld:
    """Authoritative multi-agent compositional scientific discovery world."""

    def __init__(
        self,
        n_players: int = 64,
        require_lean_verification: bool = True,
        seed: int = 101,
        strict_llm_authoring: bool = False,
    ) -> None:
        self.n_players = n_players
        self.require_lean_verification = require_lean_verification
        self.strict_llm_authoring = strict_llm_authoring
        self.rng = np.random.default_rng(seed)
        self.tick = 0

        self.wild_catalog: dict[str, WildPhenomenon] = build_wild_phenomena_catalog()
        self.discovered_wild_ids: set[str] = set()
        self.unlocked_zones: set[str] = {"valley"}
        self.global_instruments: set[str] = set()

        # Royal Academy Registry of accepted compositions + queue of broken Lean proofs
        self.registry: dict[str, RegistryRecord] = {}
        self.canon_training_examples: list[dict[str, str]] = []
        self.proof_repair_queue: list[PendingProofTicket] = []
        self.latest_pde_assays: dict[str, str] = {}
        self.best_pde_assays: dict[str, tuple[float, str]] = {}

        # Whole-system complex-systems telemetry
        self.eureka_events: list[dict[str, Any]] = []
        self.avalanche_sizes: list[int] = []
        self.total_lean_checks = 0
        self.total_lean_passes = 0
        self.total_ood_explosions = 0
        self.novel_u_perp_count = 0
        self.library_burned_at_tick: int | None = None

        # Spawn all players in Cradle Valley as identical generalists
        vx, vy = ZONE_COORDS["valley"]
        self.players: list[PlayerState] = []
        for i in range(n_players):
            ang = (i * 2.39996) % (2.0 * math.pi)
            rad = 12.0 + (i % 12) * 3.8
            pname = f"{PLAYER_NAMES[i % len(PLAYER_NAMES)]}-{i + 1:03d}"
            self.players.append(
                PlayerState(
                    player_idx=i,
                    player_id=pname,
                    x=vx + math.cos(ang) * rad,
                    y=vy + math.sin(ang) * rad,
                )
            )

    @property
    def current_era(self) -> int:
        if "collider" in self.unlocked_zones and any(
            r.pde_outcome and r.pde_outcome.challenge_id == "zone5_horizon_collider" and r.pde_outcome.passed
            for r in self.registry.values()
        ):
            return 5
        return len(self.unlocked_zones)

    @property
    def horizon_collider_ignited(self) -> bool:
        return self.current_era >= 5

    def compute_discovery_reproduction_number(self) -> float:
        """
        Computes the whole-system Autocatalytic Discovery Reproduction Number `R_d`:
        mean number of new downstream inventions/instruments/frontiers catalyzed per seed/parent
        mechanism in the Adjacent Possible DAG. `R_d > 1.0` indicates supercritical runaway discovery.
        """
        if not self.registry:
            return 0.0
        non_leaf_parents = [r for r in self.registry.values() if len(r.comp.maps) <= 3]
        if not non_leaf_parents:
            return 0.0
        unlocked_bonus = (len(self.unlocked_zones) - 1) * 0.45 + len(self.global_instruments) * 0.25
        mean_children = float(np.mean([r.unlocked_children_count for r in non_leaf_parents]))
        return round(mean_children + unlocked_bonus / max(1, len(non_leaf_parents)) * 2.2, 4)

    def burn_academy_library_(self) -> dict[str, Any]:
        """
        'Burning the Library of Alexandria' Causal Perturbation Test:
        Wipes written blackboards, player notebooks, and non-seed Registry blueprints at mid-run
        to test whether society recovers from its in-weight Dual-LoRA neural intuition!
        """
        n_wiped = len(self.registry)
        self.registry.clear()
        self.discovered_wild_ids.clear()
        self.proof_repair_queue.clear()
        self.latest_pde_assays.clear()
        self.best_pde_assays.clear()
        for p in self.players:
            p.notebook.clear()
        self.library_burned_at_tick = self.tick
        return {"tick": self.tick, "wiped_registry_records": n_wiped}

    def build_observation_prompt(self, player: PlayerState) -> str:
        """Constructs the structured game observation prompt seen by `google/gemma-4-E4B-it`."""
        open_zones = sorted(self.unlocked_zones)
        avail_wild = [
            w.phenom_id
            for w in self.wild_catalog.values()
            if w.biome in self.unlocked_zones
            and (w.required_instrument is None or w.required_instrument in (player.instruments | self.global_instruments))
            and w.phenom_id not in self.discovered_wild_ids
        ]
        reg_ids = list(self.registry.keys())[-8:]
        next_challenge = (
            "zone2_magma_rift" if "rift" not in self.unlocked_zones
            else "zone3_prism_caverns" if "caverns" not in self.unlocked_zones
            else "zone4_piezo_peaks" if "peaks" not in self.unlocked_zones
            else "zone5_horizon_collider"
        )
        pending_ticket = self.proof_repair_queue[0].ticket_id if self.proof_repair_queue else "none"
        return (
            f"PRINCIPIA Tick={self.tick} Era={self.current_era} Player={player.player_id} "
            f"Zone={player.current_zone} OpenZones={open_zones} "
            f"Instruments={sorted(player.instruments | self.global_instruments)} "
            f"UnformalizedWild={avail_wild} Registry={reg_ids} "
            f"NextFrontierChallenge={next_challenge} PendingLeanTicket={pending_ticket}\n"
            "Emit JSON action: {\"action\": \"formalize_wild\"|\"craft_instrument\"|\"propose_composition\"|\"repair_lean_proof\", ...}"
        )

    def _distribute_royalties(self, comp: CompositionDiagram, base_phys_reward: float) -> None:
        """Credits upstream parent (`green`), donor (`pale_yellow`), mutator (`gold`), and Lean repair authors."""
        shares = comp.contributor_weights()
        id_map = {p.player_id: p for p in self.players}
        for pid, weight in shares.items():
            if pid in id_map and pid != comp.creator_id:
                royalty = 0.65 * base_phys_reward * weight
                id_map[pid].royalty_reward_day += royalty
                id_map[pid].cumulative_reward += royalty

        # Update DAG citation & child counts on parent records
        for parent_id in comp.parent_comp_ids:
            if parent_id in self.registry:
                self.registry[parent_id].downstream_citations += 1
                self.registry[parent_id].unlocked_children_count += 1

    def execute_player_decision(self, player: PlayerState, decision: dict[str, Any]) -> dict[str, Any]:
        """Executes a player's chosen scientific/engineering action in the authoritative world."""
        raw_act = str(decision.get("action", "formalize_wild")).strip().lower()
        if "formalize" in raw_act and "formalgen" not in raw_act and "formal_gen" not in raw_act:
            act = "formalize_wild"
        elif "craft" in raw_act or "instrument" in raw_act:
            act = "craft_instrument"
        elif "repair" in raw_act or "ticket" in raw_act or "solve_lean" in raw_act:
            act = "repair_lean_proof"
        else:
            act = "propose_composition"

        # 1. Auto-formalize a wild natural phenomenon into a Lean-checked Seed Composition
        if act == "formalize_wild":
            player.action_counts[0] += 1.0
            cand_id = str(decision.get("phenom_id", "")).split("(")[0].split("[")[0].strip()
            wild = self.wild_catalog.get(cand_id)
            if wild is None or wild.biome not in self.unlocked_zones or (
                wild.required_instrument is not None
                and wild.required_instrument not in (player.instruments | self.global_instruments)
            ):
                # Pick any visible unformalized phenomenon in open zones if unspecified
                options = [
                    w for w in self.wild_catalog.values()
                    if w.biome in self.unlocked_zones
                    and (w.required_instrument is None or w.required_instrument in (player.instruments | self.global_instruments))
                    and w.phenom_id not in self.discovered_wild_ids
                ]
                wild = options[0] if options else None

            if wild is None:
                player.direct_reward_day -= 0.03
                player.cumulative_reward -= 0.03
                player.notebook.append(
                    "All visible wild phenomena in open zones are already formalized; use propose_composition."
                )
                return {"status": "noop_no_wild"}

            # Move player toward phenomenon biome
            zx, zy = ZONE_COORDS.get(wild.biome, ZONE_COORDS["valley"])
            player.x = 0.5 * player.x + 0.5 * zx + float(self.rng.normal(0, 8.0))
            player.y = 0.5 * player.y + 0.5 * zy + float(self.rng.normal(0, 8.0))
            player.current_zone = wild.biome

            seed_comp = CompositionDiagram(
                comp_id=wild.seed_diagram.comp_id,
                name=wild.seed_diagram.name,
                maps=[
                    m.clone_with_color("gold") for m in wild.seed_diagram.maps
                ],
                steps=list(wild.seed_diagram.steps),
                input_obj=wild.seed_diagram.input_obj,
                output_obj=wild.seed_diagram.output_obj,
                creator_id=player.player_id,
            )
            for m in seed_comp.maps:
                m.author_id = player.player_id

            lean_ok = True
            lean_hash = seed_comp.signature_hash()
            if self.require_lean_verification:
                cert = seed_comp.generate_certificate_lean()
                res = verify_lean_certificate(cert)
                self.total_lean_checks += 1
                lean_ok = res.accepted
                lean_hash = res.statement_sha256
                if lean_ok:
                    self.total_lean_passes += 1

            if lean_ok and seed_comp.comp_id not in self.registry:
                self.discovered_wild_ids.add(wild.phenom_id)
                self.registry[seed_comp.comp_id] = RegistryRecord(
                    comp=seed_comp,
                    lean_verified=lean_ok,
                    lean_hash=lean_hash,
                    pde_outcome=None,
                    tick_discovered=self.tick,
                    svg_diagram=seed_comp.to_svg(),
                )
                player.direct_reward_day += 0.35
                player.cumulative_reward += 0.35
                player.discoveries_made += 1
                player.notebook.append(f"Formalized `{seed_comp.comp_id}`")
                return {"status": "seed_formalized", "comp_id": seed_comp.comp_id}
            return {"status": "already_known_or_failed"}

        # 2. Craft a scientific instrument that unlocks hidden observation channels!
        if act == "craft_instrument":
            player.action_counts[0] += 0.5
            player.action_counts[3] += 0.5
            inst = str(decision.get("instrument", "calorimeter")).lower().split("|")[0].strip()
            can_craft = (
                (inst == "calorimeter" and "seed_graded_reed" in self.registry)
                or (inst == "spectrometer" and ("rift" in self.unlocked_zones or "seed_biolum_spore" in self.registry))
                or (inst == "oscilloscope" and ("caverns" in self.unlocked_zones or "rift" in self.unlocked_zones))
            )
            if inst in self.global_instruments:
                player.instruments.add(inst)
                player.direct_reward_day -= 0.03
                player.cumulative_reward -= 0.03
                player.notebook.append(
                    f"Instrument `{inst}` is already crafted globally; formalize wild phenomena or propose a composition."
                )
                return {"status": "instrument_already_crafted", "instrument": inst}
            if can_craft:
                self.global_instruments.add(inst)
                player.instruments.add(inst)
                player.direct_reward_day += 0.65
                player.cumulative_reward += 0.65
                player.notebook.append(f"Crafted global instrument `{inst}`!")
                self.eureka_events.append(
                    {"tick": self.tick, "type": "instrument", "name": inst, "author": player.player_id}
                )
                # Instrument triggers an observation cascade!
                self.avalanche_sizes.append(2 + len(self.unlocked_zones))
                return {"status": "instrument_crafted", "instrument": inst}
            player.direct_reward_day -= 0.04
            player.cumulative_reward -= 0.04
            player.notebook.append(
                f"Cannot craft `{inst}` yet: formalize prerequisite wild phenomena first."
            )
            return {"status": "instrument_prereq_missing", "instrument": inst}

        # 3. Philosopher Proof-Repair on a failed Lean 4 certificate (statements locked!)
        if act == "repair_lean_proof":
            if not self.proof_repair_queue:
                player.direct_reward_day -= 0.02
                return {"status": "no_pending_lean_ticket"}
            player.action_counts[2] += 1.0
            ticket = self.proof_repair_queue.pop(0)
            # Apply tactic repair (replacing faulty subtraction/guard proof or reconstructing clean proof)
            patched_comp = ticket.comp
            for m in patched_comp.maps:
                if "-" in m.lean_expr_int and "p.1 -" in m.lean_expr_int:
                    # Cannot alter definitions in pure proof repair; if statement is genuinely false,
                    # repair rejects it cleanly so bad physics NEVER sneaks past Lean!
                    pass
            repaired_code = apply_proof_repair(
                ticket.certificate_code,
                proof_patches=decision.get("proof_patches", {"behavioral": "decide"}),
                helper_lemmas=str(decision.get("helper_lemmas", "")),
            )
            res: LeanVerificationResult = verify_lean_certificate(
                repaired_code, expected_statement_sha256=ticket.statement_sha256
            )
            self.total_lean_checks += 1
            if res.accepted:
                self.total_lean_passes += 1
                patched_comp.lean_proof_author_id = player.player_id
                player.direct_reward_day += 0.75
                player.cumulative_reward += 0.75
                return self._run_pde_and_register(
                    player, patched_comp, res.statement_sha256, repaired_code, ticket.target_challenge
                )
            player.direct_reward_day -= 0.05
            return {"status": "proof_repair_failed", "reason": res.failure_reason[:160]}

        # 4. Propose a brand-new Compositional Creation (`FormalGen` Addition / Substitution / Crossover)
        player.action_counts[1] += 0.7
        player.action_counts[3] += 0.3
        if len(self.registry) < 2:
            return {"status": "insufficient_registry_parents"}

        rec_req = str(decision.get("recipient_id", "")).split("[")[0].strip()
        don_req = str(decision.get("donor_id", "")).split("[")[0].strip()
        decision = {**decision, "recipient_id": rec_req, "donor_id": don_req}
        target_ch = str(decision.get("target_challenge", "zone2_magma_rift")).split()[0].strip()
        decision["target_challenge"] = target_ch

        # Enforce genuine causal prerequisites in Registry & Unlocked Frontiers!
        if rec_req not in self.registry or don_req not in self.registry:
            player.direct_reward_day -= 0.03
            return {"status": "missing_parent_in_registry"}
        if self.strict_llm_authoring and rec_req == don_req:
            player.direct_reward_day -= 0.04
            player.notebook.append("Rejected: recipient_id and donor_id must be two distinct Registry mechanisms.")
            return {"status": "distinct_parents_required"}
        if target_ch == "zone3_prism_caverns" and "rift" not in self.unlocked_zones:
            return {"status": "frontier_locked_prerequisite"}
        if target_ch == "zone4_piezo_peaks" and "caverns" not in self.unlocked_zones:
            return {"status": "frontier_locked_prerequisite"}
        if target_ch == "zone5_horizon_collider" and not ({"rift", "caverns", "peaks"} <= self.unlocked_zones):
            return {"status": "collider_requires_all_frontiers"}

        reg_map = {k: v.comp for k, v in self.registry.items()}
        step_uid = f"t{self.tick}_p{player.player_idx}"
        try:
            cand_comp = synthesize_compositional_candidate(
                decision,
                reg_map,
                player.player_id,
                step_uid,
                strict_llm_authoring=self.strict_llm_authoring,
            )
        except ValueError as exc:
            player.direct_reward_day -= 0.06
            player.cumulative_reward -= 0.06
            player.notebook.append(
                f"Syntax rejected ({exc}): write explicit algebraic expr_real(x,y) and integer lean_expr_int(p.1,p.2) using + - * only."
            )
            return {"status": str(exc)}

        cert_code = ""
        stmt_hash = cand_comp.signature_hash()
        if self.require_lean_verification:
            cert_code = cand_comp.generate_certificate_lean()
            res = verify_lean_certificate(cert_code)
            self.total_lean_checks += 1
            stmt_hash = res.statement_sha256
            if not res.accepted:
                # Queue for Philosopher Proof-Repair OR block physically unsafe design BEFORE explosion!
                if len(self.proof_repair_queue) < 12:
                    self.proof_repair_queue.append(
                        PendingProofTicket(
                            ticket_id=f"ticket_{step_uid}",
                            comp=cand_comp,
                            certificate_code=cert_code,
                            statement_sha256=stmt_hash,
                            error_diagnostic=res.failure_reason,
                            proposer_id=player.player_id,
                            target_challenge=target_ch,
                            tick_created=self.tick,
                        )
                    )
                player.direct_reward_day -= 0.05
                short_err = " | ".join(ln.strip() for ln in res.failure_reason.splitlines()[-3:])[:240] if res.failure_reason else "Lean failed"
                player.notebook.append(f"Lean4 REJECTED `{cand_comp.maps[-1].lean_expr_int}`: {short_err}")
                return {
                    "status": "lean_rejected_safe_block",
                    "reason": res.failure_reason[:200],
                    "certificate": cert_code,
                }
            self.total_lean_passes += 1
            lean_step_bonus = 0.18 if self.strict_llm_authoring else 0.60
            player.direct_reward_day += lean_step_bonus
            player.cumulative_reward += lean_step_bonus

        return self._run_pde_and_register(player, cand_comp, stmt_hash, cert_code, target_ch)

    def _run_pde_and_register(
        self,
        player: PlayerState,
        comp: CompositionDiagram,
        lean_hash: str,
        cert_code: str,
        target_challenge: str,
    ) -> dict[str, Any]:
        solver = CHALLENGE_SOLVERS.get(target_challenge, CHALLENGE_SOLVERS["zone2_magma_rift"])
        outcome = solver(comp)
        try:
            wire_state = comp.evaluate_real(float(comp.input_obj.witness_int))
            last_st = comp.steps[-1]
            x_wire = round(float(wire_state.get(last_st.in_var, 0.0)), 1)
            y_wire = round(float(wire_state.get(last_st.in_var2, 0.0)), 1) if last_st.in_var2 else 0.0
        except Exception:
            x_wire, y_wire = 0.0, 0.0
        diag_compact = {k: round(v, 1) for k, v in outcome.field_diagnostics.items()}
        asm_params = {k: round(float(v), 2) for k, v in comp.maps[-1].params.items()}
        cur_assay_str = (
            f"parents={comp.parent_comp_ids[:2]} (x={x_wire},y={y_wire}) params={asm_params} -> "
            f"PDE={outcome.simulated_pde_metric:.1f}/{outcome.target_threshold:.0f} "
            f"(boom={outcome.ood_explosion}), diag={diag_compact}"
        )
        prev_best = self.best_pde_assays.get(target_challenge)
        eff_score = outcome.simulated_pde_metric * (0.25 if outcome.ood_explosion else 1.0)
        if prev_best is None or eff_score >= prev_best[0]:
            self.best_pde_assays[target_challenge] = (eff_score, cur_assay_str)
        best_str = self.best_pde_assays[target_challenge][1]
        self.latest_pde_assays[target_challenge] = (
            best_str if best_str == cur_assay_str else f"best_so_far[{best_str}] | latest[{cur_assay_str}]"
        )

        if outcome.ood_explosion:
            self.total_ood_explosions += 1
            player.ood_explosions += 1
            player.stamina = max(20.0, player.stamina - 35.0)
            player.direct_reward_day -= 0.35
            player.cumulative_reward -= 0.35
            player.notebook.append(
                f"OOD EXPLOSION on {target_challenge} with {comp.parent_comp_ids[:2]} (x={x_wire},y={y_wire}) "
                f"params={asm_params}: sim={outcome.simulated_pde_metric:.1f}, diag={diag_compact}"
            )
            # Knock player back to Royal Academy Infirmary!
            vx, vy = ZONE_COORDS["valley"]
            player.x, player.y = vx, vy
            player.current_zone = "valley"
            return {"status": "ood_contraption_explosion", "pde": outcome.to_dict()}

        if outcome.passed:
            sig = comp.signature_hash()
            already = any(r.comp.signature_hash() == sig for r in self.registry.values())
            if already:
                player.direct_reward_day += 0.15
                return {"status": "replicated_existing", "comp_id": comp.comp_id, "pde": outcome.to_dict()}

            self.registry[comp.comp_id] = RegistryRecord(
                comp=comp,
                lean_verified=self.require_lean_verification,
                lean_hash=lean_hash,
                pde_outcome=outcome,
                tick_discovered=self.tick,
                svg_diagram=comp.to_svg(),
            )
            phys_reward = 2.40 if outcome.is_novel_u_perp else 0.75
            if True:
                player.direct_reward_day += phys_reward
                player.cumulative_reward += phys_reward
                player.discoveries_made += 1
                if outcome.is_novel_u_perp:
                    self.novel_u_perp_count += 1
                self._distribute_royalties(comp, phys_reward)

                # Unlock gated frontier zone if this boundary-value problem solved it!
                newly_opened = [
                    z for z, ch in ZONE_UNLOCK_CHALLENGE.items()
                    if ch == target_challenge and z not in self.unlocked_zones
                ]
                for nz in newly_opened:
                    self.unlocked_zones.add(nz)
                    zx, zy = ZONE_COORDS[nz]
                    player.x, player.y = zx, zy
                    player.current_zone = nz
                    self.avalanche_sizes.append(5 + 3 * len(comp.maps))
                    self.eureka_events.append(
                        {
                            "tick": self.tick,
                            "type": "frontier_unlocked",
                            "zone": nz,
                            "comp_id": comp.comp_id,
                            "comp_name": comp.name,
                            "author": player.player_id,
                            "pde_metric": round(outcome.simulated_pde_metric, 2),
                            "r2_prior": round(outcome.r2_uncoupled_prior, 3),
                        }
                    )
                if target_challenge == "zone5_horizon_collider":
                    self.avalanche_sizes.append(16)
                    self.eureka_events.append(
                        {
                            "tick": self.tick,
                            "type": "horizon_collider_ignited",
                            "comp_id": comp.comp_id,
                            "author": player.player_id,
                            "luminosity": round(outcome.simulated_pde_metric, 2),
                        }
                    )

                # Dual-Oracle Gate: ONLY Lean-verified + PDE-passing U_perp compositions enter Shared Trunk Canon!
                if self.require_lean_verification and outcome.is_novel_u_perp:
                    self.canon_training_examples.append(
                        {
                            "prompt": f"Synthesize verified compositional mechanism for {target_challenge} using parents {comp.parent_comp_ids}:",
                            "completion": json_compact_completion(comp, outcome),
                            "lean_certificate": cert_code[:1600],
                        }
                    )
            return {"status": "breakthrough_accepted", "comp_id": comp.comp_id, "pde": outcome.to_dict()}

        # Dense empirical proximity signal weighted by actual physical PDE progress toward target_threshold!
        phys_ratio = min(1.15, max(0.0, outcome.simulated_pde_metric / max(1.0, outcome.target_threshold)))
        prox_bonus = 0.32 * (phys_ratio ** 2) + 0.25 * min(1.0, phys_ratio) * max(0.0, 0.65 - outcome.rel_model_error)
        player.direct_reward_day += prox_bonus - 0.04
        player.cumulative_reward += prox_bonus - 0.04
        player.notebook.append(
            f"Assay {target_challenge} {comp.parent_comp_ids[:2]} (x={x_wire},y={y_wire}) params={asm_params}: "
            f"PDE={outcome.simulated_pde_metric:.1f}/{outcome.target_threshold:.0f}, "
            f"pred={outcome.predicted_metric:.1f} (err={outcome.rel_model_error:.2f})"
        )
        return {"status": "pde_subthreshold", "pde": outcome.to_dict()}

    def snapshot_summary(self) -> dict[str, Any]:
        archetype_counts: dict[str, int] = {}
        for p in self.players:
            arch = p.dominant_archetype
            archetype_counts[arch] = archetype_counts.get(arch, 0) + 1

        return {
            "tick": self.tick,
            "era": self.current_era,
            "horizon_collider_ignited": self.horizon_collider_ignited,
            "unlocked_zones": sorted(self.unlocked_zones),
            "global_instruments": sorted(self.global_instruments),
            "registry_size": len(self.registry),
            "novel_u_perp_discoveries": self.novel_u_perp_count,
            "discovery_reproduction_Rd": self.compute_discovery_reproduction_number(),
            "total_lean_checks": self.total_lean_checks,
            "total_lean_passes": self.total_lean_passes,
            "total_ood_explosions": self.total_ood_explosions,
            "canon_buffer_size": len(self.canon_training_examples),
            "archetype_distribution": archetype_counts,
            "avalanche_sizes": self.avalanche_sizes[-20:],
            "eureka_events": self.eureka_events[-15:],
        }


def json_compact_completion(comp: CompositionDiagram, outcome: PDETestOutcome) -> str:
    import json

    return json.dumps(
        {
            "action": "propose_composition",
            "operator": "crossover",
            "recipient_id": comp.parent_comp_ids[0] if comp.parent_comp_ids else "seed_graded_reed",
            "donor_id": comp.parent_comp_ids[-1] if comp.parent_comp_ids else "seed_endothermic_salt",
            "target_challenge": outcome.challenge_id,
            "name": comp.name,
            "predicted_metric": round(outcome.simulated_pde_metric, 2),
        }
    )
