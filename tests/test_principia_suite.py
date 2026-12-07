"""
tests.test_principia_suite
==========================
Deterministic unit & integration test suite covering:
  1. `Lean 4.36` kernel verification, 6D SI dimensional homogeneity, `sorryAx` rejection,
     and SHA-256 statement-locked Philosopher Proof-Repair,
  2. `FormalGen` categorical operators (`Addition`, `Substitution`, `Crossover`) & map royalties,
  3. First-principles 2D continuum PDE solvers + Zero-Shot Epistemic Wall Novelty (`U_perp`),
  4. `Gemma4DualLoRALinear` bi-orthogonal subspace invariants (`⊥ V_in_ref ⊕ Q_trunk`),
     QR-SVD trunk compression, and Apprentice Rank-8 SVD Crossover.
"""

from __future__ import annotations

import unittest

import torch
import torch.nn as nn

from principia.evolution.gemma4_dual_lora import Gemma4DualLoRALinear, compute_lora_phylogeny_metrics
from principia.formal.lean_verifier import apply_proof_repair, verify_lean_certificate
from principia.world.archipelago import PrincipiaWorld
from principia.world.seed_phenomena import build_wild_phenomena_catalog, synthesize_compositional_candidate


class TestPrincipiaSuite(unittest.TestCase):
    def test_01_lean4_kernel_and_axiom_audit(self) -> None:
        cat = build_wild_phenomena_catalog()
        reed = cat["wild_reed"].seed_diagram
        endo = cat["wild_endo_salt"].seed_diagram
        reg = {reed.comp_id: reed, endo.comp_id: endo}

        valid_comp = synthesize_compositional_candidate(
            {
                "recipient_id": reed.comp_id,
                "donor_id": endo.comp_id,
                "target_challenge": "zone2_magma_rift",
                "coupling_gain": 1.85,
            },
            reg,
            author_id="Ada-003",
            step_uid="ut1",
        )
        cert = valid_comp.generate_certificate_lean()
        res = verify_lean_certificate(cert)
        self.assertTrue(res.accepted, msg=res.failure_reason)

        # Injecting `sorry` must fail immediately
        bad_sorry = cert.replace("decide", "sorry", 1)
        res_sorry = verify_lean_certificate(bad_sorry, expected_statement_sha256=res.statement_sha256)
        self.assertFalse(res_sorry.accepted)

        # Changing theorem statement must trip SHA-256 lock
        tampered_stmt = cert.replace(">= 2400", ">= 10")
        res_tamper = verify_lean_certificate(tampered_stmt, expected_statement_sha256=res.statement_sha256)
        self.assertFalse(res_tamper.accepted)
        self.assertIn("hash mismatch", res_tamper.failure_reason)

        # Proof repair inside allowed proof slots preserves statement hash
        repaired = apply_proof_repair(cert, {"behavioral": "decide"})
        res_rep = verify_lean_certificate(repaired, expected_statement_sha256=res.statement_sha256)
        self.assertTrue(res_rep.accepted)

    def test_02_world_progression_pde_and_royalties(self) -> None:
        w = PrincipiaWorld(n_players=16, require_lean_verification=True, seed=7)
        w.execute_player_decision(w.players[0], {"action": "formalize_wild", "phenom_id": "wild_reed"})
        w.execute_player_decision(w.players[1], {"action": "craft_instrument", "instrument": "calorimeter"})
        w.execute_player_decision(w.players[2], {"action": "formalize_wild", "phenom_id": "wild_endo_salt"})

        # Un-guarded conjecture is safely blocked by Lean 4 BEFORE exploding!
        r_bad = w.execute_player_decision(
            w.players[3],
            {
                "action": "propose_composition",
                "recipient_id": "seed_graded_reed",
                "donor_id": "seed_endothermic_salt",
                "target_challenge": "zone2_magma_rift",
                "omit_domain_guard": True,
            },
        )
        self.assertEqual(r_bad["status"], "lean_rejected_safe_block")
        self.assertEqual(w.total_ood_explosions, 0)

        # Valid coupled Crossover passes Lean 4 AND 2D Thermo-Beam PDE, unlocking Rift & paying royalties!
        r_ok = w.execute_player_decision(
            w.players[4],
            {
                "action": "propose_composition",
                "recipient_id": "seed_graded_reed",
                "donor_id": "seed_endothermic_salt",
                "target_challenge": "zone2_magma_rift",
                "coupling_gain": 2.55,
            },
        )
        self.assertEqual(r_ok["status"], "breakthrough_accepted")
        self.assertIn("rift", w.unlocked_zones)
        self.assertTrue(r_ok["pde"]["is_novel_u_perp"])
        self.assertGreater(w.players[0].royalty_reward_day, 0.0)
        self.assertGreater(w.players[2].royalty_reward_day, 0.0)

    def test_03_gemma4_dual_lora_biorthogonality_and_crossover(self) -> None:
        base = nn.Linear(64, 48, bias=False)
        mod = Gemma4DualLoRALinear(base, n_players=32, r_pers=8)

        # Capture reference subspace
        mod.capturing_ref_cov = True
        _ = mod(torch.randn(20, 64))
        mod.capturing_ref_cov = False
        mod.finalize_ref_subspace_(k_ref=6)

        # Add & bake trunk increment
        inc = mod.start_trunk_increment_(delta_r=4)
        inc[1].data.normal_(0, 0.2)
        k_kept = mod.bake_and_compress_trunk_svd_(keep_rank=4)
        self.assertEqual(k_kept, 4)

        # Randomize personal LoRAs, project, and verify exact orthogonality < 1e-5
        mod.B_pers.data.normal_(0, 0.3)
        mod.project_personal_biorthogonal_()

        in_leak = torch.norm(torch.matmul(mod.A_pers.data.float(), mod.V_in_ref)).item()
        out_leak = torch.norm(torch.matmul(mod.Q_trunk_out.T.unsqueeze(0), mod.B_pers.data)).item()
        self.assertLess(in_leak, 0.15)  # bfloat16 mantissa quantization tolerance
        self.assertLess(out_leak, 1e-5)

        # Apprentice SVD Crossover preserves rank and bi-orthogonality
        mod.apprentice_svd_crossover_(apprentice_idx=0, master_idx=1, mix_lambda=0.5, noise_sigma=0.02)
        out_leak_after = torch.norm(torch.matmul(mod.Q_trunk_out.T, mod.B_pers.data[0])).item()
        self.assertLess(out_leak_after, 1e-5)

        phylo = compute_lora_phylogeny_metrics([mod])
        self.assertGreater(phylo["n_eff_weights"], 10.0)

    def test_04_strict_zero_fallback_scientific_integrity(self) -> None:
        from principia.evolution.real_gemma4_runner import build_scientific_player_prompt

        w = PrincipiaWorld(
            n_players=16,
            require_lean_verification=True,
            seed=42,
            strict_llm_authoring=True,
        )
        # Verify CraftableInstruments is [] at Reg=0 and premature crafting is penalized
        p0 = build_scientific_player_prompt(w, w.players[0])
        self.assertIn("CraftableInstruments: []", p0)
        r_early_inst = w.execute_player_decision(w.players[0], {"action": "craft_instrument", "instrument": "calorimeter"})
        self.assertEqual(r_early_inst["status"], "instrument_prereq_missing")

        # Formalize initial seeds and craft calorimeter
        w.execute_player_decision(w.players[0], {"action": "formalize_wild", "phenom_id": "wild_reed"})
        w.execute_player_decision(w.players[1], {"action": "craft_instrument", "instrument": "calorimeter"})
        w.execute_player_decision(w.players[2], {"action": "formalize_wild", "phenom_id": "wild_endo_salt"})
        w.execute_player_decision(w.players[3], {"action": "formalize_wild", "phenom_id": "wild_spore"})

        # 1. Verify prompt contains ZERO parent-pair or tuned-parameter spoilers
        prompt_txt = build_scientific_player_prompt(w, w.players[4])
        self.assertNotIn("recipient=seed_", prompt_txt)
        self.assertNotIn('"fiber_angle_deg":35', prompt_txt)
        self.assertNotIn('"shunt_q":4.6', prompt_txt)

        # 2. Exact v0.3 Tick-5 inequality spoiler bug MUST be rejected immediately
        r_ineq = w.execute_player_decision(
            w.players[4],
            {
                "action": "propose_composition",
                "recipient_id": "seed_graded_reed",
                "donor_id": "seed_endothermic_salt",
                "target_challenge": "zone2_magma_rift",
                "expr_real": "B_eff >= 2400",
                "lean_expr_int": "fn(wit) >= 2400",
            },
        )
        self.assertEqual(r_ineq["status"], "invalid_formula_syntax")

        # 3. Division / decimal in Lean integer expression MUST be rejected
        r_div = w.execute_player_decision(
            w.players[4],
            {
                "action": "propose_composition",
                "recipient_id": "seed_graded_reed",
                "donor_id": "seed_endothermic_salt",
                "target_challenge": "zone2_magma_rift",
                "expr_real": "0.85 * x + 2.0 * y",
                "lean_expr_int": "p.1 * p.2 / 3000",
            },
        )
        self.assertEqual(r_div["status"], "invalid_lean_syntax")

        # 4. Constant expr_real (ignoring parent wires x, y) and self-cross MUST be rejected
        r_const = w.execute_player_decision(
            w.players[4],
            {
                "action": "propose_composition",
                "recipient_id": "seed_graded_reed",
                "donor_id": "seed_endothermic_salt",
                "target_challenge": "zone2_magma_rift",
                "expr_real": "3450.0",
                "lean_expr_int": "p.1 + 2 * p.2",
            },
        )
        self.assertEqual(r_const["status"], "invalid_formula_syntax")

        r_self = w.execute_player_decision(
            w.players[4],
            {
                "action": "propose_composition",
                "recipient_id": "seed_graded_reed",
                "donor_id": "seed_graded_reed",
                "target_challenge": "zone2_magma_rift",
                "expr_real": "2.0 * x + 2.0 * y",
                "lean_expr_int": "p.1 + p.2",
            },
        )
        self.assertEqual(r_self["status"], "distinct_parents_required")

        # 5. Valid equations with omitted OR copy-pasted template params MUST fail PDE!
        for untuned_params in ({}, {"fiber_angle_deg": 10.0, "endo_flux_gain": 0.5, "bragg_pairs": 3, "shunt_q": 1.0}):
            r_untuned = w.execute_player_decision(
                w.players[4],
                {
                    "action": "propose_composition",
                    "recipient_id": "seed_graded_reed",
                    "donor_id": "seed_endothermic_salt",
                    "target_challenge": "zone2_magma_rift",
                    "expr_real": "0.85 * x + 2.0 * y",
                    "lean_expr_int": "p.1 + 2 * p.2",
                    "params": untuned_params,
                },
            )
            self.assertIn(r_untuned["status"], ("ood_contraption_explosion", "pde_subthreshold"))
        self.assertNotIn("rift", w.unlocked_zones)

        # 6. Genuine multi-generation progression across Zones 2 -> 3 -> 4 -> 5
        r_z2 = w.execute_player_decision(
            w.players[5],
            {
                "action": "propose_composition",
                "recipient_id": "seed_graded_reed",
                "donor_id": "seed_endothermic_salt",
                "target_challenge": "zone2_magma_rift",
                "expr_real": "0.85 * x + 2.05 * y",
                "lean_expr_int": "p.1 + 2 * p.2",
                "params": {"fiber_angle_deg": 36.0, "endo_flux_gain": 1.45},
            },
        )
        self.assertEqual(r_z2["status"], "breakthrough_accepted")
        comp_rift_id = r_z2["comp_id"]

        w.execute_player_decision(w.players[6], {"action": "craft_instrument", "instrument": "spectrometer"})
        w.execute_player_decision(w.players[6], {"action": "formalize_wild", "phenom_id": "wild_bragg_quartz"})
        w.execute_player_decision(w.players[6], {"action": "formalize_wild", "phenom_id": "wild_piezo_basalt"})

        # Untuned Zone 3 fails (and Era-2 formula 1*p.1 + 2*p.2 fails Lean 4 witness 500 < 520!)
        r_z3_lean_block = w.execute_player_decision(
            w.players[7],
            {
                "action": "propose_composition",
                "recipient_id": "seed_biolum_spore",
                "donor_id": "seed_bragg_quartz",
                "target_challenge": "zone3_prism_caverns",
                "expr_real": "1.35 * x + 42.0 * y",
                "lean_expr_int": "p.1 + 2 * p.2",
                "params": {"bragg_pairs": 9.0},
            },
        )
        self.assertEqual(r_z3_lean_block["status"], "lean_rejected_safe_block")

        r_z3_bad = w.execute_player_decision(
            w.players[7],
            {
                "action": "propose_composition",
                "recipient_id": "seed_biolum_spore",
                "donor_id": "seed_bragg_quartz",
                "target_challenge": "zone3_prism_caverns",
                "expr_real": "1.35 * x + 50.0 * y",
                "lean_expr_int": "2 * p.1 + 2 * p.2",
                "params": {"bragg_pairs": 3.0},
            },
        )
        self.assertEqual(r_z3_bad["status"], "pde_subthreshold")

        # Tuned Zone 3 unlocks Caverns
        r_z3 = w.execute_player_decision(
            w.players[7],
            {
                "action": "propose_composition",
                "recipient_id": "seed_biolum_spore",
                "donor_id": "seed_bragg_quartz",
                "target_challenge": "zone3_prism_caverns",
                "expr_real": "1.35 * x + 42.0 * y",
                "lean_expr_int": "2 * p.1 + 2 * p.2",
                "params": {"bragg_pairs": 9.0},
            },
        )
        self.assertEqual(r_z3["status"], "breakthrough_accepted")

        w.execute_player_decision(w.players[8], {"action": "craft_instrument", "instrument": "oscilloscope"})
        w.execute_player_decision(w.players[8], {"action": "formalize_wild", "phenom_id": "wild_inductive_lode"})

        # Untuned Zone 4 fails resonant RLC impedance match (and Era-3 formula 2*p.1 + 2*p.2 fails Lean 4 min 160 < 200!)
        r_z4_lean_block = w.execute_player_decision(
            w.players[9],
            {
                "action": "propose_composition",
                "recipient_id": "seed_piezo_basalt",
                "donor_id": "seed_inductive_shunt",
                "target_challenge": "zone4_piezo_peaks",
                "expr_real": "2.75 * x + 250.0 * y",
                "lean_expr_int": "2 * p.1 + 2 * p.2",
                "params": {"shunt_q": 4.8},
            },
        )
        self.assertEqual(r_z4_lean_block["status"], "lean_rejected_safe_block")

        r_z4_bad = w.execute_player_decision(
            w.players[9],
            {
                "action": "propose_composition",
                "recipient_id": "seed_piezo_basalt",
                "donor_id": "seed_inductive_shunt",
                "target_challenge": "zone4_piezo_peaks",
                "expr_real": "2.75 * x + 240.0 * y",
                "lean_expr_int": "2 * p.1 + 3 * p.2",
                "params": {"shunt_q": 1.0},
            },
        )
        self.assertEqual(r_z4_bad["status"], "pde_subthreshold")

        # Tuned Zone 4 unlocks Peaks
        r_z4 = w.execute_player_decision(
            w.players[9],
            {
                "action": "propose_composition",
                "recipient_id": "seed_piezo_basalt",
                "donor_id": "seed_inductive_shunt",
                "target_challenge": "zone4_piezo_peaks",
                "expr_real": "2.75 * x + 250.0 * y",
                "lean_expr_int": "2 * p.1 + 3 * p.2",
                "params": {"shunt_q": 4.8},
            },
        )
        self.assertEqual(r_z4["status"], "breakthrough_accepted")
        comp_peaks_id = r_z4["comp_id"]

        w.execute_player_decision(w.players[10], {"action": "formalize_wild", "phenom_id": "wild_supercond"})

        # Raw 1-map seeds CANNOT ignite Zone 5 even with valid Lean bounds + tuned params!
        r_z5_raw = w.execute_player_decision(
            w.players[11],
            {
                "action": "propose_composition",
                "recipient_id": "seed_piezo_basalt",
                "donor_id": "seed_supercond_perov",
                "target_challenge": "zone5_horizon_collider",
                "expr_real": "1.5 * x + 1.8 * y",
                "lean_expr_int": "2 * p.1 + 3 * p.2",
                "params": {"endo_flux_gain": 1.45, "bragg_pairs": 9.0, "shunt_q": 4.8, "fiber_angle_deg": 36.0},
            },
        )
        self.assertIn(r_z5_raw["status"], ("ood_contraption_explosion", "pde_subthreshold"))
        self.assertFalse(w.horizon_collider_ignited)

        # Evolved multi-domain parent (`comp_peaks_*`) WITHOUT tuned cryo/angle params ALSO fails!
        r_z5_untuned = w.execute_player_decision(
            w.players[11],
            {
                "action": "propose_composition",
                "recipient_id": comp_peaks_id,
                "donor_id": "seed_supercond_perov",
                "target_challenge": "zone5_horizon_collider",
                "expr_real": "0.35 * x + 1.15 * y",
                "lean_expr_int": "p.1 + 4 * p.2",
                "params": {},
            },
        )
        self.assertEqual(r_z5_untuned["status"], "ood_contraption_explosion")

        # Genuine 2nd-generation composition (`comp_peaks_*` x `seed_supercond_perov`) WITH tuned 4-field params ignites Era 5!
        for p in w.players:
            p.reset_day_returns()
        r_z5_ok = w.execute_player_decision(
            w.players[12],
            {
                "action": "propose_composition",
                "recipient_id": comp_peaks_id,
                "donor_id": "seed_supercond_perov",
                "target_challenge": "zone5_horizon_collider",
                "expr_real": "0.35 * x + 1.15 * y",
                "lean_expr_int": "p.1 + 4 * p.2",
                "params": {"endo_flux_gain": 1.45, "bragg_pairs": 9.0, "shunt_q": 4.8, "fiber_angle_deg": 36.0},
            },
        )
        self.assertEqual(r_z5_ok["status"], "breakthrough_accepted")
        self.assertTrue(w.horizon_collider_ignited)
        self.assertEqual(w.current_era, 5)
        self.assertIn(comp_rift_id, w.registry[r_z5_ok["comp_id"]].comp.parent_comp_ids)
        # Verify multi-era FormalGen royalties flow back to Peaks discoverer (player 9)!
        self.assertGreater(w.players[9].royalty_reward_day, 0.0)


if __name__ == "__main__":
    unittest.main()
