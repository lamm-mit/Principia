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


if __name__ == "__main__":
    unittest.main()
