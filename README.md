# PRINCIPIA: *Odyssey of Laws*

**Open-Ended Compositional Scientific Discovery World with `Lean 4` Verification, Continuum Multiphysics PDEs, and `google/gemma-4-E4B-it` Dual-LoRA Self-Evolution**

<p align="center">
  <img src="assets/principia_world_overview.jpg" width="94%" alt="PRINCIPIA 5-Frontier Archipelago Overview"/>
</p>

<p align="center">
  <img src="assets/principia_gameplay_closeup.jpg" width="94%" alt="PRINCIPIA Street-Level Players, Instruments & LoRA Mentorship"/>
</p>

---

## Overview

**PRINCIPIA** studies **scientific discovery as an emergent, self-organizing whole system** across hundreds (`N = 64–512`) of embodied, self-evolving language-model players (`google/gemma-4-E4B-it`, Apache 2.0) inhabiting a progression-gated 5-biome Archipelago:

1. **Zero Pre-Scripted Tech Tree (`FormalGen` Categorical String Diagrams):**
   - Every instrument, metamaterial, and megastructure is constructed online by players applying **FormalGen** (`Marom & Buehler, 2026`) string-diagram operators—**`Addition`**, **`Substitution`**, and **`Crossover`**—over SI-typed physical morphisms (`[m, kg, s, K, A, mol]`), tracking **green** (parent), **pale-yellow** (donor), and **gold** (newly invented) map provenance.
2. **Kernel-Checked `Lean 4.36` Formal Verification (`lean/Principia`):**
   - Every candidate composition emits an immutable, SHA-256 statement-locked `Lean 4` certificate verifying **6D SI dimensional homogeneity**, **nonempty operating windows**, **domain/safety guard preservation**, and **strict kernel axiom auditing** (`propext`, `Classical.choice`, `Quot.sound` only; zero `sorryAx`).
3. **First-Principles Continuum Multiphysics PDEs & Epistemic Novelty ($U_\perp$):**
   - Ground-truth world challenges solve coupled 2D/1D **thermo-elastic graded beam**, **Helmholtz transfer-matrix wave**, **piezo-inductive RLC transient**, and **4-field superconducting collider** PDE/ODEs, audited for **Zero-Shot Epistemic Wall Novelty** ($R^2_{\text{prior}} < 0.35$).
4. **Online Three-Channel Dual-LoRA Weight Evolution (`Gemma4DualLoRALinear`):**
   - **Channel 1 (`Every 50 Ticks`):** Critic-free Era-Normalized **GRPO** + Hindsight Compiler-Repair on **`N` Player-Level Orthogonal LoRAs** (`r = 8`, $\perp \mathcal{V}_{\text{in,ref}} \oplus \mathcal{Q}_{\text{trunk}}$), executed in parallel via `torch.bmm` and fueled by map-level **Provenance Royalties**.
   - **Channel 2 (`Every 150 Ticks`):** Master–Apprentice **Rank-8 Orthogonal SVD LoRA Crossover**.
   - **Channel 3 (`Every 150 Ticks`):** Dual-Oracle (`Lean 4` $\cap$ `2D PDE`) **Shared Trunk Distillation + Exact QR-SVD Compression** (`rank <= 24`).

---

## Initial 5-Arm Verification Scorecard (`N = 64` Players, `Lean 4.36.0` + 2D Continuum PDEs)

| Experimental Arm | Era Reached | Apex Collider Ignited | Reproduction $R_d$ | OOD Contraption Blowups | Weight Diversity $N_{\text{eff}}^W$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`1_dual_lora_lean` *(Shared + Personal LoRAs + Lean 4)*** | **5 / 5** | **True** | **2.05** *(Supercritical)* | **0** | **34.6 / 64** |
| **`2_dual_lora_no_lean` *(Dual-LoRA, Empirical PDE Only)*** | 4 / 5 | False | 1.99 | **162** | 39.7 / 64 |
| **`3_frozen_rag` *(Frozen Weights, $\Delta W = 0$)*** | 1 / 5 | False | 0.28 *(Subcritical)* | 0 | 0.0 / 64 |
| **`4_shared_lora_only` *(Shared Trunk Only, $\Delta W_{\text{pers}} = 0$)*** | 1 / 5 | False | 0.28 *(Subcritical)* | 0 | 0.0 / 64 |
| **`5_personal_loras_only` *(Siloed Personal Only, $\Delta W_{\text{trunk}} = 0$)*** | 5 / 5 | True | 2.08 | 0 | 20.5 / 64 *(41% lower diversity; -30% recovery after Library Burn)* |

---

## Quickstart

### 1. Build `Lean 4` Kernel & Run Unit Tests
```bash
cd lean && lake build && cd ..
python3 -m pip install -e .
python3 -m unittest tests/test_principia_suite.py -v
```

### 2. Run the 5-Arm Controlled Ablation Benchmark (Local M4 Max or Linux GPU)
```bash
# Fast local M4 Max (`mps`) 5-arm validation sweep (N=64 players):
python3 -m principia.cli benchmark --backend policy_lora --n-players 64 --ticks 600

# Full `google/gemma-4-E4B-it` 256-player run on Linux CUDA box:
python3 -m principia.cli benchmark --backend hf_gemma4 --hf-model-id google/gemma-4-E4B-it --device cuda --n-players 256 --ticks 1200
```

### 3. One-Line Tailscale / Linux SSH Detached Launcher
```bash
bash scripts/bootstrap_and_launch_linux.sh results/linux_gemma4_n256 256 1200 hf_gemma4
```

### 4. Launch the Live Browser Observatory
```bash
python3 -m principia.cli serve --port 8780 --trace results/benchmark_5arm/1_dual_lora_lean.json
```
