# PRINCIPIA: Co-Evolution of Compositional Scientific Knowledge and Artificial Intelligence

**Through Formal Categorical String-Diagram Verification (`Lean 4`), Multiphysics Simulation, and `google/gemma-4-E4B-it` Dual-LoRA Weight Evolution**

**Markus J. Buehler**  
*Laboratory for Atomistic and Molecular Mechanics (LAMM), Massachusetts Institute of Technology (MIT)*  
**Preprint:** [By Their Own Making: Shared Representations, Emergent Capabilities, and the Discovery Regime in Science](https://www.alphaxiv.org/abs/2611.shared-representations-scientific-discovery)

<p align="center">
  <img src="assets/principia_world_overview.jpg" width="95%" alt="PRINCIPIA 5-Frontier Archipelago Overview"/>
</p>

<p align="center">
  <img src="assets/principia_gameplay_closeup.jpg" width="95%" alt="PRINCIPIA Embodied Gemma-4 Scientists, Instruments & Dual-LoRA Mentorship"/>
</p>

---

## Overview

**PRINCIPIA** investigates how **compositional scientific discovery and population-scale neural intelligence co-evolve** across **`N = 256` embodied open-weight language-model scientists** (`google/gemma-4-E4B-it`, Apache 2.0) inhabiting a progression-gated 5-biome multiphysics Archipelago:

1. **Compositional Categorical Mechanisms (`FormalGen` String Diagrams):**
   - Every composite mechanism is authored online by applying **FormalGen** (`Marom & Buehler, 2026`) string-diagram operators—**`Addition`**, **`Substitution`**, and **`Crossover`**—over 6D SI-typed physical ports (`[m, kg, s, K, A, mol]`), tracking **green** (kept recipient), **pale-yellow** (spliced donor), and **gold** (newly synthesized) map provenance royalties.
2. **Statement-Locked `Lean 4.36.0` Categorical Interface & Integer-Surrogate Formal Verification (`lean/Principia`):**
   - Every candidate string diagram compiles an immutable statement-locked `Lean 4.36.0` file verifying **categorical port & 6D SI wire interface unification**, **nonempty operating witnesses**, **integer-surrogate codomain interval preservation** (`omega` + `decide`), and **strict kernel axiom hygiene** (`propext`, `Classical.choice`, `Quot.sound` only; zero `sorryAx`) *before* invoking numerical simulation (while real-valued constitutive prediction accuracy is validated numerically by the simulator).
3. **Numerical Multiphysics Simulators & Counterfactual Mechanism Audits:**
   - Ground-truth frontier challenges evaluate a **64-node nonlinear enthalpy-conduction PDE + softening beam compliance model**, a **49-band dispersive 24 m spectral cavity-attenuation model**, a **350-step storm-impulse piezo-inductive RLC transient ODE**, and a **4-field cryo-Lorentz collider balance**, audited via counterfactual single-mechanism removal and uncoupled-baseline departure ($R^2_{\text{prior}} < 0.35$).
4. **Online Bi-Orthogonal Three-Channel Dual-LoRA Co-Evolution (`Gemma4DualLoRALinear`):**
   - **Channel 1 (`Every 16 Ticks / 1 Population Round`):** Filtered positive-advantage (`A_hat > 0.05`, top-12 active-slice) Critic-Free **GRPO** with Schulman KL anchoring against $\pi_{\text{base+tr}}$ on **`N = 256` Batched Personal Orthogonal LoRAs** (`r = 8`, per-layer $\perp \mathcal{V}_{\text{in,ref}} \oplus \mathcal{Q}_{\text{trunk}}$), cutting unified-memory allocation on `NVIDIA GB10` (`121 GiB`) from `58.4 GB` to **`24.1 GB`** at `8,192`-token context.
   - **Channel 2 (`Every 32 Ticks / Academy Convocation`):** Rank-8 Reduced **QR-SVD Master–Apprentice LoRA Mentorship** fueled by map-level provenance royalties.
   - **Channel 3 (`Upon Dual-Verified Breakthroughs`):** Dual-Verified (`Lean 4` $\cap$ simulator) **Shared Trunk Distillation + Exact QR-SVD Compression** (`rank <= 24`), tracked via a gauge-invariant $576$-probe bilinear effective weight-mode estimator ($N_{\text{eff}}^W \le 256$).

---

## Experimental Results (`N = 256` `google/gemma-4-E4B-it` Scientists, `37,376` Decisions, `3.88M` Tokens)

### Campaign II — Primary 32-Round (`512`-Tick, `24,576`-Decision, `3.33M`-Token) Zero-Spoiler Co-Evolution
*(Strict zero-fallback raw LLM formula authoring `strict_llm_authoring = True`, `8,192` input / `512` output tokens; [`results/real_v046_512_n256/`](results/real_v046_512_n256/))*

| Experimental Arm (`N = 256`, `512` Ticks) | Era (Optical Tick) | Optical Pred. (`Sim = 940.5621 W/m²`) | Registry ($U_\perp$) | Successful `Lean 4` Checks | Checks / GPU-Hour | Logged Sim. Outcomes | Peak Rate (Tick) | Bilinear Modes $N_{\text{eff}}^W$ (Peak $\to$ 496 $\to$ 512) | Trunk $\|\Delta W_{\text{tr}}\|_F$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1_dual_lora_lean` *(Shared Trunk + 256 Personal LoRAs + Lean 4)*** | **3 / 5** *(t=501)* | $768.8\text{ W/m}^2$ *(18.26% err, $x+0y$)* | **9 (2)** | **1,947 / 7,666 (25.4%)** *(4.61× RAG)* | **199.6 / h** *(2.03× RAG)* | **117** *(108 / 7 / 2)* | **40.3%** *(t=464)* | **99.6 $\to$ 80.2 $\to$ 77.3 / 256** | **0.165 $\to$ 0.232** |
| **`5_personal_loras_only` *(256 Personal LoRAs Only, No Trunk)*** | **3 / 5** *(**t=296**)* | **$940.6\text{ W/m}^2$ *(0.0040% err, $x+y$)* ** | **9 (2)** | 1,312 / 7,935 (16.5%) *(3.11× RAG)* | 169.9 / h *(1.73× RAG)* | 74 *(71 / 1 / 2)* | 28.5% *(t=480)* | 75.2 $\to$ 96.7 $\to$ 97.0 / 256 | 0.000 |
| **`3_frozen_rag` *(Frozen Gemma-4 + 8K Stigmergic RAG, $\Delta W = 0$)*** | 2 / 5 *(Unreached)* | — | 7 (1) | 422 / 7,969 (5.3%) | 98.4 / h | 21 *(20 / 0 / 1)* | 4.1% *(Flat R2–32)* | 0.0 $\to$ 0.0 $\to$ 0.0 / 256 | 0.000 |

### Campaign I — Preliminary 5-Arm Architectural Screen (`160` Ticks, `12,800` Decisions, `552k` Tokens)
*([`results/real_first_run_n256/`](results/real_first_run_n256/))*

| Experimental Arm (`N = 256`, `160` Ticks) | Era Reached | Registry ($U_\perp$) | Reproduction $R_d$ | `Lean 4` Passes | Runtime | Bilinear Modes $N_{\text{eff}}^W$ | Trunk $\|\Delta W_{\text{tr}}\|_F$ | Dominant Action Archetypes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1_dual_lora_lean` *(Full Principia)*** | **2 / 5** | **7 (1)** | **0.663** | **11 / 13** | 1.12 h | **59.4 / 256** | 0.362 | **3** *(80 DELV / 166 ALCH / 10 ARTF)* |
| **`5_personal_loras_only` *(No Shared Trunk)*** | 1 / 5 | 4 (0) | 0.275 | 6 / 10 | 0.55 h | 18.0 / 256 | 0.000 | 3 *(225 DELV / 3 ALCH / 28 ARTF)* |
| **`2_dual_lora_no_lean` *(`Lean 4` Disabled)*** | 1 / 5 | 4 (0) | 0.275 | 0 / 0 *(Verification Off)* | 0.64 h | 18.3 / 256 | 0.362 | 1 *(256 DELV)* |
| **`4_shared_lora_only` *(No Personal LoRAs)*** | 1 / 5 | 4 (0) | 0.275 | 4 / 4 | 0.33 h | 0.0 / 256 | 0.364 | 1 *(256 DELV)* |
| **`3_frozen_rag` *(Frozen Weights, $\Delta W = 0$)*** | 1 / 5 | 4 (0) | 0.275 | 5 / 5 | 0.25 h | 0.0 / 256 | 0.000 | 1 *(256 DELV)* |

---

## 512-Tick Co-Evolution & Multiphysics Dynamics

<p align="center">
  <img src="figures/Anim_Principia_Multiplex_and_FormalDynamics_512t.gif" width="98%" alt="512-Tick Live 256-Agent Multiplex Discovery Society & 3-Arm Co-Evolution Dynamics"/>
</p>

<p align="center">
  <img src="figures/Anim_Principia_Dendrogram_and_Multiphysics_512t.gif" width="98%" alt="512-Tick Curriculum-Free Circular LoRA Weight Dendrogram, FormalGen String Diagrams & Multiphysics Simulators"/>
</p>

*(Full 1080p H.264 MP4s: [`Anim_Principia_Multiplex_and_FormalDynamics_512t.mp4`](figures/Anim_Principia_Multiplex_and_FormalDynamics_512t.mp4) · [`Anim_Principia_Dendrogram_and_Multiphysics_512t.mp4`](figures/Anim_Principia_Dendrogram_and_Multiphysics_512t.mp4))*

---

## Publication Figure Suite

<p align="center">
  <img src="figures/Fig_Principia_Focused_Architecture_Comparison.png" width="98%" alt="Architecture, Formal-Productivity & Wall-Clock Efficiency Scorecard"/>
</p>

<p align="center">
  <img src="figures/Fig_Principia_Deep512_ZeroSpoiler_Dynamics.png" width="98%" alt="32-Round Zero-Spoiler Dynamics & Dispersive Spectral Cavity Optical Relay"/>
</p>

<p align="center">
  <img src="figures/Fig_Principia_Multiplex_Network_and_Dynamics.png" width="98%" alt="256-Player Multiplex Discovery Networks & Thermo-Elastic Counterfactual Audit"/>
</p>

<p align="center">
  <img src="figures/Fig_Principia_LoRA_Phylogeny_and_FormalGen.png" width="98%" alt="512-Tick 43-Layer Gemma-4 Weight-Similarity Dendrogram, Singular Spectra & Non-Circular Lagged Scaling"/>
</p>

---

## Quickstart & Reproducibility

### 1. Build `Lean 4.36.0` Categorical Physics Kernel & Run Verification Suite
```bash
cd lean && lake build && cd ..
python3 -m pip install -e .
python3 -m pytest tests/test_principia_suite.py -v
```

### 2. Launch Full Zero-Spoiler `google/gemma-4-E4B-it` Campaign (`N = 256`, `8,192` Input / `512` Output Tokens)
```bash
python3 -m principia.cli real-gemma \
  --hf-model-id google/gemma-4-E4B-it \
  --device cuda \
  --n-players 256 \
  --ticks 512 \
  --max-new-tokens 512 \
  --arms 1_dual_lora_lean,5_personal_loras_only,3_frozen_rag \
  --out results/real_v046_512_n256
```

---

## Citation

If you find this repository or study useful in your research, please cite:

```bibtex
@misc{2611.shared-representations-scientific-discovery,
      title={By Their Own Making: Shared Representations, Emergent Capabilities, and the Discovery Regime in Science},
      author={Markus J. Buehler},
      year={2026},
      publisher={alphaXiv},
      url={https://www.alphaxiv.org/abs/2611.shared-representations-scientific-discovery},
}
```

## License

Licensed under the Apache License, Version 2.0 (`Apache-2.0`). Copyright 2026 Markus J. Buehler, Laboratory for Atomistic and Molecular Mechanics (LAMM), Massachusetts Institute of Technology (MIT). See [`LICENSE`](LICENSE) for the full text.
