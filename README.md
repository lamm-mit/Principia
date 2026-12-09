# PRINCIPIA: *Odyssey of Laws*

**Compositional Scientific Discovery via Formal String-Diagram Synthesis, Machine-Checked `Lean 4.36.0` Gates, Continuum Multiphysics PDEs, and `google/gemma-4-E4B-it` Dual-LoRA Co-Evolution**

📄 **Manuscript:** [`paper/main.pdf`](paper/main.pdf) ([`paper/main.tex`](paper/main.tex))

<p align="center">
  <img src="assets/principia_world_overview.jpg" width="95%" alt="PRINCIPIA 5-Frontier Archipelago Overview"/>
</p>

<p align="center">
  <img src="assets/principia_gameplay_closeup.jpg" width="95%" alt="PRINCIPIA Embodied Gemma-4 Scientists, Instruments & Dual-LoRA Mentorship"/>
</p>

---

## Overview

**PRINCIPIA** investigates **compositional scientific discovery as an emergent, self-organizing whole system** across **`N = 256` embodied open-weight language-model scientists** (`google/gemma-4-E4B-it`, Apache 2.0) inhabiting a progression-gated 5-biome multiphysics Archipelago:

1. **Zero Pre-Scripted Tech Tree (`FormalGen` Categorical String Diagrams):**
   - Every diagnostic instrument, metamaterial, and megastructure is authored online by applying **FormalGen** (`Marom & Buehler, 2026`) categorical string-diagram operators—**`Addition`**, **`Substitution`**, and **`Crossover`**—over 6D SI-typed physical morphisms (`[m, kg, s, K, A, mol]`), tracking **green** (kept recipient), **pale-yellow** (spliced donor), and **gold** (newly synthesized) map provenance royalties.
2. **Statement-Locked `Lean 4.36.0` Kernel Safety Gate (`lean/Principia`):**
   - Every candidate string diagram compiles an immutable, SHA-256 statement-locked `Lean 4.36.0` theorem verifying **6D SI dimensional homogeneity**, **nonempty operating witnesses**, **codomain interval preservation** (`omega` + `decide_diagram`), and **strict kernel axiom hygiene** (`propext`, `Classical.choice`, `Quot.sound` only; zero `sorryAx`) *before* invoking the continuum PDE solver.
3. **First-Principles Continuum Multiphysics PDEs & Epistemic Novelty ($U_\perp$):**
   - Ground-truth frontier challenges solve coupled boundary-value **64-node enthalpy-conduction + thermal-softening Euler–Bernoulli beam**, **24 m dispersive Helmholtz transfer-matrix wave**, **storm-impulse piezo-inductive RLC transient**, and **4-field superconducting collider** PDE/ODEs, audited for **Epistemic-Wall Novelty** ($R^2_{\text{prior}} < 0.35$).
4. **Online Bi-Orthogonal Three-Channel Dual-LoRA Weight Evolution (`Gemma4DualLoRALinear`):**
   - **Channel 1 (`Every 16 Ticks / 1 Population Round`):** Active-slice Critic-Free **GRPO** with Schulman KL regularization on **`N = 256` Batched Personal Orthogonal LoRAs** (`r = 8`, $\perp \mathcal{V}_{\text{in,ref}} \oplus \mathcal{Q}_{\text{trunk}}$), cutting unified-memory allocation on `NVIDIA GB10` (`121 GiB`) from `58.4 GB` to **`24.1 GB`** at `8,192`-token context.
   - **Channel 2 (`Every 32 Ticks / Academy Convocation`):** Rank-8 Reduced **QR-SVD Master–Apprentice LoRA Crossover** fueled by map-level provenance royalties.
   - **Channel 3 (`Upon Dual-Oracle Breakthroughs`):** Dual-Oracle (`Lean 4.36.0` $\cap$ `2D PDE`) **Shared Trunk Distillation + Exact QR-SVD Compression** (`rank <= 24`).

---

## Experimental Results (`N = 256` `google/gemma-4-E4B-it` Scientists + `Lean 4.36.0`, `3.88M` Tokens)

### Campaign II — Deep 32-Round (`512`-Tick, `24,576`-Decision, `3.33M`-Token) Zero-Spoiler Co-Evolution
*(Strict zero-fallback raw LLM formula authoring `strict_llm_authoring = True`, `8,192` input / `512` output tokens; [`results/real_v046_512_n256/`](results/real_v046_512_n256/))*

| Experimental Arm (`N = 256`, `512` Ticks) | Era Reached | Registry ($U_\perp$) | Reproduction $R_d$ | Certified `Lean 4.36.0` Proofs | Peak Per-Round Rate | Weight Modes $N_{\text{eff}}^W$ (Peak $\to$ End) | Trunk $\|\Delta W_{\text{tr}}\|_F$ | Valid JSON |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1_dual_lora_lean` *(Shared SVD Trunk + 256 Personal LoRAs + Lean 4)*** | **3 / 5** | **9 (2)** | **0.954** | **1,947 / 7,666 (25.4%)** *(4.61× RAG)* | **40.3% (+96/rnd)** | **99.6 $\to$ 77.3 / 256** *(Consolidated)* | **0.232** | 99.6% |
| **`5_personal_loras_only` *(256 Personal LoRAs Only, No Trunk)*** | **3 / 5** | **9 (2)** | **0.954** | 1,312 / 7,935 (16.5%) *(3.11× RAG)* | 28.5% (+72/rnd) | 75.2 $\to$ 97.0 / 256 *(Diffuse)* | 0.000 | 99.0% |
| **`3_frozen_rag` *(Frozen Gemma-4 + 8K Stigmergic RAG, $\Delta W = 0$)*** | 2 / 5 *(Stalled 502t)* | 7 (1) | 0.663 | 422 / 7,969 (5.3%) | 4.1% *(Flat R2–32)* | 0.0 $\to$ 0.0 / 256 | 0.000 | **99.9%** |

### Campaign I — Controlled 5-Arm Architecture & Formal-Safety Ablation (`160` Ticks, `552k` Tokens)
*([`results/real_first_run_n256/`](results/real_first_run_n256/))*

| Experimental Arm (`N = 256`, `160` Ticks) | Era Reached | Registry ($U_\perp$) | Reproduction $R_d$ | `Lean 4.36.0` Proofs | Weight Modes $N_{\text{eff}}^W$ | Trunk $\|\Delta W_{\text{tr}}\|_F$ | Emergent Guilds |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1_dual_lora_lean` *(Full Principia)*** | **2 / 5** | **7 (1)** | **0.663** | **11 / 13** | **59.4 / 256** | 0.362 | **3** *(80 DELV / 166 ALCH / 10 ARTF)* |
| **`5_personal_loras_only` *(No Shared Trunk)*** | 1 / 5 | 4 (0) | 0.275 | 6 / 8 | 18.0 / 256 | 0.000 | 1 *(256 DELV)* |
| **`2_dual_lora_no_lean` *(No `Lean 4` Gate)*** | 1 / 5 | 4 (0) | 0.275 | 0 / 0 *(Unverified Drift)* | 18.3 / 256 | 0.362 | 1 *(256 DELV)* |
| **`4_shared_lora_only` *(No Personal LoRAs)*** | 1 / 5 | 4 (0) | 0.275 | 4 / 5 | 0.0 / 256 | 0.364 | 1 *(256 DELV)* |
| **`3_frozen_rag` *(Frozen Weights, $\Delta W = 0$)*** | 1 / 5 | 4 (0) | 0.275 | 5 / 6 | 0.0 / 256 | 0.000 | 1 *(256 DELV)* |

---

## Publication Figure Suite

<p align="center">
  <img src="figures/Fig_Principia_Focused_Architecture_Comparison.png" width="98%" alt="Multi-Metric Architecture & Formal-Safety Scorecard"/>
</p>

<p align="center">
  <img src="figures/Fig_Principia_Deep512_ZeroSpoiler_Dynamics.png" width="98%" alt="32-Round Zero-Spoiler Dynamics & Emergent Phase-Cooled Bragg Laser Relay"/>
</p>

<p align="center">
  <img src="figures/Fig_Principia_Multiplex_Network_and_Dynamics.png" width="98%" alt="256-Player Multiplex Discovery Networks & 2D Thermo-Elastic Viaduct PDE"/>
</p>

<p align="center">
  <img src="figures/Fig_Principia_LoRA_Phylogeny_and_FormalGen.png" width="98%" alt="512-Tick 43-Layer Gemma-4 LoRA Phylogeny, Singular Spectra & Two-Factor Law"/>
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

### 3. Regenerate Publication Figures & Compile Manuscript
```bash
python3 scripts/plot_principia_publication_suite.py
cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```
