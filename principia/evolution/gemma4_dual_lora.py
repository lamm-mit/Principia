"""
principia.evolution.gemma4_dual_lora
====================================
Device-agnostic (`CUDA` / Apple `MPS` / `CPU`) Two-Tier Continual Orthogonal Multi-LoRA
engine tailored to `google/gemma-4-E4B-it` (`model.language_model.layers.0..41`):
  - Tier 1 (`Shared SVD-Bounded Trunk LoRA`, `rank <= trunk_keep_rank`, `⊥ V_in_ref`):
    Distills Dual-Oracle (`Lean 4` Kernel ∩ Continuum PDE) accepted compositional mechanisms.
  - Tier 2 (`Batched N Player-Level Personal LoRAs`, `r_pers = 8`, `⊥ V_in_ref ⊕ Q_trunk`):
    Executed in parallel via `torch.bmm`, trained per player via Critic-Free GRPO + Hindsight
    Compiler Repair, and evolved across lineages via Rank-8 Orthogonal SVD Apprentice Crossover.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def select_device(preferred: str = "auto") -> torch.device:
    pref = preferred.lower().strip()
    if pref == "cuda" or (pref == "auto" and torch.cuda.is_available()):
        if torch.cuda.is_available():
            return torch.device("cuda")
    if pref == "mps" or (
        pref == "auto" and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
    ):
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
    return torch.device("cpu")


def _svd_dev(dev: torch.device) -> torch.device:
    """Uses `cpu` for exact `float64` QR/SVD when running on Apple `mps`, or native `cuda` on Linux GPUs."""
    return torch.device("cpu") if dev.type == "mps" else dev


class Gemma4DualLoRALinear(nn.Module):
    """Wraps a frozen `nn.Linear` projection with Shared SVD Trunk + `N` Batched Personal Orthogonal LoRAs."""

    def __init__(
        self,
        base_layer: nn.Linear,
        n_players: int = 256,
        r_pers: int = 8,
        trunk_alpha: float = 4.0,
        pers_alpha: float = 6.0,
        seed_offset: int = 0,
    ) -> None:
        super().__init__()
        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad = False

        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.n_players = n_players
        self.r_pers = r_pers
        self.trunk_alpha = trunk_alpha
        self.pers_alpha = pers_alpha

        self.enable_trunk = True
        self.enable_personal = True
        self.active_player_ids: torch.Tensor | None = None
        self.active_slot_ids: torch.Tensor | None = None
        self.B_active_slice: nn.Parameter | None = None
        self.capturing_ref_cov = False
        self._ref_chunks: list[torch.Tensor] = []

        dev = base_layer.weight.device
        # Reference pretraining input subspace V_in_ref: [d_in, r_ref]
        self.register_buffer(
            "V_in_ref", torch.empty((self.in_features, 0), device=dev, dtype=torch.float32), persistent=False
        )
        # Trunk factor matrices: A_trunk [r_T, d_in], B_trunk [d_out, r_T]
        self.register_buffer(
            "A_trunk_frozen", torch.empty((0, self.in_features), device=dev, dtype=torch.float32), persistent=False
        )
        self.register_buffer(
            "B_trunk_frozen", torch.empty((self.out_features, 0), device=dev, dtype=torch.float32), persistent=False
        )
        self.register_buffer(
            "Q_trunk_out", torch.empty((self.out_features, 0), device=dev, dtype=torch.float32), persistent=False
        )

        # Active trainable trunk increment during Canon consolidation steps
        self.A_trunk_inc: nn.Parameter | None = None
        self.B_trunk_inc: nn.Parameter | None = None

        # Tier 2: N Player-Level Personal Orthogonal LoRAs
        # `A_pers` initialized directly on target device in compact bfloat16 (<0.2s on CUDA for N=256!)
        torch.manual_seed(20261205 + self.in_features * 13 + self.out_features * 7 + seed_offset)
        a_init = torch.randn((n_players, r_pers, self.in_features), device=dev, dtype=torch.bfloat16) * (
            1.0 / math.sqrt(self.in_features)
        )
        self.A_pers = nn.Parameter(a_init, requires_grad=False)
        b_dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
        self.B_pers = nn.Parameter(
            torch.zeros((n_players, self.out_features, r_pers), device=dev, dtype=b_dtype),
            requires_grad=False,
        )
        # Lazy per-player AdamW moment states (allocated on demand only for updated players)
        self._adam_m1: dict[int, torch.Tensor] = {}
        self._adam_m2: dict[int, torch.Tensor] = {}
        self._adam_step: dict[int, int] = {}

    @torch.no_grad()
    def finalize_ref_subspace_(self, k_ref: int = 16) -> None:
        """Extracts top-`k_ref` principal input directions `V_in_ref` to protect pretraining syntax."""
        if not self._ref_chunks:
            return
        dev = self.base_layer.weight.device
        ldev = _svd_dev(dev)
        X = torch.cat(self._ref_chunks, dim=0).to(ldev).to(torch.float32)
        self._ref_chunks.clear()
        X = torch.nan_to_num(X, nan=0.0, posinf=1e3, neginf=-1e3)
        norms = torch.linalg.norm(X, dim=-1, keepdim=True)
        X = X / torch.clamp(norms, min=1e-8)
        try:
            _, _, Vh = torch.linalg.svd(X, full_matrices=False)
        except RuntimeError:
            cov = X.T @ X + 1e-5 * torch.eye(self.in_features, device=ldev, dtype=torch.float32)
            _, evecs = torch.linalg.eigh(cov)
            Vh = evecs.flip(-1).T
        k = min(k_ref, Vh.shape[0])
        self.V_in_ref = Vh[:k, :].T.to(dev, dtype=torch.float32).contiguous()
        self.project_personal_biorthogonal_()

    def start_trunk_increment_(self, delta_r: int = 4) -> list[nn.Parameter]:
        """Allocates a fresh orthogonal rank-`delta_r` increment for Shared Trunk distillation."""
        dev = self.base_layer.weight.device
        a = torch.randn((delta_r, self.in_features), device=dev, dtype=torch.float32) * (
            1.0 / math.sqrt(self.in_features)
        )
        if self.V_in_ref.shape[1] > 0:
            a = a - (a @ self.V_in_ref) @ self.V_in_ref.T
        b = torch.zeros((self.out_features, delta_r), device=dev, dtype=torch.float32)
        self.A_trunk_inc = nn.Parameter(a, requires_grad=True)
        self.B_trunk_inc = nn.Parameter(b, requires_grad=True)
        return [self.A_trunk_inc, self.B_trunk_inc]

    @torch.no_grad()
    def bake_and_compress_trunk_svd_(self, keep_rank: int = 24) -> int:
        """Merges active trunk increment and compresses Shared Trunk back to `rank <= keep_rank` via QR-SVD."""
        dev = self.base_layer.weight.device
        ldev = _svd_dev(dev)

        a_parts = []
        b_parts = []
        if self.A_trunk_frozen.shape[0] > 0:
            a_parts.append(self.A_trunk_frozen)
            b_parts.append(self.B_trunk_frozen)
        if self.A_trunk_inc is not None and self.B_trunk_inc is not None:
            a_parts.append(self.A_trunk_inc.detach())
            b_parts.append(self.B_trunk_inc.detach())
            self.A_trunk_inc = None
            self.B_trunk_inc = None

        if not a_parts:
            return 0

        A_cat = torch.cat(a_parts, dim=0).to(ldev).to(torch.float32)  # [R, d_in]
        B_cat = torch.cat(b_parts, dim=1).to(ldev).to(torch.float32)  # [d_out, R]

        if self.V_in_ref.shape[1] > 0:
            V = self.V_in_ref.to(ldev).to(torch.float32)
            A_cat = A_cat - (A_cat @ V) @ V.T

        Qb, Rb = torch.linalg.qr(B_cat, mode="reduced")
        Qa, Ra = torch.linalg.qr(A_cat.T, mode="reduced")
        core = (Rb @ Ra.T).to(torch.float64)
        U64, S64, Vh64 = torch.linalg.svd(core, full_matrices=False)
        U, S, Vh = U64.float(), S64.float(), Vh64.float()

        k = min(keep_rank, int((S > 1e-7).sum().item()))
        if k == 0:
            self.A_trunk_frozen = torch.empty((0, self.in_features), device=dev, dtype=torch.float32)
            self.B_trunk_frozen = torch.empty((self.out_features, 0), device=dev, dtype=torch.float32)
            self.Q_trunk_out = torch.empty((self.out_features, 0), device=dev, dtype=torch.float32)
            return 0

        sqrtS = torch.sqrt(S[:k])
        B_new = (Qb @ U[:, :k]) * sqrtS.unsqueeze(0)
        A_new = (Vh[:k, :] @ Qa.T) * sqrtS.unsqueeze(1)
        Q_out = Qb @ U[:, :k]

        self.A_trunk_frozen = A_new.to(dev, dtype=torch.float32).contiguous()
        self.B_trunk_frozen = B_new.to(dev, dtype=torch.float32).contiguous()
        self.Q_trunk_out = Q_out.to(dev, dtype=torch.float32).contiguous()
        self.project_personal_biorthogonal_()
        return k

    @torch.no_grad()
    def project_personal_biorthogonal_(self) -> None:
        """Enforces `ΔW_i^pers ⊥ V_in_ref` (input) and `ΔW_i^pers ⊥ Q_trunk_out` (output) across all N players."""
        if self.V_in_ref.shape[1] > 0:
            a_f = self.A_pers.data.float()
            proj_in = torch.matmul(a_f, self.V_in_ref)
            a_f.sub_(torch.matmul(proj_in, self.V_in_ref.T))
            self.A_pers.data.copy_(a_f.to(self.A_pers.dtype))
        if self.Q_trunk_out.shape[1] > 0:
            b_f = self.B_pers.data.float()
            proj_out = torch.matmul(self.Q_trunk_out.T.unsqueeze(0), b_f)
            b_f.sub_(torch.matmul(self.Q_trunk_out.unsqueeze(0), proj_out))
            self.B_pers.data.copy_(b_f.to(self.B_pers.dtype))

    @torch.no_grad()
    def apprentice_svd_crossover_(
        self,
        apprentice_idx: int,
        master_idx: int,
        mix_lambda: float = 0.50,
        noise_sigma: float = 0.025,
    ) -> None:
        """
        Rank-preserving orthogonal SVD crossover between an Apprentice and a high-Royalty Master:
          ΔW_app <- SVD_{r=8}( (1 - λ) ΔW_app + λ ΔW_master + σ P_⊥(Ξ) )
        """
        dev = self.base_layer.weight.device
        ldev = _svd_dev(dev)
        r = self.r_pers

        Ba = self.B_pers.data[apprentice_idx].to(ldev).to(torch.float32)  # [d_out, r]
        Aa = self.A_pers.data[apprentice_idx].to(ldev).to(torch.float32)  # [r, d_in]
        Bm = self.B_pers.data[master_idx].to(ldev).to(torch.float32)
        Am = self.A_pers.data[master_idx].to(ldev).to(torch.float32)

        Bn = torch.randn((self.out_features, r), device=ldev, dtype=torch.float32) * (
            noise_sigma / math.sqrt(self.out_features)
        )
        An = torch.randn((r, self.in_features), device=ldev, dtype=torch.float32) * (
            1.0 / math.sqrt(self.in_features)
        )

        B_cat = torch.cat([(1.0 - mix_lambda) * Ba, mix_lambda * Bm, Bn], dim=1)  # [d_out, 3r]
        A_cat = torch.cat([Aa, Am, An], dim=0)  # [3r, d_in]

        Qb, Rb = torch.linalg.qr(B_cat, mode="reduced")
        Qa, Ra = torch.linalg.qr(A_cat.T, mode="reduced")
        U64, S64, Vh64 = torch.linalg.svd((Rb @ Ra.T).to(torch.float64), full_matrices=False)
        U, S, Vh = U64.float(), S64.float(), Vh64.float()

        k = min(r, S.shape[0])
        sqrtS = torch.sqrt(torch.clamp(S[:k], min=0.0))
        B_out = (Qb @ U[:, :k]) * sqrtS.unsqueeze(0)
        A_out = (Vh[:k, :] @ Qa.T) * sqrtS.unsqueeze(1)

        self.B_pers.data[apprentice_idx].zero_()
        self.A_pers.data[apprentice_idx].zero_()
        self.B_pers.data[apprentice_idx, :, :k] = B_out.to(dev, dtype=self.B_pers.dtype)
        self.A_pers.data[apprentice_idx, :k, :] = A_out.to(dev, dtype=self.A_pers.dtype)
        self._adam_m1.pop(apprentice_idx, None)
        self._adam_m2.pop(apprentice_idx, None)
        self._adam_step.pop(apprentice_idx, None)
        self.project_personal_biorthogonal_()

    @torch.no_grad()
    def apply_active_slice_adamw_(
        self,
        unique_pids: list[int],
        lr: float,
        weight_decay: float = 1e-4,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        """Applies exact float32 AdamW update strictly to the `K <= 12` active players,
        storing persistent moments in compact `self.B_pers.dtype` (`bfloat16` on CUDA)."""
        if self.B_active_slice is None or self.B_active_slice.grad is None:
            self.B_active_slice = None
            return
        grads = self.B_active_slice.grad.detach().float()
        weights = self.B_active_slice.detach().float()
        st_dtype = self.B_pers.dtype
        for slot_i, pid in enumerate(unique_pids):
            g = grads[slot_i]
            w = weights[slot_i]
            t = self._adam_step.get(pid, 0) + 1
            self._adam_step[pid] = t
            m1 = self._adam_m1.get(pid)
            m2 = self._adam_m2.get(pid)
            m1_f = m1.float() if m1 is not None else torch.zeros_like(g)
            m2_f = m2.float() if m2 is not None else torch.zeros_like(g)
            m1_f.mul_(beta1).add_(g, alpha=1.0 - beta1)
            m2_f.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
            m1_hat = m1_f / (1.0 - (beta1 ** t))
            m2_hat = m2_f / (1.0 - (beta2 ** t))
            w = w * (1.0 - lr * weight_decay) - lr * (m1_hat / (torch.sqrt(m2_hat) + eps))
            self._adam_m1[pid] = m1_f.to(st_dtype)
            self._adam_m2[pid] = m2_f.to(st_dtype)
            if self.Q_trunk_out.shape[1] > 0:
                w = w - self.Q_trunk_out @ (self.Q_trunk_out.T @ w)
            self.B_pers.data[pid].copy_(w.to(st_dtype))
        self.B_active_slice.grad = None
        self.B_active_slice = None
        self.active_slot_ids = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_layer(x)
        if self.capturing_ref_cov and len(self._ref_chunks) < 24:
            flat = x.detach().reshape(-1, self.in_features)
            step = max(1, flat.shape[0] // 64)
            self._ref_chunks.append(flat[::step].float().cpu())

        orig_dtype = out.dtype

        # Tier 1: Shared Trunk contribution (keep d_in in orig_dtype; project skinny rank-r in float32)
        if self.enable_trunk:
            if self.A_trunk_frozen.shape[0] > 0:
                r_f = max(1, self.A_trunk_frozen.shape[0])
                h_t = (x @ self.A_trunk_frozen.to(orig_dtype).T).float()
                delta_t = (h_t @ self.B_trunk_frozen.T) * (self.trunk_alpha / r_f)
                out = out + delta_t.to(orig_dtype)
            if self.A_trunk_inc is not None and self.B_trunk_inc is not None:
                r_inc = max(1, self.A_trunk_inc.shape[0])
                x_f = x.float()
                if self.V_in_ref.shape[1] > 0:
                    x_perp = x_f - (x_f @ self.V_in_ref) @ self.V_in_ref.T
                else:
                    x_perp = x_f
                delta_inc = (x_perp @ self.A_trunk_inc.T) @ self.B_trunk_inc.T * (self.trunk_alpha / r_inc)
                out = out + delta_inc.to(orig_dtype)

        # Tier 2: Batched Player-Level Personal Orthogonal LoRAs via `torch.bmm`
        if self.enable_personal and self.active_player_ids is not None:
            ids = self.active_player_ids
            if x.dim() == 2:
                x_3d = x.unsqueeze(1)  # [B, 1, d_in]
                squeeze_seq = True
            else:
                x_3d = x  # [B, S, d_in]
                squeeze_seq = False

            A_sel = self.A_pers[ids].to(orig_dtype)  # [B, r, d_in]
            if self.B_active_slice is not None and self.active_slot_ids is not None:
                B_sel = self.B_active_slice[self.active_slot_ids]  # [B, d_out, r] float32 trainable slice!
                h = torch.bmm(x_3d, A_sel.transpose(1, 2)).float()
                delta_p = torch.bmm(h, B_sel.transpose(1, 2)).to(orig_dtype) * (self.pers_alpha / self.r_pers)
            else:
                B_sel = self.B_pers[ids].to(orig_dtype)  # [B, d_out, r] compact bfloat16 inference!
                h = torch.bmm(x_3d, A_sel.transpose(1, 2))
                delta_p = torch.bmm(h, B_sel.transpose(1, 2)) * (self.pers_alpha / self.r_pers)
            if squeeze_seq:
                delta_p = delta_p.squeeze(1)
            out = out + delta_p

        return out


def wrap_gemma4_language_backbone(
    hf_model: nn.Module,
    n_players: int = 256,
    r_pers: int = 8,
    unload_multimodal_towers: bool = True,
) -> list[Gemma4DualLoRALinear]:
    """
    Wraps all 42 language layers of `google/gemma-4-E4B-it` (`q_proj, k_proj, v_proj, o_proj,
    gate_proj, up_proj, down_proj` = 294 dense linear modules) with `Gemma4DualLoRALinear`,
    optionally unloading unused vision/audio encoders to save ~2 GB GPU RAM.
    """
    if unload_multimodal_towers:
        inner = getattr(hf_model, "model", hf_model)
        for tower_attr in ("vision_tower", "audio_tower", "multi_modal_projector"):
            if hasattr(inner, tower_attr):
                setattr(inner, tower_attr, None)

    target_names = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    wrapped: list[Gemma4DualLoRALinear] = []

    # Locate language layers list (`model.language_model.layers` or `model.layers`)
    root = getattr(hf_model, "model", hf_model)
    lang = getattr(root, "language_model", root)
    layers = getattr(lang, "layers", [])

    idx_counter = 0
    for layer in layers:
        for sub_name in ("self_attn", "mlp"):
            sub = getattr(layer, sub_name, None)
            if sub is None:
                continue
            for proj_name in target_names:
                mod = getattr(sub, proj_name, None)
                if isinstance(mod, nn.Linear):
                    wrapper = Gemma4DualLoRALinear(
                        base_layer=mod,
                        n_players=n_players,
                        r_pers=r_pers,
                        seed_offset=idx_counter,
                    )
                    setattr(sub, proj_name, wrapper)
                    wrapped.append(wrapper)
                    idx_counter += 1
    return wrapped


@torch.no_grad()
def compute_lora_phylogeny_metrics(lora_modules: list[Gemma4DualLoRALinear]) -> dict[str, Any]:
    """
    Computes exact low-rank Frobenius norms, pairwise weight cosine matrix across all N players,
    Participation-Ratio Effective Diversity `N_eff^W`, and Two-Factor Index `Phi_2`.
    """
    if not lora_modules:
        return {"n_eff_weights": 0.0, "mean_player_frob": 0.0, "trunk_frob": 0.0, "phi2_index": 0.0}

    n_players = lora_modules[0].n_players
    # Flatten compressed low-rank proxy `B_i @ A_i` projected onto random orthonormal sketch for O(N) speed
    sketch_vecs: list[torch.Tensor] = []
    trunk_sq = 0.0

    gen = torch.Generator(device="cpu")
    gen.manual_seed(42)

    for m in lora_modules[:: max(1, len(lora_modules) // 8)]:
        if m.A_trunk_frozen.shape[0] > 0:
            wt = m.B_trunk_frozen.cpu() @ m.A_trunk_frozen.cpu()
            trunk_sq += float((wt * wt).sum().item())

        # Sketch: u^T B_i A_i v with 64 probes per sampled layer (unbiased up to N = 512)
        p_probes = 64
        u = torch.randn((m.out_features, p_probes), generator=gen) / math.sqrt(m.out_features)
        v = torch.randn((m.in_features, p_probes), generator=gen) / math.sqrt(m.in_features)
        Bp = m.B_pers.detach().cpu().float()  # [N, d_out, r]
        Ap = m.A_pers.detach().cpu().float()  # [N, r, d_in]
        uB = torch.einsum("op,nor->npr", u, Bp)
        Av = torch.einsum("nri,ip->npr", Ap, v)
        sk = (uB * Av).sum(dim=-1) * math.sqrt(m.out_features * m.in_features / p_probes)  # [N, p_probes]
        sketch_vecs.append(sk)

    M = torch.cat(sketch_vecs, dim=1)  # [N, D_sketch]
    norms = torch.linalg.norm(M, dim=1)  # [N]
    mean_frob = float(norms.mean().item())
    trunk_frob = math.sqrt(max(0.0, trunk_sq))

    active_mask = norms > 1e-7
    k_active = int(active_mask.sum().item())
    if k_active < 2:
        n_eff = float(k_active)
        mean_cos = 0.0
        cos_mat = np.eye(min(16, n_players), dtype=np.float32)
    else:
        M_act = M[active_mask]
        M_unit = M_act / (norms[active_mask].unsqueeze(1) + 1e-8)
        gram = (M_unit @ M_unit.T).clamp(-1.0, 1.0)
        # Exact Participation Ratio: (Tr(G))^2 / ||G||_F^2 (LAPACK-free, never fails on repeated eigenvalues!)
        s1 = float(k_active)
        s2 = float((gram * gram).sum().item())
        n_eff = (s1 * s1) / max(1e-9, s2)
        off_diag = gram - torch.diag(torch.diag(gram))
        mean_cos = float(off_diag.sum().item() / max(1, k_active * (k_active - 1)))
        cos_mat = gram[:16, :16].numpy().astype(np.float32)

    phi2 = math.log1p(trunk_frob) * math.tanh(mean_frob / 2.5) * (max(1.0, n_eff) / n_players)
    return {
        "n_players": n_players,
        "n_eff_weights": round(n_eff, 3),
        "mean_player_frob": round(mean_frob, 5),
        "trunk_frob": round(trunk_frob, 5),
        "mean_pairwise_cos": round(mean_cos, 5),
        "phi2_index": round(phi2, 5),
        "player_norms": [round(float(v), 4) for v in norms[:32]],
        "cos_matrix_sample": cos_mat[:16, :16].round(3).tolist(),
    }
