"""
principia.formal.diagrams
=========================
Category-theoretic physical objects, SI-typed morphisms, multi-branch string diagrams,
deterministic `Lean 4` certificate generation, and SVG diagram rendering.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any, Literal

ProvenanceColor = Literal["green", "pale_yellow", "gold"]

SAFE_MATH_FUNCS: dict[str, Any] = {
    "abs": abs,
    "min": min,
    "max": max,
    "sqrt": lambda v: math.sqrt(max(0.0, float(v))),
    "exp": lambda v: math.exp(max(-40.0, min(40.0, float(v)))),
    "log": lambda v: math.log(max(1e-9, float(v))),
    "sin": math.sin,
    "cos": math.cos,
    "tanh": math.tanh,
}


@dataclass(frozen=True)
class SI6:
    """6D SI dimension vector `[m, kg, s, K, A, mol]` stored scaled by 2 (exact half-integers)."""

    m: int = 0
    kg: int = 0
    s: int = 0
    K: int = 0
    A: int = 0
    mol: int = 0

    def mul(self, other: SI6) -> SI6:
        return SI6(
            self.m + other.m,
            self.kg + other.kg,
            self.s + other.s,
            self.K + other.K,
            self.A + other.A,
            self.mol + other.mol,
        )

    def div(self, other: SI6) -> SI6:
        return SI6(
            self.m - other.m,
            self.kg - other.kg,
            self.s - other.s,
            self.K - other.K,
            self.A - other.A,
            self.mol - other.mol,
        )

    def pow(self, k: int) -> SI6:
        return SI6(self.m * k, self.kg * k, self.s * k, self.K * k, self.A * k, self.mol * k)

    def to_lean(self) -> str:
        return f"⟨{self.m}, {self.kg}, {self.s}, {self.K}, {self.A}, {self.mol}⟩"

    def pretty(self) -> str:
        units = [("m", self.m), ("kg", self.kg), ("s", self.s), ("K", self.K), ("A", self.A), ("mol", self.mol)]
        parts = []
        for u, val in units:
            if val == 0:
                continue
            exp_str = f"{val // 2}" if val % 2 == 0 else f"{val}/2"
            parts.append(u if exp_str == "1" else f"{u}^{exp_str}")
        return "·".join(parts) if parts else "1"

    def to_list(self) -> list[int]:
        return [self.m, self.kg, self.s, self.K, self.A, self.mol]


# Canonical physical dimensions
DIM_1 = SI6(0, 0, 0, 0, 0, 0)
DIM_LEN = SI6(2, 0, 0, 0, 0, 0)
DIM_TEMP = SI6(0, 0, 0, 2, 0, 0)
DIM_FORCE = SI6(2, 2, -4, 0, 0, 0)
DIM_PRESSURE = SI6(-2, 2, -4, 0, 0, 0)
DIM_ENERGY = SI6(4, 2, -4, 0, 0, 0)
DIM_POWER = SI6(4, 2, -6, 0, 0, 0)
DIM_IRRADIANCE = SI6(0, 2, -6, 0, 0, 0)
DIM_FLEXURAL_RIG = SI6(6, 2, -4, 0, 0, 0)
DIM_VOLTAGE = SI6(4, 2, -6, 0, -2, 0)
DIM_CURRENT = SI6(0, 0, 0, 0, 2, 0)
DIM_MAG_FIELD = SI6(0, 2, -4, 0, -2, 0)
DIM_FREQ = SI6(0, 0, -2, 0, 0, 0)


def _safe_eval_expr(expr: str, env: dict[str, float]) -> float:
    """AST-whitelisted arithmetic evaluator (zero `eval` security risk)."""
    tree = ast.parse(expr, mode="eval")

    def _walk(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id in env:
                return float(env[node.id])
            raise ValueError(f"Unknown variable `{node.id}` in map expression `{expr}`")
        if isinstance(node, ast.UnaryOp):
            v = _walk(node.operand)
            if isinstance(node.op, ast.USub):
                return -v
            if isinstance(node.op, ast.UAdd):
                return v
        if isinstance(node, ast.BinOp):
            lhs = _walk(node.left)
            rhs = _walk(node.right)
            if isinstance(node.op, ast.Add):
                return lhs + rhs
            if isinstance(node.op, ast.Sub):
                return lhs - rhs
            if isinstance(node.op, ast.Mult):
                return lhs * rhs
            if isinstance(node.op, ast.Div):
                if abs(rhs) < 1e-12:
                    raise ZeroDivisionError("Zero denominator in physical map evaluation")
                return lhs / rhs
            if isinstance(node.op, ast.Pow):
                return float(lhs ** max(-6.0, min(6.0, rhs)))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = SAFE_MATH_FUNCS.get(node.func.id)
            if fn is None:
                raise ValueError(f"Disallowed function `{node.func.id}`")
            args = [_walk(a) for a in node.args]
            return float(fn(*args))
        raise ValueError(f"Unsupported AST construct `{type(node).__name__}`")

    return _walk(tree)


@dataclass(frozen=True)
class TypedObject:
    """A physical state space `A` with 6D SI dimensions and explicit integer-scaled domain bounds."""

    obj_id: str
    name: str
    si_dim: SI6
    lower_int: int
    upper_int: int
    witness_int: int
    unit_scale: float = 1.0  # Real SI value = int_state * unit_scale

    def in_domain_real(self, val: float) -> bool:
        lo = self.lower_int * self.unit_scale
        hi = self.upper_int * self.unit_scale
        return lo - 1e-9 <= val <= hi + 1e-9

    def lean_ident(self) -> str:
        clean = "".join(ch if ch.isalnum() else "_" for ch in self.obj_id)
        return f"Obj_{clean}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "obj_id": self.obj_id,
            "name": self.name,
            "si_dim": self.si_dim.to_list(),
            "si_pretty": self.si_dim.pretty(),
            "lower_int": self.lower_int,
            "upper_int": self.upper_int,
            "witness_int": self.witness_int,
            "unit_scale": self.unit_scale,
        }


@dataclass
class TypedMap:
    """
    A FormalGen-style physical morphism `f : src -> dst` (or binary assembly `f : (src, src2) -> dst`).
    Carries map-level provenance color (`green`, `pale_yellow`, `gold`) and author credit.
    """

    map_id: str
    name: str
    src: TypedObject
    dst: TypedObject
    expr_real: str  # Expression over `x` (and optional `y` for binary assembly) + `params`
    lean_expr_int: str  # Integer-scaled bounded surrogate expression over `x` (or `p.1`, `p.2`) for Lean 4
    params: dict[str, float] = field(default_factory=dict)
    src2: TypedObject | None = None  # Set when this morphism is a 2-input assembly map `B × C -> D`
    provenance_color: ProvenanceColor = "gold"
    author_id: str = "world_seed"
    origin_biome: str = "valley"
    physics_domain: str = "mechanics"
    dim_algebra_check: tuple[SI6, Literal["mul", "div", "eq"], SI6, SI6] | None = None
    lean_proof_tactic: str = "intro x hx\n    simp at *\n    omega"

    def eval_real(self, x: float, y: float | None = None) -> float:
        env = dict(self.params)
        env["x"] = float(x)
        if y is not None:
            env["y"] = float(y)
        return _safe_eval_expr(self.expr_real, env)

    def clone_with_color(self, color: ProvenanceColor) -> TypedMap:
        return TypedMap(
            map_id=self.map_id,
            name=self.name,
            src=self.src,
            dst=self.dst,
            expr_real=self.expr_real,
            lean_expr_int=self.lean_expr_int,
            params=dict(self.params),
            src2=self.src2,
            provenance_color=color,
            author_id=self.author_id,
            origin_biome=self.origin_biome,
            physics_domain=self.physics_domain,
            dim_algebra_check=self.dim_algebra_check,
            lean_proof_tactic=self.lean_proof_tactic,
        )

    def lean_ident(self) -> str:
        clean = "".join(ch if ch.isalnum() else "_" for ch in self.map_id)
        return f"Map_{clean}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "map_id": self.map_id,
            "name": self.name,
            "src": self.src.obj_id,
            "src2": self.src2.obj_id if self.src2 else None,
            "dst": self.dst.obj_id,
            "expr_real": self.expr_real,
            "lean_expr_int": self.lean_expr_int,
            "params": self.params,
            "provenance_color": self.provenance_color,
            "author_id": self.author_id,
            "origin_biome": self.origin_biome,
            "physics_domain": self.physics_domain,
        }


@dataclass
class WiringStep:
    """DAG execution & categorical composition step inside a `CompositionDiagram`."""

    kind: Literal["unary", "addition_branch", "assembly"]
    map_id: str
    in_var: str
    out_var: str
    in_var2: str | None = None


@dataclass
class CompositionDiagram:
    """
    A complete `FormalGen`-style string diagram of typed physical maps with DAG wiring,
    provenance lineage, deterministic `Lean 4` certificate emission, and SVG visualization.
    """

    comp_id: str
    name: str
    maps: list[TypedMap]
    steps: list[WiringStep]
    input_obj: TypedObject
    output_obj: TypedObject
    operator_history: list[str] = field(default_factory=list)
    parent_comp_ids: list[str] = field(default_factory=list)
    creator_id: str = "world_seed"
    lean_proof_author_id: str | None = None
    target_zone_challenge: str | None = None
    baseline_int_floor: int | None = None

    @property
    def map_by_id(self) -> dict[str, TypedMap]:
        return {m.map_id: m for m in self.maps}

    @property
    def distinct_domains(self) -> set[str]:
        return {m.physics_domain for m in self.maps}

    @property
    def distinct_biomes(self) -> set[str]:
        return {m.origin_biome for m in self.maps}

    def contributor_weights(self) -> dict[str, float]:
        """Computes exact map-share royalty weights across green/pale_yellow/gold + Lean repair authors."""
        weights: dict[str, float] = {}
        color_mult = {"gold": 1.4, "pale_yellow": 1.1, "green": 0.8}
        for m in self.maps:
            if m.author_id == "world_seed":
                continue
            weights[m.author_id] = weights.get(m.author_id, 0.0) + color_mult.get(m.provenance_color, 1.0)
        if self.lean_proof_author_id and self.lean_proof_author_id != "world_seed":
            weights[self.lean_proof_author_id] = weights.get(self.lean_proof_author_id, 0.0) + 1.2
        total = sum(weights.values())
        if total <= 0:
            return {}
        return {k: v / total for k, v in weights.items()}

    def evaluate_real(self, x_input: float) -> dict[str, float]:
        """Executes the string diagram from `x_input` in real SI units and returns all wire states."""
        state: dict[str, float] = {"in": float(x_input)}
        m_lookup = self.map_by_id
        for st in self.steps:
            m = m_lookup[st.map_id]
            if st.kind == "assembly":
                assert st.in_var2 is not None
                val = m.eval_real(state[st.in_var], state[st.in_var2])
            else:
                val = m.eval_real(state[st.in_var])
            state[st.out_var] = val
        return state

    def signature_hash(self) -> str:
        payload = {
            "in": self.input_obj.obj_id,
            "out": self.output_obj.obj_id,
            "maps": [(m.map_id, m.expr_real, m.lean_expr_int, m.provenance_color) for m in self.maps],
            "steps": [(s.kind, s.map_id, s.in_var, s.in_var2, s.out_var) for s in self.steps],
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]

    def generate_certificate_lean(self) -> str:
        """
        Deterministically emits a self-contained `Lean 4` certificate verifying:
          1. All `PhysObj` declarations & `NonemptyDomain` witnesses,
          2. 6D SI dimensional homogeneity equations,
          3. Every `PhysMap`'s domain-preservation obligation (`∀ x, src.domain x → dst.domain (fn x)`),
          4. Full categorical string-diagram composition (`PhysMap.comp` / `PhysMap.addition`),
          5. Behavioral gain claim (`composed.fn witness >= baseline`),
          6. `#print axioms` kernel audit across every generated theorem & composed morphism.
        """
        lines: list[str] = [
            "import Principia",
            "",
            "open Principia",
            "",
            "-- BEGIN_HELPERS",
            "-- END_HELPERS",
            "",
        ]

        # Collect unique TypedObjects in deterministic order
        seen_objs: dict[str, TypedObject] = {self.input_obj.obj_id: self.input_obj}
        for m in self.maps:
            seen_objs[m.src.obj_id] = m.src
            if m.src2 is not None:
                seen_objs[m.src2.obj_id] = m.src2
            seen_objs[m.dst.obj_id] = m.dst
        seen_objs[self.output_obj.obj_id] = self.output_obj

        audit_targets: list[str] = []

        # 1. Emit Objects + NonemptyDomain Witnesses
        for obj in seen_objs.values():
            oid = obj.lean_ident()
            lines.append(
                f"def {oid} : PhysObj Int where\n"
                f"  name   := \"{obj.name}\"\n"
                f"  dims   := [{obj.si_dim.to_lean()}]\n"
                f"  domain := fun x => x >= {obj.lower_int} ∧ x <= {obj.upper_int}\n"
            )
            wid = f"nonempty_{oid}"
            lines.append(
                f"def {wid} : NonemptyDomain {oid} where\n"
                f"  witness := {obj.witness_int}\n"
                f"  valid   := by\n"
                f"    -- BEGIN_PROOF_{wid}\n"
                f"    simp [{oid}]; try omega\n"
                f"    -- END_PROOF_{wid}\n"
            )
            audit_targets.append(wid)

        # 2. Emit 6D SI Dimensional Homogeneity Obligations + Individual Morphisms
        for idx, m in enumerate(self.maps):
            mid = m.lean_ident()
            if m.dim_algebra_check is not None:
                d1, op_kind, d2, d_out = m.dim_algebra_check
                dim_thm = f"dim_ok_{mid}_{idx}"
                if op_kind == "mul":
                    lhs_expr = f"Dim6.mul {d1.to_lean()} {d2.to_lean()}"
                elif op_kind == "div":
                    lhs_expr = f"Dim6.div {d1.to_lean()} {d2.to_lean()}"
                else:
                    lhs_expr = d1.to_lean()
                lines.append(
                    f"theorem {dim_thm} : {lhs_expr} = {d_out.to_lean()} := by\n"
                    f"  -- BEGIN_PROOF_{dim_thm}\n"
                    f"  decide\n"
                    f"  -- END_PROOF_{dim_thm}\n"
                )
                audit_targets.append(dim_thm)

            dst_id = m.dst.lean_ident()
            slot = f"pres_{mid}_{idx}"
            if m.src2 is None:
                src_id = m.src.lean_ident()
                lines.append(
                    f"def {mid} : PhysMap {src_id} {dst_id} where\n"
                    f"  name      := \"{m.name}\"\n"
                    f"  fn        := fun x => {m.lean_expr_int}\n"
                    f"  preserves := by\n"
                    f"    -- BEGIN_PROOF_{slot}\n"
                    f"    intro x hx\n"
                    f"    simp [{src_id}, {dst_id}] at *; try omega\n"
                    f"    -- END_PROOF_{slot}\n"
                )
            else:
                src1_id = m.src.lean_ident()
                src2_id = m.src2.lean_ident()
                lines.append(
                    f"def {mid} : PhysMap (PhysMap.prodObj {src1_id} {src2_id}) {dst_id} where\n"
                    f"  name      := \"{m.name}\"\n"
                    f"  fn        := fun p => {m.lean_expr_int}\n"
                    f"  preserves := by\n"
                    f"    -- BEGIN_PROOF_{slot}\n"
                    f"    intro p hp\n"
                    f"    simp [PhysMap.prodObj, {src1_id}, {src2_id}, {dst_id}] at *; try omega\n"
                    f"    -- END_PROOF_{slot}\n"
                )
            audit_targets.append(mid)

        # 3. Emit Categorical String-Diagram Wiring (`PhysMap.comp` / `PhysMap.addition`)
        wire_morphisms: dict[str, tuple[str, TypedObject]] = {}
        m_lookup = self.map_by_id
        for s_idx, st in enumerate(self.steps):
            m = m_lookup[st.map_id]
            mid = m.lean_ident()
            cname = f"wire_{s_idx}_{st.out_var}"
            if st.in_var == "in" and st.kind != "assembly":
                lines.append(
                    f"def {cname} : PhysMap {self.input_obj.lean_ident()} {m.dst.lean_ident()} := {mid}\n"
                )
                wire_morphisms[st.out_var] = (cname, m.dst)
            elif st.kind == "unary":
                prev_morph, _ = wire_morphisms[st.in_var]
                lines.append(
                    f"def {cname} : PhysMap {self.input_obj.lean_ident()} {m.dst.lean_ident()} :=\n"
                    f"  PhysMap.comp {mid} {prev_morph}\n"
                )
                wire_morphisms[st.out_var] = (cname, m.dst)
            elif st.kind == "addition_branch":
                prev_morph, _ = wire_morphisms[st.in_var]
                lines.append(
                    f"def {cname} : PhysMap {self.input_obj.lean_ident()} {m.dst.lean_ident()} :=\n"
                    f"  PhysMap.comp {mid} {prev_morph}\n"
                )
                wire_morphisms[st.out_var] = (cname, m.dst)
            elif st.kind == "assembly":
                assert st.in_var2 is not None
                m1_name, _ = wire_morphisms[st.in_var]
                m2_name, _ = wire_morphisms[st.in_var2]
                lines.append(
                    f"def {cname} : PhysMap {self.input_obj.lean_ident()} {m.dst.lean_ident()} :=\n"
                    f"  PhysMap.addition {m1_name} {m2_name} {mid}\n"
                )
                wire_morphisms[st.out_var] = (cname, m.dst)

        final_morph_name, _ = wire_morphisms[self.steps[-1].out_var]
        lines.append(
            f"def composedMechanism : PhysMap {self.input_obj.lean_ident()} {self.output_obj.lean_ident()} :=\n"
            f"  {final_morph_name}\n"
        )
        audit_targets.append("composedMechanism")

        # Nonemptiness pushforward across the entire composed string diagram
        lines.append(
            f"def composedOutputNonempty : NonemptyDomain {self.output_obj.lean_ident()} :=\n"
            f"  PhysMap.pushNonempty composedMechanism nonempty_{self.input_obj.lean_ident()}\n"
        )
        audit_targets.append("composedOutputNonempty")

        # 4. Behavioral Gain / Target Threshold Obligation
        floor_val = (
            self.baseline_int_floor
            if self.baseline_int_floor is not None
            else self.output_obj.lower_int
        )
        lines.append(
            f"theorem behavioral_response_claim :\n"
            f"    composedMechanism.fn {self.input_obj.witness_int} >= {floor_val} := by\n"
            f"  -- BEGIN_PROOF_behavioral\n"
            f"  decide\n"
            f"  -- END_PROOF_behavioral\n"
        )
        audit_targets.append("behavioral_response_claim")

        # 5. Kernel Axiom Audit Trailer
        lines.append("-- Strict Kernel Axiom Audit")
        for tgt in audit_targets:
            lines.append(f"#print axioms {tgt}")

        return "\n".join(lines) + "\n"

    def to_svg(self, width: int = 620, height: int = 190) -> str:
        """Renders a FormalGen-style color-coded string diagram SVG (green / pale_yellow / gold)."""
        palette = {
            "green": ("#bbf7d0", "#15803d", "#052e16"),
            "pale_yellow": ("#fef9c3", "#a16207", "#422006"),
            "gold": ("#fde68a", "#d97706", "#451a03"),
        }
        n = max(1, len(self.maps))
        box_w = min(122, max(78, (width - 110) // n - 14))
        gap = (width - 80 - n * box_w) // max(1, n)
        svg = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
            '<rect width="100%" height="100%" rx="8" fill="#0f172a"/>',
            f'<text x="14" y="22" fill="#e2e8f0" font-family="monospace" font-size="11" font-weight="bold">{self.name}</text>',
        ]
        y_mid = height // 2 + 8
        for i, m in enumerate(self.maps):
            fill, stroke, txt = palette.get(m.provenance_color, palette["gold"])
            bx = 42 + i * (box_w + max(12, gap))
            by = (
                y_mid - 22
                if m.src2 is None
                else y_mid - 26
            )
            if i > 0:
                prev_x = 42 + (i - 1) * (box_w + max(12, gap)) + box_w
                svg.append(
                    f'<line x1="{prev_x}" y1="{y_mid}" x2="{bx}" y2="{y_mid}" stroke="#94a3b8" stroke-width="2"/>'
                )
            svg.append(
                f'<rect x="{bx}" y="{by}" width="{box_w}" height="44" rx="6" fill="{fill}" stroke="{stroke}" stroke-width="2"/>'
            )
            short_name = m.name[:15]
            svg.append(
                f'<text x="{bx + box_w // 2}" y="{by + 18}" text-anchor="middle" fill="{txt}" font-family="sans-serif" font-size="9.5" font-weight="bold">{short_name}</text>'
            )
            svg.append(
                f'<text x="{bx + box_w // 2}" y="{by + 33}" text-anchor="middle" fill="{txt}" font-family="monospace" font-size="8">{m.dst.si_dim.pretty()}</text>'
            )
        svg.append("</svg>")
        return "\n".join(svg)

    def to_dict(self) -> dict[str, Any]:
        return {
            "comp_id": self.comp_id,
            "name": self.name,
            "signature_hash": self.signature_hash(),
            "input_obj": self.input_obj.to_dict(),
            "output_obj": self.output_obj.to_dict(),
            "maps": [m.to_dict() for m in self.maps],
            "steps": [s.__dict__ for s in self.steps],
            "operator_history": self.operator_history,
            "parent_comp_ids": self.parent_comp_ids,
            "creator_id": self.creator_id,
            "lean_proof_author_id": self.lean_proof_author_id,
            "distinct_domains": sorted(self.distinct_domains),
            "distinct_biomes": sorted(self.distinct_biomes),
            "contributor_weights": self.contributor_weights(),
        }
