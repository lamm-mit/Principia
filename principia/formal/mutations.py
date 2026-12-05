"""
principia.formal.mutations
==========================
Implements the exact three `FormalGen` string-diagram mutation operators (Marom & Buehler, 2026):
  1. `apply_addition`     : Keeps parent maps (`green`), runs a new parallel branch (`gold`),
                            and joins their outputs via a newly invented assembly map (`gold`).
  2. `apply_substitution` : Replaces a map at fixed domain and codomain (`D_B -> D_C`),
                            coloring kept maps `green` and the upgraded morphism `gold`.
  3. `apply_crossover`    : Grafts a donor sub-diagram (`pale_yellow`) from another biome/player
                            into a recipient (`green`) via newly invented entry/exit adapters (`gold`).
Plus `screen_compatible_interfaces` (automated categorical typing & domain compatibility screener).
"""

from __future__ import annotations

from typing import Any

from principia.formal.diagrams import CompositionDiagram, TypedMap, WiringStep


def apply_substitution(
    parent: CompositionDiagram,
    target_map_id: str,
    replacement_map: TypedMap,
    new_comp_id: str,
    new_name: str,
    author_id: str,
    baseline_int_floor: int | None = None,
) -> CompositionDiagram:
    """Replaces `target_map_id` in `parent` at strictly fixed domain & codomain."""
    old_map = parent.map_by_id.get(target_map_id)
    if old_map is None:
        raise ValueError(f"Target map `{target_map_id}` not found in `{parent.comp_id}`")

    if (
        old_map.src.si_dim != replacement_map.src.si_dim
        or old_map.dst.si_dim != replacement_map.dst.si_dim
        or old_map.src.obj_id != replacement_map.src.obj_id
        or old_map.dst.obj_id != replacement_map.dst.obj_id
    ):
        raise ValueError(
            f"Substitution domain/codomain mismatch: `{old_map.src.obj_id}->{old_map.dst.obj_id}` "
            f"vs `{replacement_map.src.obj_id}->{replacement_map.dst.obj_id}`"
        )

    new_maps: list[TypedMap] = []
    for m in parent.maps:
        if m.map_id == target_map_id:
            gold_rep = replacement_map.clone_with_color("gold")
            gold_rep.author_id = author_id
            new_maps.append(gold_rep)
        else:
            new_maps.append(m.clone_with_color("green"))

    new_steps: list[WiringStep] = []
    for st in parent.steps:
        if st.map_id == target_map_id:
            new_steps.append(
                WiringStep(
                    kind=st.kind,
                    map_id=replacement_map.map_id,
                    in_var=st.in_var,
                    out_var=st.out_var,
                    in_var2=st.in_var2,
                )
            )
        else:
            new_steps.append(st)

    return CompositionDiagram(
        comp_id=new_comp_id,
        name=new_name,
        maps=new_maps,
        steps=new_steps,
        input_obj=parent.input_obj,
        output_obj=parent.output_obj,
        operator_history=[*parent.operator_history, f"Substitution({target_map_id}->{replacement_map.map_id})"],
        parent_comp_ids=[parent.comp_id],
        creator_id=author_id,
        baseline_int_floor=baseline_int_floor,
    )


def apply_addition(
    parent: CompositionDiagram,
    parallel_branch_map: TypedMap,
    assembly_map: TypedMap,
    new_comp_id: str,
    new_name: str,
    author_id: str,
    branch_from_var: str = "in",
    baseline_int_floor: int | None = None,
) -> CompositionDiagram:
    """
    Runs `parallel_branch_map` alongside `parent`'s main chain and joins `(parent_out, branch_out)`
    through `assembly_map : B × C -> D`.
    """
    if assembly_map.src2 is None:
        raise ValueError("`assembly_map` in Addition must declare `src2` (`B × C -> D`).")
    if assembly_map.src.obj_id != parent.output_obj.obj_id:
        raise ValueError(
            f"Assembly first input `{assembly_map.src.obj_id}` must match parent output `{parent.output_obj.obj_id}`."
        )
    if assembly_map.src2.obj_id != parallel_branch_map.dst.obj_id:
        raise ValueError(
            f"Assembly second input `{assembly_map.src2.obj_id}` must match branch output `{parallel_branch_map.dst.obj_id}`."
        )

    kept_maps = [m.clone_with_color("green") for m in parent.maps]
    gold_branch = parallel_branch_map.clone_with_color("gold")
    gold_branch.author_id = author_id
    gold_asm = assembly_map.clone_with_color("gold")
    gold_asm.author_id = author_id

    parent_final_var = parent.steps[-1].out_var
    branch_var = f"br_{len(parent.steps)}"
    asm_out_var = f"asm_{len(parent.steps) + 1}"

    branch_kind = "unary" if branch_from_var == "in" else "addition_branch"
    new_steps = [
        *parent.steps,
        WiringStep(kind=branch_kind, map_id=gold_branch.map_id, in_var=branch_from_var, out_var=branch_var),
        WiringStep(
            kind="assembly",
            map_id=gold_asm.map_id,
            in_var=parent_final_var,
            in_var2=branch_var,
            out_var=asm_out_var,
        ),
    ]

    return CompositionDiagram(
        comp_id=new_comp_id,
        name=new_name,
        maps=[*kept_maps, gold_branch, gold_asm],
        steps=new_steps,
        input_obj=parent.input_obj,
        output_obj=gold_asm.dst,
        operator_history=[*parent.operator_history, f"Addition(+{gold_branch.map_id},{gold_asm.map_id})"],
        parent_comp_ids=[parent.comp_id],
        creator_id=author_id,
        baseline_int_floor=baseline_int_floor,
    )


def apply_crossover(
    recipient: CompositionDiagram,
    donor: CompositionDiagram,
    entry_adapter: TypedMap | None,
    assembly_or_exit_map: TypedMap,
    new_comp_id: str,
    new_name: str,
    author_id: str,
    baseline_int_floor: int | None = None,
) -> CompositionDiagram:
    """
    Grafts `donor`'s connected mechanism (`pale_yellow`) onto `recipient` (`green`) via an optional
    `entry_adapter` (`gold`) and an exit/assembly morphism `assembly_or_exit_map` (`gold`).
    Supports both:
      - Sequential graft (`recipient -> entry_adapter -> donor -> exit_map`), and
      - Coupled branch graft (`recipient` || `entry_adapter -> donor` joined via binary `assembly_map`).
    """
    rec_maps = [m.clone_with_color("green") for m in recipient.maps]
    don_maps: list[TypedMap] = []
    id_remap: dict[str, str] = {}
    for idx, dm in enumerate(donor.maps):
        cloned = dm.clone_with_color("pale_yellow")
        # Namespace donor map IDs if colliding with recipient
        if cloned.map_id in recipient.map_by_id:
            new_mid = f"{cloned.map_id}_don{idx}"
            id_remap[dm.map_id] = new_mid
            cloned.map_id = new_mid
        else:
            id_remap[dm.map_id] = cloned.map_id
        don_maps.append(cloned)

    added_gold: list[TypedMap] = []
    new_steps = list(recipient.steps)
    rec_out_var = recipient.steps[-1].out_var

    # Wire entry into donor
    donor_in_var = "in"
    if entry_adapter is not None:
        gold_entry = entry_adapter.clone_with_color("gold")
        gold_entry.author_id = author_id
        added_gold.append(gold_entry)
        entry_in = rec_out_var if gold_entry.src.obj_id == recipient.output_obj.obj_id else "in"
        donor_in_var = f"xentry_{len(new_steps)}"
        new_steps.append(
            WiringStep(kind="unary", map_id=gold_entry.map_id, in_var=entry_in, out_var=donor_in_var)
        )
    elif donor.input_obj.obj_id == recipient.output_obj.obj_id:
        donor_in_var = rec_out_var

    # Replay donor internal wiring with remapped variable names
    var_remap: dict[str, str] = {"in": donor_in_var}
    for d_idx, dst_step in enumerate(donor.steps):
        mapped_out = f"xdon_{d_idx}_{dst_step.out_var}"
        var_remap[dst_step.out_var] = mapped_out
        new_steps.append(
            WiringStep(
                kind=dst_step.kind,
                map_id=id_remap[dst_step.map_id],
                in_var=var_remap[dst_step.in_var],
                in_var2=var_remap[dst_step.in_var2] if dst_step.in_var2 else None,
                out_var=mapped_out,
            )
        )
    donor_out_var = var_remap[donor.steps[-1].out_var]

    # Final exit or binary coupling assembly
    gold_exit = assembly_or_exit_map.clone_with_color("gold")
    gold_exit.author_id = author_id
    added_gold.append(gold_exit)
    final_var = f"xout_{len(new_steps)}"
    if gold_exit.src2 is not None:
        new_steps.append(
            WiringStep(
                kind="assembly",
                map_id=gold_exit.map_id,
                in_var=rec_out_var,
                in_var2=donor_out_var,
                out_var=final_var,
            )
        )
    else:
        new_steps.append(
            WiringStep(kind="unary", map_id=gold_exit.map_id, in_var=donor_out_var, out_var=final_var)
        )

    return CompositionDiagram(
        comp_id=new_comp_id,
        name=new_name,
        maps=[*rec_maps, *don_maps, *added_gold],
        steps=new_steps,
        input_obj=recipient.input_obj,
        output_obj=gold_exit.dst,
        operator_history=[
            *recipient.operator_history,
            f"Crossover({recipient.comp_id}x{donor.comp_id})",
        ],
        parent_comp_ids=[recipient.comp_id, donor.comp_id],
        creator_id=author_id,
        baseline_int_floor=baseline_int_floor,
    )


def screen_compatible_interfaces(
    compositions: list[CompositionDiagram],
) -> list[dict[str, Any]]:
    """
    Automated categorical interface screener (modeled after `FormalGen/benchmark/connection_screen.py`):
    identifies pairs of mechanisms with composable object interfaces or shared input spaces across
    distinct physical domains/biomes.
    """
    opportunities: list[dict[str, Any]] = []
    for i, c1 in enumerate(compositions):
        for j, c2 in enumerate(compositions):
            if i == j:
                continue
            cross_biome = c1.distinct_biomes != c2.distinct_biomes
            cross_domain = c1.distinct_domains != c2.distinct_domains
            if c1.output_obj.obj_id == c2.input_obj.obj_id:
                opportunities.append(
                    {
                        "operator": "SequentialCrossover",
                        "recipient": c1.comp_id,
                        "donor": c2.comp_id,
                        "shared_interface": c1.output_obj.obj_id,
                        "cross_biome": cross_biome,
                        "cross_domain": cross_domain,
                    }
                )
            if c1.input_obj.obj_id == c2.input_obj.obj_id and i < j:
                opportunities.append(
                    {
                        "operator": "ParallelAdditionOrCrossover",
                        "recipient": c1.comp_id,
                        "donor": c2.comp_id,
                        "shared_input": c1.input_obj.obj_id,
                        "outputs_to_couple": (c1.output_obj.obj_id, c2.output_obj.obj_id),
                        "cross_biome": cross_biome,
                        "cross_domain": cross_domain,
                    }
                )
    return opportunities
