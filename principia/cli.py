"""
principia.cli
=============
Command-line interface for PRINCIPIA:
  - `principia benchmark` : Runs the 5-arm controlled ablation benchmark (+ optional Library Burn test)
  - `principia run`       : Runs a single society (`policy_lora` or `hf_gemma4` on `google/gemma-4-E4B-it`)
  - `principia serve`     : Launches the live browser Observatory HTTP server (`http://127.0.0.1:8780`)
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from principia.evolution.trainer import ArmName, EvolutionConfig, PrincipiaEvolutionRunner

ALL_ARMS: list[ArmName] = [
    "1_dual_lora_lean",
    "2_dual_lora_no_lean",
    "3_frozen_rag",
    "4_shared_lora_only",
    "5_personal_loras_only",
]


def save_atomic_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def cmd_run(args: argparse.Namespace) -> None:
    cfg = EvolutionConfig(
        arm=args.arm,
        backend=args.backend,
        hf_model_id=args.hf_model_id,
        device=args.device,
        n_players=args.n_players,
        total_ticks=args.ticks,
        burn_library_at_tick=args.burn_at_tick,
        seed=args.seed,
    )
    runner = PrincipiaEvolutionRunner(cfg)
    result = runner.run()
    out_path = Path(args.output)
    save_atomic_json(out_path, result)
    s = result["final_summary"]
    p = result["final_lora_phylogeny"]
    print(
        f"[{cfg.arm}] Era={s['era']} | Collider={s['horizon_collider_ignited']} | "
        f"Zones={len(s['unlocked_zones'])}/5 | Novel_U_perp={s['novel_u_perp_discoveries']} | "
        f"R_d={s['discovery_reproduction_Rd']} | Explosions={s['total_ood_explosions']} | "
        f"N_eff^W={p['n_eff_weights']}/{cfg.n_players} -> Saved {out_path}"
    )


def cmd_benchmark(args: argparse.Namespace) -> None:
    summary_table: dict[str, Any] = {}
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for arm in ALL_ARMS:
        cfg = EvolutionConfig(
            arm=arm,
            backend=args.backend,
            hf_model_id=args.hf_model_id,
            device=args.device,
            n_players=args.n_players,
            total_ticks=args.ticks,
            burn_library_at_tick=args.burn_at_tick,
            seed=args.seed,
        )
        runner = PrincipiaEvolutionRunner(cfg)
        res = runner.run()
        save_atomic_json(out_dir / f"{arm}.json", res)
        s = res["final_summary"]
        p = res["final_lora_phylogeny"]
        summary_table[arm] = {
            "era_reached": s["era"],
            "horizon_collider_ignited": s["horizon_collider_ignited"],
            "unlocked_zones": s["unlocked_zones"],
            "novel_u_perp_discoveries": s["novel_u_perp_discoveries"],
            "discovery_reproduction_Rd": s["discovery_reproduction_Rd"],
            "ood_contraption_explosions": s["total_ood_explosions"],
            "lean_passes": s["total_lean_passes"],
            "n_eff_weights": p["n_eff_weights"],
            "trunk_frob": p["trunk_frob"],
            "phi2_index": p["phi2_index"],
            "elapsed_sec": res["elapsed_sec"],
        }
        print(
            f"  {arm:24s} | Era {s['era']}/5 | Collider={str(s['horizon_collider_ignited']):5s} | "
            f"R_d={s['discovery_reproduction_Rd']:5.2f} | OOD_Booms={s['total_ood_explosions']:3d} | "
            f"N_eff={p['n_eff_weights']:6.1f}/{args.n_players}"
        )

    save_atomic_json(out_dir / "benchmark_5arm_summary.json", summary_table)
    print(f"\nSaved 5-arm benchmark scorecard -> {out_dir / 'benchmark_5arm_summary.json'}")


def cmd_real_gemma(args: argparse.Namespace) -> None:
    from principia.evolution.real_gemma4_runner import RealGemma4PrincipiaRunner, RealGemmaRunConfig

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    summary: dict[str, Any] = {}
    out_dir = Path(args.work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for arm in arms:
        cfg = RealGemmaRunConfig(
            arm=arm,
            hf_model_id=args.hf_model_id,
            device=args.device,
            n_players=args.n_players,
            total_ticks=args.ticks,
            day_ticks=args.day_ticks,
            convocation_ticks=args.convocation_ticks,
            players_per_wave=args.players_per_wave,
            max_new_tokens=args.max_new_tokens,
            burn_library_at_tick=args.burn_at_tick,
            work_dir=str(out_dir),
            seed=args.seed,
        )
        runner = RealGemma4PrincipiaRunner(cfg)
        res = runner.run()
        summary[arm] = {
            "era": res["final_summary"]["era"],
            "collider": res["final_summary"]["horizon_collider_ignited"],
            "unlocked_zones": res["final_summary"]["unlocked_zones"],
            "novel_u_perp": res["final_summary"]["novel_u_perp_discoveries"],
            "R_d": res["final_summary"]["discovery_reproduction_Rd"],
            "ood_booms": res["final_summary"]["total_ood_explosions"],
            "lean_passes": res["final_summary"]["total_lean_passes"],
            "n_eff_weights": res["final_lora_phylogeny"]["n_eff_weights"],
            "trunk_frob": res["final_lora_phylogeny"]["trunk_frob"],
            "tokens_generated": res["total_tokens_generated"],
            "elapsed_sec": res["elapsed_sec"],
        }
        save_atomic_json(out_dir / "real_gemma_campaign_summary.json", summary)
        del runner
        import gc, torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def cmd_serve(args: argparse.Namespace) -> None:
    from principia.web.server import serve_observatory

    serve_observatory(host=args.host, port=args.port, trace_path=args.trace)


def main() -> None:
    parser = argparse.ArgumentParser(prog="principia", description="PRINCIPIA Discovery World CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run a single PRINCIPIA society")
    p_run.add_argument("--arm", default="1_dual_lora_lean", choices=ALL_ARMS)
    p_run.add_argument("--backend", default="policy_lora", choices=["policy_lora", "hf_gemma4"])
    p_run.add_argument("--hf-model-id", default="google/gemma-4-E4B-it")
    p_run.add_argument("--device", default="auto")
    p_run.add_argument("--n-players", type=int, default=64)
    p_run.add_argument("--ticks", type=int, default=600)
    p_run.add_argument("--burn-at-tick", type=int, default=None)
    p_run.add_argument("--seed", type=int, default=101)
    p_run.add_argument("--output", default="results/single_run.json")
    p_run.set_defaults(func=cmd_run)

    p_bench = sub.add_parser("benchmark", help="Run the 5-arm controlled ablation benchmark")
    p_bench.add_argument("--backend", default="policy_lora", choices=["policy_lora", "hf_gemma4"])
    p_bench.add_argument("--hf-model-id", default="google/gemma-4-E4B-it")
    p_bench.add_argument("--device", default="auto")
    p_bench.add_argument("--n-players", type=int, default=64)
    p_bench.add_argument("--ticks", type=int, default=600)
    p_bench.add_argument("--burn-at-tick", type=int, default=None)
    p_bench.add_argument("--seed", type=int, default=101)
    p_bench.add_argument("--output-dir", default="results/benchmark_5arm")
    p_bench.set_defaults(func=cmd_benchmark)

    p_srv = sub.add_parser("serve", help="Launch live PRINCIPIA Web Observatory")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8780)
    p_srv.add_argument("--trace", default="results/benchmark_5arm/1_dual_lora_lean.json")
    p_srv.set_defaults(func=cmd_serve)

    p_real = sub.add_parser("real-gemma", help="Run 100% free-form generative google/gemma-4-E4B-it campaign")
    p_real.add_argument("--arms", default="1_dual_lora_lean,3_frozen_rag,2_dual_lora_no_lean,4_shared_lora_only,5_personal_loras_only")
    p_real.add_argument("--hf-model-id", default="google/gemma-4-E4B-it")
    p_real.add_argument("--device", default="cuda")
    p_real.add_argument("--n-players", type=int, default=256)
    p_real.add_argument("--ticks", type=int, default=512)
    p_real.add_argument("--day-ticks", type=int, default=16)
    p_real.add_argument("--convocation-ticks", type=int, default=32)
    p_real.add_argument("--players-per-wave", type=int, default=16)
    p_real.add_argument("--max-new-tokens", type=int, default=192)
    p_real.add_argument("--burn-at-tick", type=int, default=None)
    p_real.add_argument("--seed", type=int, default=101)
    p_real.add_argument("--work-dir", default="results/real_spark2_n256")
    p_real.set_defaults(func=cmd_real_gemma)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
