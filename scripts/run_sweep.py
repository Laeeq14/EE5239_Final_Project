"""Resumable sweep orchestrator: calibrates unconstrained drift D, checks forgetting, runs all arms."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from constrained_ft.lm.data import (
    load_adaptation_datasets,
    load_lambada_examples,
    load_wikitext_tokens,
)
from constrained_ft.lm.trainer import TrainRunConfig, run_lm_training


def _load_pretrained_model(model_name: str):
    try:
        return AutoModelForCausalLM.from_pretrained(model_name, use_kernels=False)
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(model_name)


def _make_base_cfg(cfg_raw: dict, method: str, out_dir: Path, seed: int, **overrides) -> TrainRunConfig:
    tr_cfg = cfg_raw["training"]
    ev_cfg = cfg_raw["eval"]
    al_cfg = cfg_raw["aug_lag"]
    pd_cfg = cfg_raw["primal_dual"]
    lo_cfg = cfg_raw["lora"]

    kwargs = dict(
        method=method,
        out_dir=str(out_dir),
        model_name=cfg_raw["model_name"],
        seed=seed,
        learning_rate=float(tr_cfg["learning_rate"]),
        sgd_learning_rate=float(tr_cfg.get("sgd_learning_rate", 1e-2)),
        sgd_momentum=float(tr_cfg.get("sgd_momentum", 0.9)),
        weight_decay=float(tr_cfg.get("weight_decay", 0.0)),
        batch_size=int(tr_cfg["batch_size"]),
        grad_accum_steps=int(tr_cfg["grad_accum_steps"]),
        max_steps=int(tr_cfg["max_steps"]),
        warmup_steps=int(tr_cfg["warmup_steps"]),
        bf16=bool(tr_cfg.get("bf16", True)),
        fp16=bool(tr_cfg.get("fp16", False)),
        gradient_checkpointing=bool(tr_cfg.get("gradient_checkpointing", False)),
        eval_every=int(tr_cfg["eval_every"]),
        checkpoint_every=int(tr_cfg["checkpoint_every"]),
        norm_eps=float(tr_cfg.get("norm_eps", 0.0)),
        outer_iters=int(al_cfg["outer_iters"]),
        inner_steps=int(al_cfg["inner_steps"]),
        c=float(al_cfg["c"]),
        c_growth=float(al_cfg.get("c_growth", 1.0)),
        c_max=float(al_cfg.get("c_max", 100.0)),
        dual_lr=float(pd_cfg["dual_lr"]),
        mu_init=float(al_cfg.get("mu_init", 0.0)),
        lora_r=int(lo_cfg["r"]),
        lora_alpha=int(lo_cfg["alpha"]),
        lora_dropout=float(lo_cfg["dropout"]),
        wikitext_stride=int(ev_cfg.get("wikitext_stride", 256)),
        resume=True,
    )
    kwargs.update(overrides)
    return TrainRunConfig(**kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full constrained fine-tuning sweep.")
    parser.add_argument("--config", type=str, default="configs/msi_a40.yaml")
    parser.add_argument("--out-dir", type=str, default="outputs/msi_sweep")
    parser.add_argument("--cache-dir", type=str, default="data_cache")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["plain", "aug_lag", "proj_adamw", "proj_sgd", "l2_sp", "primal_dual", "lora"],
        help="Subset of methods to run.",
    )
    parser.add_argument("--include-per-layer", action="store_true")
    args = parser.parse_args()

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    cfg_raw = yaml.safe_load(Path(args.config).read_text())

    ds_cfg = cfg_raw["dataset"]
    ev_cfg = cfg_raw["eval"]
    sw_cfg = cfg_raw["sweep"]
    model_name = cfg_raw["model_name"]

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_ds, val_ds, manifest = load_adaptation_datasets(
        tokenizer=tokenizer,
        dataset_name=ds_cfg["name"],
        dataset_config=ds_cfg.get("config"),
        split=ds_cfg.get("split", "train"),
        num_docs=ds_cfg["num_docs"],
        val_docs=ds_cfg["val_docs"],
        block_size=ds_cfg["block_size"],
        seed=ds_cfg.get("seed", 42),
        text_field=ds_cfg.get("text_field"),
        data_dir=ds_cfg.get("data_dir"),
        cache_dir=args.cache_dir,
    )
    (out_root / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2))

    wikitext_tokens = load_wikitext_tokens(
        tokenizer=tokenizer,
        dataset_name=ev_cfg.get("wikitext_dataset", "wikitext"),
        dataset_config=ev_cfg.get("wikitext_config", "wikitext-2-raw-v1"),
        split=ev_cfg.get("wikitext_split", "test"),
        max_tokens=ev_cfg.get("wikitext_max_tokens"),
        cache_dir=args.cache_dir,
    )
    lambada_examples = load_lambada_examples(
        dataset_name=ev_cfg.get("lambada_dataset", "EleutherAI/lambada_openai"),
        max_examples=ev_cfg.get("lambada_max_examples"),
    )

    seeds: list[int] = list(sw_cfg["seeds"])

    # Step 1: Plain unconstrained runs to calibrate D = ||theta_end - theta0||_2 and check forgetting
    plain_drifts: list[float] = []
    for seed in seeds:
        model = _load_pretrained_model(model_name)
        run_dir = out_root / f"plain_s{seed}"
        summary = run_lm_training(
            cfg=_make_base_cfg(cfg_raw, "plain", run_dir, seed),
            model=model,
            tokenizer=tokenizer,
            train_dataset=train_ds,
            val_dataset=val_ds,
            wikitext_tokens=wikitext_tokens,
            lambada_examples=lambada_examples,
        )
        plain_drifts.append(float(summary["final_drift"]))
        init_wiki = (summary.get("initial_eval") or {}).get("wikitext_ppl")
        final_wiki = summary.get("final_wikitext_ppl")
        print(
            f"[plain s{seed}] drift={summary['final_drift']:.3f} "
            f"wikitext_ppl: {init_wiki} -> {final_wiki}"
        )

    plan_file = out_root / "sweep_plan.json"
    if plan_file.exists():
        plan = json.loads(plan_file.read_text())
        mean_D = float(plan["mean_unconstrained_drift_D"])
        radii = [float(r) for r in plan["radii"]]
    else:
        mean_D = float(np.mean(plain_drifts))
        radii = [round(float(frac) * mean_D, 4) for frac in sw_cfg["radius_fractions"]]
        plan = {
            "mean_unconstrained_drift_D": mean_D,
            "plain_drifts": plain_drifts,
            "radius_fractions": sw_cfg["radius_fractions"],
            "radii": radii,
            "l2_sp_lambdas": sw_cfg["l2_sp_lambdas"],
        }
        plan_file.write_text(json.dumps(plan, indent=2))

    # Step 2: Radius-parameterized methods
    for seed in seeds:
        for idx, r in enumerate(radii):
            if "aug_lag" in args.methods:
                model = _load_pretrained_model(model_name)
                run_lm_training(
                    cfg=_make_base_cfg(cfg_raw, "aug_lag", out_root / f"aug_lag_r{idx}_s{seed}", seed, radius=r),
                    model=model,
                    tokenizer=tokenizer,
                    train_dataset=train_ds,
                    val_dataset=val_ds,
                    wikitext_tokens=wikitext_tokens,
                    lambada_examples=lambada_examples,
                )
            if args.include_per_layer:
                model = _load_pretrained_model(model_name)
                run_lm_training(
                    cfg=_make_base_cfg(
                        cfg_raw, "aug_lag", out_root / f"aug_lag_perlayer_r{idx}_s{seed}", seed, radius=r, per_layer=True
                    ),
                    model=model,
                    tokenizer=tokenizer,
                    train_dataset=train_ds,
                    val_dataset=val_ds,
                    wikitext_tokens=wikitext_tokens,
                    lambada_examples=lambada_examples,
                )
            if "proj_adamw" in args.methods:
                model = _load_pretrained_model(model_name)
                run_lm_training(
                    cfg=_make_base_cfg(
                        cfg_raw, "proj", out_root / f"proj_adamw_r{idx}_s{seed}", seed, radius=r, optimizer_type="adamw"
                    ),
                    model=model,
                    tokenizer=tokenizer,
                    train_dataset=train_ds,
                    val_dataset=val_ds,
                    wikitext_tokens=wikitext_tokens,
                    lambada_examples=lambada_examples,
                )
            if "proj_sgd" in args.methods:
                model = _load_pretrained_model(model_name)
                run_lm_training(
                    cfg=_make_base_cfg(
                        cfg_raw, "proj", out_root / f"proj_sgd_r{idx}_s{seed}", seed, radius=r, optimizer_type="sgd"
                    ),
                    model=model,
                    tokenizer=tokenizer,
                    train_dataset=train_ds,
                    val_dataset=val_ds,
                    wikitext_tokens=wikitext_tokens,
                    lambada_examples=lambada_examples,
                )

        # Plain primal-dual ablation at mid-radius (H2)
        if "primal_dual" in args.methods and radii:
            mid_idx = len(radii) // 2
            model = _load_pretrained_model(model_name)
            run_lm_training(
                cfg=_make_base_cfg(
                    cfg_raw, "primal_dual", out_root / f"primal_dual_r{mid_idx}_s{seed}", seed, radius=radii[mid_idx]
                ),
                model=model,
                tokenizer=tokenizer,
                train_dataset=train_ds,
                val_dataset=val_ds,
                wikitext_tokens=wikitext_tokens,
                lambada_examples=lambada_examples,
            )

        # L2-SP lambda grid
        if "l2_sp" in args.methods:
            for l_idx, lam in enumerate(sw_cfg["l2_sp_lambdas"]):
                model = _load_pretrained_model(model_name)
                run_lm_training(
                    cfg=_make_base_cfg(cfg_raw, "l2_sp", out_root / f"l2_sp_l{l_idx}_s{seed}", seed, lam=float(lam)),
                    model=model,
                    tokenizer=tokenizer,
                    train_dataset=train_ds,
                    val_dataset=val_ds,
                    wikitext_tokens=wikitext_tokens,
                    lambada_examples=lambada_examples,
                )

        # LoRA baseline
        if "lora" in args.methods:
            model = _load_pretrained_model(model_name)
            run_lm_training(
                cfg=_make_base_cfg(cfg_raw, "lora", out_root / f"lora_s{seed}", seed),
                model=model,
                tokenizer=tokenizer,
                train_dataset=train_ds,
                val_dataset=val_ds,
                wikitext_tokens=wikitext_tokens,
                lambada_examples=lambada_examples,
            )


if __name__ == "__main__":
    main()
