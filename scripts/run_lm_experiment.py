"""Run a single GPT-2 constrained fine-tuning experiment with checkpoint/resume."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from constrained_ft.lm.data import (
    load_adaptation_datasets,
    load_lambada_examples,
    load_wikitext_tokens,
)
from constrained_ft.lm.trainer import TrainRunConfig, run_lm_training


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a single GPT-2 fine-tuning experiment.")
    parser.add_argument("--config", type=str, default="configs/laptop_dev.yaml")
    parser.add_argument(
        "--method",
        type=str,
        required=True,
        choices=["plain", "l2_sp", "proj", "aug_lag", "primal_dual", "lora"],
    )
    parser.add_argument("--optimizer", type=str, default="adamw", choices=["adamw", "sgd"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--radius", type=float, default=1.0)
    parser.add_argument("--lam", type=float, default=1e-3)
    parser.add_argument("--c", type=float, default=None)
    parser.add_argument("--per-layer", action="store_true")
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--cache-dir", type=str, default="data_cache")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    cfg_raw = yaml.safe_load(Path(args.config).read_text())
    ds_cfg = cfg_raw["dataset"]
    ev_cfg = cfg_raw["eval"]
    tr_cfg = cfg_raw["training"]
    al_cfg = cfg_raw["aug_lag"]
    pd_cfg = cfg_raw["primal_dual"]
    lo_cfg = cfg_raw["lora"]

    model_name = cfg_raw["model_name"]
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, use_kernels=False)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_name)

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

    out_path = Path(args.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2))

    run_cfg = TrainRunConfig(
        method=args.method,
        out_dir=args.out_dir,
        model_name=model_name,
        seed=args.seed,
        optimizer_type=args.optimizer,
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
        radius=float(args.radius),
        lam=float(args.lam),
        norm_eps=float(tr_cfg.get("norm_eps", 0.0)),
        per_layer=bool(args.per_layer or al_cfg.get("per_layer", False)),
        outer_iters=int(al_cfg["outer_iters"]),
        inner_steps=int(al_cfg["inner_steps"]),
        c=float(args.c if args.c is not None else al_cfg["c"]),
        c_growth=float(al_cfg.get("c_growth", 1.0)),
        c_max=float(al_cfg.get("c_max", 100.0)),
        dual_lr=float(pd_cfg["dual_lr"]),
        mu_init=float(al_cfg.get("mu_init", 0.0)),
        lora_r=int(lo_cfg["r"]),
        lora_alpha=int(lo_cfg["alpha"]),
        lora_dropout=float(lo_cfg["dropout"]),
        wikitext_stride=int(ev_cfg.get("wikitext_stride", 256)),
        resume=not args.no_resume,
        extra_metadata={"dataset_manifest": manifest},
    )

    summary = run_lm_training(
        cfg=run_cfg,
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        val_dataset=val_ds,
        wikitext_tokens=wikitext_tokens,
        lambada_examples=lambada_examples,
    )
    print(
        json.dumps(
            {
                "method": summary["method"],
                "seed": summary["seed"],
                "final_drift": summary["final_drift"],
                "final_mu_mean": summary["final_mu_mean"],
                "final_val_task_loss": summary["final_val_task_loss"],
                "final_wikitext_ppl": summary["final_wikitext_ppl"],
                "final_lambada_acc": summary["final_lambada_acc"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
