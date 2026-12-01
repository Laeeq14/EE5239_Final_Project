"""End-to-end tiny GPT-2 smoke tests for all methods, evals, and checkpoint resume."""

from pathlib import Path
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from constrained_ft.analysis.plots import generate_lm_plots
from constrained_ft.analysis.sensitivity import (
    compute_finite_diff_sensitivity,
    compute_h1_efficiency_comparison,
    summaries_to_dataframe,
)
from constrained_ft.lm.data import (
    load_adaptation_datasets,
    load_lambada_examples,
    load_wikitext_tokens,
)
from constrained_ft.lm.trainer import TrainRunConfig, run_lm_training


class _SimpleByteTokenizer:
    """Minimal offline tokenizer for unit tests without downloading Hugging Face files."""

    name_or_path = "offline-byte"
    eos_token_id = 0
    pad_token_id = 0
    vocab_size = 260

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [1 + (b % 255) for b in text.encode("utf-8")]


def _tiny_gpt2() -> GPT2LMHeadModel:
    cfg = GPT2Config(
        vocab_size=260,
        n_positions=64,
        n_embd=32,
        n_layer=2,
        n_head=2,
    )
    return GPT2LMHeadModel(cfg)


def test_lm_methods_and_resume_smoke(tmp_path: Path):
    tok = _SimpleByteTokenizer()
    train_ds, val_ds, manifest = load_adaptation_datasets(
        tokenizer=tok,
        dataset_name="synthetic",
        num_docs=40,
        val_docs=10,
        block_size=32,
        seed=0,
        cache_dir=tmp_path / "cache",
    )
    wiki = load_wikitext_tokens(tok, dataset_name="synthetic", max_tokens=256, cache_dir=tmp_path / "cache")
    lambada = load_lambada_examples(dataset_name="synthetic", max_examples=6)
    assert manifest["actual_train_docs"] == 40

    summaries = []
    # 1. Plain + checkpoint resume test
    plain_dir = tmp_path / "plain_s0"
    res_plain_part = run_lm_training(
        cfg=TrainRunConfig(
            method="plain",
            out_dir=str(plain_dir),
            seed=0,
            batch_size=4,
            grad_accum_steps=1,
            max_steps=4,
            warmup_steps=1,
            eval_every=2,
            checkpoint_every=2,
            bf16=False,
            wikitext_stride=32,
            cleanup_checkpoint_on_done=False,
        ),
        model=_tiny_gpt2(),
        tokenizer=tok,
        train_dataset=train_ds,
        val_dataset=val_ds,
        wikitext_tokens=wiki,
        lambada_examples=lambada,
    )
    assert res_plain_part["total_steps"] == 4
    # Simulate incomplete checkpoint at step 2 and resume to step 6
    (plain_dir / "run_summary.json").unlink()
    res_plain = run_lm_training(
        cfg=TrainRunConfig(
            method="plain",
            out_dir=str(plain_dir),
            seed=0,
            batch_size=4,
            grad_accum_steps=1,
            max_steps=6,
            warmup_steps=1,
            eval_every=2,
            checkpoint_every=2,
            bf16=False,
            wikitext_stride=32,
            resume=True,
        ),
        model=_tiny_gpt2(),
        tokenizer=tok,
        train_dataset=train_ds,
        val_dataset=val_ds,
        wikitext_tokens=wiki,
        lambada_examples=lambada,
    )
    assert res_plain["total_steps"] == 6
    assert not (plain_dir / "checkpoint_latest.pt").exists()
    summaries.append(res_plain)

    # 2. AugLag across two radii, Proj (AdamW & SGD), L2-SP, Primal-Dual, LoRA
    for idx, r in enumerate([0.1, 0.25]):
        summaries.append(
            run_lm_training(
                cfg=TrainRunConfig(
                    method="aug_lag",
                    out_dir=str(tmp_path / f"al_{idx}"),
                    seed=0,
                    radius=r,
                    outer_iters=2,
                    inner_steps=2,
                    c=2.0,
                    batch_size=4,
                    grad_accum_steps=1,
                    eval_every=2,
                    checkpoint_every=4,
                    bf16=False,
                    wikitext_stride=32,
                ),
                model=_tiny_gpt2(),
                tokenizer=tok,
                train_dataset=train_ds,
                val_dataset=val_ds,
                wikitext_tokens=wiki,
                lambada_examples=lambada,
            )
        )

    for opt in ("adamw", "sgd"):
        res_proj = run_lm_training(
            cfg=TrainRunConfig(
                method="proj",
                optimizer_type=opt,
                out_dir=str(tmp_path / f"proj_{opt}"),
                seed=0,
                radius=0.1,
                batch_size=4,
                grad_accum_steps=1,
                max_steps=4,
                warmup_steps=1,
                eval_every=4,
                checkpoint_every=4,
                bf16=False,
                wikitext_stride=32,
            ),
            model=_tiny_gpt2(),
            tokenizer=tok,
            train_dataset=train_ds,
            val_dataset=val_ds,
            wikitext_tokens=wiki,
            lambada_examples=lambada,
        )
        assert res_proj["final_drift"] <= 0.1 + 1e-4
        summaries.append(res_proj)

    summaries.append(
        run_lm_training(
            cfg=TrainRunConfig(
                method="l2_sp",
                out_dir=str(tmp_path / "l2_sp"),
                seed=0,
                lam=0.05,
                batch_size=4,
                grad_accum_steps=1,
                max_steps=4,
                warmup_steps=1,
                eval_every=4,
                checkpoint_every=4,
                bf16=False,
                wikitext_stride=32,
            ),
            model=_tiny_gpt2(),
            tokenizer=tok,
            train_dataset=train_ds,
            val_dataset=val_ds,
            wikitext_tokens=wiki,
            lambada_examples=lambada,
        )
    )

    summaries.append(
        run_lm_training(
            cfg=TrainRunConfig(
                method="primal_dual",
                out_dir=str(tmp_path / "primal_dual"),
                seed=0,
                radius=0.1,
                outer_iters=2,
                inner_steps=2,
                dual_lr=2.0,
                batch_size=4,
                grad_accum_steps=1,
                eval_every=2,
                checkpoint_every=4,
                bf16=False,
                wikitext_stride=32,
            ),
            model=_tiny_gpt2(),
            tokenizer=tok,
            train_dataset=train_ds,
            val_dataset=val_ds,
            wikitext_tokens=wiki,
            lambada_examples=lambada,
        )
    )

    res_lora = run_lm_training(
        cfg=TrainRunConfig(
            method="lora",
            out_dir=str(tmp_path / "lora"),
            seed=0,
            lora_r=4,
            lora_alpha=8,
            batch_size=4,
            grad_accum_steps=1,
            max_steps=4,
            warmup_steps=1,
            eval_every=4,
            checkpoint_every=4,
            bf16=False,
            wikitext_stride=32,
            cleanup_checkpoint_on_done=False,
        ),
        model=_tiny_gpt2(),
        tokenizer=tok,
        train_dataset=train_ds,
        val_dataset=val_ds,
        wikitext_tokens=wiki,
        lambada_examples=lambada,
    )
    assert res_lora["final_drift"] > 0.0
    summaries.append(res_lora)

    df = summaries_to_dataframe(summaries)
    sens = compute_finite_diff_sensitivity(df)
    h1 = compute_h1_efficiency_comparison(df)
    figs = generate_lm_plots(summaries, tmp_path / "figs")
    assert not sens.empty
    assert h1["aug_lag_mean_steps_per_target_radius"] == 4.0
    assert len(figs) >= 2
