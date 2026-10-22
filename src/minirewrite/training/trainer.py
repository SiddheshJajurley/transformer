"""The training loop: teacher forcing, AdamW, warmup + cosine schedule, clipping, checkpoints.

Outputs in `training.output_dir`:
    tokenizer.json   copy of the tokenizer, so the run directory is self-contained
    last.pt          latest checkpoint (for --resume)
    best.pt          checkpoint with the lowest validation loss (for generation)
    metrics.jsonl    one JSON object per logged training step or evaluation
"""

import json
import logging
import math
import os
import random
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F
from torch.optim.lr_scheduler import LambdaLR

from minirewrite.data.dataset import IGNORE_INDEX, Batch, RewriteDataset, make_loader
from minirewrite.data.jsonl import read_jsonl
from minirewrite.data.schema import RewriteExample
from minirewrite.inference.generate import greedy_generate
from minirewrite.model.transformer import ModelConfig, Seq2SeqTransformer, count_parameters
from minirewrite.tokenizer.tokenizer import TOKENIZER_FILE, RewriteTokenizer
from minirewrite.training.config import TrainConfig

logger = logging.getLogger(__name__)

LAST_CHECKPOINT = "last.pt"
BEST_CHECKPOINT = "best.pt"
MIN_LR_RATIO = 0.1  # the cosine schedule decays to 10% of the peak learning rate


@dataclass(frozen=True)
class TrainResult:
    step: int
    best_val_loss: float
    last_train_loss: float
    stopped_early: bool
    output_dir: Path


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device = 'cuda' but no CUDA GPU is usable; run scripts/check_env.py")
    return torch.device(name)


def lr_multiplier(step: int, warmup_steps: int, max_steps: int) -> float:
    """Linear warmup from ~0 to 1, then cosine decay to MIN_LR_RATIO at max_steps.

    Warmup matters for Adam-style optimizers: their early update sizes rest on very few
    gradient samples, so large steps at the start can destabilize training.
    """
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return MIN_LR_RATIO + (1.0 - MIN_LR_RATIO) * cosine


def compute_loss(
    model: Seq2SeqTransformer, batch: Batch, label_smoothing: float = 0.0
) -> torch.Tensor:
    """Mean cross-entropy over real target tokens (positions labelled IGNORE_INDEX are skipped)."""
    logits = model(batch.source_ids, batch.source_mask, batch.decoder_input_ids, batch.decoder_mask)
    return F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]).float(),  # (B*T, V); float32 for a stable softmax
        batch.labels.reshape(-1),  # (B*T,)
        ignore_index=IGNORE_INDEX,
        label_smoothing=label_smoothing,
    )


def train(config: TrainConfig, resume: bool = False) -> TrainResult:
    cfg = config.training
    device = resolve_device(cfg.device)
    use_bf16 = cfg.precision == "bf16"
    if use_bf16 and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("precision = 'bf16' needs a CUDA GPU with bfloat16 support")
    output_dir = cfg.output_dir
    last_path = output_dir / LAST_CHECKPOINT
    if resume and not last_path.is_file():
        raise FileNotFoundError(f"--resume given but {last_path} does not exist")
    if not resume and last_path.exists():
        raise FileExistsError(
            f"{last_path} exists; pass --resume or choose a new training.output_dir"
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)  # also seeds CUDA

    tokenizer = RewriteTokenizer.load(config.data.tokenizer_dir)
    shutil.copyfile(Path(config.data.tokenizer_dir) / TOKENIZER_FILE, output_dir / TOKENIZER_FILE)
    train_examples = read_jsonl(config.data.train_path)
    val_examples = read_jsonl(config.data.val_path)
    if not train_examples or not val_examples:
        raise ValueError("training and validation files must each contain at least one example")
    _check_no_overlap(train_examples, val_examples)

    lengths = (config.data.max_source_length, config.data.max_target_length)
    train_set = RewriteDataset(train_examples, tokenizer, *lengths)
    val_set = RewriteDataset(val_examples, tokenizer, *lengths)
    logger.info(
        "data: %d train / %d val examples; truncated train sources %d, targets %d",
        len(train_set),
        len(val_set),
        train_set.num_truncated_sources,
        train_set.num_truncated_targets,
    )

    model_config = config.model_config(tokenizer.vocab_size, tokenizer.pad_id)
    model = Seq2SeqTransformer(model_config).to(device)
    logger.info(
        "model: %s parameters on %s (%s)", f"{count_parameters(model):,}", device, cfg.precision
    )

    # Weight decay only on matrices; decaying biases and LayerNorm gains does not help.
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": cfg.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=cfg.learning_rate,
    )
    scheduler = LambdaLR(
        optimizer, lambda step: lr_multiplier(step, cfg.warmup_steps, cfg.max_steps)
    )

    step, best_val_loss, stale_evals = 0, math.inf, 0
    if resume:
        state = load_checkpoint(last_path, model, optimizer, scheduler, device)
        step, best_val_loss, stale_evals = (
            state["step"],
            state["best_val_loss"],
            state["stale_evals"],
        )
        logger.info("resumed from %s at step %d", last_path, step)

    steps_per_epoch = math.ceil(len(train_set) / cfg.batch_size)
    metrics_path = output_dir / "metrics.jsonl"
    last_train_loss = math.nan
    stopped_early = False
    window_start, window_tokens = time.perf_counter(), 0

    while step < cfg.max_steps and not stopped_early:
        # Shuffle order depends only on (seed, epoch), so a resumed run replays the same order.
        epoch, skip = divmod(step, steps_per_epoch)
        loader = make_loader(
            train_set, cfg.batch_size, tokenizer.pad_id, shuffle=True, seed=cfg.seed + epoch
        )
        for batch_index, batch in enumerate(loader):
            if batch_index < skip:
                continue  # already trained on before the interruption
            model.train()
            batch = batch.to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                loss = compute_loss(model, batch, cfg.label_smoothing)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite training loss {loss.item()} at step {step}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            if not torch.isfinite(grad_norm):
                raise FloatingPointError(f"non-finite gradient norm at step {step}")
            optimizer.step()
            scheduler.step()
            step += 1
            last_train_loss = loss.item()
            window_tokens += int(batch.decoder_mask.sum())

            if step % cfg.log_every == 0:
                elapsed = time.perf_counter() - window_start
                record = {
                    "step": step,
                    "split": "train",
                    "loss": last_train_loss,
                    "lr": scheduler.get_last_lr()[0],
                    "grad_norm": float(grad_norm),
                    "target_tokens_per_sec": window_tokens / max(elapsed, 1e-9),
                }
                if device.type == "cuda":
                    record["max_gpu_memory_mib"] = torch.cuda.max_memory_allocated(device) / 2**20
                _append_jsonl(metrics_path, record)
                logger.info("step %d  loss %.4f  lr %.2e", step, last_train_loss, record["lr"])
                window_start, window_tokens = time.perf_counter(), 0

            if step % cfg.eval_every == 0 or step == cfg.max_steps:
                val_loss = evaluate_loss(
                    model, val_set, cfg.batch_size, tokenizer.pad_id, device, use_bf16
                )
                samples = evaluate_samples(
                    model,
                    tokenizer,
                    val_set,
                    val_examples,
                    cfg.num_eval_samples,
                    device,
                    config.data.max_target_length,
                )
                improved = val_loss < best_val_loss
                if improved:
                    best_val_loss, stale_evals = val_loss, 0
                else:
                    stale_evals += 1
                _append_jsonl(
                    metrics_path,
                    {"step": step, "split": "val", "loss": val_loss, **samples["metrics"]},
                )
                logger.info(
                    "eval step %d  val loss %.4f  exact match %.3f%s",
                    step,
                    val_loss,
                    samples["metrics"]["exact_match"],
                    "  (best)" if improved else "",
                )
                for line in samples["examples"][:3]:
                    logger.info("  %s", line)
                state = _checkpoint_state(
                    model, optimizer, scheduler, model_config, step, best_val_loss, stale_evals
                )
                _atomic_save(state, last_path)
                if improved:
                    _atomic_save(state, output_dir / BEST_CHECKPOINT)
                if cfg.early_stopping_patience and stale_evals >= cfg.early_stopping_patience:
                    logger.info("early stopping: no improvement in %d evaluations", stale_evals)
                    stopped_early = True
            if step >= cfg.max_steps or stopped_early:
                break

    return TrainResult(step, best_val_loss, last_train_loss, stopped_early, output_dir)


@torch.no_grad()
def evaluate_loss(
    model: Seq2SeqTransformer,
    dataset: RewriteDataset,
    batch_size: int,
    pad_id: int,
    device: torch.device,
    use_bf16: bool = False,
) -> float:
    """Validation loss per target token, without label smoothing, so runs stay comparable."""
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for batch in make_loader(dataset, batch_size, pad_id, shuffle=False):
        batch = batch.to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            loss = compute_loss(model, batch)
        tokens = int((batch.labels != IGNORE_INDEX).sum())
        total_loss += loss.item() * tokens  # undo the per-batch mean so every token counts equally
        total_tokens += tokens
    return total_loss / total_tokens


def evaluate_samples(
    model: Seq2SeqTransformer,
    tokenizer: RewriteTokenizer,
    dataset: RewriteDataset,
    examples: list[RewriteExample],
    limit: int,
    device: torch.device,
    max_new_tokens: int,
) -> dict[str, Any]:
    """Greedy-decode up to `limit` validation examples and compare them with the targets."""
    count = min(limit, len(dataset))
    if count == 0:
        return {"metrics": {"exact_match": math.nan}, "examples": []}
    items = [dataset[i] for i in range(count)]
    length = max(len(item.source_ids) for item in items)
    source_ids = torch.full((count, length), tokenizer.pad_id, dtype=torch.long)
    for row, item in enumerate(items):
        source_ids[row, : len(item.source_ids)] = torch.tensor(item.source_ids)
    source_ids = source_ids.to(device)
    outputs = greedy_generate(
        model,
        source_ids,
        source_ids != tokenizer.pad_id,
        tokenizer.bos_id,
        tokenizer.eos_id,
        max_new_tokens,
    )
    predictions = [tokenizer.decode(ids) for ids in outputs]
    matches = sum(
        pred.strip() == ex.target for pred, ex in zip(predictions, examples, strict=False)
    )
    lines = [
        f"{ex.id}: {ex.source!r} -> {pred!r}"
        for pred, ex in zip(predictions, examples, strict=False)
    ]
    return {"metrics": {"exact_match": matches / count, "num_samples": count}, "examples": lines}


def load_checkpoint(
    path: Path,
    model: Seq2SeqTransformer,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: LambdaLR | None = None,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Restore the model, and optionally optimizer, scheduler and RNG state.

    Raises if the checkpoint's model config differs from the model's.
    """
    # weights_only=True refuses arbitrary pickled objects, so a tampered file cannot run code.
    state = torch.load(path, map_location=device, weights_only=True)
    saved = ModelConfig(**state["model_config"])
    if saved != model.config:
        raise ValueError(
            f"checkpoint {path} was trained with {saved}, but the model is {model.config}"
        )
    model.load_state_dict(state["model"])
    if optimizer is not None:
        optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None:
        scheduler.load_state_dict(state["scheduler"])
        # Restoring the random state makes dropout after a resume identical to an uninterrupted run.
        torch.set_rng_state(state["cpu_rng_state"].cpu())
        if torch.cuda.is_available() and state.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state(state["cuda_rng_state"].cpu())
    return state


def load_model_for_inference(
    run_dir: str | Path, device: torch.device | str = "cpu", checkpoint: str = BEST_CHECKPOINT
) -> tuple[Seq2SeqTransformer, RewriteTokenizer]:
    run_dir = Path(run_dir)
    path = run_dir / checkpoint
    if not path.is_file():
        raise FileNotFoundError(f"no checkpoint at {path}")
    state = torch.load(path, map_location=device, weights_only=True)
    model = Seq2SeqTransformer(ModelConfig(**state["model_config"])).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    return model, RewriteTokenizer.load(run_dir)


def _checkpoint_state(
    model, optimizer, scheduler, model_config, step, best_val_loss, stale_evals
) -> dict[str, Any]:
    return {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "model_config": asdict(model_config),
        "step": step,
        "best_val_loss": best_val_loss,
        "stale_evals": stale_evals,
        "cpu_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
    }


def _atomic_save(state: dict[str, Any], path: Path) -> None:
    """Write to a temporary file, then rename. An interrupted save leaves the old file intact."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record) + "\n")


def _check_no_overlap(train: list[RewriteExample], val: list[RewriteExample]) -> None:
    """Leakage check: no ID, and no identical (source, controls) input, in both splits."""
    train_ids = {ex.id for ex in train}
    train_inputs = {(ex.source, ex.task, ex.tone, ex.style) for ex in train}
    shared_ids = sorted(ex.id for ex in val if ex.id in train_ids)
    shared_inputs = sorted(
        ex.id for ex in val if (ex.source, ex.task, ex.tone, ex.style) in train_inputs
    )
    if shared_ids or shared_inputs:
        raise ValueError(
            f"validation overlaps training (data leakage): shared ids {shared_ids[:10]}, "
            f"validation ids whose input also appears in training {shared_inputs[:10]}"
        )
