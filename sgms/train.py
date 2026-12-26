"""SGMS training loop (spec §5).

Minimal, deterministic trainer for the spike: synthetic MQAR (§5.1), AdamW +
cosine schedule with 3% warmup (§5.2), task loss + stability objectives
(§3.7), and first-class routing statistics logged every eval (§6.1):
per-layer utilization, routing entropy, gate confidence, flip rate between
adjacent evals, and the minimum utilization collapse detector (§6.4).

Usage:
    python -m sgms.train --config configs/sgms/spike.yaml [--seed 0]
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

from .baselines import build_model
from .config import SGMSConfig
from .losses import sgms_auxiliary_loss
from .router import RoutingOutput, routing_stats
from .tasks.mqar import MQARConfig, make_mqar_batch


def _set_seeds(seed: int):
    torch.manual_seed(seed)


def _lr_at(step: int, total: int, base: float, warmup_frac: float) -> float:
    warmup = max(1, int(total * warmup_frac))
    if step < warmup:
        return base * (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup)
    return base * 0.5 * (1 + math.cos(math.pi * t))


def evaluate(
    model,
    task_cfg: MQARConfig,
    batch_size: int,
    seed: int,
    device="cpu",
    chunk_len: int = 512,
    return_routings: bool = False,
) -> float | tuple[float, list[RoutingOutput] | None]:
    """Recall accuracy at scored (post-query) positions on a fixed batch.

    Long contexts are evaluated through the streaming state hand-off
    (chunked ≡ full by the fp64 state-passing tests), bounding peak memory
    on small GPUs.  The eval batch is capped so the SSD scan stays small:
    batch × chunk ≤ 512 (≈8 M scan elements ≈ 32 MB per Hillis-Steele
    buffer), and chunks shrink to 256 beyond 1k context.
    """
    model.eval()
    g = torch.Generator().manual_seed(seed)
    chunk = min(chunk_len, task_cfg.seq_len)
    if task_cfg.seq_len > 1024:
        chunk = min(chunk, 256)
    eval_batch = max(1, min(batch_size, max(1, 512 // chunk)))
    ids, labels = make_mqar_batch(task_cfg, eval_batch, g, device)
    collected_routings = None
    with torch.no_grad():
        if ids.shape[1] <= chunk:
            out = model(ids)
            logits = out["logits"]
            collected_routings = out.get("routings")
        else:
            outs = []
            states = None
            chunk_routings = []
            for lo in range(0, ids.shape[1], chunk):
                out = model(ids[:, lo : lo + chunk], states)
                outs.append(out["logits"])
                states = out["states"]
                if return_routings and "routings" in out and out["routings"] is not None:
                    chunk_routings.append(out["routings"])
            logits = torch.cat(outs, dim=1)
            if chunk_routings:
                num_layers = len(chunk_routings[0])
                collected_routings = []
                for layer in range(num_layers):
                    layer_cr = [cr[layer] for cr in chunk_routings]
                    gates = torch.cat([r.gates for r in layer_cr], dim=1)
                    mask = torch.cat([r.mask for r in layer_cr], dim=1)
                    indices = torch.cat([r.indices for r in layer_cr], dim=1)
                    logits_cat = (
                        torch.cat([r.logits for r in layer_cr], dim=1)
                        if layer_cr[0].logits is not None
                        else None
                    )
                    probs_cat = (
                        torch.cat([r.probs for r in layer_cr], dim=1)
                        if layer_cr[0].probs is not None
                        else None
                    )
                    collected_routings.append(
                        RoutingOutput(gates, mask, indices, logits_cat, probs_cat)
                    )
    # logits[t] predicts token t+1: compare against labels shifted by one.
    pred = logits[:, :-1].argmax(-1)
    tgt = labels[:, 1:]
    scored = tgt != -100
    model.train()
    acc = float((pred[scored] == tgt[scored]).float().mean())
    if return_routings:
        return acc, collected_routings
    return acc


def _routing_log(routings, prev_indices: list | None) -> tuple[dict, list]:
    """First-class routing metrics (§6.1) + flip rate between evals."""
    stats = routing_stats(routings)
    indices = [r.indices.detach().clone() for r in routings]
    if prev_indices is not None:
        flips = [
            float((a != b).float().mean()) for a, b in zip(indices, prev_indices, strict=False)
        ]
        stats["flip_rate"] = sum(flips) / len(flips) if flips else 0.0
    for layer in stats["layers"]:
        layer["utilization"] = layer["utilization"].tolist()
    return stats, indices


def train_one(config: dict, seed: int, device: str = "cpu") -> dict:
    """One seeded run. Returns history + final metrics (spec §5.2 determinism)."""
    _set_seeds(seed)
    cfg = SGMSConfig.from_dict(config["model"])
    task_cfg = MQARConfig(**{k: v for k, v in config["task"].items() if k != "name"})
    optim = config["optim"]
    steps = optim["steps"]
    eval_every = config.get("eval_every", max(1, steps // 10))

    kind = config["model"].get("kind", "sgms")
    model = build_model(kind, cfg, task_cfg.vocab_size).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        params, lr=optim["lr"], weight_decay=optim["weight_decay"], betas=(0.9, 0.95)
    )
    data_gen = torch.Generator().manual_seed(seed + 1)

    use_amp = bool(optim.get("bf16", False))
    device_type = "cuda" if str(device).startswith("cuda") else "cpu"
    is_sgms = hasattr(model, "blocks") and kind in ("sgms", "B4", "B5")
    history = []
    prev_indices = None
    t0 = time.time()
    for step in range(steps):
        lr = _lr_at(step, steps, optim["lr"], optim["warmup_frac"])
        for g in opt.param_groups:
            g["lr"] = lr

        ids, labels = make_mqar_batch(task_cfg, optim["batch_size"], data_gen, device)
        with torch.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=use_amp):
            out = model(ids)
            logits = out["logits"]
            task_loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.shape[-1]),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
            if is_sgms:
                aux, parts = sgms_auxiliary_loss(out["routings"], cfg.lambda_bal, cfg.lambda_z)
                loss = task_loss + aux
                if cfg.use_surprise_predictor:
                    loss = loss + cfg.surprise_pred_loss_weight * out["pred_loss"]
                bal, z = parts["bal"], parts["z"]
            else:
                loss = task_loss
                bal = z = 0.0
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, optim["grad_clip"])
        opt.step()
        if is_sgms and cfg.use_surprise_predictor:
            for block in model.blocks:
                if block.surprise_predictor is not None:
                    # EMA baseline lags the just-stepped online weights.
                    block.surprise_predictor.update_ema()

        record = {
            "step": step,
            "task_loss": task_loss.detach(),
            "bal": bal,
            "z": z,
            "lr": lr,
        }
        if (step + 1) % eval_every == 0 or step == steps - 1:
            if is_sgms:
                eval_acc, routings = evaluate(
                    model,
                    task_cfg,
                    optim["batch_size"],
                    seed=999,
                    device=device,
                    return_routings=True,
                )
                record["accuracy"] = eval_acc
                if routings is not None:
                    stats, prev_indices = _routing_log(routings, prev_indices)
                    record.update(stats)
            else:
                # baselines carry no router: keep the log schema consistent
                record["accuracy"] = evaluate(
                    model, task_cfg, optim["batch_size"], seed=999, device=device
                )
                record["layers"] = []
                record["min_utilization"] = None
        history.append(record)

    loss_tensors = [
        rec["task_loss"] for rec in history if isinstance(rec["task_loss"], torch.Tensor)
    ]
    if loss_tensors:
        loss_floats = torch.stack(loss_tensors).cpu().tolist()
        for idx, rec in enumerate(history):
            rec["task_loss"] = loss_floats[idx]
            if isinstance(rec["bal"], torch.Tensor):
                rec["bal"] = float(rec["bal"])
            if isinstance(rec["z"], torch.Tensor):
                rec["z"] = float(rec["z"])

    summary = {
        "seed": seed,
        "kind": kind,
        "history": history,
        "final": history[-1],
        "param_report": model.param_report() if hasattr(model, "param_report") else {},
        "wall_time_s": round(time.time() - t0, 2),
    }
    # Context generalization (spike gate §6.4: recall @ 4k). Evaluated at the
    # same num_pairs with longer contexts than training.
    accuracy_by_context = {}
    for ctx in config.get("eval_contexts", []):
        ctx_cfg = MQARConfig(
            vocab_size=task_cfg.vocab_size, num_pairs=task_cfg.num_pairs, seq_len=ctx
        )
        accuracy_by_context[str(ctx)] = evaluate(
            model, ctx_cfg, optim["batch_size"], seed=999, device=device
        )
    summary["accuracy_by_context"] = accuracy_by_context
    # Checkpoint for the analysis suite (§7) and later fine-tuning.
    ckpt_dir = Path(config.get("log_dir", "output/sgms")) / config.get("experiment", "run")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"seed{seed}.pt"
    torch.save({"model_state": model.state_dict(), "config": config}, ckpt_path)
    summary["checkpoint"] = str(ckpt_path)
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description="SGMS spike trainer (MQAR)")
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=None, help="override; default: config seeds")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)

    with open(args.config) as f:
        config = yaml.safe_load(f)

    seeds = [args.seed] if args.seed is not None else config.get("seeds", [0])
    log_dir = Path(config.get("log_dir", "output/sgms")) / config.get("experiment", "run")
    log_dir.mkdir(parents=True, exist_ok=True)

    finals = []
    for seed in seeds:
        summary = train_one(config, seed, device=args.device)
        out_file = log_dir / f"seed{seed}.json"
        out_file.write_text(json.dumps(summary, indent=2))
        acc = summary["final"].get("accuracy", float("nan"))
        min_util = summary["final"].get("min_utilization")
        min_util_s = f"{min_util:.3f}" if min_util is not None else "-"
        print(
            f"[{config.get('experiment')}] seed={seed} acc={acc:.4f} "
            f"task_loss={summary['final']['task_loss']:.4f} min_util={min_util_s} "
            f"params={summary['param_report'].get('total', 0):,} → {out_file}"
        )
        finals.append(acc)

    if len(finals) > 1:
        t = torch.tensor(finals)
        print(f"mean ± std accuracy over {len(finals)} seeds: {t.mean():.4f} ± {t.std():.4f}")


if __name__ == "__main__":
    main()
