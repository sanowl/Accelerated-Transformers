"""
Training script for YuriiFormer.

Follows the paper (Section 5, Appendix A):
  - Mixed Muon+AdamW optimizer
    * Muon: non-embedding 2D+ weight matrices, zero weight decay
    * AdamW: embeddings (incl. weight-tied), normalization, learned scalars
    * AdamW weight decay 0.1 for embeddings, 0 for norm/scalar params
    * Scalar group uses 5x learning-rate multiplier
  - Cosine LR schedule with linear warmup
  - Global gradient-norm clipping at 1.0
  - bfloat16 mixed precision
  - Validation every 100 steps
  - Best-checkpoint and final-checkpoint saving

Usage:
  python train.py --dataset tinystories --update_rule nesterov_lie_trotter
  python train.py --dataset openwebtext --update_rule gd_lie_trotter --n_layer 24 --n_head 16 --n_embd 1024
"""

import argparse
import math
import os
import time

import torch

from yuriiformer.model import GPT, GPTConfig
from yuriiformer.update_rules import UpdateRule
from yuriiformer.data import tokenize_and_save, TokenBlockDataset
from yuriiformer.muon import Muon


# ---- Hyperparameter defaults from Table 1 ----
DEFAULTS = {
    "tinystories": {
        "train_steps": 10_000,
        "warmup_steps": 1_000,
        "muon_lr": 0.02,
        "adamw_lr": 6e-4,
    },
    "openwebtext": {
        "train_steps": 30_000,
        "warmup_steps": 3_000,
        "muon_lr": 0.004,  # for 12L; use 0.006 for 24L
        "adamw_lr": 6e-4,
    },
}

SCALAR_LR_MULTIPLIER = 5.0
GRAD_CLIP = 1.0
BATCH_SIZE = 30
GRAD_ACCUM_STEPS = 16
BLOCK_SIZE = 1024
VAL_INTERVAL = 100
VAL_BATCHES = 160


def get_lr(step: int, warmup_steps: int, max_steps: int, peak_lr: float, min_lr_ratio: float = 0.1) -> float:
    """Cosine schedule with linear warmup."""
    if step < warmup_steps:
        return peak_lr * (step + 1) / warmup_steps
    if step >= max_steps:
        return peak_lr * min_lr_ratio
    progress = (step - warmup_steps) / (max_steps - warmup_steps)
    return peak_lr * (min_lr_ratio + (1 - min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))


def build_optimizer(model: GPT, muon_lr: float, adamw_lr: float):
    """Build the mixed Muon+AdamW optimizer per Appendix A.3.

    Parameter groups:
      1. Muon: 2D+ non-embedding weight matrices, zero weight decay
      2. AdamW embedding: token embeddings (weight-tied), velocity embeddings; wd=0.1
      3. AdamW norm: LayerNorm parameters; wd=0
      4. AdamW scalar: learned update-rule scalars; wd=0, 5x LR multiplier
    """
    muon_params = []
    adamw_embed_params = []
    adamw_norm_params = []
    adamw_scalar_params = []

    # Collect names of embedding parameters for identification
    embed_names = {"wte.weight", "wpe.weight"}
    if hasattr(model, "wte_v"):
        embed_names.add("wte_v.weight")
        embed_names.add("wpe_v.weight")

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        # Learned scalar parameters (from update rule blocks)
        if ".mu" in name or ".beta" in name or ".gamma" in name:
            if name.endswith(".param"):
                adamw_scalar_params.append(param)
                continue

        # Embedding parameters
        if name in embed_names:
            adamw_embed_params.append(param)
            continue

        # LayerNorm parameters
        if "ln" in name and name.endswith(".weight"):
            adamw_norm_params.append(param)
            continue

        # Remaining 2D+ parameters -> Muon
        if param.ndim >= 2:
            muon_params.append(param)
        else:
            # Any remaining 1D params (shouldn't happen with bias=False)
            adamw_norm_params.append(param)

    optimizers = []

    # Muon optimizer for weight matrices
    if muon_params:
        muon_opt = Muon(muon_params, lr=muon_lr, momentum=0.95)
        optimizers.append(("muon", muon_opt, muon_params))

    # AdamW for everything else
    adamw_groups = []
    if adamw_embed_params:
        adamw_groups.append({
            "params": adamw_embed_params,
            "lr": adamw_lr,
            "weight_decay": 0.1,
            "group_name": "embed",
        })
    if adamw_norm_params:
        adamw_groups.append({
            "params": adamw_norm_params,
            "lr": adamw_lr,
            "weight_decay": 0.0,
            "group_name": "norm",
        })
    if adamw_scalar_params:
        adamw_groups.append({
            "params": adamw_scalar_params,
            "lr": adamw_lr * SCALAR_LR_MULTIPLIER,
            "weight_decay": 0.0,
            "group_name": "scalar",
        })

    adamw_opt = torch.optim.AdamW(adamw_groups, betas=(0.9, 0.95)) if adamw_groups else None
    if adamw_opt:
        optimizers.append(("adamw", adamw_opt, None))

    return optimizers


def clip_grad_norm(model: GPT, max_norm: float) -> float:
    """Clip gradient norm across all parameters."""
    params = [p for p in model.parameters() if p.grad is not None]
    if not params:
        return 0.0
    total_norm = torch.nn.utils.clip_grad_norm_(params, max_norm)
    return total_norm.item()


@torch.no_grad()
def evaluate(model: GPT, val_data_path: str, device: torch.device, dtype: torch.dtype) -> float:
    """Compute average validation loss over VAL_BATCHES batches."""
    model.eval()
    val_dataset = TokenBlockDataset(val_data_path, BLOCK_SIZE, seed=0, epoch=0)
    total_loss = 0.0
    count = 0

    for i in range(min(VAL_BATCHES, len(val_dataset) // BATCH_SIZE)):
        batch_x = []
        batch_y = []
        for j in range(BATCH_SIZE):
            idx = i * BATCH_SIZE + j
            if idx >= len(val_dataset):
                break
            x, y = val_dataset[idx]
            batch_x.append(x)
            batch_y.append(y)

        if not batch_x:
            break

        x = torch.stack(batch_x).to(device)
        y = torch.stack(batch_y).to(device)

        with torch.autocast(device_type=device.type, dtype=dtype, enabled=(device.type != "cpu")):
            _, loss = model(x, y)

        total_loss += loss.item()
        count += 1

    model.train()
    return total_loss / max(count, 1)


def main():
    parser = argparse.ArgumentParser(description="Train YuriiFormer")
    parser.add_argument("--dataset", type=str, default="tinystories", choices=["tinystories", "openwebtext"])
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--update_rule", type=str, default="nesterov_lie_trotter",
                        choices=[r.value for r in UpdateRule])
    parser.add_argument("--n_layer", type=int, default=12)
    parser.add_argument("--n_head", type=int, default=12)
    parser.add_argument("--n_embd", type=int, default=768)
    parser.add_argument("--train_steps", type=int, default=None)
    parser.add_argument("--warmup_steps", type=int, default=None)
    parser.add_argument("--muon_lr", type=float, default=None)
    parser.add_argument("--adamw_lr", type=float, default=None)
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--grad_accum_steps", type=int, default=GRAD_ACCUM_STEPS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", type=str, default="out")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--compile", action="store_true", help="Use torch.compile")
    parser.add_argument("--tokenize_only", action="store_true", help="Only tokenize data, don't train")
    args = parser.parse_args()

    # Fill defaults from paper's Table 1
    defaults = DEFAULTS[args.dataset]
    if args.train_steps is None:
        args.train_steps = defaults["train_steps"]
    if args.warmup_steps is None:
        args.warmup_steps = defaults["warmup_steps"]
    if args.muon_lr is None:
        args.muon_lr = defaults["muon_lr"]
        if args.dataset == "openwebtext" and args.n_layer == 24:
            args.muon_lr = 0.006
    if args.adamw_lr is None:
        args.adamw_lr = defaults["adamw_lr"]

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    dtype = torch.bfloat16

    # ---- Tokenize data ----
    print(f"Preparing {args.dataset} data...")
    train_path = tokenize_and_save(args.dataset, args.data_dir, "train")
    val_split = "validation" if args.dataset == "tinystories" else "test"
    val_path = tokenize_and_save(args.dataset, args.data_dir, val_split)

    if args.tokenize_only:
        print("Tokenization complete.")
        return

    # ---- Build model ----
    rule = UpdateRule(args.update_rule)
    config = GPTConfig(
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        update_rule=rule,
    )
    model = GPT(config).to(device)

    param_counts = model.count_parameters()
    print(f"Model: {args.n_layer}L/{args.n_head}H/{args.n_embd}d")
    print(f"Update rule: {rule.value}")
    print(f"Non-positional parameters: {param_counts['non_positional']:,}")
    if param_counts["velocity_extra"] > 0:
        print(f"Velocity token embedding (extra): {param_counts['velocity_extra']:,}")
    print(f"Total parameters: {param_counts['total']:,}")

    if args.compile and hasattr(torch, "compile"):
        print("Compiling model with torch.compile...")
        model = torch.compile(model)

    # ---- Build optimizers ----
    optimizers = build_optimizer(model, args.muon_lr, args.adamw_lr)
    print(f"Optimizers: {[name for name, _, _ in optimizers]}")

    # ---- Training loop ----
    os.makedirs(args.out_dir, exist_ok=True)
    tokens_per_step = args.batch_size * args.grad_accum_steps * BLOCK_SIZE
    print(f"Tokens per optimizer step: {tokens_per_step:,}")
    print(f"Training for {args.train_steps} steps ({args.train_steps * tokens_per_step / 1e9:.2f}B tokens)")

    model.train()
    best_val_loss = float("inf")
    step = 0
    epoch = 0

    train_dataset = TokenBlockDataset(str(train_path), BLOCK_SIZE, args.seed, epoch)
    data_idx = 0

    log_file = os.path.join(args.out_dir, "log.txt")
    with open(log_file, "w") as f:
        f.write("step,train_loss,val_loss,lr,grad_norm,time\n")

    t0 = time.time()

    while step < args.train_steps:
        # Zero gradients
        for _, opt, _ in optimizers:
            opt.zero_grad(set_to_none=True)

        # Gradient accumulation
        accum_loss = 0.0
        for micro in range(args.grad_accum_steps):
            # Get batch
            batch_x = []
            batch_y = []
            for _ in range(args.batch_size):
                if data_idx >= len(train_dataset):
                    epoch += 1
                    train_dataset.set_epoch(epoch)
                    data_idx = 0
                x, y = train_dataset[data_idx]
                batch_x.append(x)
                batch_y.append(y)
                data_idx += 1

            x = torch.stack(batch_x).to(device)
            y = torch.stack(batch_y).to(device)

            with torch.autocast(device_type=device.type, dtype=dtype, enabled=(device.type != "cpu")):
                _, loss = model(x, y)
                loss = loss / args.grad_accum_steps

            loss.backward()
            accum_loss += loss.item()

        # Gradient clipping
        grad_norm = clip_grad_norm(model, GRAD_CLIP)

        # Update learning rates
        for name, opt, _ in optimizers:
            if name == "muon":
                lr = get_lr(step, args.warmup_steps, args.train_steps, args.muon_lr)
                for pg in opt.param_groups:
                    pg["lr"] = lr
            else:
                for pg in opt.param_groups:
                    base_lr = args.adamw_lr
                    multiplier = SCALAR_LR_MULTIPLIER if pg.get("group_name") == "scalar" else 1.0
                    pg["lr"] = get_lr(step, args.warmup_steps, args.train_steps, base_lr * multiplier)

        # Optimizer step
        for _, opt, _ in optimizers:
            opt.step()

        step += 1

        # Logging
        if step % 10 == 0 or step == 1:
            current_lr = get_lr(step, args.warmup_steps, args.train_steps, args.muon_lr)
            dt = time.time() - t0
            tps = tokens_per_step * step / dt if dt > 0 else 0
            print(f"step {step:6d} | loss {accum_loss:.4f} | lr {current_lr:.6f} | "
                  f"grad_norm {grad_norm:.4f} | {tps:.0f} tok/s")

        # Validation
        val_loss = None
        if step % VAL_INTERVAL == 0 or step == args.train_steps:
            val_loss = evaluate(model, str(val_path), device, dtype)
            print(f"  >>> val loss: {val_loss:.4f}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                ckpt = {
                    "model": model.state_dict() if not hasattr(model, "_orig_mod") else model._orig_mod.state_dict(),
                    "config": config,
                    "step": step,
                    "val_loss": val_loss,
                }
                torch.save(ckpt, os.path.join(args.out_dir, "best.pt"))
                print(f"  >>> saved best checkpoint (val_loss={val_loss:.4f})")

        # Log to file
        with open(log_file, "a") as f:
            vl = f"{val_loss:.6f}" if val_loss is not None else ""
            current_lr = get_lr(step, args.warmup_steps, args.train_steps, args.muon_lr)
            f.write(f"{step},{accum_loss:.6f},{vl},{current_lr:.8f},{grad_norm:.4f},{time.time()-t0:.1f}\n")

    # Save final checkpoint
    ckpt = {
        "model": model.state_dict() if not hasattr(model, "_orig_mod") else model._orig_mod.state_dict(),
        "config": config,
        "step": step,
        "val_loss": val_loss,
    }
    torch.save(ckpt, os.path.join(args.out_dir, "final.pt"))

    total_time = time.time() - t0
    print(f"\nTraining complete. {step} steps in {total_time:.1f}s")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Final validation loss: {val_loss:.4f}")


if __name__ == "__main__":
    main()
