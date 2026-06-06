import os
import sys

sys.path.append(os.path.abspath("."))
import argparse
import datetime
import random
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from prismatic.action_vqvae.dynamics_consistency import ForwardDynamicsMLP
from prismatic.vla.datasets import RLDSActionBatchTransform, VqVAERLDSDataset


def get_args():
    parser = argparse.ArgumentParser("Train a forward dynamics model for tokenizer consistency.")
    parser.add_argument("--data_root_dir", required=True, help="path where datasets are placed")
    parser.add_argument("--train_dataset_name", default="libero_90_no_noops", help="dataset name")
    parser.add_argument("--output_dir", default="outputs", help="base output directory")
    parser.add_argument("--run_name", default=None, help="run directory name")
    parser.add_argument("--batch_size", default=1024, type=int)
    parser.add_argument("--total_steps", default=50000, type=int)
    parser.add_argument("--lr", default=1e-3, type=float)
    parser.add_argument("--weight_decay", default=1e-4, type=float)
    parser.add_argument("--grad_clip", default=1.0, type=float)
    parser.add_argument("--print_freq", default=100, type=int)
    parser.add_argument("--save_freq", default=5000, type=int)
    parser.add_argument("--shuffle_buffer_size", default=200000, type=int)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--state_dim", default=9, type=int)
    parser.add_argument("--action_dim", default=7, type=int)
    parser.add_argument("--action_chunk_size", default=5, type=int)
    parser.add_argument("--hidden_dim", default=256, type=int)
    parser.add_argument("--num_layers", default=3, type=int)
    parser.add_argument("--dynamics_target_offset", default=-1, type=int)
    parser.add_argument(
        "--state_loss_mask",
        default="",
        help=(
            "Optional comma-separated mask over proprio dimensions for dynamics MSE. "
            "For LIBERO-90 state [eef6, pad1, gripper2], use 1,1,1,1,1,1,0,1,1."
        ),
    )
    parser.add_argument("--predict_delta", action="store_true", default=True)
    parser.add_argument("--no_predict_delta", action="store_false", dest="predict_delta")
    return parser.parse_args()


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def prepare_target(target_state: torch.Tensor) -> torch.Tensor:
    if target_state.ndim == 3:
        target_state = target_state[:, -1, :]
    elif target_state.ndim == 1:
        target_state = target_state.unsqueeze(0)
    return target_state.float()


def parse_state_loss_mask(mask: str, state_dim: int, device: torch.device):
    if mask is None or mask == "":
        return None
    values = [float(value.strip()) for value in mask.replace(";", ",").split(",") if value.strip()]
    if len(values) != int(state_dim):
        raise ValueError(f"Expected state_loss_mask with {state_dim} values, got {len(values)}.")
    return torch.tensor(values, dtype=torch.float32, device=device)


def masked_state_mse(prediction: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor] = None):
    error = (prediction.float() - target.float()).pow(2)
    if mask is None:
        return F.mse_loss(prediction.float(), target.float())
    loss_mask = mask.to(device=error.device, dtype=error.dtype)
    while loss_mask.ndim < error.ndim:
        loss_mask = loss_mask.unsqueeze(0)
    return (error * loss_mask).sum() / (loss_mask.sum().clamp_min(1.0) * error.shape[0])


def save_checkpoint(model, optimizer, args, output_dir: Path, step: int, final: bool = False):
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = "dynamics-checkpoint.pth" if final else f"dynamics-checkpoint-{step}.pth"
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": step,
            "args": vars(args),
        },
        output_dir / filename,
    )


def next_batch(dataloader, iterator):
    try:
        return next(iterator), iterator
    except StopIteration:
        iterator = iter(dataloader)
        return next(iterator), iterator


def main(args):
    seed_everything(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")

    if args.run_name is None:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        args.run_name = f"e5_forward_dynamics_{args.train_dataset_name}_{timestamp}"
    output_dir = Path(args.output_dir) / args.train_dataset_name / args.run_name

    batch_transform = RLDSActionBatchTransform(include_proprio=True, include_dynamics_targets=True)
    training_dataset = VqVAERLDSDataset(
        args.data_root_dir,
        args.train_dataset_name,
        batch_transform,
        window_size=args.action_chunk_size,
        shuffle_buffer_size=args.shuffle_buffer_size,
        only_action=False,
        load_proprio=True,
        include_future_proprio=True,
        future_proprio_offset=args.dynamics_target_offset,
        sample_ratio=1,
    )
    train_dataloader = DataLoader(
        training_dataset,
        batch_size=args.batch_size,
        sampler=None,
        num_workers=0,
        pin_memory=True,
    )

    model = ForwardDynamicsMLP(
        state_dim=args.state_dim,
        action_dim=args.action_dim,
        action_chunk_size=args.action_chunk_size,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        predict_delta=args.predict_delta,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    state_loss_mask = parse_state_loss_mask(args.state_loss_mask, args.state_dim, device)

    print(f"Training forward dynamics model on {args.train_dataset_name}")
    print(f"Output directory: {output_dir}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.3f} M")
    if state_loss_mask is not None:
        print(f"Using state loss mask: {state_loss_mask.tolist()}")

    data_iter = iter(train_dataloader)
    running_loss = 0.0
    running_identity_loss = 0.0
    running_count = 0
    start_time = time.time()
    model.train()
    for step in range(1, args.total_steps + 1):
        batch, data_iter = next_batch(train_dataloader, data_iter)
        state = batch["state_condition"].to(device, non_blocking=True).float()
        actions = batch["actions"].to(device, non_blocking=True).float()
        target = prepare_target(batch["target_state_condition"].to(device, non_blocking=True))

        pred = model(state, actions)
        loss = masked_state_mse(pred, target, state_loss_mask)
        identity_loss = masked_state_mse(prepare_target(state), target, state_loss_mask)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if args.grad_clip is not None and args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        running_loss += loss.item()
        running_identity_loss += identity_loss.item()
        running_count += 1
        if step % args.print_freq == 0 or step == 1:
            avg_loss = running_loss / max(running_count, 1)
            avg_identity_loss = running_identity_loss / max(running_count, 1)
            running_loss = 0.0
            running_identity_loss = 0.0
            running_count = 0
            print(f"step {step:07d} | dynamics_mse {avg_loss:.6f} | identity_mse {avg_identity_loss:.6f}")

        if args.save_freq > 0 and step % args.save_freq == 0:
            save_checkpoint(model, optimizer, args, output_dir, step)

    save_checkpoint(model, optimizer, args, output_dir, args.total_steps, final=True)
    total_time = time.time() - start_time
    print(f"Training time {str(datetime.timedelta(seconds=int(total_time)))}")
    print(f"Final checkpoint: {output_dir / 'dynamics-checkpoint.pth'}")


if __name__ == "__main__":
    main(get_args())
