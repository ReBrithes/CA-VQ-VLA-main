import os
import sys

sys.path.append(os.path.abspath("."))
import argparse
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import DataLoader

from prismatic.action_vqvae.dynamics_consistency import ForwardDynamicsMLP, load_forward_dynamics_checkpoint
from prismatic.vla.datasets import RLDSActionBatchTransform, VqVAERLDSDataset


def get_args():
    parser = argparse.ArgumentParser("Evaluate a forward dynamics model against an identity baseline.")
    parser.add_argument("--data_root_dir", required=True)
    parser.add_argument("--train_dataset_name", default="libero_90_no_noops")
    parser.add_argument("--dynamics_model_path", required=True)
    parser.add_argument("--batch_size", default=1024, type=int)
    parser.add_argument("--eval_steps", default=200, type=int)
    parser.add_argument("--shuffle_buffer_size", default=200000, type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--eval_on_train_split",
        action="store_true",
        default=True,
        help=(
            "Evaluate on the RLDS train split. LIBERO-90 no-noops is usually materialized with a train split only, "
            "so this is the default for robust pipeline checks."
        ),
    )
    parser.add_argument(
        "--eval_on_validation_split",
        action="store_false",
        dest="eval_on_train_split",
        help="Use the validation/test split if the dataset provides one.",
    )
    parser.add_argument("--state_dim", default=9, type=int)
    parser.add_argument("--action_dim", default=7, type=int)
    parser.add_argument("--action_chunk_size", default=5, type=int)
    parser.add_argument("--hidden_dim", default=256, type=int)
    parser.add_argument("--num_layers", default=3, type=int)
    parser.add_argument("--dynamics_target_offset", default=-1, type=int)
    parser.add_argument(
        "--state_loss_mask",
        default="",
        help="Optional comma-separated proprio mask, e.g. 1,1,1,1,1,1,0,1,1 for LIBERO-90.",
    )
    parser.add_argument("--predict_delta", action="store_true", default=True)
    parser.add_argument("--no_predict_delta", action="store_false", dest="predict_delta")
    return parser.parse_args()


def prepare_state(state: torch.Tensor) -> torch.Tensor:
    if state.ndim == 3:
        state = state[:, -1, :]
    elif state.ndim == 1:
        state = state.unsqueeze(0)
    return state.float()


def parse_state_loss_mask(mask: str, state_dim: int, device: torch.device) -> Optional[torch.Tensor]:
    if mask is None or mask == "":
        return None
    values = [float(value.strip()) for value in mask.replace(";", ",").split(",") if value.strip()]
    if len(values) != int(state_dim):
        raise ValueError(f"Expected state_loss_mask with {state_dim} values, got {len(values)}.")
    return torch.tensor(values, dtype=torch.float32, device=device)


def masked_state_mse(prediction: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor] = None):
    error = (prediction.float() - target.float()).pow(2)
    if mask is None:
        return error.mean()
    loss_mask = mask.to(device=error.device, dtype=error.dtype)
    while loss_mask.ndim < error.ndim:
        loss_mask = loss_mask.unsqueeze(0)
    return (error * loss_mask).sum() / (loss_mask.sum().clamp_min(1.0) * error.shape[0])


def next_batch(dataloader, iterator):
    try:
        return next(iterator), iterator
    except StopIteration:
        iterator = iter(dataloader)
        try:
            return next(iterator), iterator
        except StopIteration:
            return None, iterator


def main(args):
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    state_loss_mask = parse_state_loss_mask(args.state_loss_mask, args.state_dim, device)

    batch_transform = RLDSActionBatchTransform(include_proprio=True, include_dynamics_targets=True)
    dataset = VqVAERLDSDataset(
        args.data_root_dir,
        args.train_dataset_name,
        batch_transform,
        window_size=args.action_chunk_size,
        shuffle_buffer_size=args.shuffle_buffer_size,
        train=args.eval_on_train_split,
        only_action=False,
        load_proprio=True,
        include_future_proprio=True,
        future_proprio_offset=args.dynamics_target_offset,
        sample_ratio=1,
    )
    dataloader = DataLoader(dataset, batch_size=args.batch_size, num_workers=0, pin_memory=True)

    model = ForwardDynamicsMLP(
        state_dim=args.state_dim,
        action_dim=args.action_dim,
        action_chunk_size=args.action_chunk_size,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        predict_delta=args.predict_delta,
    ).to(device)
    load_result = load_forward_dynamics_checkpoint(model, args.dynamics_model_path)
    model.eval()

    model_loss_sum = 0.0
    identity_loss_sum = 0.0
    count = 0
    iterator = iter(dataloader)
    with torch.no_grad():
        for _ in range(args.eval_steps):
            batch, iterator = next_batch(dataloader, iterator)
            if batch is None:
                break
            state = batch["state_condition"].to(device, non_blocking=True).float()
            actions = batch["actions"].to(device, non_blocking=True).float()
            target = prepare_state(batch["target_state_condition"].to(device, non_blocking=True))
            current = prepare_state(state)
            pred = model(state, actions)

            model_loss = masked_state_mse(pred, target, state_loss_mask)
            identity_loss = masked_state_mse(current, target, state_loss_mask)
            batch_size = target.shape[0]
            model_loss_sum += model_loss.item() * batch_size
            identity_loss_sum += identity_loss.item() * batch_size
            count += batch_size

    if count == 0:
        split_name = "train" if args.eval_on_train_split else "validation/test"
        raise RuntimeError(
            f"No dynamics evaluation examples were produced from the {split_name} split of "
            f"{args.train_dataset_name}. Try --eval_on_train_split or check the dataset path."
        )

    model_mse = model_loss_sum / max(count, 1)
    identity_mse = identity_loss_sum / max(count, 1)
    improvement = 1.0 - model_mse / max(identity_mse, 1e-12)

    print(f"checkpoint: {Path(args.dynamics_model_path)}")
    print(f"load_result: {load_result}")
    if state_loss_mask is not None:
        print(f"state_loss_mask: {state_loss_mask.tolist()}")
    print(f"examples: {count}")
    print(f"model_mse: {model_mse:.8f}")
    print(f"identity_mse: {identity_mse:.8f}")
    print(f"relative_improvement_vs_identity: {improvement * 100:.2f}%")


if __name__ == "__main__":
    main(get_args())
