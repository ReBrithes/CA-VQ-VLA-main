import argparse
import os
import sys
from pathlib import Path

sys.path.append(os.path.abspath('.'))

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from prismatic.action_vqvae import ActionVQVAELossWrapper
from prismatic.vla.datasets import RLDSActionBatchTransform, VqVAERLDSDataset


def init_dist_once():
    if dist.is_available() and not dist.is_initialized():
        init_file = '/tmp/vqvla_diag_statecond_init'
        Path(init_file).unlink(missing_ok=True)
        dist.init_process_group(backend='gloo', init_method=f'file://{init_file}', rank=0, world_size=1)


def get_batch(args):
    transform = RLDSActionBatchTransform(include_proprio=True)
    ds = VqVAERLDSDataset(
        args.data_root_dir,
        args.dataset_name,
        transform,
        window_size=5,
        shuffle_buffer_size=args.shuffle_buffer_size,
        only_action=False,
        load_proprio=True,
        sample_ratio=1,
    )
    loader = DataLoader(ds, batch_size=args.batch_size, sampler=None, num_workers=0)
    actions, states = [], []
    seen = 0
    for batch in loader:
        actions.append(batch['actions'])
        states.append(batch['state_condition'])
        seen += batch['actions'].shape[0]
        if seen >= args.num_samples:
            break
    return torch.cat(actions, 0)[: args.num_samples], torch.cat(states, 0)[: args.num_samples]


def build_e2(args, device):
    model = ActionVQVAELossWrapper(
        args.vqvae_config_path,
        use_action_type_pe=True,
        use_time_pe=True,
        checkpoint_path=args.e2_checkpoint,
        is_eval=True,
    ).to(device)
    model.eval()
    return model


def build_e3(args, device):
    model = ActionVQVAELossWrapper(
        args.vqvae_config_path,
        use_action_type_pe=True,
        use_time_pe=True,
        use_state_condition=True,
        state_condition_dim=args.state_condition_dim,
        checkpoint_path=args.e3_checkpoint,
        zero_anchor_state_condition=args.zero_anchor_state_condition,
        is_eval=True,
    ).to(device)
    model.eval()
    return model


@torch.no_grad()
def get_codes(model, actions, states=None, device='cuda', batch_size=64):
    chunks = []
    for i in range(0, actions.shape[0], batch_size):
        a = actions[i : i + batch_size].to(device)
        if states is None:
            c = model.get_code(a)
        else:
            s = states[i : i + batch_size].to(device)
            c = model.get_code(a, state_condition=s)
        chunks.append(c.cpu())
    return torch.cat(chunks, 0)


@torch.no_grad()
def recon_stats(model, actions, states=None, device='cuda', batch_size=64):
    mses, maes = [], []
    for i in range(0, actions.shape[0], batch_size):
        a = actions[i : i + batch_size].to(device)
        s = None if states is None else states[i : i + batch_size].to(device)
        latents = model.vqvae.encode(a, state_condition=s).latents
        flat = latents.view(latents.size(0), -1, latents.size(1))
        quantized, _, _ = model.vqvae.vq_layer(flat)
        dec = model.vqvae.decode(quantized.view(latents.size(0), -1))
        mses.append(((dec - a) ** 2).mean(dim=(1, 2)).cpu())
        maes.append((dec - a).abs().mean(dim=(1, 2)).cpu())
    mse = torch.cat(mses)
    mae = torch.cat(maes)
    return {
        'mse_mean': mse.mean().item(),
        'mse_median': mse.median().item(),
        'mae_mean': mae.mean().item(),
        'mae_median': mae.median().item(),
    }


@torch.no_grad()
def condition_strength(model, actions, states, device='cuda', batch_size=64):
    ratios, h_norms, c_norms = [], [], []
    for i in range(0, actions.shape[0], batch_size):
        a = actions[i : i + batch_size].to(device)
        s = states[i : i + batch_size].to(device)
        x = model.vqvae.preprocess(a)
        h = model.vqvae.encoder(x).reshape(a.shape[0], -1)
        cond = model.vqvae._prepare_state_condition(s, h.dtype)
        h_norm = h.float().norm(dim=1)
        c_norm = cond.float().norm(dim=1)
        ratios.append((c_norm / h_norm.clamp_min(1e-8)).cpu())
        h_norms.append(h_norm.cpu())
        c_norms.append(c_norm.cpu())
    ratios = torch.cat(ratios)
    h_norms = torch.cat(h_norms)
    c_norms = torch.cat(c_norms)
    return {
        'h_norm_mean': h_norms.mean().item(),
        'cond_norm_mean': c_norms.mean().item(),
        'cond_over_h_mean': ratios.mean().item(),
        'cond_over_h_p90': ratios.quantile(0.9).item(),
    }


def match_stats(name, left, right):
    token = (left == right).float().mean().item()
    chunk = (left == right).all(dim=1).float().mean().item()
    group = (left == right).float().mean(dim=0).tolist()
    print(f'{name}: token_match={token:.6f} chunk_match={chunk:.6f} group_match={[round(x,6) for x in group]}')


def print_stats(name, stats):
    items = ' '.join(f'{k}={v:.8f}' for k, v in stats.items())
    print(f'{name}: {items}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root_dir', default='/home/fh/datasets/libero_90_rlds')
    parser.add_argument('--dataset_name', default='libero_90_no_noops')
    parser.add_argument('--vqvae_config_path', default='train_vae/scripts/action_vqvae_config')
    parser.add_argument('--e2_checkpoint', default='/home/fh/VQ-VLA-main/outputs/libero_90_no_noops/vq_scratch_libero90_20260412_133251/checkpoint-400000.pth')
    parser.add_argument('--e3_checkpoint', required=True)
    parser.add_argument('--state_condition_dim', type=int, default=9)
    parser.add_argument('--zero_anchor_state_condition', action='store_true', default=False)
    parser.add_argument('--num_samples', type=int, default=512)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--shuffle_buffer_size', type=int, default=10000)
    args = parser.parse_args()

    init_dist_once()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    actions, states = get_batch(args)
    print(f'actions={tuple(actions.shape)} states={tuple(states.shape)} device={device}')
    print(f'e2_checkpoint={args.e2_checkpoint}')
    print(f'e3_checkpoint={args.e3_checkpoint}')

    e2 = build_e2(args, device)
    e3 = build_e3(args, device)

    e2_codes = get_codes(e2, actions, None, device, args.batch_size)
    e3_correct = get_codes(e3, actions, states, device, args.batch_size)
    e3_zero = get_codes(e3, actions, torch.zeros_like(states), device, args.batch_size)
    e3_wrong = get_codes(e3, actions, states.flip(0), device, args.batch_size)

    match_stats('E2 vs E3 correct-state', e2_codes, e3_correct)
    match_stats('E2 vs E3 zero-state', e2_codes, e3_zero)
    match_stats('E3 correct vs zero-state', e3_correct, e3_zero)
    match_stats('E3 correct vs wrong-state', e3_correct, e3_wrong)

    print_stats('E2 reconstruction', recon_stats(e2, actions, None, device, args.batch_size))
    print_stats('E3 reconstruction correct-state', recon_stats(e3, actions, states, device, args.batch_size))
    print_stats('E3 reconstruction zero-state', recon_stats(e3, actions, torch.zeros_like(states), device, args.batch_size))
    print_stats('E3 state condition strength', condition_strength(e3, actions, states, device, args.batch_size))


if __name__ == '__main__':
    main()
