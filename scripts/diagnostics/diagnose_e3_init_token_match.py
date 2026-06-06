import os
import sys
from pathlib import Path
sys.path.append(os.path.abspath('.'))

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from prismatic.action_vqvae import ActionVQVAELossWrapper
from prismatic.vla.datasets import RLDSActionBatchTransform, VqVAERLDSDataset

DATA_ROOT = '/home/fh/datasets/libero_90_rlds'
DATASET = 'libero_90_no_noops'
CONFIG = 'train_vae/scripts/action_vqvae_config'
E2_CKPT = '/home/fh/VQ-VLA-main/outputs/libero_90_no_noops/vq_scratch_libero90_20260412_133251/checkpoint-400000.pth'
N = int(os.environ.get('N_SAMPLES', '512'))
BATCH = int(os.environ.get('BATCH_SIZE', '32'))

def get_batch():
    transform = RLDSActionBatchTransform(include_proprio=True)
    ds = VqVAERLDSDataset(
        DATA_ROOT,
        DATASET,
        transform,
        window_size=5,
        shuffle_buffer_size=10000,
        only_action=False,
        load_proprio=True,
        sample_ratio=1,
    )
    loader = DataLoader(ds, batch_size=BATCH, sampler=None, num_workers=0)
    acts, props = [], []
    seen = 0
    for batch in loader:
        act = batch['actions'] if isinstance(batch, dict) else batch[0]
        proprio = batch.get('state_condition', None) if isinstance(batch, dict) else None
        if proprio is None and isinstance(batch, dict):
            proprio = batch.get('proprio', None)
        if proprio is None and isinstance(batch, dict):
            proprio = batch.get('state', None)
        if proprio is None:
            raise RuntimeError(f'Cannot find proprio/state in batch keys: {list(batch.keys()) if isinstance(batch, dict) else type(batch)}')
        acts.append(act)
        props.append(proprio)
        seen += act.shape[0]
        if seen >= N:
            break
    return torch.cat(acts, 0)[:N], torch.cat(props, 0)[:N]

def build_e2(device):
    model = ActionVQVAELossWrapper(
        CONFIG,
        use_action_type_pe=True,
        use_time_pe=True,
        checkpoint_path=E2_CKPT,
        is_eval=True,
    ).to(device)
    model.eval()
    return model

def build_e3_init(device):
    model = ActionVQVAELossWrapper(
        CONFIG,
        use_action_type_pe=True,
        use_time_pe=True,
        use_state_condition=True,
        state_condition_dim=9,
        init_from_checkpoint_path=E2_CKPT,
        zero_init_state_condition=True,
        is_eval=True,
    ).to(device)
    model.eval()
    return model

@torch.no_grad()
def codes(model, actions, proprio=None, device='cuda'):
    out = []
    for i in range(0, actions.shape[0], BATCH):
        a = actions[i:i+BATCH].to(device)
        p = None if proprio is None else proprio[i:i+BATCH].to(device)
        if p is None:
            c = model.get_code(a)
        else:
            c = model.get_code(a, state_condition=p)
        out.append(c.cpu())
    return torch.cat(out, 0)

def summarize(name, c1, c2):
    token_match = (c1 == c2).float().mean().item()
    chunk_match = (c1 == c2).all(dim=1).float().mean().item()
    group_match = (c1 == c2).float().mean(dim=0).tolist()
    print(f'{name}: token_match={token_match:.6f} chunk_match={chunk_match:.6f} group_match={[round(x,6) for x in group_match]}')


def main():
    if not dist.is_available() or not dist.is_initialized():
        init_file = '/tmp/vqvla_diag_dist_init'
        Path(init_file).unlink(missing_ok=True)
        dist.init_process_group(backend='gloo', init_method=f'file://{init_file}', rank=0, world_size=1)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    actions, proprio = get_batch()
    print(f'batch actions={tuple(actions.shape)} proprio={tuple(proprio.shape)} device={device}')
    e2 = build_e2(device)
    e3 = build_e3_init(device)
    c_e2 = codes(e2, actions, None, device)
    c_e3_correct = codes(e3, actions, proprio, device)
    c_e3_zero = codes(e3, actions, torch.zeros_like(proprio), device)
    c_e3_wrong = codes(e3, actions, proprio.flip(0), device)
    summarize('E2 vs E3-init correct-state', c_e2, c_e3_correct)
    summarize('E2 vs E3-init zero-state', c_e2, c_e3_zero)
    summarize('E3-init correct vs zero-state', c_e3_correct, c_e3_zero)
    summarize('E3-init correct vs wrong-state', c_e3_correct, c_e3_wrong)

if __name__ == '__main__':
    main()
