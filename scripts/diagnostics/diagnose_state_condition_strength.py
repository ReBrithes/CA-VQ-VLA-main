import torch
import torch.distributed as dist
import numpy as np
from torch.utils.data import DataLoader
from prismatic.action_vqvae import ActionVQVAELossWrapper
from prismatic.vla.datasets import RLDSActionBatchTransform, VqVAERLDSDataset

DATA_ROOT='/home/fh/datasets/libero_90_rlds'; DATASET='libero_90_no_noops'; CONFIG='train_vae/scripts/action_vqvae_config'
CKPT='/home/fh/VQ-VLA-main/outputs/libero_90_no_noops/e3_statecond_libero90_20260507_122225/checkpoint-400000.pth'
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
if dist.is_available() and not dist.is_initialized(): dist.init_process_group('gloo', init_method='tcp://127.0.0.1:29681', rank=0, world_size=1)
model=ActionVQVAELossWrapper(CONFIG, checkpoint_path=CKPT, use_action_type_pe=True, use_time_pe=True, use_state_condition=True, state_condition_dim=9, freeze=True, is_eval=True).to(DEVICE).eval()
ds=VqVAERLDSDataset(DATA_ROOT, DATASET, RLDSActionBatchTransform(include_proprio=True), window_size=5, shuffle_buffer_size=4096, only_action=False, load_proprio=True)
dl=DataLoader(ds,batch_size=64,num_workers=0)
h_norm=[]; c_norm=[]; ratio=[]; delta=[]
for i,b in enumerate(dl):
    if i>=8: break
    act=b['actions'].to(DEVICE,dtype=torch.bfloat16)
    st=b['state_condition'].to(DEVICE,dtype=torch.bfloat16)
    with torch.no_grad(), torch.cuda.amp.autocast(enabled=DEVICE=='cuda', dtype=torch.bfloat16):
        x=model.vqvae.preprocess(act)
        h=model.vqvae.encoder(x).reshape(x.shape[0], -1)
        c=model.vqvae._prepare_state_condition(st, h.dtype)
        h0=h
        h1=h+c
        h_norm.append(h0.float().norm(dim=1).cpu())
        c_norm.append(c.float().norm(dim=1).cpu())
        ratio.append((c.float().norm(dim=1)/(h0.float().norm(dim=1)+1e-8)).cpu())
        delta.append((h1.float()-h0.float()).norm(dim=1).cpu())
print('N', sum(len(x) for x in h_norm))
for name,xs in [('h_norm',h_norm),('cond_norm',c_norm),('cond_over_h',ratio),('delta_norm',delta)]:
    x=torch.cat(xs)
    print(name, 'mean', float(x.mean()), 'median', float(x.median()), 'p90', float(x.quantile(0.9)), 'min', float(x.min()), 'max', float(x.max()))
print('state_proj_weight_norm', float(model.vqvae.state_condition_proj[1].weight.float().norm().cpu()))
print('state_proj_bias_norm', float(model.vqvae.state_condition_proj[1].bias.float().norm().cpu()))
