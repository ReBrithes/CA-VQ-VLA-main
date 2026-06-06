import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from prismatic.action_vqvae import ActionVQVAELossWrapper
from prismatic.vla.datasets import RLDSActionBatchTransform, VqVAERLDSDataset

DATA_ROOT = "/home/fh/datasets/libero_90_rlds"
DATASET = "libero_90_no_noops"
CONFIG_DIR = "train_vae/scripts/action_vqvae_config"
E2_CKPT = "/home/fh/VQ-VLA-main/outputs/libero_90_no_noops/vq_scratch_libero90_20260412_133251/checkpoint-400000.pth"
E3_CKPT = "/home/fh/VQ-VLA-main/outputs/libero_90_no_noops/e3_statecond_libero90_20260507_122225/checkpoint-400000.pth"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

if dist.is_available() and not dist.is_initialized():
    dist.init_process_group("gloo", init_method="tcp://127.0.0.1:29679", rank=0, world_size=1)

def load(ckpt, statecond):
    m = ActionVQVAELossWrapper(CONFIG_DIR, checkpoint_path=ckpt, use_action_type_pe=True, use_time_pe=True, use_state_condition=statecond, state_condition_dim=9, freeze=True, is_eval=True)
    return m.to(DEVICE).eval()

def codes(model, actions, state=None):
    actions=actions.to(DEVICE,dtype=torch.bfloat16)
    if state is not None: state=state.to(DEVICE,dtype=torch.bfloat16)
    with torch.no_grad(), torch.cuda.amp.autocast(enabled=DEVICE=='cuda', dtype=torch.bfloat16):
        lat=model.vqvae.encode(actions,state_condition=state).latents
        q,c,_=model.vqvae.vq_layer(lat.view(lat.size(0),-1,lat.size(1)))
    return c.detach().cpu().view(c.shape[0], -1)

def stats(name, arr):
    print(f"\n== {name} == shape={arr.shape}")
    for g in range(arr.shape[1]):
        vals,cnts=np.unique(arr[:,g],return_counts=True)
        p=cnts/cnts.sum()
        ent=float(-(p*np.log2(p+1e-12)).sum())
        perplex=2**ent
        top=sorted(zip(cnts.tolist(), vals.tolist()), reverse=True)[:10]
        print(f"g{g}: unique={len(vals)} entropy={ent:.3f} perplex={perplex:.1f} top={top}")
    # adjacent code repeat and transition entropy roughness
    for g in range(arr.shape[1]):
        repeat=float((arr[1:,g]==arr[:-1,g]).mean())
        print(f"g{g}: adjacent_repeat={repeat:.4f}")
    # chunk duplicate rate
    chunks=[tuple(x.tolist()) for x in arr]
    uniq=len(set(chunks))
    print(f"chunk_unique={uniq}/{len(chunks)} duplicate_rate={1-uniq/len(chunks):.4f}")

def main():
    e2=load(E2_CKPT,False); e3=load(E3_CKPT,True)
    ds=VqVAERLDSDataset(DATA_ROOT, DATASET, RLDSActionBatchTransform(include_proprio=True), window_size=5, shuffle_buffer_size=20000, only_action=False, load_proprio=True)
    dl=DataLoader(ds,batch_size=128,num_workers=0)
    e2_all=[]; e3_all=[]; n=0
    for i,b in enumerate(dl):
        e2_all.append(codes(e2,b['actions'],None))
        e3_all.append(codes(e3,b['actions'],b['state_condition']))
        n += b['actions'].shape[0]
        print('batch',i+1,'N',n)
        if n>=4096: break
    e2a=torch.cat(e2_all,0).numpy(); e3a=torch.cat(e3_all,0).numpy()
    stats('E2',e2a); stats('E3',e3a)
    print('\n== E2/E3 relation ==')
    print('token_match', float((e2a==e3a).mean()), 'chunk_match', float((e2a==e3a).all(axis=1).mean()))
    # code correlations via normalized mutual info-ish per group
    for g in range(e2a.shape[1]):
        pairs=list(zip(e2a[:,g].tolist(), e3a[:,g].tolist()))
        print(f'g{g}: pair_unique={len(set(pairs))}')
    print('DONE')
if __name__=='__main__': main()
