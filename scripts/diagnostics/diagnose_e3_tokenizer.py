import json
import math
from pathlib import Path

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


def init_dist():
    if not dist.is_available() or dist.is_initialized():
        return
    # VqVAERLDSDataset currently calls dist.get_rank/world_size in __iter__.
    dist.init_process_group("gloo", init_method="tcp://127.0.0.1:29673", rank=0, world_size=1)


def load_model(name, ckpt, statecond=False):
    m = ActionVQVAELossWrapper(
        CONFIG_DIR,
        checkpoint_path=ckpt,
        use_action_type_pe=True,
        use_time_pe=True,
        use_state_condition=statecond,
        state_condition_dim=9,
        freeze=True,
        is_eval=True,
    )
    m.to(DEVICE)
    m.eval()
    print(f"loaded {name}: token_num={m.token_num}, statecond={m.vqvae.state_condition_proj is not None}")
    return m


def get_codes_and_recon(model, actions, state=None):
    actions = actions.to(DEVICE, dtype=torch.bfloat16)
    if state is not None:
        state = state.to(DEVICE, dtype=torch.bfloat16)
    with torch.no_grad(), torch.cuda.amp.autocast(enabled=(DEVICE == "cuda"), dtype=torch.bfloat16):
        latents = model.vqvae.encode(actions, state_condition=state).latents
        flat = latents.view(latents.size(0), -1, latents.size(1))
        quant, codes, vq_loss = model.vqvae.vq_layer(flat)
        dec = model.vqvae.decode(quant.view(latents.size(0), -1))
        mse = ((actions.float() - dec.float()) ** 2).mean(dim=(1, 2))
        mae = (actions.float() - dec.float()).abs().mean(dim=(1, 2))
    return codes.detach().cpu(), dec.detach().float().cpu(), mse.detach().cpu(), mae.detach().cpu()


def summarize_codes(prefix, codes):
    # codes: [N, 4]
    arr = codes.numpy()
    print(f"{prefix}_shape={arr.shape}")
    for g in range(arr.shape[1]):
        vals, cnts = np.unique(arr[:, g], return_counts=True)
        top = sorted(zip(cnts.tolist(), vals.tolist()), reverse=True)[:8]
        entropy = 0.0
        probs = cnts / cnts.sum()
        entropy = float(-(probs * np.log2(probs + 1e-12)).sum())
        print(f"{prefix}_group{g}: unique={len(vals)} entropy={entropy:.3f} top_count_code={top}")


def main():
    init_dist()
    torch.manual_seed(0)
    np.random.seed(0)

    e2 = load_model("E2", E2_CKPT, statecond=False)
    e3 = load_model("E3", E3_CKPT, statecond=True)

    ds = VqVAERLDSDataset(
        DATA_ROOT,
        DATASET,
        RLDSActionBatchTransform(include_proprio=True),
        window_size=5,
        shuffle_buffer_size=4096,
        only_action=False,
        load_proprio=True,
        sample_ratio=1.0,
    )
    dl = DataLoader(ds, batch_size=32, num_workers=0)

    max_batches = 8
    e2_mse=[]; e2_mae=[]; e3_mse=[]; e3_mae=[]; e3_wrong_mse=[]; e3_wrong_mae=[]; e3_zero_mse=[]; e3_zero_mae=[]
    e2_codes=[]; e3_codes=[]; e3_wrong_codes=[]; e3_zero_codes=[]
    action_mean=[]; action_std=[]; state_mean=[]; state_std=[]

    for bi, batch in enumerate(dl):
        if bi >= max_batches:
            break
        actions = batch["actions"]
        state = batch["state_condition"]
        # Same convention as current code: use last state in chunk.
        wrong_state = state.roll(shifts=1, dims=0)
        zero_state = torch.zeros_like(state)
        e2c, _, m, a = get_codes_and_recon(e2, actions, None)
        e3c, _, m3, a3 = get_codes_and_recon(e3, actions, state)
        e3wc, _, mw, aw = get_codes_and_recon(e3, actions, wrong_state)
        e3zc, _, mz, az = get_codes_and_recon(e3, actions, zero_state)
        e2_codes.append(e2c); e3_codes.append(e3c); e3_wrong_codes.append(e3wc); e3_zero_codes.append(e3zc)
        e2_mse.append(m); e2_mae.append(a); e3_mse.append(m3); e3_mae.append(a3); e3_wrong_mse.append(mw); e3_wrong_mae.append(aw); e3_zero_mse.append(mz); e3_zero_mae.append(az)
        action_mean.append(actions.float().mean(dim=(0,1)))
        action_std.append(actions.float().std(dim=(0,1)))
        state_mean.append(state.float().mean(dim=(0,1)))
        state_std.append(state.float().std(dim=(0,1)))
        print(f"batch {bi+1}/{max_batches} done")

    def cat(xs): return torch.cat(xs, dim=0)
    e2_codes=cat(e2_codes); e3_codes=cat(e3_codes); e3_wrong_codes=cat(e3_wrong_codes); e3_zero_codes=cat(e3_zero_codes)
    e2_mse=cat(e2_mse); e2_mae=cat(e2_mae); e3_mse=cat(e3_mse); e3_mae=cat(e3_mae)
    e3_wrong_mse=cat(e3_wrong_mse); e3_wrong_mae=cat(e3_wrong_mae); e3_zero_mse=cat(e3_zero_mse); e3_zero_mae=cat(e3_zero_mae)

    n = e2_codes.shape[0]
    print("\n===== Reconstruction =====")
    for name, mse, mae in [
        ("E2", e2_mse, e2_mae),
        ("E3_correct_state", e3_mse, e3_mae),
        ("E3_wrong_state", e3_wrong_mse, e3_wrong_mae),
        ("E3_zero_state", e3_zero_mse, e3_zero_mae),
    ]:
        print(f"{name}: N={len(mse)} mse_mean={mse.mean().item():.8f} mse_med={mse.median().item():.8f} mae_mean={mae.mean().item():.8f} mae_med={mae.median().item():.8f}")

    print("\n===== Code Stability =====")
    def match_rate(a,b):
        eq = (a == b)
        return eq.float().mean().item(), eq.all(dim=1).float().mean().item()
    token_match, chunk_match = match_rate(e3_codes, e3_wrong_codes)
    print(f"E3 correct vs wrong-state code token_match={token_match:.4f} chunk_exact_match={chunk_match:.4f}")
    token_match, chunk_match = match_rate(e3_codes, e3_zero_codes)
    print(f"E3 correct vs zero-state code token_match={token_match:.4f} chunk_exact_match={chunk_match:.4f}")
    token_match, chunk_match = match_rate(e2_codes, e3_codes)
    print(f"E2 vs E3_correct code token_match={token_match:.4f} chunk_exact_match={chunk_match:.4f}")

    print("\n===== Codebook Usage =====")
    summarize_codes("E2", e2_codes)
    summarize_codes("E3_correct", e3_codes)
    summarize_codes("E3_wrong", e3_wrong_codes)
    summarize_codes("E3_zero", e3_zero_codes)

    print("\n===== Data Scale =====")
    print("action_mean", torch.stack(action_mean).mean(0).tolist())
    print("action_std", torch.stack(action_std).mean(0).tolist())
    print("state_mean", torch.stack(state_mean).mean(0).tolist())
    print("state_std", torch.stack(state_std).mean(0).tolist())

    print("\n===== Diagnosis Hints =====")
    if e3_mse.mean() <= e2_mse.mean() * 1.5 and (e3_codes != e3_wrong_codes).float().mean() > 0.2:
        print("HINT: E3 reconstructs with correct state but codes change under wrong/zero state. VLA does not observe state, so labels may be conditionally ambiguous.")
    if e3_mse.mean() > e2_mse.mean() * 2:
        print("HINT: E3 tokenizer reconstruction is much worse than E2; inspect tokenizer architecture/training before VLA.")
    print("DONE")

if __name__ == "__main__":
    main()
