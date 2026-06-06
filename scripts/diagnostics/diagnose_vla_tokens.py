import gc
import json
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from experiments.robot.openvla_utils import get_processor, get_vqvla
from prismatic.util.data_utils import PaddedCollatorForActionPrediction, IGNORE_INDEX
from prismatic.vla.action_tokenizer import VQVAEActionTokenizer
from prismatic.vla.datasets import RLDSDataset, RLDSVQBatchTransform
from prismatic.models.backbones.llm.prompting import PurePromptBuilder, VicunaV15ChatPromptBuilder

DATA_ROOT = "/home/fh/datasets/libero_90_rlds"
DATASET = "libero_90_no_noops"
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

RUNS = [
    {
        "name": "E2_15k",
        "model": "/home/fh/VQ-VLA-main/runs_e2_15k/e2_lr1e4_10k+libero_90_no_noops+b16+lr-0.0001+lora-r8+dropout-0.0+q-4bit--e2_lr1e4_15k_from10k--image_aug--as5--test",
        "vqvae": "/home/fh/VQ-VLA-main/outputs/libero_90_no_noops/vq_scratch_libero90_20260412_133251/checkpoint-400000.pth",
        "statecond": False,
    },
    {
        "name": "E3_15k_statecond",
        "model": "/home/fh/VQ-VLA-main/runs_e3_statecond_15k/openvla-7b+libero_90_no_noops+b16+lr-0.0001+lora-r8+dropout-0.0+q-4bit+statecond--e3_statecond_15k--image_aug--as5--test",
        "vqvae": "/home/fh/VQ-VLA-main/outputs/libero_90_no_noops/e3_statecond_libero90_20260507_122225/checkpoint-400000.pth",
        "statecond": True,
    },
]


def make_cfg(run):
    return SimpleNamespace(
        model_family="vqvla",
        pretrained_checkpoint=run["model"],
        load_in_8bit=False,
        load_in_4bit=False,
        center_crop=True,
        task_suite_name="libero_90",
        vqvae_ckpt=run["vqvae"],
    )


def tensor_item(x, i):
    if isinstance(x, torch.Tensor):
        return x[i : i + 1]
    if isinstance(x, dict):
        return {k: tensor_item(v, i) for k, v in x.items()}
    raise TypeError(type(x))


def prompt_cut(input_ids, labels, action_begin):
    mask = labels > action_begin
    idxs = torch.nonzero(mask, as_tuple=False).flatten()
    if len(idxs) == 0:
        return input_ids
    return input_ids[: idxs[0].item()]


def summarize_generation(name, pred_ids, gt_ids, vocab_size, offset=256):
    pred = np.array(pred_ids, dtype=np.int64).reshape(-1, 4)
    gt = np.array(gt_ids, dtype=np.int64).reshape(-1, 4)
    disc = vocab_size - pred - 1
    gt_disc = vocab_size - gt - 1
    group_ranges = [(0,255),(256,511),(512,767),(768,1023)]
    valid = []
    exact_group = []
    for g, (lo, hi) in enumerate(group_ranges):
        valid.append(((disc[:, g] >= lo) & (disc[:, g] <= hi)).mean())
        exact_group.append((pred[:, g] == gt[:, g]).mean())
    token_exact = (pred == gt).mean()
    chunk_exact = (pred == gt).all(axis=1).mean()
    print(f"{name}_gen_token_exact={token_exact:.4f} chunk_exact={chunk_exact:.4f}")
    print(f"{name}_gen_group_valid={['%.3f'%v for v in valid]} group_token_exact={['%.3f'%v for v in exact_group]}")
    for g in range(4):
        vals, cnts = np.unique(disc[:, g], return_counts=True)
        top = sorted(zip(cnts.tolist(), vals.tolist()), reverse=True)[:8]
        gt_vals, gt_cnts = np.unique(gt_disc[:, g], return_counts=True)
        gt_top = sorted(zip(gt_cnts.tolist(), gt_vals.tolist()), reverse=True)[:8]
        print(f"{name}_gen_disc_g{g}_top={top} gt_top={gt_top}")


def run_one(run):
    print("\n" + "="*20 + f" {run['name']} " + "="*20)
    cfg = make_cfg(run)
    model = get_vqvla(cfg)
    model.eval()
    model.to(DEVICE)
    processor = get_processor(cfg)
    action_tokenizer = VQVAEActionTokenizer(model.vqvae_model, processor.tokenizer, offset=model.vqvae_model.vqvae.vqvae_n_embed)
    print("vocab_size", processor.tokenizer.vocab_size, "model_vocab_size", model.vocab_size, "action_begin", action_tokenizer.action_token_begin_idx)
    print("model output_token_num", getattr(model, "output_token_num", None), "chunk", getattr(model, "action_chunk_size", None))

    batch_transform = RLDSVQBatchTransform(
        action_tokenizer,
        processor.tokenizer,
        image_transform=processor.image_processor.apply_transform,
        prompt_builder_fn=PurePromptBuilder if "v01" not in run["model"] else VicunaV15ChatPromptBuilder,
        image_window_size=1,
        use_state_condition=run["statecond"],
    )
    ds = RLDSDataset(
        DATA_ROOT,
        DATASET,
        batch_transform,
        resize_resolution=tuple(model.config.image_sizes),
        shuffle_buffer_size=4096,
        image_aug=False,
        window_size=5,
        image_window_size=1,
        load_proprio=run["statecond"],
    )
    collator = PaddedCollatorForActionPrediction(processor.tokenizer.model_max_length, processor.tokenizer.pad_token_id, padding_side="right")
    dl = DataLoader(ds, batch_size=4, collate_fn=collator, num_workers=0)

    losses=[]; accs=[]; counts=[]; group_accs=[]
    gen_pred=[]; gen_gt=[]; l1s=[]; invalid_non_action=[]
    max_batches=12
    gen_examples=16
    generated=0
    patches = model.vision_backbone.featurizer.patch_embed.num_patches
    for bi, batch in enumerate(dl):
        if bi >= max_batches:
            break
        input_ids = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        labels = batch["labels"].to(DEVICE)
        pixel_values = batch["pixel_values"].to(DEVICE, dtype=torch.bfloat16)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE.type=="cuda"):
            out = model(input_ids=input_ids, attention_mask=attention_mask, pixel_values=pixel_values, labels=labels)
        losses.append(float(out.loss.detach().cpu()))
        action_logits = out.logits[:, patches:-1]
        action_preds = action_logits.argmax(dim=2)
        action_gt = labels[:, 1:].to(action_preds.device)
        mask = action_gt > action_tokenizer.action_token_begin_idx
        correct = (action_preds == action_gt) & mask
        accs.append(float(correct.sum().float().cpu() / mask.sum().float().cpu()))
        counts.append(int(mask.sum().item()))
        # group accuracy among four action token positions, using first 4 masked tokens per row.
        row_group=[]
        for r in range(input_ids.shape[0]):
            pos = torch.nonzero(mask[r], as_tuple=False).flatten()[:4]
            if len(pos) == 4:
                row_group.append((action_preds[r, pos] == action_gt[r, pos]).detach().cpu().numpy())
        if row_group:
            group_accs.append(np.stack(row_group, axis=0))

        # greedy generation from prompt-only, one by one
        for r in range(input_ids.shape[0]):
            if generated >= gen_examples:
                continue
            row_labels = labels[r]
            row_input = input_ids[r]
            action_pos = torch.nonzero(row_labels > action_tokenizer.action_token_begin_idx, as_tuple=False).flatten()
            if len(action_pos) < 4:
                continue
            gt = row_labels[action_pos[:4]].detach().cpu().numpy().tolist()
            prompt_ids = row_input[: action_pos[0].item()].unsqueeze(0)
            if not torch.all(prompt_ids[:, -1] == 29871):
                prompt_ids = torch.cat((prompt_ids, torch.tensor([[29871]], device=prompt_ids.device, dtype=prompt_ids.dtype)), dim=1)
            pix = tensor_item(pixel_values, r)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE.type=="cuda"):
                gen = model.generate(prompt_ids, pixel_values=pix, max_new_tokens=model.output_token_num, do_sample=False)
            pred = gen[0, -model.output_token_num:].detach().cpu().numpy().tolist()
            gen_pred.extend(pred)
            gen_gt.extend(gt)
            pred_arr = np.array(pred)
            if not np.all(pred_arr > action_tokenizer.action_token_begin_idx):
                invalid_non_action.append(pred)
            try:
                pred_actions = action_tokenizer.decode_token_ids_to_actions(np.array(pred).reshape(1, -1)).detach().cpu().float()
                gt_actions = action_tokenizer.decode_token_ids_to_actions(np.array(gt).reshape(1, -1)).detach().cpu().float()
                l1s.append(torch.nn.functional.l1_loss(pred_actions, gt_actions).item())
            except Exception as e:
                print("decode_error", e, "pred", pred, "gt", gt)
            generated += 1
        print(f"batch {bi+1}/{max_batches}: loss={losses[-1]:.4f} tf_acc={accs[-1]:.4f} action_tokens={counts[-1]} generated={generated}")

    print("\n--- Teacher Forcing Summary ---")
    print(f"loss_mean={np.mean(losses):.6f} loss_med={np.median(losses):.6f}")
    print(f"token_acc_mean={np.mean(accs):.6f} token_acc_weighted={np.average(accs, weights=counts):.6f} total_tokens={sum(counts)}")
    if group_accs:
        ga=np.concatenate(group_accs, axis=0)
        print("group_acc", [round(float(x),4) for x in ga.mean(axis=0)])
    print("\n--- Greedy Generation Summary ---")
    if gen_pred:
        summarize_generation(run["name"], gen_pred, gen_gt, model.vocab_size, offset=model.vqvae_model.vqvae.vqvae_n_embed)
        print(f"{run['name']}_gen_l1_mean={np.mean(l1s):.6f} l1_med={np.median(l1s):.6f} invalid_non_action={len(invalid_non_action)}/{len(gen_pred)//4}")
        if invalid_non_action[:3]: print("invalid_examples", invalid_non_action[:3])

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    torch.manual_seed(0)
    np.random.seed(0)
    for run in RUNS:
        run_one(run)
    print("DONE")

if __name__ == "__main__":
    main()
