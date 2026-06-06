import copy
from collections import OrderedDict
from contextlib import nullcontext

import torch
import torch.nn as nn

from .dynamics_consistency import ForwardDynamicsMLP, load_forward_dynamics_checkpoint
from .modeling_causal_vae import ActionVQVAE, ActionVQVAEPE


class ActionVQVAELossWrapper(nn.Module):
    """
    The causal action vqvae training and inference running wrapper
    """

    def __init__(
        self,
        model_path,
        freeze=False,
        checkpoint_path=None,
        use_action_type_pe=False,
        use_time_pe=False,
        use_state_condition=False,
        state_condition_dim=9,
        init_from_checkpoint_path=None,
        zero_init_state_condition=False,
        zero_anchor_state_condition=False,
        train_state_condition_only=False,
        use_adaptive_token_granularity=False,
        adaptive_min_vq_groups=1,
        adaptive_dropout_multiple_of=1,
        train_adaptive_decoder_only=False,
        use_dynamics_consistency=False,
        dynamics_model_path=None,
        dynamics_loss_weight=0.0,
        dynamics_state_dim=9,
        dynamics_action_dim=7,
        dynamics_action_chunk_size=5,
        dynamics_hidden_dim=256,
        dynamics_num_layers=3,
        dynamics_predict_delta=True,
        dynamics_state_loss_mask=None,
        state_condition_reg_weight=0.0,
        state_condition_anchor_weight=0.0,
        resume=False,
        is_eval=False,
        **kwargs,
    ):
        super().__init__()

        if use_action_type_pe and use_time_pe:
            self.vqvae = ActionVQVAEPE.from_config(f"{model_path}/config_action_type_pe_time_pe.json")
        elif use_action_type_pe:
            self.vqvae = ActionVQVAEPE.from_config(f"{model_path}/config_action_type_pe.json")
        elif use_time_pe:
            self.vqvae = ActionVQVAEPE.from_config(f"{model_path}/config_time_pe.json")
        else:
            self.vqvae = ActionVQVAE.from_config(f"{model_path}/config.json")
        self.vqvae.zero_anchor_state_condition = zero_anchor_state_condition
        if use_state_condition:
            self.vqvae.enable_state_conditioning(state_condition_dim)
        if use_adaptive_token_granularity:
            if not hasattr(self.vqvae, "enable_adaptive_granularity"):
                raise ValueError("Adaptive token granularity requires a VQVAE with residual VQ groups.")
            self.vqvae.enable_adaptive_granularity(adaptive_min_vq_groups, adaptive_dropout_multiple_of)
            print(
                "Enabled adaptive token granularity with "
                f"min_vq_groups={self.vqvae.adaptive_min_vq_groups}, "
                f"dropout_multiple_of={adaptive_dropout_multiple_of}."
            )
        self.token_num = self.vqvae.vqvae_groups
        self.train_state_condition_only = train_state_condition_only
        self.use_adaptive_token_granularity = use_adaptive_token_granularity
        self.train_adaptive_decoder_only = train_adaptive_decoder_only
        self.use_dynamics_consistency = use_dynamics_consistency
        self.dynamics_loss_weight = float(dynamics_loss_weight)
        self.state_condition_reg_weight = float(state_condition_reg_weight)
        self.state_condition_anchor_weight = float(state_condition_anchor_weight)
        self.last_dynamics_loss = None
        self.last_state_condition_reg_loss = None
        self.last_state_condition_anchor_loss = None
        self.dynamics_model = None
        self.state_condition_anchor_proj = None
        self.dynamics_state_loss_mask = self._parse_state_loss_mask(dynamics_state_loss_mask, dynamics_state_dim)

        if self.use_dynamics_consistency:
            if not dynamics_model_path:
                raise ValueError("use_dynamics_consistency=True requires dynamics_model_path.")
            self.dynamics_model = ForwardDynamicsMLP(
                state_dim=dynamics_state_dim,
                action_dim=dynamics_action_dim,
                action_chunk_size=dynamics_action_chunk_size,
                hidden_dim=dynamics_hidden_dim,
                num_layers=dynamics_num_layers,
                predict_delta=dynamics_predict_delta,
            )
            load_result = load_forward_dynamics_checkpoint(self.dynamics_model, dynamics_model_path)
            self.dynamics_model.eval()
            self.dynamics_model.requires_grad_(False)
            print(
                "Loaded frozen forward dynamics model from "
                f"{dynamics_model_path}, load result: {load_result}"
            )
            if self.dynamics_state_loss_mask is not None:
                print(f"Using dynamics state loss mask: {self.dynamics_state_loss_mask.tolist()}")

        if train_state_condition_only and train_adaptive_decoder_only:
            raise ValueError("train_state_condition_only and train_adaptive_decoder_only are mutually exclusive.")

        if zero_init_state_condition:
            self.zero_init_state_conditioning()

        if init_from_checkpoint_path is not None:
            self.load_checkpoint(init_from_checkpoint_path, strict=False)

        if resume:
            assert checkpoint_path is not None, "resume mode must provide checkpoint path"
            self.load_checkpoint(checkpoint_path)
        elif checkpoint_path is not None:
            self.load_checkpoint(checkpoint_path)
        if self.state_condition_anchor_weight > 0:
            self.snapshot_state_condition_anchor()
        if is_eval:
            self.vqvae.encoder.eval()
            self.vqvae.decoder.eval()
            self.vqvae.vq_layer.eval()

        if freeze:
            for parameter in self.vqvae.encoder.parameters():
                parameter.requires_grad = False
            for parameter in self.vqvae.decoder.parameters():
                parameter.requires_grad = False
            for parameter in self.vqvae.vq_layer.parameters():
                parameter.requires_grad = False
        if train_state_condition_only:
            self.freeze_all_except_state_conditioning()
        if train_adaptive_decoder_only:
            self.freeze_all_except_decoder_for_adaptive_granularity()

        self.loss = None

    def train(self, mode: bool = True):
        super().train(mode)

        if mode and self.train_state_condition_only:
            self.vqvae.encoder.eval()
            self.vqvae.decoder.eval()
            self.vqvae.vq_layer.train()

            state_condition_proj = getattr(self.vqvae, "state_condition_proj", None)
            if state_condition_proj is not None:
                state_condition_proj.train()

        if mode and self.train_adaptive_decoder_only:
            self.vqvae.encoder.eval()
            self.vqvae.vq_layer.train()
            self.vqvae.decoder.train()

            state_condition_proj = getattr(self.vqvae, "state_condition_proj", None)
            if state_condition_proj is not None:
                state_condition_proj.eval()

        if self.dynamics_model is not None:
            self.dynamics_model.eval()

        return self

    @staticmethod
    def _read_checkpoint_arg(args, name):
        if args is None:
            return None
        if isinstance(args, dict):
            return args.get(name)
        return getattr(args, name, None)

    def zero_init_state_conditioning(self):
        state_condition_proj = getattr(self.vqvae, "state_condition_proj", None)
        if state_condition_proj is None:
            return

        for module in state_condition_proj.modules():
            if isinstance(module, nn.Linear):
                nn.init.zeros_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        print("Zero-initialized state conditioning projection.")

    @staticmethod
    def _parse_state_loss_mask(mask, state_dim: int):
        if mask is None or mask == "":
            return None
        if isinstance(mask, str):
            values = [float(value.strip()) for value in mask.replace(";", ",").split(",") if value.strip()]
        else:
            values = [float(value) for value in mask]
        if len(values) != int(state_dim):
            raise ValueError(f"Expected dynamics_state_loss_mask with {state_dim} values, got {len(values)}.")
        return torch.tensor(values, dtype=torch.float32)

    def snapshot_state_condition_anchor(self):
        state_condition_proj = getattr(self.vqvae, "state_condition_proj", None)
        if state_condition_proj is None:
            raise ValueError("state_condition_anchor_weight > 0 requires state conditioning to be enabled.")
        self.state_condition_anchor_proj = copy.deepcopy(state_condition_proj)
        self.state_condition_anchor_proj.eval()
        self.state_condition_anchor_proj.requires_grad_(False)
        print("Snapshotted frozen state-conditioning anchor projection.")

    def _project_state_condition(self, module, state_condition, dtype):
        if module is None or state_condition is None:
            return None
        if not torch.is_tensor(state_condition):
            state_condition = torch.tensor(state_condition)
        state_condition = state_condition.to(self.device)
        if state_condition.ndimension() == 3:
            state_condition = state_condition[:, -1, :]
        elif state_condition.ndimension() == 1:
            state_condition = state_condition.unsqueeze(0)
        if state_condition.shape[-1] != self.vqvae.state_condition_dim:
            raise ValueError(
                f"Expected state condition dim {self.vqvae.state_condition_dim}, got {state_condition.shape[-1]}."
            )
        projected_state = module(state_condition.to(dtype=dtype))
        if not self.vqvae.zero_anchor_state_condition:
            return projected_state

        zero_state = torch.zeros_like(state_condition, device=state_condition.device, dtype=dtype)
        return projected_state - module(zero_state)

    def _masked_state_mse(self, prediction, target):
        error = (prediction.float() - target.float()).pow(2)
        if self.dynamics_state_loss_mask is None:
            return error.mean()
        mask = self.dynamics_state_loss_mask.to(device=error.device, dtype=error.dtype)
        while mask.ndimension() < error.ndimension():
            mask = mask.unsqueeze(0)
        return (error * mask).sum() / (mask.sum().clamp_min(1.0) * error.shape[0])

    def freeze_all_except_state_conditioning(self):
        self.vqvae.requires_grad_(False)
        self.vqvae.freeze_codebook_updates = True

        state_condition_proj = getattr(self.vqvae, "state_condition_proj", None)
        if state_condition_proj is None:
            raise ValueError("train_state_condition_only=True requires state conditioning to be enabled.")

        state_condition_proj.requires_grad_(True)
        print("Froze tokenizer backbone; only state_condition_proj is trainable.")

    def freeze_all_except_decoder_for_adaptive_granularity(self):
        if not self.use_adaptive_token_granularity:
            raise ValueError(
                "train_adaptive_decoder_only=True requires use_adaptive_token_granularity=True."
            )

        self.vqvae.requires_grad_(False)
        self.vqvae.freeze_codebook_updates = True
        self.vqvae.decoder.requires_grad_(True)
        print("Froze encoder/codebook; only decoder is trainable for adaptive granularity.")

    def load_checkpoint(self, checkpoint_path, strict=True, **kwargs):
        checkpoint_obj = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        checkpoint_args = checkpoint_obj.get("args") if isinstance(checkpoint_obj, dict) else None
        checkpoint = checkpoint_obj
        if "model" in checkpoint:
            checkpoint = checkpoint["model"]

        ckpt_zero_anchor = self._read_checkpoint_arg(checkpoint_args, "zero_anchor_state_condition")
        if ckpt_zero_anchor is not None and bool(ckpt_zero_anchor) != bool(self.vqvae.zero_anchor_state_condition):
            print(
                "[WARNING] zero_anchor_state_condition mismatch while loading "
                f"{checkpoint_path}: checkpoint={bool(ckpt_zero_anchor)}, "
                f"current={bool(self.vqvae.zero_anchor_state_condition)}. "
                "Mismatched tokenizer flags can change token assignments."
            )

        condition_weight_key = "vqvae.state_condition_proj.1.weight"
        if condition_weight_key in checkpoint and self.vqvae.state_condition_proj is None:
            condition_dim = checkpoint[condition_weight_key].shape[-1]
            self.vqvae.enable_state_conditioning(condition_dim)

        vqvae_checkpoint = OrderedDict()

        for key in checkpoint.keys():
            if key.startswith("vqvae."):
                new_key = key.split(".")
                new_key = ".".join(new_key[1:])
                vqvae_checkpoint[new_key] = checkpoint[key]

        vqvae_ckpt_load_result = self.vqvae.load_state_dict(vqvae_checkpoint, strict=strict)
        print(
            f"Load vae checkpoint from {checkpoint_path}, strict={strict}, "
            f"load result: {vqvae_ckpt_load_result}"
        )

    def _prepare_dynamics_target(self, target_state_condition):
        if target_state_condition is None:
            return None
        if not torch.is_tensor(target_state_condition):
            target_state_condition = torch.tensor(target_state_condition)
        target_state_condition = target_state_condition.to(self.device)
        if target_state_condition.ndimension() == 3:
            target_state_condition = target_state_condition[:, -1, :]
        elif target_state_condition.ndimension() == 1:
            target_state_condition = target_state_condition.unsqueeze(0)
        return target_state_condition.float()

    def forward(self, act, state_condition=None, target_state_condition=None, robot_type=None, frequency=None):
        self.last_dynamics_loss = None
        self.last_state_condition_reg_loss = None
        self.last_state_condition_anchor_loss = None
        outputs = self.vqvae(
            act,
            state_condition=state_condition,
            robot_type=robot_type,
            frequency=frequency,
            return_dict=False,
            return_decoded=self.use_dynamics_consistency,
        )
        if self.use_dynamics_consistency:
            commit_loss, recon_loss, loss, decoded_actions = outputs
            if state_condition is None:
                raise ValueError("Dynamics consistency requires state_condition in each batch.")
            dynamics_target = self._prepare_dynamics_target(target_state_condition)
            if dynamics_target is None:
                raise ValueError("Dynamics consistency requires target_state_condition in each batch.")

            autocast_context = torch.cuda.amp.autocast(enabled=False) if decoded_actions.is_cuda else nullcontext()
            with autocast_context:
                dynamics_pred = self.dynamics_model(state_condition.to(self.device).float(), decoded_actions.float())
                dynamics_loss = self._masked_state_mse(dynamics_pred, dynamics_target.float())
            loss = loss + self.dynamics_loss_weight * dynamics_loss
            self.last_dynamics_loss = dynamics_loss.detach()
        else:
            commit_loss, recon_loss, loss = outputs

        state_condition_residual = getattr(self.vqvae, "last_state_condition_residual", None)
        if self.state_condition_reg_weight > 0:
            if state_condition_residual is not None:
                state_condition_reg_loss = state_condition_residual.float().pow(2).mean()
                loss = loss + self.state_condition_reg_weight * state_condition_reg_loss
                self.last_state_condition_reg_loss = state_condition_reg_loss.detach()
        if self.state_condition_anchor_weight > 0:
            if state_condition_residual is None or state_condition is None:
                raise ValueError("state_condition_anchor_weight > 0 requires state_condition in each batch.")
            with torch.no_grad():
                anchor_residual = self._project_state_condition(
                    self.state_condition_anchor_proj,
                    state_condition,
                    state_condition_residual.dtype,
                )
            state_condition_anchor_loss = torch.nn.functional.mse_loss(
                state_condition_residual.float(),
                anchor_residual.float(),
            )
            loss = loss + self.state_condition_anchor_weight * state_condition_anchor_loss
            self.last_state_condition_anchor_loss = state_condition_anchor_loss.detach()
        return commit_loss, recon_loss, loss

    def get_code(self, x, state_condition=None):
        with torch.no_grad():
            latents = self.vqvae.encode(x, state_condition=state_condition).latents
            B = latents.shape[0]  # B
            state_rep_flat = latents.view(latents.size(0), -1, latents.size(1))
            state_rep_flat, vq_code, vq_loss_state = self.vqvae.vq_layer(state_rep_flat)
            vq_code = vq_code.view(B, -1)  # b,2
        return vq_code

    def draw_code_forward(self, encoding_indices):
        with torch.no_grad():
            z_embed = self.vqvae.vq_layer.get_output_from_indices(encoding_indices)
        return z_embed

    def get_action_from_latent(self, latent, robot_type=None, control_frequency=None):
        dec = self.vqvae.decode(latent, robot_type, control_frequency)
        return dec

    @property
    def device(self):
        return next(self.parameters()).device

    @property
    def dtype(self):
        return next(self.parameters()).dtype
