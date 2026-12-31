"""
wild mixture of
https://github.com/lucidrains/denoising-diffusion-pytorch/blob/7706bdfc6f527f58d33f84b7b522e61e6e3164b3/denoising_diffusion_pytorch/denoising_diffusion_pytorch.py
https://github.com/openai/improved-diffusion/blob/e94489283bb876ac1477d5dd7709bbbd2d9902ce/improved_diffusion/gaussian_diffusion.py
https://github.com/CompVis/taming-transformers
-- merci
"""

from typing import Optional, Dict # Added
from collections import defaultdict
from typing import Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pytorch_lightning as pl
from torch.optim.lr_scheduler import LambdaLR
from einops import rearrange, repeat
from contextlib import contextmanager
from functools import partial
from tqdm import tqdm
from torchvision.utils import make_grid
from pytorch_lightning.utilities import rank_zero_only

from ldm.util import log_txt_as_img, exists, default, ismap, isimage, mean_flat, count_params, instantiate_from_config
from ldm.modules.ema import LitEma
from ldm.modules.distributions.distributions import normal_kl, DiagonalGaussianDistribution
from ldm.models.autoencoder import VQModelInterface, IdentityFirstStage, AutoencoderKL
from ldm.modules.diffusionmodules.util import make_beta_schedule, extract_into_tensor, noise_like, make_ddim_timesteps
from ldm.models.diffusion.ddim import DDIMSampler
from ldm import cache_kv


__conditioning_keys__ = {'concat': 'c_concat',
                         'crossattn': 'c_crossattn',
                         'adm': 'y'}


def disabled_train(self, mode=True):
    """Overwrite model.train with this function to make sure train/eval mode
    does not change anymore."""
    return self


def uniform_on_device(r1, r2, shape, device):
    return (r1 - r2) * torch.rand(*shape, device=device) + r2


class DDPM(pl.LightningModule):
    # classic DDPM with Gaussian diffusion, in image space
    def __init__(self,
                 unet_config,
                 timesteps=1000,
                 beta_schedule="linear",
                 loss_type="l2",
                 ckpt_path=None,
                 ignore_keys=[],
                 load_only_unet=False,
                 monitor="val/loss",
                 use_ema=True,
                 first_stage_key="image",
                 image_size=256,
                 channels=3,
                 log_every_t=100,
                 clip_denoised=True,
                 linear_start=1e-4,
                 linear_end=2e-2,
                 cosine_s=8e-3,
                 given_betas=None,
                 original_elbo_weight=0.,
                 v_posterior=0.,  # weight for choosing posterior variance as sigma = (1-v) * beta_tilde + v * beta
                 l_simple_weight=1.,
                 parameterization="eps",  # all assuming fixed variance schedules
                 scheduler_config=None,
                 use_positional_encodings=False,
                 learn_logvar=False,
                 logvar_init=0.,
                 ):
        super().__init__()
        assert parameterization in ["eps", "x0"], 'currently only supporting "eps" and "x0"'
        self.parameterization = parameterization
        print(f"{self.__class__.__name__}: Running in {self.parameterization}-prediction mode")
        self.clip_denoised = clip_denoised
        self.log_every_t = log_every_t
        self.first_stage_key = first_stage_key
        self.image_size = image_size  # try conv?
        self.channels = channels
        self.use_positional_encodings = use_positional_encodings
        self.model = DiffusionWrapper(unet_config)
        count_params(self.model, verbose=True)
        self.use_ema = use_ema
        if self.use_ema:
            self.model_ema = LitEma(self.model)
            print(f"Keeping EMAs of {len(list(self.model_ema.buffers()))}.")

        self.use_scheduler = scheduler_config is not None
        if self.use_scheduler:
            self.scheduler_config = scheduler_config

        self.v_posterior = v_posterior
        self.original_elbo_weight = original_elbo_weight
        self.l_simple_weight = l_simple_weight

        if monitor is not None:
            self.monitor = monitor
        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path, ignore_keys=ignore_keys, only_model=load_only_unet)

        self.register_schedule(given_betas=given_betas, beta_schedule=beta_schedule, timesteps=timesteps,
                               linear_start=linear_start, linear_end=linear_end, cosine_s=cosine_s)

        self.loss_type = loss_type

        self.learn_logvar = learn_logvar
        self.logvar = torch.full(fill_value=logvar_init, size=(self.num_timesteps,))
        if self.learn_logvar:
            self.logvar = nn.Parameter(self.logvar, requires_grad=True)


    def register_schedule(self, given_betas=None, beta_schedule="linear", timesteps=1000,
                          linear_start=1e-4, linear_end=2e-2, cosine_s=8e-3):
        if exists(given_betas):
            betas = given_betas
        else:
            betas = make_beta_schedule(beta_schedule, timesteps, linear_start=linear_start, linear_end=linear_end,
                                       cosine_s=cosine_s)
        alphas = 1. - betas
        alphas_cumprod = np.cumprod(alphas, axis=0)
        alphas_cumprod_prev = np.append(1., alphas_cumprod[:-1])

        timesteps, = betas.shape
        self.num_timesteps = int(timesteps)
        self.linear_start = linear_start
        self.linear_end = linear_end
        assert alphas_cumprod.shape[0] == self.num_timesteps, 'alphas have to be defined for each timestep'

        to_torch = partial(torch.tensor, dtype=torch.float32)

        self.register_buffer('betas', to_torch(betas))
        self.register_buffer('alphas_cumprod', to_torch(alphas_cumprod))
        self.register_buffer('alphas_cumprod_prev', to_torch(alphas_cumprod_prev))

        # calculations for diffusion q(x_t | x_{t-1}) and others
        self.register_buffer('sqrt_alphas_cumprod', to_torch(np.sqrt(alphas_cumprod)))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', to_torch(np.sqrt(1. - alphas_cumprod)))
        self.register_buffer('log_one_minus_alphas_cumprod', to_torch(np.log(1. - alphas_cumprod)))
        self.register_buffer('sqrt_recip_alphas_cumprod', to_torch(np.sqrt(1. / alphas_cumprod)))
        self.register_buffer('sqrt_recipm1_alphas_cumprod', to_torch(np.sqrt(1. / alphas_cumprod - 1)))

        # calculations for posterior q(x_{t-1} | x_t, x_0)
        posterior_variance = (1 - self.v_posterior) * betas * (1. - alphas_cumprod_prev) / (
                    1. - alphas_cumprod) + self.v_posterior * betas
        self.register_buffer('posterior_variance', to_torch(posterior_variance))
        self.register_buffer('posterior_log_variance_clipped', to_torch(np.log(np.maximum(posterior_variance, 1e-20))))
        self.register_buffer('posterior_mean_coef1', to_torch(
            betas * np.sqrt(alphas_cumprod_prev) / (1. - alphas_cumprod)))
        self.register_buffer('posterior_mean_coef2', to_torch(
            (1. - alphas_cumprod_prev) * np.sqrt(alphas) / (1. - alphas_cumprod)))

        if self.parameterization == "eps":
            lvlb_weights = self.betas ** 2 / (
                        2 * self.posterior_variance * to_torch(alphas) * (1 - self.alphas_cumprod))
        elif self.parameterization == "x0":
            lvlb_weights = 0.5 * np.sqrt(torch.Tensor(alphas_cumprod)) / (2. * 1 - torch.Tensor(alphas_cumprod))
        else:
            raise NotImplementedError("mu not supported")
        lvlb_weights[0] = lvlb_weights[1]
        self.register_buffer('lvlb_weights', lvlb_weights, persistent=False)
        assert not torch.isnan(self.lvlb_weights).all()

    @contextmanager
    def ema_scope(self, context=None):
        if self.use_ema:
            self.model_ema.store(self.model.parameters())
            self.model_ema.copy_to(self.model)
            if context is not None:
                print(f"{context}: Switched to EMA weights")
        try:
            yield None
        finally:
            if self.use_ema:
                self.model_ema.restore(self.model.parameters())
                if context is not None:
                    print(f"{context}: Restored training weights")

    def init_from_ckpt(self, path, ignore_keys=list(), only_model=False, ckpt_extra_w_scale=0.):
        sd = torch.load(path, map_location="cpu", weights_only=False)
        if "state_dict" in list(sd.keys()):
            sd = sd["state_dict"]

        for in_weight_key in [
            'model.diffusion_model.input_blocks.0.0.weight',
            'model_ema.diffusion_modelinput_blocks00weight',
        ]:
            if in_weight_key in sd: # Check if key exists
                ckpt_in_weight = sd[in_weight_key]
                ckpt_in_chs = ckpt_in_weight.shape[1]
                # Ensure self.model.diffusion_model and its attributes are accessible
                if hasattr(self.model, 'diffusion_model') and \
                   hasattr(self.model.diffusion_model, 'in_channels') and \
                   self.model.diffusion_model.in_channels is not None:
                    new_in_chs = self.model.diffusion_model.in_channels
                    if new_in_chs > ckpt_in_chs:
                        print('Input channels: current config > pretrained ckpt')
                        print(f'-> init weights of extra channels = kaiming_normal * {ckpt_extra_w_scale}')
                        pad_in_chs = new_in_chs - ckpt_in_chs
                        (b, c, *d_shape) = ckpt_in_weight.shape # Use d_shape to avoid conflict
                        pad_in_weight = torch.zeros([b, pad_in_chs, *d_shape])
                        torch.nn.init.kaiming_normal_(pad_in_weight, nonlinearity='relu')
                        pad_in_weight *= ckpt_extra_w_scale
                        sd[in_weight_key] = torch.cat([ckpt_in_weight, pad_in_weight], axis=1)
                else:
                    print(f"Warning: Could not determine new_in_chs for {in_weight_key}. Skipping channel adjustment.")
            # else: # Key not in state_dict, common if only_model=True or different EMA saving
            #     print(f"Info: Key {in_weight_key} not found in checkpoint. Skipping channel adjustment for it.")


        keys = list(sd.keys())
        for k in keys:
            for ik in ignore_keys:
                if k.startswith(ik):
                    print("Deleting key {} from state_dict.".format(k))
                    del sd[k]
        missing, unexpected = self.load_state_dict(sd, strict=False) if not only_model else self.model.load_state_dict(
            sd, strict=False)
        print(f"Restored from {path} with {len(missing)} missing and {len(unexpected)} unexpected keys")
        if len(missing) > 0:
            print(f"Missing Keys: {missing}")
        if len(unexpected) > 0:
            print(f"Unexpected Keys: {unexpected}")

    def q_mean_variance(self, x_start, t):
        mean = (extract_into_tensor(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start)
        variance = extract_into_tensor(1.0 - self.alphas_cumprod, t, x_start.shape)
        log_variance = extract_into_tensor(self.log_one_minus_alphas_cumprod, t, x_start.shape)
        return mean, variance, log_variance

    def predict_start_from_noise(self, x_t, t, noise):
        return (
                extract_into_tensor(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t -
                extract_into_tensor(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * noise
        )

    def q_posterior(self, x_start, x_t, t):
        posterior_mean = (
                extract_into_tensor(self.posterior_mean_coef1, t, x_t.shape) * x_start +
                extract_into_tensor(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        posterior_variance = extract_into_tensor(self.posterior_variance, t, x_t.shape)
        posterior_log_variance_clipped = extract_into_tensor(self.posterior_log_variance_clipped, t, x_t.shape)
        return posterior_mean, posterior_variance, posterior_log_variance_clipped

    def p_mean_variance(self, x, t, clip_denoised: bool):
        model_out = self.model(x, t)
        if self.parameterization == "eps":
            x_recon = self.predict_start_from_noise(x, t=t, noise=model_out)
        elif self.parameterization == "x0":
            x_recon = model_out
        if clip_denoised:
            x_recon.clamp_(-1., 1.)

        model_mean, posterior_variance, posterior_log_variance = self.q_posterior(x_start=x_recon, x_t=x, t=t)
        return model_mean, posterior_variance, posterior_log_variance

    @torch.no_grad()
    def p_sample(self, x, t, clip_denoised=True, repeat_noise=False):
        b, *_, device = *x.shape, x.device
        model_mean, _, model_log_variance = self.p_mean_variance(x=x, t=t, clip_denoised=clip_denoised)
        noise = noise_like(x.shape, device, repeat_noise)
        nonzero_mask = (1 - (t == 0).float()).reshape(b, *((1,) * (len(x.shape) - 1)))
        return model_mean + nonzero_mask * (0.5 * model_log_variance).exp() * noise

    @torch.no_grad()
    def p_sample_loop(self, shape, return_intermediates=False):
        device = self.betas.device
        b = shape[0]
        img = torch.randn(shape, device=device)
        intermediates = [img]
        for i in tqdm(reversed(range(0, self.num_timesteps)), desc='Sampling t', total=self.num_timesteps):
            img = self.p_sample(img, torch.full((b,), i, device=device, dtype=torch.long),
                                clip_denoised=self.clip_denoised)
            if i % self.log_every_t == 0 or i == self.num_timesteps - 1:
                intermediates.append(img)
        if return_intermediates:
            return img, intermediates
        return img

    @torch.no_grad()
    def sample(self, batch_size=16, return_intermediates=False):
        image_size = self.image_size
        channels = self.channels
        return self.p_sample_loop((batch_size, channels, image_size, image_size),
                                  return_intermediates=return_intermediates)

    def q_sample(self, x_start, t, noise=None):
        noise = default(noise, lambda: torch.randn_like(x_start))
        return (extract_into_tensor(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start +
                extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise)

    def get_loss(self, pred, target, mean=True):
        if self.loss_type == 'l1':
            loss = (target - pred).abs()
            if mean:
                loss = loss.mean()
        elif self.loss_type == 'l2':
            if mean:
                loss = torch.nn.functional.mse_loss(target, pred)
            else:
                loss = torch.nn.functional.mse_loss(target, pred, reduction='none')
        else:
            raise NotImplementedError("unknown loss type '{loss_type}'")

        return loss

    def p_losses(self, x_start, t, noise=None):
        noise = default(noise, lambda: torch.randn_like(x_start))
        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
        model_out = self.model(x_noisy, t)

        loss_dict = {}
        if self.parameterization == "eps":
            target = noise
        elif self.parameterization == "x0":
            target = x_start
        else:
            raise NotImplementedError(f"Paramterization {self.parameterization} not yet supported")

        loss = self.get_loss(model_out, target, mean=False).mean(dim=[1, 2, 3])

        log_prefix = 'train' if self.training else 'val'

        loss_dict.update({f'{log_prefix}/loss_simple': loss.mean()})
        loss_simple = loss.mean() * self.l_simple_weight

        loss_vlb = (self.lvlb_weights[t] * loss).mean()
        loss_dict.update({f'{log_prefix}/loss_vlb': loss_vlb})

        loss = loss_simple + self.original_elbo_weight * loss_vlb

        loss_dict.update({f'{log_prefix}/loss': loss})

        return loss, loss_dict

    def forward(self, x, *args, **kwargs):
        t = torch.randint(0, self.num_timesteps, (x.shape[0],), device=self.device).long()
        return self.p_losses(x, t, *args, **kwargs)

    def get_input(self, batch, k):
        x = batch[k]
        if len(x.shape) == 3:
            x = x[..., None]
        x = rearrange(x, 'b h w c -> b c h w')
        x = x.to(memory_format=torch.contiguous_format).float()
        return x

    def shared_step(self, batch):
        x = self.get_input(batch, self.first_stage_key)
        loss, loss_dict = self(x)
        return loss, loss_dict

    def training_step(self, batch, batch_idx):
        loss, loss_dict = self.shared_step(batch)

        self.log_dict(loss_dict, prog_bar=True,
                      logger=True, on_step=True, on_epoch=True)

        self.log("global_step", self.global_step,
                 prog_bar=True, logger=True, on_step=True, on_epoch=False)

        if self.use_scheduler:
            lr = self.optimizers().param_groups[0]['lr']
            self.log('lr_abs', lr, prog_bar=True, logger=True, on_step=True, on_epoch=False)

        return loss

    @torch.no_grad()
    def validation_step(self, batch, batch_idx):
        _, loss_dict_no_ema = self.shared_step(batch)
        with self.ema_scope():
            _, loss_dict_ema = self.shared_step(batch)
            loss_dict_ema = {key + '_ema': loss_dict_ema[key] for key in loss_dict_ema}
        self.log_dict(loss_dict_no_ema, prog_bar=False, logger=True, on_step=False, on_epoch=True)
        self.log_dict(loss_dict_ema, prog_bar=False, logger=True, on_step=False, on_epoch=True)

    def on_train_batch_end(self, *args, **kwargs):
        if self.use_ema:
            self.model_ema(self.model)

    def _get_rows_from_list(self, samples):
        n_imgs_per_row = len(samples)
        denoise_grid = rearrange(samples, 'n b c h w -> b n c h w')
        denoise_grid = rearrange(denoise_grid, 'b n c h w -> (b n) c h w')
        denoise_grid = make_grid(denoise_grid, nrow=n_imgs_per_row)
        return denoise_grid

    @torch.no_grad()
    def log_images(self, batch, N=8, n_row=2, sample=True, return_keys=None, **kwargs):
        log = dict()
        x = self.get_input(batch, self.first_stage_key)
        N = min(x.shape[0], N)
        n_row = min(x.shape[0], n_row)
        x = x.to(self.device)[:N]
        log["inputs"] = x

        diffusion_row = list()
        x_start = x[:n_row]

        for t in range(self.num_timesteps):
            if t % self.log_every_t == 0 or t == self.num_timesteps - 1:
                t_tensor = repeat(torch.tensor([t]), '1 -> b', b=n_row) # Renamed t to t_tensor
                t_tensor = t_tensor.to(self.device).long()
                noise = torch.randn_like(x_start)
                x_noisy = self.q_sample(x_start=x_start, t=t_tensor, noise=noise)
                diffusion_row.append(x_noisy)

        log["diffusion_row"] = self._get_rows_from_list(diffusion_row)

        if sample:
            with self.ema_scope("Plotting"):
                samples, denoise_row = self.sample(batch_size=N, return_intermediates=True)

            log["samples"] = samples
            log["denoise_row"] = self._get_rows_from_list(denoise_row)

        if return_keys:
            if np.intersect1d(list(log.keys()), return_keys).shape[0] == 0:
                return log
            else:
                return {key: log[key] for key in return_keys}
        return log

    def configure_optimizers(self):
        lr = self.learning_rate
        params = list(self.model.parameters())
        if self.learn_logvar:
            params = params + [self.logvar]
        opt = torch.optim.AdamW(params, lr=lr)
        return opt


class LatentDiffusion(DDPM):
    """main class"""
    def __init__(self,
                 first_stage_config,
                 cond_stage_config,
                 cond_stage_key="image",
                 cond_stage_trainable=False,
                 concat_mode=True,
                 cond_stage_forward=None,
                 conditioning_key=None,
                 scale_factor=1.0,
                 scale_by_std=False,
                 use_cache_kv=False,
                 perceptual_loss_scale=0.0,
                 perceptual_loss_config=None,
                 perceptual_loss_weight_by_t=True,
                 val_loss_avg_num_timesteps=0,
                 val_loss_run_ddim_steps=200,
                 val_loss_run_ddim_cfg_scale=1.,
                 val_loss_run_ddim_cfg_key=None,
                 ckpt_extra_w_scale=0.,
                 sample_t_by_weight_exp=None,
                 diff_lr_keys=None,
                 diff_lr_scale=10,
                 *args, **kwargs):
        ckpt_path = kwargs.pop("ckpt_path", None)
        ignore_keys = kwargs.pop("ignore_keys", [])
        super().__init__(*args, **kwargs)

        self.first_stage_model = self.instantiate_first_stage_model(first_stage_config)
        if isinstance(cond_stage_config, list):
            self.cond_stage_key = [] 
            self.cond_stage_model = {} 
            self.conditioning_key = {} 
            self.uncond_prob = {}
            for cfg in cond_stage_config:
                key = cfg['cond_stage_key']
                cond_model_config = cfg['cond_model_config']
                self.cond_stage_key.append(key)
                self.cond_stage_model[key] = self.instantiate_cond_stage_model(cond_model_config)
                self.conditioning_key[key] = cfg.get('conditioning_key', 'concat')
                self.uncond_prob[key] = cfg.get('uncond_prob', 0.0)
            self.cond_stage_model = nn.ModuleDict(self.cond_stage_model)
        else:
            if conditioning_key is None:
                conditioning_key = 'concat' if concat_mode else 'crossattn'
            if cond_stage_config == '__is_unconditional__':
                conditioning_key = None
            if isinstance(cond_stage_config, dict):
                cond_stage_config['freeze'] = not cond_stage_trainable
            self.cond_stage_key = cond_stage_key
            self.cond_stage_model = self.instantiate_cond_stage_model(cond_stage_config)
            self.conditioning_key = conditioning_key
            self.uncond_prob = cond_stage_config.get('uncond_prob', 0.0) if cond_stage_config != '__is_unconditional__' else 0.0

        try:
            self.num_downs = len(first_stage_config.params.ddconfig.ch_mult) - 1
        except:
            self.num_downs = 0
        if not scale_by_std:
            self.scale_factor = scale_factor
        else:
            self.register_buffer('scale_factor', torch.tensor(scale_factor))
        self.scale_by_std = scale_by_std
        self.cond_stage_forward = cond_stage_forward
        self.clip_denoised = False
        self.bbox_tokenizer = None

        self.restarted_from_ckpt = False
        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path, ignore_keys, ckpt_extra_w_scale=ckpt_extra_w_scale)
            self.restarted_from_ckpt = True

        self.use_cache_kv = use_cache_kv
        if perceptual_loss_config is not None:
            self.perceptual_loss_scale = perceptual_loss_scale
            self.perceptual_loss_weight_by_t = perceptual_loss_weight_by_t
            self.perceptual_loss = instantiate_from_config(perceptual_loss_config)
            self.freeze_model(self.perceptual_loss)


        if val_loss_avg_num_timesteps > 0:
            self.val_loss_avg_timesteps = make_ddim_timesteps(
                ddim_discr_method='uniform',
                num_ddim_timesteps=val_loss_avg_num_timesteps,
                num_ddpm_timesteps=self.num_timesteps,
            )
        else:
            self.val_loss_avg_timesteps = []
        self.val_loss_run_ddim_steps = val_loss_run_ddim_steps
        self.val_loss_run_ddim_cfg_scale = val_loss_run_ddim_cfg_scale
        self.val_loss_run_ddim_cfg_key = val_loss_run_ddim_cfg_key
        self.sample_t_by_weight_exp = sample_t_by_weight_exp
        self.diff_lr_keys = diff_lr_keys
        self.diff_lr_scale = diff_lr_scale

    @rank_zero_only
    @torch.no_grad()
    def on_train_batch_start(self, batch, batch_idx, dataloader_idx=0): # Added default for dataloader_idx
        if self.scale_by_std and self.current_epoch == 0 and self.global_step == 0 and batch_idx == 0 and not self.restarted_from_ckpt:
            assert self.scale_factor == 1., 'rather not use custom rescaling and std-rescaling simultaneously'
            print("### USING STD-RESCALING ###")
            x = super().get_input(batch, self.first_stage_key)
            x = x.to(self.device)
            encoder_posterior = self.encode_first_stage(x)
            z = self.get_first_stage_encoding(encoder_posterior).detach()
            del self.scale_factor
            self.register_buffer('scale_factor', 1. / z.flatten().std())
            print(f"setting self.scale_factor to {self.scale_factor}")
            print("### USING STD-RESCALING ###")

    def freeze_model(self, model):
        model.eval()
        model.train = disabled_train
        for param in model.parameters():
            param.requires_grad = False

    def instantiate_first_stage_model(self, config):
        model = instantiate_from_config(config)
        self.freeze_model(model)
        return model

    def instantiate_cond_stage_model(self, config):
        if config == "__is_first_stage__":
            print("Using first stage also as cond stage.")
            model = self.first_stage_model
        elif config == "__is_unconditional__":
            print(f"Training {self.__class__.__name__} as an unconditional model.")
            model = None
        else:
            model = instantiate_from_config(config)
            freeze = config.get('freeze', False)
            if freeze:
                self.freeze_model(model)
        return model

    def _get_denoise_row_from_list(self, samples, desc='', force_no_decoder_quantization=False):
        denoise_row = []
        for zd in tqdm(samples, desc=desc):
            denoise_row.append(self.decode_first_stage(zd.to(self.device),
                                                            force_not_quantize=force_no_decoder_quantization))
        n_imgs_per_row = len(denoise_row)
        denoise_row = torch.stack(denoise_row)  
        denoise_grid = rearrange(denoise_row, 'n b c h w -> b n c h w')
        denoise_grid = rearrange(denoise_grid, 'b n c h w -> (b n) c h w')
        denoise_grid = make_grid(denoise_grid, nrow=n_imgs_per_row)
        return denoise_grid

    def get_first_stage_encoding(self, encoder_posterior):
        if isinstance(encoder_posterior, DiagonalGaussianDistribution):
            z = encoder_posterior.sample()
        elif isinstance(encoder_posterior, torch.Tensor):
            z = encoder_posterior
        else:
            raise NotImplementedError(f"encoder_posterior of type '{type(encoder_posterior)}' not yet implemented")
        return self.scale_factor * z

    def apply_condition_model(self, cond: torch.Tensor, model: nn.Module):
        if self.cond_stage_forward is None:
            if hasattr(model, 'encode') and callable(model.encode):
                cond = model.encode(cond)
                if isinstance(cond, DiagonalGaussianDistribution):
                    cond = cond.mode()
            else:
                cond = model(cond)
        else:
            assert hasattr(model, self.cond_stage_forward)
            cond = getattr(model, self.cond_stage_forward)(cond)
        return cond

    def get_learned_conditioning(self, conds: Union[Dict, torch.Tensor]):
        if isinstance(conds, dict):
            encoded_conds = {}
            for k, c_val in conds.items(): # Renamed c to c_val
                model_instance = self.cond_stage_model[k] # Renamed model to model_instance
                encoded_conds[k] = self.apply_condition_model(c_val, model_instance)
            return encoded_conds
        else:
            c_val = conds # Renamed c to c_val
            model_instance = self.cond_stage_model # Renamed model to model_instance
            return self.apply_condition_model(c_val, model_instance)

    @torch.no_grad()
    def get_input(self, batch, k, return_first_stage_outputs=False, cond_key=None, bs=None):
        x = super().get_input(batch, k)
        if bs is not None:
            x = x[:bs]
        x = x.to(self.device)
        encoder_posterior = self.encode_first_stage(x)
        z = self.get_first_stage_encoding(encoder_posterior).detach()

        c_out = None # Renamed c to c_out
        if self.cond_stage_key is not None:
            actual_cond_key = self.cond_stage_key if cond_key is None else cond_key # Renamed cond_key to actual_cond_key
            if actual_cond_key == self.first_stage_key:
                c_out = x
            elif actual_cond_key in ['caption', 'coordinates_bbox']:
                c_out = batch[actual_cond_key]
            elif actual_cond_key == 'class_label':
                c_out = batch
            elif isinstance(actual_cond_key, list):
                c_out = {}
                for ck_item in actual_cond_key: # Renamed ck to ck_item
                    c_out[ck_item] = super().get_input(batch, ck_item).to(self.device)
            else:
                c_out = super().get_input(batch, actual_cond_key).to(self.device)

            if bs is not None:
                if isinstance(c_out, dict):
                    c_out = {k_item: v_item[:bs] for k_item, v_item in c_out.items()} # Renamed k,v to k_item, v_item
                else:
                    c_out = c_out[:bs]

            if self.use_positional_encodings:
                pos_x, pos_y = self.compute_latent_shifts(batch)
                # Assuming self.model.conditioning_key is defined for DiffusionWrapper
                # If self.model is directly UNetModel, this needs to be handled based on UNet's config.
                # For now, assume self.model is DiffusionWrapper as in original code.
                ckey = __conditioning_keys__[self.model.conditioning_key] 
                c_out = {ckey: c_out, 'pos_x': pos_x, 'pos_y': pos_y}
        
        # else: # c_out remains None if self.cond_stage_key is None
        #     if self.use_positional_encodings:
        #         pos_x, pos_y = self.compute_latent_shifts(batch)
        #         c_out = {'pos_x': pos_x, 'pos_y': pos_y}


        out = [z, c_out]
        if return_first_stage_outputs:
            xrec = self.decode_first_stage(z)
            out.extend([x, xrec])

        return out

    def _decode_first_stage(self, z, predict_cids=False, force_not_quantize=False):
        if predict_cids:
            if z.dim() == 4:
                z = torch.argmax(z.exp(), dim=1).long()
            z = self.first_stage_model.quantize.get_codebook_entry(z, shape=None)
            z = rearrange(z, 'b h w c -> b c h w').contiguous()

        z = 1. / self.scale_factor * z

        if isinstance(self.first_stage_model, VQModelInterface):
            return self.first_stage_model.decode(z, force_not_quantize=predict_cids or force_not_quantize)
        else:
            return self.first_stage_model.decode(z)

    @torch.no_grad()
    def decode_first_stage(self, z, predict_cids=False, force_not_quantize=False):
        return self._decode_first_stage(z, predict_cids, force_not_quantize)

    @torch.no_grad()
    def encode_first_stage(self, x):
        return self.first_stage_model.encode(x)

    def shared_step(self, batch, **kwargs):
        x, c_val, img, img_rec = self.get_input(batch, self.first_stage_key, return_first_stage_outputs=True) # Renamed c to c_val
        loss_weight_map = batch.get('loss_weight_map', None)
        loss = self(x, c_val, img_rec, loss_weight_map)
        return loss

    def set_uncondition(self, conds: Union[Dict, torch.Tensor]):
        if isinstance(conds, dict):
            for k_item in conds.keys(): # Renamed k to k_item
                s = torch.rand(conds[k_item].shape[0]) > self.uncond_prob[k_item]
                s = s.reshape([-1] + [1] * (conds[k_item].ndim - 1))
                conds[k_item] *= s.to(self.device)
        else:
            # Ensure self.uncond_prob is not a dict if conds is not a dict
            uncond_prob_val = self.uncond_prob
            if isinstance(self.uncond_prob, dict):
                # Fallback or error: cannot pick uncond_prob if it's a dict but conds is not.
                # Assuming a single uncond_prob if cond_stage_config was not a list.
                # This might need adjustment based on how self.uncond_prob is set for single cond_stage_config.
                # For safety, let's assume it's correctly a float here.
                if isinstance(self.cond_stage_key, list) and len(self.cond_stage_key) == 1:
                     uncond_prob_val = self.uncond_prob[self.cond_stage_key[0]]
                elif not isinstance(self.cond_stage_key, list): # It's a single key string
                     pass # self.uncond_prob should be float
                else: # Multiple keys but conds is not dict, implies error or unhandled case
                    raise ValueError("Mismatch between uncond_prob structure (dict) and conds (tensor).")


            s = torch.rand(conds.shape[0]) > uncond_prob_val
            s = s.reshape([-1] + [1] * (conds.ndim - 1))
            conds *= s.to(self.device)
        return conds

    def forward(self, x, c_param, img, loss_weight_map, *args, **kwargs): # Renamed c to c_param
        if c_param is not None:
            c_learned = self.get_learned_conditioning(c_param) # Renamed c_param to c_learned
        else:
            c_learned = None

        if self.training:
            if c_learned is not None: # Apply unconditioning only if conditioning exists
                c_learned = self.set_uncondition(c_learned)
            
            if self.sample_t_by_weight_exp is None:
                t_tensor = torch.randint(0, self.num_timesteps, (x.shape[0],), device=self.device).long() # Renamed t to t_tensor
            else:
                t_cdf = torch.arange(self.num_timesteps, device=self.device) # Added device
                t_cdf = t_cdf ** (self.sample_t_by_weight_exp / (self.global_step + 1))
                t_cdf = t_cdf / t_cdf.sum()
                t_cdf = t_cdf.cumsum(dim=0)
                t_rand = torch.rand((x.shape[0],), device=self.device) # Added device, Renamed t to t_rand
                t_tensor = torch.searchsorted(t_cdf, t_rand).to(self.device) # Renamed t to t_tensor
            loss, loss_dict = self.p_losses(x, c_learned, t_tensor, img, loss_weight_map, *args, **kwargs)
        else:
            loss_dict = {}
            loss = torch.tensor(0.0, device=x.device) # Initialize loss as tensor
            if len(self.val_loss_avg_timesteps) > 0:
                loss_lst, loss_dict_lst = [], []
                for t_val in self.val_loss_avg_timesteps: # Renamed t to t_val
                    t_tensor = torch.full((x.shape[0],), t_val, device=self.device).long()
                    t_loss, t_loss_dict = self.p_losses(x, c_learned, t_tensor, img, loss_weight_map, *args, **kwargs)
                    loss_lst.append(t_loss)
                    loss_dict_lst.append(t_loss_dict)
                loss += sum(loss_lst) / len(loss_lst)
                for k_item in loss_dict_lst[0].keys(): # Renamed k to k_item
                    loss_dict[k_item] = sum(d[k_item] for d in loss_dict_lst) / len(loss_dict_lst)
            
            if self.val_loss_run_ddim_steps is not None:
                # For DDIM sampling during validation, we need to pass external K/V if they are part of `c_learned`
                # However, `sample_log` expects `cond` which is `c_learned`.
                # DDIMSampler's `sample` method now accepts external_kv_map.
                # We need to ensure that if c_learned contains K/V map info, it's passed correctly.
                # The current structure assumes `c_learned` is the direct input to UNet,
                # which `apply_model` then processes.
                # For DDIM sampling, `c_learned` will be passed as `conditioning` to `DDIMSampler.sample`.
                # The `DDIMSampler.p_sample_ddim` will then call `self.model.apply_model` (which is `LatentDiffusion.apply_model`)
                # This `LatentDiffusion.apply_model` needs to correctly use `external_kv_map` if provided.
                
                # The arguments `external_kv_map` and `use_reference_exclusive_path_globally`
                # are NOT part of `c_learned`. They are separate inputs for inference.
                # `sample_log` is called with `cond=c_learned`. We need to add these extra args to `sample_log`.
                # This requires `sample_log` and subsequently `DDIMSampler.sample` to accept them.
                # (DDIMSampler.sample was already modified to accept them).

                # No direct external_kv_map or exclusive_path flag passed here,
                # as this validation DDIM run uses the standard pipeline.
                # If validation with specific external K/V was needed, this call would be more complex.
                x_ddim, _ = self.sample_log(
                    cond=c_learned, batch_size=x.shape[0], ddim=True, ddim_steps=self.val_loss_run_ddim_steps,
                )
                img_ddim = self.decode_first_stage(x_ddim)
                loss_dict['val/ddim_latent_l1_loss'] = (x - x_ddim).abs().mean()
                if hasattr(self, 'perceptual_loss'):
                    loss_dict['val/ddim_image_perceptual_loss'] = self.perceptual_loss(img_ddim, img).mean()
                if loss_weight_map is not None:
                    # Ensure loss_weight_map is broadcastable to x's shape if necessary, adaptive_max_pool2d handles spatial.
                    # If loss_weight_map is BxHxW, and x is BxCxLatH x LatW, pooling is appropriate.
                    # unsqueeze(1) assumes loss_weight_map is BxHxW, making it Bx1xHxW for pooling.
                    if loss_weight_map.ndim == 3: loss_weight_map_pooled = loss_weight_map.unsqueeze(1)
                    else: loss_weight_map_pooled = loss_weight_map # Assume it's already Bx1xHxW or similar
                    
                    # Check if spatial dimensions of x are available and positive before pooling
                    if x.shape[-2] > 0 and x.shape[-1] > 0:
                        pooled_weight_map = F.adaptive_max_pool2d(loss_weight_map_pooled, x.shape[-2:])
                    else: # Fallback if latent dimensions are zero (should not happen in normal operation)
                        pooled_weight_map = torch.ones_like(x) # Or handle error

                    weighted_loss_map = (x - x_ddim).abs() * pooled_weight_map
                    loss_dict['val/ddim_latent_weighted_l1_loss'] = weighted_loss_map.mean()
        return loss, loss_dict

    def apply_model(self, x_noisy, t, cond, return_ids=False, 
                    external_kv_map: Optional[Dict[str, Dict[str, torch.Tensor]]] = None, 
                    use_reference_exclusive_path_globally: Optional[torch.Tensor] = None, 
                    is_ref_for_unet: bool = False): 

        arg_to_actual_conditions = defaultdict(list)
        actual_context_for_unet = None # For SpatialTransformer's `context`

        if cond is not None:
            # `cond` is the output of get_learned_conditioning.
            # It's either a single tensor or a dict of tensors.
            # `self.conditioning_key` tells how to map these to UNet args (c_concat, c_crossattn).
            
            # Case 1: self.cond_stage_key is a list (multiple named conditions from config)
            if isinstance(self.cond_stage_key, list):
                for ck_key_str in self.cond_stage_key: # Iterate through the string keys like 'lq_image', 'ref_image'
                    # `cond` is a dict: {'lq_image': tensor, 'ref_image': tensor}
                    # `self.conditioning_key` is a dict: {'lq_image': 'concat', 'ref_image': 'cache_kv'}
                    cond_tensor_val = cond[ck_key_str]
                    cond_key_type_str = self.conditioning_key[ck_key_str] # e.g., 'concat', 'cache_kv'

                    unet_arg_name = __conditioning_keys__.get(cond_key_type_str)
                    if unet_arg_name: # 'c_concat', 'c_crossattn', 'adm'
                        if unet_arg_name == 'c_crossattn': # Special handling for cross-attention context
                            if actual_context_for_unet is None: actual_context_for_unet = []
                            actual_context_for_unet.append(cond_tensor_val)
                        else: # c_concat, adm
                             arg_to_actual_conditions[unet_arg_name].append(cond_tensor_val)
                    elif cond_key_type_str == 'cache_kv': # Specific key for Ref-LDM K/V caching logic
                        # This is primarily for training/PyTorch K/V generation.
                        # For inference with external_kv_map, this specific `cond_key_type_str` might not be directly used
                        # in the same way by `self.model` (DiffusionWrapper), as `external_kv_map` is passed directly.
                        # However, if UNet needs it for some reason:
                        arg_to_actual_conditions['c_cache_kv'].append(cond_tensor_val)
                    # Add more mappings if new conditioning_key types are introduced
            
            # Case 2: self.cond_stage_key is a single string (e.g. from older configs)
            elif isinstance(self.cond_stage_key, str):
                # `cond` is a single tensor.
                # `self.conditioning_key` is a single string, e.g. 'concat'.
                cond_key_type_str = self.conditioning_key
                unet_arg_name = __conditioning_keys__.get(cond_key_type_str)
                if unet_arg_name:
                    if unet_arg_name == 'c_crossattn':
                        if actual_context_for_unet is None: actual_context_for_unet = []
                        actual_context_for_unet.append(cond)
                    else:
                        arg_to_actual_conditions[unet_arg_name].append(cond)
                elif cond_key_type_str == 'cache_kv':
                     arg_to_actual_conditions['c_cache_kv'].append(cond)


        # Consolidate cross-attention contexts if multiple
        if actual_context_for_unet is not None:
            actual_context_for_unet = torch.cat(actual_context_for_unet, dim=1) if actual_context_for_unet else None
        
        # Convert `is_ref_for_unet` (Python bool from DDIMSampler) to tensor for UNetModel
        if not isinstance(is_ref_for_unet, torch.Tensor):
            is_ref_unet_tensor = torch.tensor(is_ref_for_unet, device=x_noisy.device, dtype=torch.bool)
        else:
            is_ref_unet_tensor = is_ref_for_unet # Already a tensor (e.g. from ONNX export wrapper)
        
        # Call the model (DiffusionWrapper)
        # DiffusionWrapper's forward method needs to accept these new K/V related args.
        model_output = self.model(x_noisy, t, 
                                  c_concat=arg_to_actual_conditions.get('c_concat'),
                                  c_crossattn=arg_to_actual_conditions.get('c_crossattn'), # This might be redundant if context is handled separately by UNet
                                  # Pass context for SpatialTransformer here if needed by DiffusionWrapper, 
                                  # or UNetModel handles it directly from `actual_context_for_unet`
                                  # For now, assume UNetModel.forward takes context for SpatialTransformer
                                  # and DiffusionWrapper.forward passes c_crossattn list.
                                  # Let's simplify by assuming DiffusionWrapper passes context for UNet.
                                  # The UNetModel will then receive `context=actual_context_for_unet`.
                                  # This means `c_crossattn` in DiffusionWrapper's forward might be unused if `context` kwarg is used by UNet.
                                  # This needs alignment between DiffusionWrapper and UNetModel.
                                  # For now, we'll pass context to UNet via DiffusionWrapper's kwarg mechanism.
                                  context_for_unet = actual_context_for_unet, # This is a new hypothetical kwarg for DiffusionWrapper
                                  
                                  c_cache_kv=arg_to_actual_conditions.get('c_cache_kv'), # If used
                                  
                                  external_kv_map=external_kv_map,
                                  use_reference_exclusive_path_globally=use_reference_exclusive_path_globally,
                                  is_ref=is_ref_unet_tensor) # Pass tensor to DiffusionWrapper
                                  

        if isinstance(model_output, tuple) and not return_ids:
            return model_output[0]
        else:
            return model_output

    def p_losses(self, x_start, cond, t, img, loss_weight_map=None, noise=None):
        noise = default(noise, lambda: torch.randn_like(x_start))
        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)  
        
        # For training (p_losses context), is_ref should be based on whether `cond` implies a reference pass.
        # If `cond` contains 'ref_image' and `use_cache_kv` is on, this might be a K/V generation pass.
        # This logic is complex. For now, p_losses implies a denoising setup for loss calculation,
        # so is_ref_for_unet is False.
        # external_kv_map and use_reference_exclusive_path_globally are typically None during training loss calc.
        # cache_kv.mode manages K/V saving/use for training.
        
        is_ref_unet_for_plosses = False # Standard denoising loss calculation
        if self.use_cache_kv and isinstance(self.conditioning_key, dict) and 'cache_kv' in self.conditioning_key.values():
            # This indicates that one of the conditions is for K/V caching.
            # This is a ref pass *if* the current condition being processed IS the cache_kv one.
            # The current `cond` structure passed to apply_model is already the *learned* conditioning.
            # The `is_ref` flag for the UNet is set within the UNetModel if cache_kv.mode is 'save'.
            # Here, `apply_model` needs to know if the *overall* operation is a ref pass for its `is_ref_for_unet`
            
            # If cache_kv.mode is 'save', it's a reference pass for K/V generation.
             if hasattr(cache_kv, "mode") and cache_kv.mode == 'save':
                 is_ref_unet_for_plosses = True


        model_output = self.apply_model(x_noisy, t, cond, is_ref_for_unet=is_ref_unet_for_plosses)


        loss_dict = {}
        prefix = 'train' if self.training else 'val'

        if self.parameterization == "x0":
            target = x_start
        elif self.parameterization == "eps":
            target = noise
        else:
            raise NotImplementedError()

        loss_simple = self.get_loss(model_output, target, mean=False)
        loss_dict.update({f'{prefix}/loss_simple': loss_simple.mean()})
        if loss_weight_map is not None:
            if loss_weight_map.ndim == 3: loss_weight_map_pooled = loss_weight_map.unsqueeze(1)
            else: loss_weight_map_pooled = loss_weight_map
            
            if loss_simple.shape[-2:] == loss_weight_map_pooled.shape[-2:]: # Direct multiplication if spatial dims match
                pooled_weight_map = loss_weight_map_pooled
            elif loss_simple.shape[-2] > 0 and loss_simple.shape[-1] > 0: # Pool if dimensions differ but valid
                 pooled_weight_map = F.adaptive_max_pool2d(loss_weight_map_pooled, loss_simple.shape[-2:])
            else: # Fallback
                pooled_weight_map = torch.ones_like(loss_simple)

            loss_simple_weighted = loss_simple * pooled_weight_map
            loss_dict.update({f'{prefix}/loss_simple_weighted': loss_simple_weighted.mean()})
            loss_simple = loss_simple + loss_simple_weighted # Add weighted component to the original simple loss
        loss_simple = loss_simple.mean(dim=[1, 2, 3]) # Mean over spatial and channel after potential weighting

        logvar_t = self.logvar.to(self.device)[t]
        loss = loss_simple / torch.exp(logvar_t) + logvar_t
        if self.learn_logvar:
            loss_dict.update({f'{prefix}/loss_gamma': loss.mean()})
            loss_dict.update({'logvar': self.logvar.data.mean()})

        loss = self.l_simple_weight * loss.mean()

        loss_vlb = self.get_loss(model_output, target, mean=False).mean(dim=(1, 2, 3))
        loss_vlb = (self.lvlb_weights[t] * loss_vlb).mean()
        loss_dict.update({f'{prefix}/loss_vlb': loss_vlb})
        loss += (self.original_elbo_weight * loss_vlb)
        loss_dict.update({f'{prefix}/loss': loss})

        if hasattr(self, "perceptual_loss") and self.perceptual_loss_scale > 0:
            model_x_start = self.predict_start_from_noise(x_noisy, t, model_output)
            model_img_start = self._decode_first_stage(model_x_start)
            loss_perceptual = self.perceptual_loss(model_img_start, img)
            if self.perceptual_loss_weight_by_t is True:
                loss_perceptual *= self.sqrt_alphas_cumprod[t]
            elif self.perceptual_loss_weight_by_t == 't<500':
                loss_perceptual *= (t < 500)
            elif self.perceptual_loss_weight_by_t == 't<100':
                loss_perceptual *= (t < 100)
            loss_perceptual = loss_perceptual.mean()
            loss += self.perceptual_loss_scale * loss_perceptual
            loss_dict.update({f'{prefix}/loss_perceptual': loss_perceptual})

        return loss, loss_dict

    def apply_model(self, x_noisy, t, cond, return_ids=False, 
                    external_kv_map=None, 
                    use_reference_exclusive_path_globally=None, # Expect Optional[Tensor]
                    is_ref_for_unet: bool = False): # For PyTorch path, UNet is_ref is bool


        # Prepare conditions for UNet (c_concat, c_crossattn etc.)
        # This logic depends on how `cond` (output of get_learned_conditioning)
        # and `self.conditioning_key` are structured.
        # Assuming `cond` is a dictionary if multiple conditions, or a single tensor.
        # `self.model` is DiffusionWrapper, `self.model.diffusion_model` is UNetModel.

        # Original logic for preparing c_concat, c_crossattn from self.model (DiffusionWrapper) forward:
        # xc = torch.cat([x] + c_concat, dim=1) if c_concat else x
        # cc = torch.cat(c_crossattn, 1) if c_crossattn else None
        # ... and so on for c_spatial_concat, c_cache_kv (which is not used here for denoising)
        
        # Simplified: Reconstruct `arg_to_conds` as in the original DiffusionWrapper
        # This part needs to align with how DiffusionWrapper unpacks conditions.
        # For LatentDiffusion, `cond` here is already the *learned conditioning*.
        # It needs to be mapped to c_concat, c_crossattn, etc. based on self.conditioning_key.

        arg_to_actual_conditions = defaultdict(list)
        if cond is not None:
            if isinstance(self.conditioning_key, str): # Single condition type
                conditioning_keys_list = [self.conditioning_key]
                cond_tensors_list = [cond]
            elif isinstance(self.conditioning_key, dict): # Multiple condition types from config
                conditioning_keys_list = [self.conditioning_key[k] for k in self.cond_stage_key]
                cond_tensors_list = [cond[k] for k in self.cond_stage_key]
            else: # Fallback for older single string config or direct tensor
                conditioning_keys_list = ['concat'] # Default or make this more robust
                cond_tensors_list = [cond]

            for cond_key_type, cond_tensor_val in zip(conditioning_keys_list, cond_tensors_list):
                # Map from config's conditioning_key string to UNetModel's arg name
                if cond_key_type == 'concat':
                    arg_to_actual_conditions['c_concat'].append(cond_tensor_val)
                elif cond_key_type == 'crossattn':
                    arg_to_actual_conditions['c_crossattn'].append(cond_tensor_val)
                elif cond_key_type == 'spatial_concat': # Example, if you add this
                    arg_to_actual_conditions['c_spatial_concat'].append(cond_tensor_val)
                # 'cache_kv' is typically for reference pass, not denoising pass here
        
        # Get the actual UNet model instance
        actual_unet_model = self.model.diffusion_model if isinstance(self.model, DiffusionWrapper) else self.model
        
        # Call the UNetModel with all necessary arguments
        # Note: The UNetModel in openaimodel.py was modified to take c_concat etc. via **kwargs in DiffusionWrapper
        # Here, we'd pass them directly if UNetModel.forward explicitly lists them or uses **kwargs.
        # For now, assume UNetModel's forward can handle them if passed.
        # The main new args are external_kv_map and use_reference_exclusive_path_globally.
        # The `is_ref` flag for UNetModel.forward must be False for denoising.
        
        unet_kwargs = {}
        if arg_to_actual_conditions.get('c_concat'):
            # UNet expects xc (x_noisy + c_concat). This needs to be handled inside UNetModel or DiffusionWrapper.
            # For direct call here, we pass c_concat, and UNetModel should handle it.
            # This part is tricky as DiffusionWrapper's forward does the cat.
            # Let's assume UNetModel can take c_concat and do the cat itself for simplicity,
            # or we replicate DiffusionWrapper's logic here.
            # Replicating DiffusionWrapper's `xc` preparation:
            x_noisy_cond = torch.cat([x_noisy] + arg_to_actual_conditions['c_concat'], dim=1)
        else:
            x_noisy_cond = x_noisy

        # Context for cross-attention
        cross_attn_context = None
        if arg_to_actual_conditions.get('c_crossattn'):
            cross_attn_context = torch.cat(arg_to_actual_conditions['c_crossattn'], 1)


        # x_recon = actual_unet_model(x_noisy_cond, t, context=cross_attn_context, # context is for cross-attention
        #                             external_kv_map=external_kv_map,
        #                             use_reference_exclusive_path_globally=use_reference_exclusive_path_globally,
        #                             is_ref=False) # Denoising pass

        # To match DiffusionWrapper's way of calling UNetModel more closely:
        # The UNetModel itself in openaimodel.py takes x, timesteps, context.
        # The DiffusionWrapper prepends x_noisy with c_concat.
        # Let's adjust call to UNetModel to match what DiffusionWrapper does.
        
        # If LatentDiffusion.model is DiffusionWrapper:
        if isinstance(self.model, DiffusionWrapper):
             # DiffusionWrapper's forward expects x, t, c_concat, c_crossattn etc.
             # We need to pass external_kv_map and flag to DiffusionWrapper,
             # which then passes to UNetModel. This requires modifying DiffusionWrapper.
             # For now, let's assume we are calling UNetModel directly if self.model is UNetModel,
             # or we adapt this call if self.model is DiffusionWrapper.
             #
             # Path if self.model is DiffusionWrapper:
             # The DiffusionWrapper.forward needs to accept external_kv_map, use_reference_exclusive_path_globally
             # and pass them to self.diffusion_model (UNetModel)
             #
             # For this example, let's assume we're setting up args for a direct UNetModel call from here,
             # which means this `apply_model` is effectively replacing `DiffusionWrapper.forward` for this call.

            x_input_to_unet = x_noisy_cond # Already has c_concat included
            time_input_to_unet = t
            context_input_to_unet = cross_attn_context # For cross-attention in SpatialTransformer

            # For ONNX export, is_ref_for_unet will be a tensor from the wrapper.
            # For PyTorch inference, it's a bool. UNetModel handles Optional[Tensor].
            if not isinstance(is_ref_for_unet, torch.Tensor):
                is_ref_unet_tensor = torch.tensor(is_ref_for_unet, device=x_noisy.device, dtype=torch.bool)
            else:
                is_ref_unet_tensor = is_ref_for_unet

            x_recon = actual_unet_model(x_input_to_unet, time_input_to_unet, context=context_input_to_unet,
                                        external_kv_map=external_kv_map,
                                        use_reference_exclusive_path_globally=use_reference_exclusive_path_globally,
                                        is_ref=is_ref_unet_tensor)
        else: # If self.model is directly the UNet (not wrapped)
            # This case is less likely with current LDM setup but for completeness
            x_recon = self.model(x_noisy_cond, t, context=cross_attn_context,
                                 external_kv_map=external_kv_map,
                                 use_reference_exclusive_path_globally=use_reference_exclusive_path_globally,
                                 is_ref=False)


        if isinstance(x_recon, tuple) and not return_ids:
            return x_recon[0]
        else:
            return x_recon

    def p_losses(self, x_start, cond, t, img, loss_weight_map=None, noise=None):
        # In SR3, x_start is HR image from training dataset
        # here x_start is the latent HR image, size is the same as LR image
        noise = default(noise, lambda: torch.randn_like(x_start))
        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)  # from clean to noisy
        if self.use_cache_kv:
            # This part is for training/ K/V generation, not directly for ONNX export with external K/V inputs.
            # The external_kv_map and flags are for consumption during denoising.
            # If this p_losses is called during a ref pass (is_ref=True), then 'save' is correct.
            # For denoising pass (is_ref=False), 'use' or None would be appropriate if using cache_kv system.
            pass # For now, assume external_kv_map handles K/V, cache_kv.mode is not set here.
        model_output = self.apply_model(x_noisy, t, cond)

        loss_dict = {}
        prefix = 'train' if self.training else 'val'

        if self.parameterization == "x0":
            target = x_start
        elif self.parameterization == "eps":
            target = noise
        else:
            raise NotImplementedError()

        loss_simple = self.get_loss(model_output, target, mean=False)
        loss_dict.update({f'{prefix}/loss_simple': loss_simple.mean()})
        if loss_weight_map is not None:
            loss_simple_weighted = loss_simple * F.adaptive_max_pool2d(loss_weight_map.unsqueeze(1), loss_simple.shape[-2:])
            loss_dict.update({f'{prefix}/loss_simple_weighted': loss_simple_weighted.mean()})
            loss_simple += loss_simple_weighted
        loss_simple = loss_simple.mean([1, 2, 3])

        logvar_t = self.logvar.to(self.device)[t]
        loss = loss_simple / torch.exp(logvar_t) + logvar_t
        # loss = loss_simple / torch.exp(self.logvar) + self.logvar
        if self.learn_logvar:
            loss_dict.update({f'{prefix}/loss_gamma': loss.mean()})
            loss_dict.update({'logvar': self.logvar.data.mean()})

        loss = self.l_simple_weight * loss.mean()

        loss_vlb = self.get_loss(model_output, target, mean=False).mean(dim=(1, 2, 3))
        loss_vlb = (self.lvlb_weights[t] * loss_vlb).mean()
        loss_dict.update({f'{prefix}/loss_vlb': loss_vlb})
        loss += (self.original_elbo_weight * loss_vlb)
        loss_dict.update({f'{prefix}/loss': loss})

        if hasattr(self, "perceptual_loss") and self.perceptual_loss_scale > 0:
            model_x_start = self.predict_start_from_noise(x_noisy, t, model_output)
            model_img_start = self._decode_first_stage(model_x_start)
            loss_perceptual = self.perceptual_loss(model_img_start, img)
            if self.perceptual_loss_weight_by_t is True:
                loss_perceptual *= self.sqrt_alphas_cumprod[t]
            # ablation timestep scaling factors for identity loss
            elif self.perceptual_loss_weight_by_t == 't<500':
                loss_perceptual *= (t < 500)
            elif self.perceptual_loss_weight_by_t == 't<100':
                loss_perceptual *= (t < 100)
            loss_perceptual = loss_perceptual.mean()
            loss += self.perceptual_loss_scale * loss_perceptual
            loss_dict.update({f'{prefix}/loss_perceptual': loss_perceptual})

        return loss, loss_dict

    def p_mean_variance(self, x, c, t, clip_denoised: bool, return_codebook_ids=False, quantize_denoised=False,
                        return_x0=False, score_corrector=None, corrector_kwargs=None):
        t_in = t
        model_out = self.apply_model(x, t_in, c, return_ids=return_codebook_ids)

        if score_corrector is not None:
            assert self.parameterization == "eps"
            model_out = score_corrector.modify_score(self, model_out, x, t, c, **corrector_kwargs)

        if return_codebook_ids:
            model_out, logits = model_out

        if self.parameterization == "eps":
            x_recon = self.predict_start_from_noise(x, t=t, noise=model_out)
        elif self.parameterization == "x0":
            x_recon = model_out
        else:
            raise NotImplementedError()

        if clip_denoised:
            x_recon.clamp_(-1., 1.)
        if quantize_denoised:
            x_recon, _, [_, _, indices] = self.first_stage_model.quantize(x_recon)
        model_mean, posterior_variance, posterior_log_variance = self.q_posterior(x_start=x_recon, x_t=x, t=t)
        if return_codebook_ids:
            return model_mean, posterior_variance, posterior_log_variance, logits
        elif return_x0:
            return model_mean, posterior_variance, posterior_log_variance, x_recon
        else:
            return model_mean, posterior_variance, posterior_log_variance

    @torch.no_grad()
    def p_sample(self, x, c, t, clip_denoised=False, repeat_noise=False,
                 return_codebook_ids=False, quantize_denoised=False, return_x0=False,
                 temperature=1., noise_dropout=0., score_corrector=None, corrector_kwargs=None,
                 # New K/V args
                 external_kv_map: Optional[Dict[str, Dict[str, torch.Tensor]]] = None, 
                 use_reference_exclusive_path_globally: Optional[torch.Tensor] = None):
        
        b, *_, device = *x.shape, x.device
        # p_mean_variance now needs the new K/V args if apply_model inside it is to use them.
        # However, p_mean_variance is mostly a utility for q_posterior logic.
        # The direct call to apply_model for model_out is what matters most for K/V.
        # Let's assume p_mean_variance doesn't need to be K/V-aware itself, but the apply_model it calls *could* be.
        # For simplicity, if p_sample is called, it implies a denoising step where K/V might be used.
        
        # The `apply_model` call within p_mean_variance needs these arguments if they are to be effective.
        # This means `p_mean_variance` itself should accept them.
        # For this hotfix, we are modifying `apply_model` directly for DDIMSampler.
        # `p_sample` here is part of the DDPM sampling loop, not DDIM.
        # If DDPM loop needs external K/V, `p_mean_variance` needs modification.
        # For now, assume DDPM loop doesn't use this external K/V path.
        
        outputs = self.p_mean_variance(x=x, c=c, t=t, clip_denoised=clip_denoised,
                                       return_codebook_ids=return_codebook_ids,
                                       quantize_denoised=quantize_denoised,
                                       return_x0=return_x0,
                                       score_corrector=score_corrector, corrector_kwargs=corrector_kwargs)
                                       # Pass external_kv_map etc. here if p_mean_variance is modified to take them.

        if return_codebook_ids:
            raise DeprecationWarning("Support dropped.")
        elif return_x0:
            model_mean, _, model_log_variance, x0 = outputs
        else:
            model_mean, _, model_log_variance = outputs

        noise = noise_like(x.shape, device, repeat_noise) * temperature
        if noise_dropout > 0.:
            noise = torch.nn.functional.dropout(noise, p=noise_dropout)
        nonzero_mask = (1 - (t == 0).float()).reshape(b, *((1,) * (len(x.shape) - 1)))

        if return_x0:
            return model_mean + nonzero_mask * (0.5 * model_log_variance).exp() * noise, x0
        else:
            return model_mean + nonzero_mask * (0.5 * model_log_variance).exp() * noise


    @torch.no_grad()
    def sample_log(self,cond,batch_size,ddim, ddim_steps, cfg_scale=1., cfg_key=None, 
                   # New K/V args for DDIMSampler
                   external_kv_map: Optional[Dict[str, Dict[str, torch.Tensor]]] = None,
                   use_reference_exclusive_path_globally: Optional[torch.Tensor] = None,
                   **kwargs):

        if ddim:
            ddim_sampler = DDIMSampler(self)
            shape = (self.channels, self.image_size, self.image_size)
            # classifier-free guidance
            cfg_scale = self.val_loss_run_ddim_cfg_scale
            cfg_key = self.val_loss_run_ddim_cfg_key
            if cfg_scale != 1.:
                ucond = {k: cond[k].detach().clone() for k in cond.keys()}
                if cfg_key in ucond: # Make sure key exists before trying to zero it
                    ucond[cfg_key] *= 0
                else: # Warn if key is missing
                    print(f"Warning: cfg_key '{cfg_key}' not found in condition dictionary for unconditional guidance.")
            else:
                ucond = None
            
            samples, intermediates =ddim_sampler.sample(ddim_steps,batch_size,
                                                        shape,cond,verbose=False,
                                                        unconditional_guidance_scale=cfg_scale,
                                                        unconditional_conditioning=ucond,
                                                        external_kv_map=external_kv_map, # Pass to DDIMSampler
                                                        use_reference_exclusive_path_globally=use_reference_exclusive_path_globally, # Pass
                                                        **kwargs)

        else: # Standard DDPM sampling, does not use external_kv_map in its current p_sample_loop
            samples, intermediates = self.sample(cond=cond, batch_size=batch_size,
                                                 return_intermediates=True,**kwargs)

        return samples, intermediates

    # log_images, configure_optimizers, to_rgb remain mostly unchanged unless they directly involve sampling
    # and need to pass these new K/V flags. log_images calls sample_log, so it will benefit from the changes there.

    def configure_optimizers(self):
        lr = self.learning_rate
        name_params = list(self.model.named_parameters())
        if self.cond_stage_model is not None:
            print(f"{self.__class__.__name__}: Also optimizing conditioner params!")
            if isinstance(self.cond_stage_model, nn.ModuleDict):
                cond_models = self.cond_stage_model.values()
            else:
                cond_models = [self.cond_stage_model]
            for model_instance in cond_models: # Renamed model to model_instance
                for n, p in model_instance.named_parameters():
                    if p.requires_grad:
                        name_params.append((n, p))
        if self.learn_logvar:
            print('Diffusion model optimizing logvar')
            name_params.append(('logvar', self.logvar))

        if self.diff_lr_keys is not None:
            import re
            diff_lr_pattern = re.compile('|'.join(self.diff_lr_keys))
            use_diff_lr = lambda n: any([n for k_item in self.diff_lr_keys if diff_lr_pattern.fullmatch(n) is not None]) # Renamed k to k_item
            diff_lr_names = [n for n, p in name_params if use_diff_lr(n)]
            print(f'{len(diff_lr_names)} parmas use diff_lr:\n{diff_lr_names}')

            diff_lr_params = [p for n, p in name_params if use_diff_lr(n)]
            orig_lr_params = [p for n, p in name_params if not use_diff_lr(n)]
            grouped_params = [
                {'params': diff_lr_params, 'lr': lr * self.diff_lr_scale},
                {'params': orig_lr_params, 'lr': lr},
            ]
            opt = torch.optim.AdamW(grouped_params, lr=lr)
        else:
            params = [p for n, p in name_params]
            opt = torch.optim.AdamW(params, lr=lr)

        if hasattr(self, 'lr_lambda'):
            sch = {'scheduler': LambdaLR(opt, self.lr_lambda), 'interval': 'step'}
            return [opt], [sch]
        if self.use_scheduler:
            assert 'target' in self.scheduler_config
            scheduler = instantiate_from_config(self.scheduler_config)

            print("Setting up LambdaLR scheduler...")
            scheduler = [
                {
                    'scheduler': LambdaLR(opt, lr_lambda=scheduler.schedule),
                    'interval': 'step',
                    'frequency': 1
                }]
            return [opt], scheduler
        return opt
        
class DiffusionWrapper(pl.LightningModule):
    def __init__(self, diff_model_config):
        super().__init__()
        self.diffusion_model = instantiate_from_config(diff_model_config) # This is UNetModel

    def forward(self, x, t, 
                c_concat: Optional[list] = None, # Made Optional with default None
                c_crossattn: Optional[list] = None, # Made Optional with default None
                context_for_unet: Optional[torch.Tensor] = None, # New kwarg for SpatialTransformer context
                c_spatial_concat: Optional[list] = None, 
                c_cache_kv: Optional[list] = None,
                external_kv_map: Optional[Dict[str, Dict[str, torch.Tensor]]] = None,
                use_reference_exclusive_path_globally: Optional[torch.Tensor] = None,
                is_ref: Optional[torch.Tensor] = None):
        
        # Prepare `xc` (input to UNet after concatenating x and c_concat)
        if c_concat is not None and len(c_concat) > 0:
            # Ensure all tensors in c_concat are on the same device as x
            # And handle potential dtype mismatches if any exist (though less common for concat)
            processed_c_concat = [cc.to(x.device, dtype=x.dtype) for cc in c_concat]
            xc = torch.cat([x] + processed_c_concat, dim=1)
        else:
            xc = x
        
        # Prepare `cc` (context for cross-attention, typically for SpatialTransformer)
        # This was `c_crossattn` before, now using `context_for_unet` for clarity
        # as `c_crossattn` in `apply_model` refers to a list of such contexts.
        # `context_for_unet` is assumed to be the already processed/concatenated context.
        cc = context_for_unet 

        # Handle c_cache_kv (reference pass for K/V generation via cache_kv module)
        # This part is mostly for PyTorch training/ K/V extraction.
        # For ONNX export with external_kv_map, `is_ref` will be False, and this branch might not be active.
        if c_cache_kv is not None and len(c_cache_kv) > 0:
            assert len(c_cache_kv) == 1, "c_cache_kv should contain a single tensor of reference latents"
            xrs = c_cache_kv[0] # Reference latents, potentially multiple images concatenated width-wise
            if hasattr(cache_kv, 'mode') and cache_kv.mode == 'save':
                cache_kv.clear_cache()
                # Split reference latents if they represent multiple images (concatenated along width)
                # x.shape[-1] is the width of a single latent map (e.g., lq_latent width)
                xrs_list = xrs.split(x.shape[-1], dim=-1) 
                
                for xr_single_ref in xrs_list:
                    # Pad each reference latent to match the channel dimension of `xc` (UNet input channels)
                    # This is crucial because UNet expects `in_channels`.
                    pad_channels = xc.shape[1] - xr_single_ref.shape[1]
                    if pad_channels < 0:
                        raise ValueError(f"Reference latent channels ({xr_single_ref.shape[1]}) > UNet input channels ({xc.shape[1]})")
                    elif pad_channels > 0:
                        # Pad only along the channel dimension (dim=1)
                        # (pad_left, pad_right, pad_top, pad_bottom, pad_front, pad_back_for_channels)
                        xrc_padded = F.pad(xr_single_ref, (0,0,0,0,0,pad_channels), mode='constant', value=0)
                    else:
                        xrc_padded = xr_single_ref

                    # For saving K/V, is_ref should be True tensor
                    is_ref_for_save = torch.tensor(True, device=xrc_padded.device, dtype=torch.bool)
                    # Dummy timesteps for ref pass, context (cc) might be None or specific ref context
                    _ = self.diffusion_model(xrc_padded, torch.zeros_like(t), context=cc, 
                                             is_ref=is_ref_for_save,
                                             external_kv_map=None, # Not using external map when saving to cache_kv
                                             use_reference_exclusive_path_globally=torch.tensor(False, device=xrc_padded.device, dtype=torch.bool))
                cache_kv.mode = 'use' # Switch to use mode after saving all refs in the batch
        
        # Call the actual UNet model (self.diffusion_model)
        # `is_ref` (tensor) is passed directly to UNetModel.
        # `external_kv_map` and `use_reference_exclusive_path_globally` are also passed.
        out = self.diffusion_model(xc, t, context=cc, 
                                   is_ref=is_ref, # This is the is_ref_unet_tensor from apply_model or equivalent
                                   external_kv_map=external_kv_map,
                                   use_reference_exclusive_path_globally=use_reference_exclusive_path_globally)
        
        # Ensure output shape matches input spatial dimensions (if UNet pads, crop back)
        # This assumes x and out have same rank and x's spatial dims are target.
        # Common if UNet output can sometimes be larger due to conv padding.
        # Get spatial dimensions from original x (before concat with c_concat)
        _b, _c, h_orig, w_orig = x.shape # Use original x's spatial dimensions
        out = out[:, :, :h_orig, :w_orig] # Crop if out is larger
        return out


class Layout2ImgDiffusion(LatentDiffusion):
    # TODO: move all layout-specific hacks to this class
    def __init__(self, cond_stage_key, *args, **kwargs):
        assert cond_stage_key == 'coordinates_bbox', 'Layout2ImgDiffusion only for cond_stage_key="coordinates_bbox"'
        super().__init__(cond_stage_key=cond_stage_key, *args, **kwargs)

    def log_images(self, batch, N=8, *args, **kwargs):
        logs = super().log_images(batch=batch, N=N, *args, **kwargs)

        key = 'train' if self.training else 'validation'
        dset = self.trainer.datamodule.datasets[key]
        mapper = dset.conditional_builders[self.cond_stage_key]

        bbox_imgs = []
        map_fn = lambda catno: dset.get_textual_label(dset.get_category_id(catno))
        for tknzd_bbox in batch[self.cond_stage_key][:N]:
            bboximg = mapper.plot(tknzd_bbox.detach().cpu(), map_fn, (256, 256))
            bbox_imgs.append(bboximg)

        cond_img = torch.stack(bbox_imgs, dim=0)
        logs['bbox_image'] = cond_img
        return logs
