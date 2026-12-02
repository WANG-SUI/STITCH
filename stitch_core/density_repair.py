"""Internal diffusion repair of a spatial density image, followed by QMC decoding."""
from copy import deepcopy
from types import SimpleNamespace
import numpy as np
import torch
from .utils.checkpoint import write_checkpoint


class DensityRepair:
    """Prepare density inputs, train/load SinDiffusion, infer an image and decode cells."""

    def __init__(self, config):
        self.config = deepcopy(config)
        self.model = self.diffusion = None
        self.model_args = None
        self.history = []

    def prepare(self, adata=None):
        """Prepare raw Xenium input, or rasterize explicitly supplied prepared cells."""
        from .data.density import prepare_xenium_expression, rasterize_density
        if adata is None:
            adata = prepare_xenium_expression(self.config)
        return rasterize_density(adata, self.config)

    def _build_model(self, model_args=None):
        from ._vendor.sindiffusion.script_util import model_and_diffusion_defaults, create_model_and_diffusion
        settings = self.config.repair
        values = model_and_diffusion_defaults()
        values.update({key: getattr(settings, key) for key in (
            "image_size", "num_channels", "num_res_blocks", "num_head_channels",
            "channel_mult", "attention_resolutions", "diffusion_steps", "noise_schedule")})
        values.update(resblock_updown=False, use_scale_shift_norm=True, learn_sigma=False, use_fp16=False)
        if model_args is not None:
            values.update(model_args)
        self.model_args = values
        self.model, self.diffusion = create_model_and_diffusion(**values)
        self.model.to(self.config.runtime.device)
        return self

    def train(self):
        """Run the provided single-device trainer; data cropping and EMA stay internal."""
        from PIL import Image
        import pandas as pd
        from ._vendor.sindiffusion import logger
        from ._vendor.sindiffusion.image_datasets import load_data
        from ._vendor.sindiffusion.resample import create_named_schedule_sampler
        from ._vendor.sindiffusion.script_util import adjust_scales2image
        from ._vendor.sindiffusion.train_util import TrainLoop
        if self.model is None:
            self._build_model()
        self.model.train()
        settings, runtime = self.config.repair, self.config.runtime
        training = settings.training
        image_path = self.config.resolve(settings.image_dir) / settings.train_image_name
        image = np.asarray(Image.open(image_path).convert("RGB")).copy()
        real = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).float() / 255.
        scales = SimpleNamespace(min_size=training.min_size, max_size=training.max_size,
                                 scale_factor_init=training.scale_factor_init, nc_im=3,
                                 device=runtime.device)
        adjust_scales2image(real, scales)
        data = load_data(
            data_dir=str(image_path), batch_size=training.batch_size, image_size=settings.image_size,
            class_cond=False, random_crop=False, random_flip=False,
            scale_init=scales.scale1, scale_factor=scales.scale_factor,
            stop_scale=scales.stop_scale, current_scale=scales.stop_scale,
            use_crop=training.use_crop, min_valid_ratio=training.min_valid_ratio,
            size_step=training.patch_alignment, num_workers=training.num_workers,
            mask_path=str(self.config.resolve(settings.image_dir) / settings.mask_image_name))
        folder = self.config.resolve(settings.training_dir)
        resume = self.config.resolve(training.resume_checkpoint) if training.resume_checkpoint is not None else ""
        with logger.scoped_configure(dir=str(folder), format_strs=["csv"]):
            loop = TrainLoop(
                model=self.model, diffusion=self.diffusion, data=data,
                batch_size=training.batch_size, microbatch=training.microbatch,
                lr=training.lr, weight_decay=training.weight_decay, ema_rate=training.ema_rate,
                log_interval=training.log_interval, save_interval=training.save_interval,
                resume_checkpoint=str(resume), use_fp16=False,
                schedule_sampler=create_named_schedule_sampler(training.schedule_sampler, self.diffusion),
                lr_anneal_steps=training.iterations, device=runtime.device)
            loop.run_loop()
        self.history = pd.read_csv(folder / "progress.csv").to_dict("records")
        self.model.eval()
        return self

    @torch.no_grad()
    def infer(self):
        """Apply the original reverse-diffusion loop with known-region fusion."""
        from PIL import Image
        if self.model is None:
            raise RuntimeError("Train or load DensityRepair before inference.")
        self.model.eval()
        settings, device = self.config.repair, self.config.runtime.device
        folder = self.config.resolve(settings.image_dir)
        image = np.array(Image.open(folder / settings.train_image_name).convert("RGB"))
        base = (torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).float() / 127.5 - 1.).to(device)
        mask = np.array(Image.open(folder / settings.mask_image_name).convert("L"))
        mask = torch.from_numpy((mask > 128).astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)
        shape = tuple(base.shape)
        x = torch.randn(*shape, device=device)
        for index in range(self.model_args["diffusion_steps"] - 1, -1, -1):
            time = torch.tensor([index] * shape[0], device=device)
            output = self.diffusion.p_mean_variance(self.model, x, time, clip_denoised=True, model_kwargs={})
            fused = torch.where(mask > .5, base, output["pred_xstart"])
            mean, _, _ = self.diffusion.q_posterior_mean_variance(x_start=fused, x_t=x, t=time)
            noise = torch.randn_like(x)
            nonzero = (time != 0).float().view(-1, *([1] * (len(x.shape) - 1)))
            x = mean + nonzero * torch.exp(.5 * output["log_variance"]) * noise
        result = ((x + 1.) * 127.5).clamp(0, 255).to(torch.uint8)[0, 0].cpu().numpy()
        path = self.config.resolve(settings.filled_image)
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(result).save(path)
        return result

    def decode(self, filled_image=None, adata=None, seed=None):
        """Decode with the existing count/QMC/jitter rule; an explicit seed is optional."""
        from .data.density import decode_density
        return decode_density(self.config, filled_image, adata, seed)

    def save(self, path):
        return write_checkpoint(self.config.resolve(path), {
            "api_config": self.config, "model_state_dict": self.model.state_dict(),
            "model_args": self.model_args, "history": self.history})

    @classmethod
    def load(cls, path, config=None, device=None):
        """Load a public checkpoint or the original plain SinDiffusion state dictionary."""
        from .utils.checkpoint import read_checkpoint
        state, config = read_checkpoint(path, config, device)
        result = cls(config)._build_model(state.get("model_args"))
        result.model.load_state_dict(state.get("model_state_dict", state))
        result.history = state.get("history", [])
        result.model.eval()
        return result
