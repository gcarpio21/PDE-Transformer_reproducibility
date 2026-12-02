import argparse 
import json
import os
import sys
import time

os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
os.environ.setdefault("MIOPEN_FIND_ENFORCE", "NONE")

import lightning
import pandas as pd
import torch
import torch.distributed as dist
from lightning.pytorch.loggers import CSVLogger

from pdetransformer.callback import EmaGradClip
from pdetransformer.core.mixed_channels import PDETransformer as PDETransformerMC
from pdetransformer.core.mixed_channels import SingleStepSupervised
from pdetransformer.core.separate_channels import PDETransformer as PDETransformerSC
from pdetransformer.core.separate_channels import Supervised
from pdetransformer.data import MultiDataModule
from pdetransformer.metric import SimulationMSE

if not hasattr(dist, "is_initialized"):
    dist.is_initialized = lambda: False

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model"))
from resize_mc_embedder import resize_mc_embedder

NUM_FRAMES = 29
TRIM_START = 1
N_SCORED = NUM_FRAMES - TRIM_START
CHANNELS = 5

CONFIGS = {
    "sc-pretrained": ("FT-SC-EULER", "euler_ft_sc"),
    "sc-scratch": ("FT-SC-SCRATCH-EULER", "euler_ft_sc_scratch"),
    "mc-pretrained": ("FT-MC-EULER", "euler_ft_mc"),
    "mc-scratch": ("FT-MC-SCRATCH-EULER", "euler_ft_mc_scratch"),
}

FLAGS = {"configuration": "--configuration", "steps": "--steps", "accum": "--accum",
         "lr": "--lr", "seed": "--seed", "trial_id": "--trial-id",
         "downsample": "--downsample"}

def build(config, lr):
    if config == "sc-pretrained":
        model = PDETransformerSC.from_pretrained("thuerey-group/pde-transformer", subfolder="sc-s")
        module = Supervised(model, timesteps=2, patch_size=4)
    elif config == "sc-scratch":
        model = PDETransformerSC(sample_size=256, num_timesteps=2, type="PDE-S", patch_size=4, periodic=True, carrier_token_active=False)
        module = Supervised(model, timesteps=2, patch_size=4)
    elif config == "mc-pretrained":
        model = PDETransformerMC.from_pretrained("thuerey-group/pde-transformer", subfolder="mc-s")
        model, _ = resize_mc_embedder(model, CHANNELS)
        module = SingleStepSupervised(model)
    elif config == "mc-scratch": 
        model = PDETransformerMC(sample_size=128, in_channels=CHANNELS, out_channels=CHANNELS, type="PDE-S", patch_size=4, periodic=True, carrier_token_active=False)
        module = SingleStepSupervised(model)
    else:
        raise ValueError(f"unknown config {config}")

    module.learning_rate = lr
    return module

def test(module, dm):
    module.eval()
    module.to("cuda")
    metric = SimulationMSE(frequency=1, num_tasks=1, max_length=100, normalized=True)
    for batch in dm.test_dataloader():
        labels = batch["loading_metadata"]["dataset_idx"].flatten()
        vid, ref = module.predict(batch, device="cuda", num_frames=NUM_FRAMES)
        metric.update(torch.from_numpy(vid)[:, TRIM_START:], torch.from_numpy(ref)[:, TRIM_START:], labels)
    curve = metric.compute()[0]
    times = metric.times
    return [float(curve[times.index(t)]) for t in range(N_SCORED)], float(curve[[times.index(t) for t in range(20)]].mean())

def make_dm(downsample):
    return MultiDataModule(
        path_index={"2D_WELL": "dataset/euler"},
        dataset_names=["euler_multi_quadrants_periodicBC"],
        dataset_type="2D_WELL",
        unrolling_steps = 1,
        test_unrolling_steps = 29,
        batch_size = 1,
        num_workers = 0,
        normalize_data="mean-std",
        normalize_const="mean-std",
        max_channels=CHANNELS,
        downsample_factor=downsample,
        different_resolution_strategy="none",
    )

def main(args):
    lightning.seed_everything(args.seed, workers=True)

    dm = make_dm(args.downsample)
    module = build(args.configuration, args.lr)
    module.save_hyperparameters(ignore=["model"])

    logger = CSVLogger("logs", name=args.configuration)

    trainer = lightning.Trainer(
        max_steps=args.steps,
        accumulate_grad_batches=args.accum,
        devices=1,
        accelerator="gpu",
        precision="32-true",
        enable_checkpointing=False,
        logger=logger,
        num_sanity_val_steps=0,
        check_val_every_n_epoch=None,
        val_check_interval=args.accum *50,
        callbacks = [EmaGradClip()],
    )

    t0 = time.perf_counter()
    trainer.fit(module, datamodule=dm)
    per_step, first_20 = test(module, dm)

    metrics = pd.read_csv(os.path.join(logger.log_dir, "metrics.csv"))
    val_rows = (metrics[metrics["val/loss_epoch"].notna()]
                if "val/loss_epoch" in metrics else metrics.iloc[0:0])
    loss_col = next((c for c in ("loss_step", "loss", "loss_epoch") if c in metrics), None)
    trial_id, stem = CONFIGS[args.configuration]

    result = {
        "configuration": args.configuration,
        "trial_id": args.trial_id or trial_id,
        "steps": args.steps,
        "accum": args.accum,
        "learning_rate": args.lr,
        "downsample": args.downsample,
        "loss" : metrics[loss_col].dropna().tolist() if loss_col else [],
        "val_loss": ([] if val_rows.empty else
                     [{"step": int(s), "loss": float(v)}
                      for s, v in zip(val_rows["step"], val_rows["val/loss_epoch"])]),
        "nrmse_per_step": per_step,
        "nrmse_first_20": first_20,
        "data": "dataset/euler",
        "args": " ".join(f"{FLAGS[k]} {v}" for k, v in vars(args).items() if v is not None),
        "seed": args.seed,
        "wall_seconds": round(time.perf_counter() - t0, 1),
    }   

    os.makedirs("results", exist_ok=True)
    torch.save(module.state_dict(), f"results/{stem}.pt")
    with open(f"results/{stem}.json", "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k not in ("loss", "nrmse_per_step")}, indent=2))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--configuration", choices=CONFIGS.keys(), required=True)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--trial-id", type=str, default=None)
    parser.add_argument("--downsample", type=int, default=1, choices=(1, 2))
    args = parser.parse_args()
    main(args)
  