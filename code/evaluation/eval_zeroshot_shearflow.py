import argparse
import json
import os
import time

import torch
import torch.distributed as dist

from pdetransformer.core.separate_channels import PDETransformer, Supervised
from pdetransformer.data import MultiDataModule
from pdetransformer.metric import SimulationMSE

if not hasattr(dist, "is_initialized"):
    dist.is_initialized = lambda: False

NUM_FRAMES = 29
TRIM_START = 1
N_SCORED = NUM_FRAMES - TRIM_START

def main(steps, limit, out, downsample=1):
    step_size = 29
    patch_size = 4
    dm = MultiDataModule(
        path_index={"2D_WELL": "dataset/well"},
        dataset_names=["shear_flow"],
        dataset_type="2D_WELL",
        unrolling_steps = 1,
        test_unrolling_steps = step_size,
        batch_size = 1,
        num_workers = 0,
        normalize_data="mean-std",
        normalize_const="mean-std",
        max_channels=2,
        downsample_factor=downsample,
        different_resolution_strategy="none",
    )
    dm.setup("test")

    model = PDETransformer.from_pretrained("thuerey-group/pde-transformer", subfolder="sc-s").eval()
    module = Supervised(model, timesteps=2, patch_size=patch_size).eval().to("cuda")

    metric = SimulationMSE(frequency=1, num_tasks=1, max_length=N_SCORED, normalized=True)
    generator = torch.Generator(device="cuda").manual_seed(0)
    t0 = time.perf_counter()

    n = 0
    for batch in dm.test_dataloader():
        vid, ref = module.predict(batch, device="cuda", num_frames=NUM_FRAMES)
        pred = torch.from_numpy(vid)
        target = torch.from_numpy(ref)
        metric.update(pred[:, TRIM_START:], target[:, TRIM_START:], torch.zeros(pred.shape[0], dtype=torch.long))

        n += 1
        print(f"traj {n}: model nRMSE@1={float(metric.compute()[0, metric.times.index(1)]):.4f}", flush=True)
        if limit and n >= limit:
            break

    curve = metric.compute()[0]
    times = metric.times
    result = {
        "subfolder": "sc-s",
        "n_trajectories": n,
        "steps": steps,
        "steps_scored": N_SCORED,
        "downsample": downsample,
        "nrmse_per_step": [float(curve[times.index(t)]) for t in range(N_SCORED)],
        "nrmse_first_20": float(curve[[times.index(t) for t in range(min(steps, N_SCORED))]].mean()),
        "data": "dataset/well",
        "args": f"main({steps}, {limit}, {out!r}, downsample={downsample})",
        "seed": 0,
        "trial_id": "ZS-SC",
        "wall_seconds": round(time.perf_counter() - t0, 1),
    }
    print(json.dumps({k: v for k, v in result.items() if not k.endswith("per_step")}, indent=2))
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    print("wrote", out)

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--downsample", type=int, default=1, choices=(1, 2))
    p.add_argument("--out", default=None)
    a = p.parse_args()
    main(20, 0, a.out or ("results/zs_sc_128.json" if a.downsample == 2
                          else "results/zs_sc.json"), a.downsample)
