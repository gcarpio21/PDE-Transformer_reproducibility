import fsspec, h5py, numpy as np, json, os, random

BASE = ("https://sdsc-users.flatironinstitute.org/~polymathic/data/the_well/datasets/shear_flow/data/")
PAIRS = [(re, sc) for re in ("1e4", "5e4", "1e5", "5e5") for sc in ("1e-1", "2e-1", "5e-1", "1e0", "2e0", "5e0", "1e1")]
ROOT = "dataset/well"
os.makedirs(ROOT, exist_ok=True)
SPLITS = ("train", "valid", "test")
N = {"train": 42, "valid": 8, "test": 10}
PER = {"train": 32, "valid": 4, "test": 4}
FRAMES, SEED = 30, 0

SETUP = {
    "PDE": "Navier-Stokes: Shear Flow",
    "Dimension": 2,
    "Fields Scheme": "dpVV",
    "Fields": ["Density", "Pressure", "Velocity X", "Velocity Y"],
    "Constants": ["Reynolds Number", "Schmidt Number"],
    "Boundary Conditions": ["periodic"] * 4,
    "Boundary Conditions Order": ["x negative", "x positive", "y negative", "y positive"],
    "Dt": 0.1,
    "Domain Extent": [1, 2],
    "Resolution": [256, 512],
    "Time Steps": FRAMES,
}

rng = random.Random(SEED)  
fs = fsspec.filesystem("http")

def draw(n, per):
    pool = [(re, sc, t) for (re, sc) in PAIRS for t in range(per)]
    return rng.sample(pool, n)  

for split, n in N.items():
    picks = draw(n, PER[split])
    data = np.zeros((n, FRAMES, 4, 256, 512), np.float32)
    rows = []
    for i, (re, sc, t) in enumerate(picks):
        url = f"{BASE}{split}/shear_flow_Reynolds_{re}_Schmidt_{sc}.hdf5"
        with fs.open(url, "rb") as f, h5py.File(f, "r") as h:
            off = rng.randrange(0,200 - FRAMES + 1)
            sl = slice(off, off + FRAMES)
            data[i, :, 0] = h["t0_fields/tracer"][t, sl]
            data[i, :, 1] = h["t0_fields/pressure"][t, sl]
            data[i, :, 2:] = np.transpose(h["t1_fields/velocity"][t, sl], (0,3,1,2))  
            rows.append(dict(url=url, reynolds=re, schmidt=sc, traj=t, offset=off))

    path = f"{ROOT}/shear_flow_{split}.hdf5"
    with h5py.File(path, "w") as out:
        sims = out.create_group("sims")
        for k, v in SETUP.items():
            sims.attrs[k] = v
        for i, (re, sc, t) in enumerate(picks):
            ds = sims.create_dataset(f"sim{i}", data=data[i])
            ds.attrs["Reynolds Number"] = float(re)
            ds.attrs["Schmidt Number"] = float(sc)

    with open(f"{ROOT}/shear_flow_{split}.json", "w") as f:
        json.dump(rows, f, indent=1)
    print(split, data.shape)
