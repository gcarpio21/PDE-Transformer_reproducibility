import fsspec, h5py, numpy as np, json, os, random

BASE = ("https://sdsc-users.flatironinstitute.org/~polymathic/data/the_well/datasets/"
        "euler_multi_quadrants_periodicBC/data/")
GASES = ["1.13_C3H8_16", "1.22_C2H6_15", "1.3_CO2_20", "1.33_H2O_20", "1.365_Dry_air_1000",
         "1.4_Dry_air_20", "1.404_H2_100_Dry_air_-15", "1.453_H2_-76", "1.597_H2_-181",
         "1.76_Ar_-180"]
ROOT = "dataset/euler"
os.makedirs(ROOT, exist_ok=True)
SPLITS = ("train", "valid", "test")
N = {"train": 42, "valid": 8, "test": 10}
PER = {"train": 400, "valid": 50, "test": 50}
FRAMES, SEED = 30, 0

SETUP = {
    "PDE": "euler", 
    "Dimension": 2,
    "Fields Scheme": "edpMM",
    "Fields": ["Energy", "Density", "Pressure", "Momentum X", "Momentum Y"],
    "Constants": ["Gamma"],
    "Boundary Conditions": ["periodic"] * 4,
    "Boundary Conditions Order": ["x negative", "x positive", "y negative",
                                  "y positive"],
    "Dt": 1.0,
    "Domain Extent": [0.0, 1.0],
    "Resolution": [512, 512],
    "Time Steps": FRAMES,
}

rng = random.Random(SEED)
fs = fsspec.filesystem("http")

def draw(n, per):
    pool = [(gas, t) for gas in GASES for t in range(per)]
    return rng.sample(pool, n)  

for split, n in N.items():
    picks = draw(n, PER[split])
    data = np.zeros((n, FRAMES, 5, 512, 512), np.float32)
    gammas = []
    rows = []
    for i, (gas, t) in enumerate(picks):
        url = f"{BASE}{split}/euler_multi_quadrants_periodicBC_gamma_{gas}.hdf5"
        with fs.open(url, "rb") as f, h5py.File(f, "r") as h:
            off = rng.randrange(0,101 - FRAMES + 1)
            sl = slice(off, off + FRAMES)
            gamma = float(h["scalars/gamma"][()])
            data[i, :, 0] = h["t0_fields/energy"][t, sl]
            data[i, :, 1] = h["t0_fields/density"][t, sl]
            data[i, :, 2] = h["t0_fields/pressure"][t, sl]
            momentum = h["t1_fields/momentum"][t, sl]
            data[i, :, 3] = momentum[..., 0]
            data[i, :, 4] = momentum[..., 1]

        gammas.append(gamma)
        rows.append(dict(url=url, gamma=gamma, traj=t, offset=off))
        print(f"{split} {i+1}/{n} gamma={gamma:.3f}, traj={t}, offset={off}", flush=True)

    path = f"{ROOT}/euler_multi_quadrants_periodicBC_{split}.hdf5"
    with h5py.File(path, "w") as out:
        sims = out.create_group("sims")
        for k, v in SETUP.items():
            sims.attrs[k] = v
        for i, (gas, t) in enumerate(picks):
            ds = sims.create_dataset(f"sim{i}", data=data[i])
            ds.attrs["Gamma"] = gammas[i]

    with open(f"{ROOT}/euler_multi_quadrants_periodicBC_{split}.json", "w") as f:
        json.dump(rows, f, indent=1)
    print(split, data.shape)
