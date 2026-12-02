from pdetransformer.core.mixed_channels import PDETransformer as MC_PDETransformer
from pdetransformer.core.separate_channels import PDETransformer as SC_PDETransformer
import torch

CLASSES = {"SC": SC_PDETransformer, "MC": MC_PDETransformer}

def load_model(representation, subfolder, device = "cuda", dtype = torch.float32):
  model = CLASSES[representation].from_pretrained('thuerey-group/pde-transformer', subfolder=subfolder, torch_dtype=dtype)
  inner = model.model
  model = model.to(device)
  meta = {
    "representation": representation,
    "subfolder": subfolder,
    "class_path": f"{type(model).__module__}.{type(model).__name__}",
    "in_channels": inner.in_channels,
    "out_channels": inner.out_channels,
    "patch_size": inner.patch_size,
    "device": str(device),
    "dtype": str(dtype).replace("torch.", ""),
  }
  return model, meta
    
