import torch

from pdetransformer.core.mixed_channels import PDETransformer

FIELDS = ["density", "pressure", "velocity_x", "velocity_y"]

def resize_mc_embedder(model, channels=4, channel_order=None):
    inner = model.model
    old_in = tuple(inner.x_embedder.proj.weight.shape)
    old_out = tuple(inner.final_layer.out_proj.weight.shape)
    before = sum(p.numel() for p in model.parameters())

    w = inner.x_embedder.proj.weight
    conv = torch.nn.Conv2d(channels, w.shape[0], w.shape[2], w.shape[3])
    conv.weight.data[:, :w.shape[1]] = w
    conv.weight.data[:, w.shape[1]:] = 0
    conv.bias.data = inner.x_embedder.proj.bias.data
    inner.x_embedder.proj = conv
    inner.in_channels = channels

    old = inner.final_layer.out_proj
    w, b = old.weight.data, old.bias.data
    p, c_old = inner.patch_size, inner.out_channels
    new = torch.nn.Conv2d(w.shape[1], channels * p * p, 3, padding=1)
    w2 = torch.zeros(channels * p * p, *w.shape[1:])
    b2 = torch.zeros(channels * p * p)
    for ph in range(p):
        for pw in range(p):
            for c in range(c_old):
                src = (ph * p + pw) * c_old + c
                dst = (ph * p + pw) * channels + c
                w2[dst] = w[src]
                b2[dst] = b[src]
    new.weight.data = w2
    new.bias.data = b2
    inner.final_layer.out_proj = new
    inner.out_channels = channels

    model.in_channels = channels
    model.out_channels = channels
    model.register_to_config(in_channels=channels, out_channels=channels)

    after = sum(p.numel() for p in model.parameters())
    report = {
        "old_in": old_in,
        "new_in": tuple(inner.x_embedder.proj.weight.shape),
        "old_out": old_out,
        "new_out": tuple(inner.final_layer.out_proj.weight.shape),
        "copied_input_slices": list(range(old_in[1])),
        "zeroed_input_slices": list(range(old_in[1], channels)),
        "copied_output_rows": [((ph * p + pw) * c_old +c, (ph * p + pw) * channels + c) 
                               for ph in range(p) for pw in range(p) for c in range(c_old)],
        "added_parameters": after - before,
        "channel_order": channel_order or FIELDS,
    }
    return model, report

def assert_parameter_delta(report, total_params):
    added = report["added_parameters"]
    expected = 3072 + 55328
    assert added == expected, f"expected +{expected} added parameters, got +{added}"
    assert abs(added / total_params - 0.00176) < 1e-5, "delta is not 0.176% of the model"

if __name__ == "__main__":
    model = PDETransformer.from_pretrained("thuerey-group/pde-transformer", subfolder="mc-s")
    total = sum(p.numel() for p in model.parameters())
    model, report = resize_mc_embedder(model, channels=4)
    assert_parameter_delta(report, total)
    for k in ("old_in", "new_in", "old_out", "new_out", "added_parameters"):
        print(f"{k}: {report[k]}")

    x = torch.randn(1, 4, 64, 64)
    with torch.no_grad():
        out = model(x, class_labels=torch.tensor([25])).sample
    print("output shape:", tuple(out.shape))
    print("channels 2-3 all zero at init:", bool((out[:, 2:] == 0).all()))