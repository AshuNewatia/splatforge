
import torch
import gsplat
import time

device = "cuda"

print("GPU:", torch.cuda.get_device_name(0))
print("gsplat:", gsplat.__file__)

# Create 1,000 3D Gaussians
N = 1000
means = torch.rand(N, 3, device=device) - 0.5
means[:, 2] += 3.0

# Identity rotations (w, x, y, z)
quats = torch.zeros(N, 4, device=device)
quats[:, 0] = 1.0

scales = torch.full((N, 3), 0.035, device=device)
opacities = torch.full((N,), 0.7, device=device)
colors = torch.rand(N, 3, device=device)

# Camera
viewmats = torch.eye(4, device=device)[None]

K = torch.tensor([
    [80.0, 0.0, 64.0],
    [0.0, 80.0, 64.0],
    [0.0, 0.0, 1.0]
], device=device)[None]

print("Rendering 3D Gaussians...")

torch.cuda.synchronize()
start = time.time()

rendered, alpha, metadata = gsplat.rasterization(
    means=means,
    quats=quats,
    scales=scales,
    opacities=opacities,
    colors=colors,
    viewmats=viewmats,
    Ks=K,
    width=128,
    height=128,
)

torch.cuda.synchronize()

print("SUCCESS!")
print("Rendered shape:", rendered.shape)
print("Alpha shape:", alpha.shape)
print("Time:", round(time.time() - start, 4), "seconds")
print(
    "GPU memory:",
    round(torch.cuda.max_memory_allocated() / 1024**2, 2),
    "MB"
)

# Save rendered image
from PIL import Image

image = (
    rendered[0].detach().clamp(0, 1).cpu().numpy() * 255
).astype("uint8")

Image.fromarray(image).save("gsplat_render.png")

print("Saved gsplat_render.png")
