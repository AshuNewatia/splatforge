
import torch
import torch.nn as nn
import torch.nn.functional as F
import time

# -----------------------------
# Configuration
# -----------------------------
device = "cuda"
N = 128
H = W = 96
STEPS = 300

print("GPU:", torch.cuda.get_device_name(0))

# Pixel coordinates
y, x = torch.meshgrid(
    torch.linspace(0, 1, H, device=device),
    torch.linspace(0, 1, W, device=device),
    indexing="ij"
)

# -----------------------------
# Create target image
# -----------------------------
# A synthetic coloured object made from Gaussian blobs.
target = torch.zeros(3, H, W, device=device)

blobs = [
    (0.5, 0.5, 0.20, 0.20, (0.9, 0.1, 0.1)),
    (0.5, 0.3, 0.10, 0.10, (1.0, 0.7, 0.1)),
    (0.35, 0.6, 0.08, 0.12, (0.1, 0.4, 1.0)),
    (0.65, 0.6, 0.08, 0.12, (0.1, 0.8, 0.3)),
]

for cx, cy, sx, sy, color in blobs:
    g = torch.exp(
        -0.5 * (
            ((x - cx) / sx) ** 2 +
            ((y - cy) / sy) ** 2
        )
    )
    target += torch.tensor(
        color, device=device
    )[:, None, None] * g

target = target.clamp(0, 1)

# -----------------------------
# Gaussian parameters
# -----------------------------
positions = nn.Parameter(
    torch.rand(N, 2, device=device)
)

scales = nn.Parameter(
    torch.full((N, 2), 0.08, device=device)
)

colors = nn.Parameter(
    torch.rand(N, 3, device=device)
)

opacity = nn.Parameter(
    torch.full((N, 1), 0.5, device=device)
)

optimizer = torch.optim.Adam(
    [positions, scales, colors, opacity],
    lr=0.02
)

# -----------------------------
# Differentiable renderer
# -----------------------------
def render():
    px = positions[:, 0, None, None]
    py = positions[:, 1, None, None]

    sx = scales[:, 0, None, None].clamp(0.01, 0.3)
    sy = scales[:, 1, None, None].clamp(0.01, 0.3)

    dx = (x[None] - px) / sx
    dy = (y[None] - py) / sy

    gaussian = torch.exp(
        -0.5 * (dx.square() + dy.square())
    )

    weights = gaussian * opacity[:, :, None].clamp(0, 1)

    # Normalized additive splatting
    weights = weights / (
        1.0 + weights.sum(dim=0, keepdim=True)
    )

    image = torch.einsum(
        "nhw,nc->chw",
        weights,
        colors.clamp(0, 1)
    )

    return image.clamp(0, 1)


# -----------------------------
# Optimization
# -----------------------------
torch.cuda.synchronize()
start = time.time()

for step in range(STEPS):
    optimizer.zero_grad(set_to_none=True)

    rendered = render()

    loss = F.l1_loss(rendered, target)

    loss.backward()
    optimizer.step()

    with torch.no_grad():
        positions.clamp_(0, 1)
        scales.clamp_(0.01, 0.3)
        colors.clamp_(0, 1)
        opacity.clamp_(0, 1)

    if step % 50 == 0:
        print(
            f"Step {step:03d} | "
            f"Loss: {loss.item():.6f}"
        )

torch.cuda.synchronize()

print("\nOptimization complete!")
print("Final loss:", loss.item())
print("Time:", round(time.time() - start, 2), "seconds")
print(
    "GPU memory:",
    round(torch.cuda.max_memory_allocated() / 1024**2, 2),
    "MB"
)

# Save results
torch.save({
    "positions": positions.detach().cpu(),
    "scales": scales.detach().cpu(),
    "colors": colors.detach().cpu(),
    "opacity": opacity.detach().cpu()
}, "gaussian_result.pt")

print("Saved gaussian_result.pt")
