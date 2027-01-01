
import torch
import time

device = "cuda"

print("GPU:", torch.cuda.get_device_name(0))

# Create tensors directly on GPU
a = torch.randn(2048, 2048, device=device)
b = torch.randn(2048, 2048, device=device)

torch.cuda.synchronize()
start = time.time()

c = torch.matmul(a, b)

torch.cuda.synchronize()

print("Matrix multiplication successful!")
print("Output shape:", c.shape)
print("Device:", c.device)
print("Time:", round(time.time() - start, 4), "seconds")

print("Allocated VRAM:",
      round(torch.cuda.memory_allocated() / 1024**2, 2), "MB")
