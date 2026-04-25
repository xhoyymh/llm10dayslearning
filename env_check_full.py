#env_check
import torch

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("CUDA version used by PyTorch:", torch.version.cuda)

if torch.cuda.is_available():
    print("GPU count:", torch.cuda.device_count())
    print("GPU name:", torch.cuda.get_device_name(0))

    x = torch.randn(4096, 4096).cuda()
    y = torch.randn(4096, 4096).cuda()
    z = x @ y

    print("Tensor device:", z.device)
    print("GPU test passed.")
else:
    print("CUDA is not available. PyTorch is currently CPU-only.")