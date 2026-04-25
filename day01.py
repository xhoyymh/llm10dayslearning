#env_check
import sys
import torch
import transformers
import datasets
import accelerate

print("=" * 50)
print("Python executable:")
print(sys.executable)

print("=" * 50)
print("Package versions:")
print("torch:", torch.__version__)
print("transformers:", transformers.__version__)
print("datasets:", datasets.__version__)
print("accelerate:", accelerate.__version__)

print("=" * 50)
print("CUDA check:")
print("CUDA available:", torch.cuda.is_available())
print("PyTorch CUDA version:", torch.version.cuda)

if torch.cuda.is_available():
    print("GPU name:", torch.cuda.get_device_name(0))
    print("GPU memory allocated:", torch.cuda.memory_allocated(0) / 1024**3, "GB")
    print("GPU memory reserved:", torch.cuda.memory_reserved(0) / 1024**3, "GB")

    a = torch.randn(2048, 2048, device="cuda")
    b = torch.randn(2048, 2048, device="cuda")
    c = a @ b

    print("Matrix multiplication device:", c.device)
    print("GPU environment is ready.")
else:
    print("GPU not detected by PyTorch.")