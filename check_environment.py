"""Verify the research project's Python environment and GPU support."""

import sys
from importlib.metadata import version

import cv2
import torch
from rfdetr import RFDETRNano


def main() -> None:
    print(f"Interpreter: {sys.executable}")
    print(f"Python: {sys.version.split()[0]}")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA runtime: {torch.version.cuda}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"RF-DETR: {version('rfdetr')}")
    print(f"OpenCV: {cv2.__version__}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in the selected interpreter.")

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    result = torch.ones(2, device="cuda") + 1
    print(f"CUDA calculation: {result.tolist()}")
    print(f"RF-DETR Nano import: {RFDETRNano.__name__}")
    print("Environment check passed.")


if __name__ == "__main__":
    main()
