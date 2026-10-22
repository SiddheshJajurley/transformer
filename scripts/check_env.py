"""Report the Python and PyTorch environment, and check that the expected device works.

Usage:
    uv run python scripts/check_env.py                 # development machine
    uv run python scripts/check_env.py --require-cuda  # training laptop
"""

import argparse
import platform
import sys

INSTALL_HINT = """\
Install PyTorch through exactly one extra:
  uv sync --extra cpu    (development machine)
  uv sync --extra cuda   (training laptop)"""


def main() -> int:
    parser = argparse.ArgumentParser(description="Report the Python and PyTorch environment.")
    parser.add_argument(
        "--require-cuda",
        action="store_true",
        help="exit with an error unless a CUDA GPU is usable",
    )
    args = parser.parse_args()

    print(f"Python      : {sys.version.split()[0]} ({sys.executable})")
    print(f"Platform    : {platform.platform()}")

    # Imported here, not at the top, so a missing torch prints instructions instead of a traceback.
    try:
        import torch
    except ImportError:
        print(f"PyTorch     : not installed\n\n{INSTALL_HINT}")
        return 1

    print(f"PyTorch     : {torch.__version__}")
    # The CUDA version the wheel was compiled against; None means a CPU-only build.
    print(f"CUDA build  : {torch.version.cuda or 'none (CPU-only build)'}")
    print(f"CPU threads : {torch.get_num_threads()}")

    if not torch.cuda.is_available():
        print("CUDA GPU    : not available")
        if args.require_cuda:
            print("\nERROR: --require-cuda was given, but no usable CUDA GPU was found.")
            if torch.version.cuda is None:
                print("This is the CPU-only PyTorch build. On the training laptop run:")
                print("  uv sync --extra cuda")
            else:
                print("PyTorch has CUDA support, so check the NVIDIA driver with: nvidia-smi")
            return 1
        return 0

    props = torch.cuda.get_device_properties(0)
    print(f"CUDA GPU    : {props.name}")
    print(f"VRAM        : {props.total_memory / 1024**3:.1f} GiB")
    print(f"Compute cap.: sm_{props.major}{props.minor}")
    print(f"bfloat16    : {'supported' if torch.cuda.is_bf16_supported() else 'not supported'}")

    # Launching a real kernel catches driver/runtime problems that is_available() can miss.
    x = torch.randn(256, 256, device="cuda")
    (x @ x).sum().item()
    print("GPU matmul  : ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
