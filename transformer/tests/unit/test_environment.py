"""Smoke tests: the package imports from the source tree, and PyTorch computes correctly."""

from pathlib import Path

import pytest
import torch

import minirewrite


def test_package_is_imported_from_the_src_tree() -> None:
    # The editable install points Python at src/minirewrite. If this fails, an old copy
    # installed somewhere else is shadowing the code you are editing.
    assert Path(minirewrite.__file__).parent.parent.name == "src"


def test_cpu_matmul_matches_hand_computed_result() -> None:
    a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    b = torch.tensor([[5.0, 6.0], [7.0, 8.0]])
    # Row i of a dotted with column j of b, e.g. top-left = 1*5 + 2*7 = 19.
    expected = torch.tensor([[19.0, 22.0], [43.0, 50.0]])

    torch.testing.assert_close(a @ b, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU (training laptop)")
def test_cuda_matmul_matches_cpu() -> None:
    generator = torch.Generator().manual_seed(0)
    a = torch.randn(64, 32, generator=generator)
    b = torch.randn(32, 16, generator=generator)

    on_gpu = (a.to("cuda") @ b.to("cuda")).cpu()

    assert on_gpu.shape == (64, 16)
    # GPU kernels add the 32 products in a different order than the CPU does, and float
    # addition is not associative, so the last few bits can differ. Compare with a tolerance.
    torch.testing.assert_close(on_gpu, a @ b, rtol=1e-4, atol=1e-4)
