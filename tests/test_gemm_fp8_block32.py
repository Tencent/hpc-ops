import pytest
import torch

import hpc


pytestmark = pytest.mark.skipif(torch.cuda.get_device_capability() != (9, 0), reason="SM90 only")
SHAPES = [(32768, 1280), (5120, 8192)]


@pytest.mark.parametrize("n,k", SHAPES)
def test_gemm_fp8_block32(n, k):
    # Small integers and powers of two keep every partial sum exact in FP32.
    # Vary both sets of scales to catch interchanged K blocks and output rows.
    gen = torch.Generator(device="cuda").manual_seed(42)

    def inputs(rows, scale_rows):
        values = torch.randint(-2, 3, (rows, k), device="cuda", dtype=torch.int8, generator=gen)
        shifts = torch.randint(0, 3, (scale_rows, k // 32), device="cuda", generator=gen)
        return values.to(torch.float8_e4m3fn), (1 << shifts).float()

    w, sw = inputs(n, n // 32)
    x, sx = inputs(8, 8)
    a = x.float() * sx.repeat_interleave(32, dim=1)
    b = w.float() * sw.repeat_interleave(32, dim=0).repeat_interleave(32, dim=1)
    expected = (a @ b.T).bfloat16()
    for m in range(1, 9):
        y = hpc.gemm_fp8_block32(x[:m], w, sx[:m], sw)
        torch.testing.assert_close(y, expected[:m], rtol=0, atol=0)


def test_gemm_fp8_block32_contract():
    n, k = SHAPES[0]
    x = torch.empty((9, k), device="cuda", dtype=torch.float8_e4m3fn)
    w = x.new_empty((n, k))
    sx = torch.ones((9, k // 32), device="cuda")
    sw = torch.ones((n // 32, k // 32), device="cuda")
    with pytest.raises(RuntimeError, match="1 to 8"):
        hpc.gemm_fp8_block32(x, w, sx, sw)
    with pytest.raises(RuntimeError, match="weight_scale"):
        hpc.gemm_fp8_block32(x[:1], w, sx[:1], sw[:-1])
    unaligned = x.new_empty(k + 1)[1:].view(1, k)
    with pytest.raises(RuntimeError, match="aligned"):
        hpc.gemm_fp8_block32(unaligned, w, sx[:1], sw)
