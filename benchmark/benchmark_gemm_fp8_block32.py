"""Compare the SM90 projection and DeepGEMM with four rotating weight buffers.

Run with an installed SM90 hpc-ops build and DeepGEMM supporting recipe (1, 32, 32).
"""

from statistics import median

import deep_gemm
import torch

import hpc


def measure(m, n, k):
    def make_operand(rows, scales):
        x = torch.randn(rows, k, device="cuda").mul_(55).clamp_(-448, 448)
        s = torch.rand(scales, k // 32, device="cuda").add_(0.5).mul_(0.012)
        return x.to(torch.float8_e4m3fn), s

    x, sx = make_operand(m, m)
    w, sw = make_operand(n, n // 32)
    weights = [(w, sw)] + [(w.clone(), sw.clone()) for _ in range(3)]
    out = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")

    def baseline(b, sb):
        deep_gemm.fp8_gemm_nt((x, sx), (b, sb), out, recipe=(1, 32, 32))
        return out

    def projection(b, sb):
        return hpc.gemm_fp8_block32(x, b, sx, sb)

    a = x.float() * sx.repeat_interleave(32, 1)
    b = w.float() * sw.repeat_interleave(32, 0).repeat_interleave(32, 1)
    ref = a @ b.T
    graphs = []
    for fn in (baseline, projection):
        for _ in range(4):
            result = fn(w, sw)
        expected = result.clone()
        error = (expected.float() - ref).norm() / ref.norm()
        assert error.item() < 0.005, error
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            for _ in range(4):
                for pair in weights:
                    captured = fn(*pair)
        graph.replay()
        assert torch.equal(captured, expected)
        graphs.append(graph)

    samples = [[], []]
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for i in range(12):
        for j in (i % 2, 1 - i % 2):
            start.record()
            for _ in range(16):
                graphs[j].replay()
            end.record()
            end.synchronize()
            samples[j].append(start.elapsed_time(end) * 1000 / (16 * 4 * len(weights)))
    return tuple(map(median, samples))


if __name__ == "__main__":
    torch.manual_seed(0)
    print("M,N,K,deepgemm_us,hpc_us")
    with torch.cuda.stream(torch.cuda.Stream()):
        for n, k in ((32768, 1280), (5120, 8192)):
            for m in range(1, 9):
                print(m, n, k, *measure(m, n, k), sep=",")
