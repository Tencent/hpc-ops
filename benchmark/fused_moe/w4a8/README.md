# H20 W4A8 routed MoE

`hpc.fuse_moe_w4a8` runs the complete native SM90 routed expert FFN:
GPU routing, group128 FP8 activation quantization, two W4A8 GEMMs,
SiLU/multiply, and weighted Top-K reduction. It accepts BF16 input and output,
1–512 experts on a single GPU, positive multiples of 256 for `H` and `I`,
and `1 <= Top-K <= min(16, E)`. The caller handles Top-K selection, shared
experts, and communication.

```python
import hpc
from hpc.w4a8 import prepare_w4a8_weights

# Once per checkpoint, outside forward and CUDA Graph capture.
w13 = prepare_w4a8_weights(raw_w13.cuda(), raw_s13.cuda())
w2 = prepare_w4a8_weights(raw_w2.cuda(), raw_s2.cuda())
# x: BF16 [M,H], ids: int32 [M,Top-K], probabilities: FP32 [M,Top-K].
y = hpc.fuse_moe_w4a8(x, *w13, *w2, ids, probabilities)
```

The logical W13 and W2 shapes are `[E,2I,H]` and `[E,H,I]`. For a routed
layer with Hy4-flash geometry (`E=512`, `H=I=1536`, `Top-K=16`), pass its
1536-wide latent input and `swiglu_limit=10.0`. The limit caps the gate
from above and clamps the up projection to `[-limit, limit]` before
SiLU/multiply. The default `None` uses ordinary SwiGLU.

Preparation accepts original E2M1 weights `[E,N,K/2]` and E8M0 group32 scales
`[E,N,K/32]`. It returns packed int32 `[E,K/64,8*N]`, relative uint8
`[E,K/32,N]`, and FP32 common scales `[E,N]`. Each logical output channel
uses its own exponent window. Nonzero K32 groups more than 11 exponent steps
below their channel maximum are requantized. Preparation raises their exponent
to `max_exp - 11`, scales their FP4 values down by the corresponding power
of two, and rounds to nearest with ties away from zero as in Humming 0.1.20.
Pass `strict=True` to reject any such conversion.

Pass the three prepared tensors directly to the native operator. W13 uses
logical gate-then-up channel order for its common scales. Regenerate cached
packed tensors, including caches with per-expert `[E]` scales, from the
original weights and scales using the matching `prepare_w4a8_weights`.

Forward inputs must be contiguous on the same CUDA device. IDs must be in
`[0,E)`; forward does not read them back to the CPU for validation. Input and
packed weight/relative-scale storage must be 16-byte aligned. An optional output
must be contiguous BF16 `[M,H]`, 16-byte aligned, and not overlap inputs.
Routing metadata is rebuilt on the GPU, including when values change during
CUDA Graph replay. Runtime and preparation require no installed Humming package.

`bench_moe_e2e.py` compares the complete native operator with external Humming.
`bench_humming_baseline.py` and `common.py` retain the frozen baseline,
reference, timing and error helpers. The control environment is SGLang
`af98fcd545f90eaaf4b26d20bfb42e3ec1d91020` with Humming 0.1.18 (`bb9f595d3`).
Use the built hpc package and pinned SGLang `python/` directory on `PYTHONPATH`:

```bash
python3 -m pytest -q tests/test_w4a8_prepare.py tests/test_fuse_moe_w4a8.py
python3 benchmark/fused_moe/w4a8/bench_moe_e2e.py \
  --fixture /path/to/canonical-e256.pt --output native-moe.json --cold
```

Keep the original fixture SHA256
`50823fdf999ff9250137da24f028af68a7eac3c8e4d1c6289e5d79860182f859`.
The default comparison uses M=1/4/8/16/64/256/1024 and 3 rounds: warm Graphs
contain 4 calls and replay 13 times; cold Graphs contain 1 call and replay
20 times per round after 256 MiB eviction, with eviction excluded from timing.
Compare `event_graph_median` and `cold_graph.median`; eager fields remain in
this frozen harness but are not used for the Graph performance comparison.
Cold-cache timing is an eviction-based approximation. Weight preparation,
fixture loading, JIT and warmup are excluded; each backend computes its own
full intermediate chain. The separate optimization artifacts retain the frozen
Graph-only harness with a native preparation adapter.

The independent reference decodes original MXFP4, emulates group128 E4M3
quantization with `max(amax / 448, 1e-30)`, and uses FP32 dots/SiLU/sum with
BF16 stage boundaries. Every result must be finite with relative L2 below
0.035. Performance acceptance still requires the same paired warm/cold Graph
runs; changing the implementation or preparation API alone establishes no gain.
