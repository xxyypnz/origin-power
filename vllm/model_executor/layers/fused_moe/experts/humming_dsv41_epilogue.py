# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501  (the patch strings must match the humming headers line for line)
"""Humming GEMMs with patched epilogues for the DeepSeek-V4.1 MXFP4 MoE.

- w13 (indexed, w13 rows interleaved [gate_j | up_j] in 128-row blocks at load): the epilogue writes
  SiLU(min(gate, L)) * clamp(up, -L, L) as E4M3 with one fp32 scale per 128 values (the w2 input),
  instead of the bf16 gate/up tile, from the same bf16-rounded tile values;
- w2 (indexed): the epilogue adds each route row, already router-weighted through its input
  scales, into the token output out[route // top_k] with bf16x2 atomic adds (the top-k sum;
  tokens with several local routes are summed in arbitrary order).

The patched headers are generated from the installed humming headers (exact-string patches,
asserted) into VLLM_CACHE_ROOT and compiled by a HummingKernel subclass with its own compiler and
kernel cache; production's humming kernels and caches are untouched.
"""

import hashlib
import json
import os

import torch

from vllm import envs

_PIPE_OLD = """      } else {
        gmem_writer.write(slice_id, slice_count, 0);
      }"""
_PIPE_NEW = """      } else {
#if defined(DSV41_MOE_FUSED_SWIGLU_FP8)
        ctx.sync_math_threads();  // both warpgroups' halves of the tile are in shared memory
        gmem_writer.write_fused_swiglu();
#elif defined(DSV41_MOE_W2_ATOMIC_OUT)
        ctx.sync_math_threads();
        gmem_writer.write_w2_atomic();
#else
        gmem_writer.write(slice_id, slice_count, 0);
#endif
      }"""

_GW_ANCHOR = """  CUDA_INLINE
  void seek(uint32_t m_block_id, uint32_t n_block_id, uint32_t current_shape_m, uint32_t m_offset) {"""
_GW_FUSED = """#ifdef DSV41_MOE_FUSED_SWIGLU_FP8
  // One w13 tile = BlockShape::M routed rows x 256 columns laid out [gate 128 | up 128]. Writes
  // act = SiLU(min(gate, L)) * clamp(up, -L, L) as E4M3 with one fp32 scale per row and tile
  // (128 values) into the output buffer: q [R, I] bytes first, then scales [R, I / 128] fp32.
  CUDA_INLINE void write_fused_swiglu() {
    static_assert(!kUseStreamK && !kUseTmaC && kIsIndexedGemm, "fused SwiGLU: indexed, no stream-K, no TMA C");
    static_assert(BlockShape::N == 256 && kOutputRows == BlockShape::M, "fused SwiGLU: 256-column tiles, one chunk");
    static_assert(BlockShape::M == WarpShape::M && BlockShape::K == WarpShape::K, "fused SwiGLU: one warp row");
    static_assert(PadShape::N == 0, "fused SwiGLU: unpadded N");
    static_assert(Ctx::kUseWgmma && kOutputRows % 8 == 0, "fused SwiGLU: WGMMA shared-memory layout, 8-row swizzle");
    constexpr uint32_t kInter = ProblemShape::N / 2;
    constexpr uint32_t kGroups = kInter / 128;
    constexpr uint32_t kItems = BlockShape::M * 16;
    constexpr uint32_t kIters = CEIL_DIV(kItems, kNumMathThreads);
    constexpr float kLimit = DSV41_MOE_SWIGLU_LIMIT;
    const uint32_t smem_base = offsetof(SharedStorage, reduce) / 128 % 8;
    const uint32_t n_block = col_offset / BlockShape::N;
    uint8_t *q_base = reinterpret_cast<uint8_t *>(gmem_ptr_raw);
    float *s_base = reinterpret_cast<float *>(q_base + static_cast<uint64_t>(output_shape_m) * kInter);
    PRAGMA_UNROLL
    for (uint32_t it = 0; it < kIters; it++) {
      const uint32_t item = ctx.math_thread_id() + it * kNumMathThreads;
      const uint32_t local_row = item / 16;
      const uint32_t sub = item % 16;
      const bool active = item < kItems;
      uint32_t gmem_row = 0xffffffffu;
      float a[8];
      float amax = 0.f;
      if (active) {
        gmem_row = ctx.get_wr_row_index()[local_row];
        const uint32_t cb = sub / 8, c8 = sub % 8;
        const uint32_t rg = cb * kOutputRows + local_row;
        const uint32_t ru = (2 + cb) * kOutputRows + local_row;
        int4 g4 = ctx.smem.reduce[rg * 8 + (c8 ^ ((rg + smem_base) % 8))];
        int4 u4 = ctx.smem.reduce[ru * 8 + (c8 ^ ((ru + smem_base) % 8))];
        const uint32_t *gw = reinterpret_cast<const uint32_t *>(&g4);
        const uint32_t *uw = reinterpret_cast<const uint32_t *>(&u4);
        PRAGMA_UNROLL
        for (uint32_t j = 0; j < 8; j++) {
          const uint32_t gbits = j % 2 == 0 ? (gw[j / 2] << 16) : (gw[j / 2] & 0xffff0000u);
          const uint32_t ubits = j % 2 == 0 ? (uw[j / 2] << 16) : (uw[j / 2] & 0xffff0000u);
          const float gate = fminf(__uint_as_float(gbits), kLimit);
          const float up = fmaxf(fminf(__uint_as_float(ubits), kLimit), -kLimit);
          // fast exp / division (the epilogue runs inside the tensor-bound mainloop's critical path)
          const float act = __fdividef(gate, 1.f + __expf(-gate)) * up;
          a[j] = act;
          amax = fmaxf(amax, fabsf(act));
        }
      }
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
      const float scale = fmaxf(amax * (1.f / 448.f), 1e-30f);
      const float mult = __frcp_rn(scale);
      if (active && gmem_row < output_shape_m) {
        uint32_t packed[2];
        PRAGMA_UNROLL
        for (uint32_t h = 0; h < 2; h++) {
          uint16_t p0, p1;
          asm("{ .reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %2, %1; mov.b16 %0, t; }"
              : "=h"(p0) : "f"(a[4 * h + 0] * mult), "f"(a[4 * h + 1] * mult));
          asm("{ .reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %2, %1; mov.b16 %0, t; }"
              : "=h"(p1) : "f"(a[4 * h + 2] * mult), "f"(a[4 * h + 3] * mult));
          packed[h] = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
        }
        uint2 *dst = reinterpret_cast<uint2 *>(q_base + static_cast<uint64_t>(gmem_row) * kInter + n_block * 128 + sub * 8);
        *dst = make_uint2(packed[0], packed[1]);
        if (sub == 0) {
          float *slot = s_base + static_cast<uint64_t>(gmem_row) * kGroups + n_block;
#ifdef DSV41_MOE_SCALE_TIMES_SEED
          *slot = scale * *slot;  // the slot was seeded with this route's router weight
#else
          *slot = scale;
#endif
        }
      }
    }
  }
#endif

#ifdef DSV41_MOE_W2_ATOMIC_OUT
  // w2 tile (rows = routes, already weighted through their input scales): add each row into the
  // token output out[route / top_k] with 16-byte bf16x2 atomic adds instead of storing it.
  CUDA_INLINE void write_w2_atomic() {
    static_assert(!kUseStreamK && !kUseTmaC && kIsIndexedGemm, "w2 atomic out: indexed, no stream-K, no TMA C");
    static_assert(kOutputRows == BlockShape::M && BlockShape::M == WarpShape::M && BlockShape::K == WarpShape::K,
                  "w2 atomic out: one chunk, one warp row");
    static_assert(Ctx::kUseWgmma && kOutputRows % 8 == 0 && BlockShape::N % 64 == 0 && PadShape::N == 0,
                  "w2 atomic out: WGMMA shared-memory layout");
    static_assert(std::is_same<ElementC, BFloat16>::value, "w2 atomic out: bf16 output");
    constexpr uint32_t kRowInt4 = BlockShape::N / 8;
    constexpr uint32_t kItems = BlockShape::M * kRowInt4;
    constexpr uint32_t kIters = CEIL_DIV(kItems, kNumMathThreads);
    constexpr uint32_t kShapeN = ProblemShape::N;
    const uint32_t smem_base = offsetof(SharedStorage, reduce) / 128 % 8;
    uint16_t *out = reinterpret_cast<uint16_t *>(gmem_ptr_raw);
    PRAGMA_UNROLL
    for (uint32_t it = 0; it < kIters; it++) {
      const uint32_t item = ctx.math_thread_id() + it * kNumMathThreads;
      if (item >= kItems) continue;
      const uint32_t local_row = item / kRowInt4;
      const uint32_t c8 = item % kRowInt4;
      const uint32_t gmem_row = ctx.get_wr_row_index()[local_row];
      if (gmem_row >= output_shape_m) continue;
      const uint32_t srow = (c8 / 8) * kOutputRows + local_row;
      const int4 v = ctx.smem.reduce[srow * 8 + ((c8 % 8) ^ ((srow + smem_base) % 8))];
      uint16_t *dst = out + static_cast<uint64_t>(gmem_row / DSV41_MOE_TOPK) * kShapeN + col_offset + c8 * 8;
      asm volatile("red.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};"
                   :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
    }
  }
#endif

"""


def _humming_include_dir() -> str:
    from humming.jit.compiler import Compiler

    return Compiler.humming_include_dir()


def _overlay_dir() -> str:
    return os.path.join(envs.VLLM_CACHE_ROOT, "humming_dsv41_epilogue")


def make_overlay() -> str:
    """Writes the patched epilogue headers into the overlay directory; returns their hash."""
    src = os.path.join(_humming_include_dir(), "humming", "epilogue")
    dst = os.path.join(_overlay_dir(), "humming", "epilogue")
    os.makedirs(dst, exist_ok=True)
    with open(os.path.join(src, "pipeline.cuh")) as f:
        pipe = f.read()
    with open(os.path.join(src, "gmem_writer.cuh")) as f:
        gw = f.read()
    if pipe.count(_PIPE_OLD) != 1 or gw.count(_GW_ANCHOR) != 1:
        raise RuntimeError(
            "the installed humming epilogue headers changed: the DeepSeek-V4.1 fused "
            "epilogue patch does not apply (unset VLLM_DSV41_HUMMING_MOE)"
        )
    pipe = pipe.replace(_PIPE_OLD, _PIPE_NEW)
    gw = gw.replace(_GW_ANCHOR, _GW_FUSED + _GW_ANCHOR)
    for name, text in (("pipeline.cuh", pipe), ("gmem_writer.cuh", gw)):
        path = os.path.join(dst, name)
        current = None
        if os.path.exists(path):
            with open(path) as f:
                current = f.read()
        if current != text:
            tmp = f"{path}.{os.getpid()}.tmp"
            with open(tmp, "w") as f:
                f.write(text)
            os.replace(tmp, path)
    return hashlib.sha1((pipe + gw).encode()).hexdigest()[:16]


def w13_defines(limit: float) -> str:
    return (
        "#define DSV41_MOE_FUSED_SWIGLU_FP8 1\n"
        f"#define DSV41_MOE_SWIGLU_LIMIT ({float(limit)!r}f)\n"
        "#define DSV41_MOE_SCALE_TIMES_SEED 1\n"
    )


def w2_defines(top_k: int) -> str:
    return f"#define DSV41_MOE_W2_ATOMIC_OUT 1\n#define DSV41_MOE_TOPK {int(top_k)}u\n"


_KERNEL_CLS: dict[str, type] = {}


def _kernel_class(extra_defines: str) -> type:
    """A HummingKernel subclass compiling with the overlay first on the include path."""
    if extra_defines in _KERNEL_CLS:
        return _KERNEL_CLS[extra_defines]
    from humming.jit.runtime import KernelRuntime
    from humming.kernel.humming import HummingKernel

    digest = make_overlay()
    base_compiler = KernelRuntime._get_compiler()
    overlay = _overlay_dir()

    class _OverlayCompiler(base_compiler):  # type: ignore[valid-type,misc]
        @staticmethod
        def include_dirs():
            return [overlay, _humming_include_dir()]

    defines = f"// dsv41 fused-epilogue overlay {digest}\n" + extra_defines
    tag = hashlib.sha1(defines.encode()).hexdigest()[:8]

    class FusedEpilogueKernel(HummingKernel):
        _str2kernel_cache: dict = {}

        @staticmethod
        def _get_compiler():
            return _OverlayCompiler

        def prepare(self):
            if not self.code.startswith("// dsv41 fused-epilogue overlay"):
                self.code = defines + self.code
            super().prepare()

    # KernelRuntime caches instances by class name: one name per define set
    FusedEpilogueKernel.__name__ = f"Dsv41FusedEpilogueKernel_{tag}"
    FusedEpilogueKernel.__qualname__ = FusedEpilogueKernel.__name__
    _KERNEL_CLS[extra_defines] = FusedEpilogueKernel
    return FusedEpilogueKernel


def prepare_fused_kernel(
    layer_config_str: str,
    compute_config_str: str,
    tuning: dict,
    extra_defines: str,
    device_index: int,
) -> torch.Tensor:
    """Compiles (or reuses) the kernel for one tuning dict; returns its launcher config."""
    cls = _kernel_class(extra_defines)
    key = (
        layer_config_str,
        compute_config_str,
        json.dumps(tuning, sort_keys=True),
        device_index,
    )
    cached = cls._str2kernel_cache.get(key)
    if cached is not None:
        return cached
    layer_obj, compute_obj, _ = cls._resolve_configs(
        layer_config_str, compute_config_str, tuning, device_index
    )
    cfg = layer_obj | compute_obj | dict(tuning)
    num_sms = cfg.pop("num_sms", 0)
    with torch.cuda.device(device_index):
        kernel = cls(**cfg)
    res = torch.tensor(
        [0, 1 << 30, kernel.kernel_id, num_sms], dtype=torch.int64, device="cpu"
    )
    cls._str2kernel_cache[key] = res
    return res
