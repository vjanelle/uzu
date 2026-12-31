#include <metal_stdlib>
#include "../common/dsl.h"

using namespace metal;

// Each threadgroup handles one of the four independent 2048-channel streams.
static inline float4 loop_mean(float4 sum, threadgroup float4* partial, uint tid) {
  sum = simd_sum(sum);
  if (tid % 32 == 0) partial[tid / 32] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return simd_sum(tid % 32 < 8 ? partial[tid % 32] : float4(0)) / 2048.0f;
}

// Pack normalized [previous exit, anchor] for entry, or just the exit for a mixer.
KERNEL(Qwen4LoopNorm)(
    const device bfloat* previous,
    const device bfloat* anchor,
    const device float* scales,
    device void* output,
    constant uint& rows,
    constant uint& streams,
    constant uint& adaptive,
    threadgroup float4 partial[8],
    uint group GROUPS(rows * streams),
    uint tid THREADS(256)
) {
  const uint s = group % streams;
  const device bfloat* src = (s < 4 ? previous : anchor) + (group / streams * 4 + s % 4) * 2048;
  float sum = 0;
  for (uint i = tid; i < 2048; i += 256) {
    float x = float(src[i]);
    sum += x * x;
  }
  const float inv = rsqrt(loop_mean(float4(sum), partial, tid).x + 1e-6f);
  for (uint i = tid; i < 2048; i += 256) {
    const float x = float(src[i]) * inv * ((adaptive ? 0.0f : 1.0f) + scales[s * 2048 + i]);
    if (adaptive) static_cast<device float*>(output)[group * 2048 + i] = x;
    else static_cast<device bfloat*>(output)[group * 2048 + i] = bfloat(x);
  }
}

static inline float loop_delta(const device void* delta, uint i, uint adaptive) {
  if (adaptive) return static_cast<const device float*>(delta)[i];
  return float(static_cast<const device bfloat*>(delta)[i]);
}

KERNEL(Qwen4LoopBlend)(
    const device bfloat* reference,
    const device bfloat* previous,
    const device void* delta,
    const device float* scales,
    const device float* gates,
    device bfloat* output,
    constant uint& rows,
    constant uint& entry,
    constant uint& adaptive,
    threadgroup float4 partial[8],
    uint group GROUPS(rows * 4),
    uint tid THREADS(256)
) {
  const uint base = group * 2048;
  const uint offset = (group % 4) * 2048;
  // The Rapid-MLX export already includes the unit offset in the norm scale.
  const float bias = adaptive ? 0.0f : 1.0f;
  float4 sum = 0;
  for (uint i = tid; i < 2048; i += 256) {
    const float e = entry ? float(previous[base + i]) : 0;
    const float4 v(float(reference[base + i]), loop_delta(delta, base + i, adaptive), e, e * (bias + scales[offset + i]));
    sum += v * v;
  }
  const float4 ms = loop_mean(sum, partial, tid);
  const float rms = sqrt(ms.x + 1e-6f);
  const float delta_scale = rms * rsqrt(ms.y + 1e-6f);
  // RMS-match the normalized exit before rounding it to BF16.
  const float inv = rsqrt(ms.z + 1e-6f);
  const float state_scale = inv * rms * (adaptive ? 1.0f : rsqrt(ms.w * inv * inv + 1e-6f));
  for (uint i = tid; i < 2048; i += 256) {
    const uint c = offset + i;
    const float x = float(reference[base + i]);
    const float d = loop_delta(delta, base + i, adaptive) * delta_scale;
    float value = gates[c] * x;
    if (entry) {
      const float state = float(previous[base + i]) * (bias + scales[c]) * state_scale;
      value = x + gates[c] * (state - x);
    }
    output[base + i] = bfloat(value + gates[8192 + c] * d);
  }
}

// Rapid-MLX keeps both projection activations in F32. Its matrices are BF16.
KERNEL(Qwen4LoopProject)(
    const device float* input,
    const device bfloat* weights,
    device float* output,
    constant uint& rows,
    constant uint& k,
    constant uint& n,
    uint group GROUPS(rows * (n / 4)),
    uint lane THREADS(32),
    uint simd THREADS(4)
) {
  const uint index = group * 4 + simd;
  const uint row = index / n;
  const uint column = index % n;
  float sum = 0;
  for (uint i = lane; i < k; i += 32)
    sum += input[row * k + i] * float(weights[column * k + i]);
  sum = simd_sum(sum);
  if (lane == 0) output[index] = sum;
}

// Prefill reuses each input fragment across 16 output columns and each
// weight fragment across 16 tokens. All projection dimensions are multiples of 16.
KERNEL(Qwen4LoopProjectRows)(
    const device float* input,
    const device bfloat* weights,
    device float* output,
    constant uint& rows,
    constant uint& k,
    constant uint& n,
    uint panel GROUPS(rows.div_ceil(16)),
    uint tile GROUPS(n / 16),
    uint lane THREADS(32)
) {
  auto elements = [](thread simdgroup_float8x8& m) -> thread float2& { return (thread float2&)m.thread_elements(); };
  // Each SIMD lane owns two adjacent columns in an 8x8 fragment.
  const uint r = (lane & 16) / 4 + (lane / 2) % 4;
  const uint c = (lane & 8) / 2 + 2 * (lane & 1);
  const uint row = panel * 16 + r;
  const uint col = tile * 16 + c;
  simdgroup_float8x8 sums[2][2];
  for (uint i = 0; i < 2; ++i)
    sums[i][0] = sums[i][1] = simdgroup_float8x8(0.0f);
  for (uint base = 0; base < k; base += 8) {
    simdgroup_float8x8 x[2], w[2];
    METAL_PRAGMA_UNROLL
    for (uint i = 0; i < 2; ++i) {
      const uint token = row + i * 8;
      elements(x[i]) = token < rows ? *reinterpret_cast<const device float2*>(input + token * k + base + c) : float2(0);
      const uint offset = (col + i * 8) * k + base + r;
      elements(w[i]) = float2(weights[offset], weights[offset + k]);
    }
    METAL_PRAGMA_UNROLL
    for (uint i = 0; i < 2; ++i) {
      METAL_PRAGMA_UNROLL
      for (uint j = 0; j < 2; ++j)
        simdgroup_multiply_accumulate(sums[i][j], x[i], w[j], sums[i][j]);
    }
  }
  for (uint i = 0; i < 2; ++i) {
    if (row + i * 8 >= rows) continue;
    for (uint j = 0; j < 2; ++j)
      *reinterpret_cast<device float2*>(output + (row + i * 8) * n + col + j * 8) = elements(sums[i][j]);
  }
}

KERNEL(Qwen4LoopRestore)(
    const device uint4* previous,
    const device uint* stopped,
    device uint4* stream,
    constant uint& count,
    uint group GROUPS(count),
    uint tid THREADS(256)
) {
  const uint start = stopped[group] * 1024;
  for (uint i = tid; i < 1024; i += 256)
    stream[start + i] = previous[start + i];
}

KERNEL(Qwen4LoopSyndrome)(
    const device bfloat* stream,
    device float* result,
    constant uint& rows,
    threadgroup float4 partial[8],
    uint row GROUPS(rows),
    uint tid THREADS(256)
) {
  float4 values[8];
  float4 squares = 0;
  for (uint j = 0; j < 8; ++j) {
    const device bfloat* x = stream + row * 8192 + j * 256 + tid;
    values[j] = float4(float(x[0]), float(x[2048]), float(x[4096]), float(x[6144]));
    squares += values[j] * values[j];
  }
  const float4 inv = rsqrt(loop_mean(squares, partial, tid) * 2048 + 1e-12f);
  float total = 0;
  for (uint j = 0; j < 8; ++j) {
    float s = dot(values[j], inv);
    total += s * s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float score = 4.0f - loop_mean(float4(total), partial, tid).x * 512;
  if (tid == 0) result[row] = score;
}
