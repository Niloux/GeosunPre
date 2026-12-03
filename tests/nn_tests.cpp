#include "gpu/device.h"
#include "nn/ops.h"
#include "nn/tensor.h"
#include "nn/weight_file.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace geosun::nn::tests {
namespace {

void Require(bool cond, const std::string& msg) {
  if (!cond)
    throw std::runtime_error(msg);
}

void CheckMaxAbsDiff(const std::vector<float>& got, const std::vector<double>& expected, double tol,
                     const std::string& label) {
  Require(got.size() == expected.size(), label + ": size mismatch");
  double max_err = 0.0;
  size_t worst_idx = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    if (!std::isfinite(got[i])) {
      std::ostringstream oss;
      oss << label << ": non-finite value at index " << i;
      throw std::runtime_error(oss.str());
    }
    const double err = std::abs(static_cast<double>(got[i]) - expected[i]);
    if (err > max_err) {
      max_err = err;
      worst_idx = i;
    }
  }
  if (!(max_err <= tol)) {
    std::ostringstream oss;
    oss << label << ": max_err=" << max_err << " > tol=" << tol << " at idx=" << worst_idx
        << " (got=" << got[worst_idx] << ", expected=" << expected[worst_idx] << ")";
    throw std::runtime_error(oss.str());
  }
}

std::vector<float> RandomFloats(std::mt19937& rng, size_t n, float lo = -1.0f, float hi = 1.0f) {
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<float> out(n);
  for (float& v : out)
    v = dist(rng);
  return out;
}

std::vector<uint16_t> ToHalfVec(const std::vector<float>& v) {
  std::vector<uint16_t> out(v.size());
  for (size_t i = 0; i < v.size(); ++i)
    out[i] = FloatToHalfBits(v[i]);
  return out;
}

std::vector<double> ToDoubleRoundHalf(const std::vector<float>& v) {
  std::vector<double> out(v.size());
  for (size_t i = 0; i < v.size(); ++i)
    out[i] = static_cast<double>(HalfBitsToFloat(FloatToHalfBits(v[i])));
  return out;
}

std::vector<double> ToDouble(const std::vector<float>& v) {
  std::vector<double> out(v.size());
  for (size_t i = 0; i < v.size(); ++i)
    out[i] = static_cast<double>(v[i]);
  return out;
}

OwnedTensor UploadAs(const std::vector<int64_t>& shape, const std::vector<float>& data, DType dt,
                     StreamHandle stream) {
  if (dt == DType::F32)
    return OwnedTensor::FromHostF32(shape, data.data(), stream);
  const auto h = ToHalfVec(data);
  return OwnedTensor::FromHostRaw(shape, DType::F16, h.data(), h.size() * sizeof(uint16_t),
                                  stream);
}

std::vector<float> DownloadTensorF32(NnTensor t, StreamHandle stream) {
  if (t.Empty())
    return {};
  const size_t n = t.Numel();
  if (t.dtype == DType::F32) {
    std::vector<float> out(n);
    CopyD2HAsync(out.data(), t.data, n * sizeof(float), stream);
    SynchronizeStream(stream);
    return out;
  }
  if (t.dtype == DType::F16) {
    std::vector<uint16_t> raw(n);
    CopyD2HAsync(raw.data(), t.data, n * sizeof(uint16_t), stream);
    SynchronizeStream(stream);
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i)
      out[i] = HalfBitsToFloat(raw[i]);
    return out;
  }
  throw std::runtime_error("DownloadTensorF32 requires F32 or F16");
}

std::vector<int32_t> DownloadTensorI32(NnTensor t, StreamHandle stream) {
  if (t.Empty())
    return {};
  Require(t.dtype == DType::I32, "DownloadTensorI32 requires I32");
  const size_t n = t.Numel();
  std::vector<int32_t> out(n);
  CopyD2HAsync(out.data(), t.data, n * sizeof(int32_t), stream);
  SynchronizeStream(stream);
  return out;
}

double ActCpu(double x, Activation act) {
  switch (act) {
    case Activation::None:
      return x;
    case Activation::Relu:
      return x > 0.0 ? x : 0.0;
    case Activation::GeluErf:
      return 0.5 * x * (1.0 + std::erf(x * 0.7071067811865475244));
    case Activation::GeluTanh:
      return 0.5 * x *
             (1.0 + std::tanh(0.7978845608028653559 * (x + 0.044715 * x * x * x)));
    case Activation::Silu:
      return x / (1.0 + std::exp(-x));
    case Activation::Sigmoid:
      return 1.0 / (1.0 + std::exp(-x));
    case Activation::Exp:
      return std::exp(x);
  }
  return x;
}

struct TempDirGuard {
  fs::path dir;
  explicit TempDirGuard(const std::string& tag) {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    dir = fs::temp_directory_path() / ("geosunpre_" + tag + "_" + std::to_string(stamp));
    fs::create_directories(dir);
  }
  ~TempDirGuard() {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
};

template <class Fn>
void ExpectThrows(Fn&& fn, const std::string& msg) {
  bool threw = false;
  try {
    fn();
  } catch (const std::exception&) {
    threw = true;
  }
  Require(threw, msg);
}

// --- Test 1: WeightFile roundtrip & validation ---

void TestNnWeightFileRoundtripAndValidation() {
  TempDirGuard tmp("gsw_test");
  const fs::path path = tmp.dir / L"权重测试_model.gsw";

  const std::vector<float> w_f32 = {1.5f, -2.25f, 0.0f, 3.75f, -0.125f, 4.5f};
  const std::vector<float> w_f16_src = {0.5f, -1.0f, 2.5f, 0.25f, -3.5f, 1.25f, 0.0f, 7.0f};
  const std::vector<uint16_t> w_f16 = ToHalfVec(w_f16_src);
  const std::vector<int32_t> w_i32 = {10, -20, 30, 40};

  const Json meta = {{"version_tag", "test-1"}, {"num_prompts", 4}};
  WriteWeightFile(
      path, "test_net", meta,
      {
          {"layer0.weight", DType::F32, {2, 3}, w_f32.data(), w_f32.size() * sizeof(float)},
          {"layer1.weight", DType::F16, {2, 4}, w_f16.data(), w_f16.size() * sizeof(uint16_t)},
          {"layer1.indices", DType::I32, {4}, w_i32.data(), w_i32.size() * sizeof(int32_t)},
      });

  const WeightFile wf = WeightFile::Open(path);
  Require(wf.ModelName() == "test_net", "ModelName mismatch");
  Require(wf.Meta().at("num_prompts") == 4, "Meta mismatch");
  Require(wf.Contains("layer0.weight") && wf.Contains("layer1.weight") &&
              wf.Contains("layer1.indices"),
          "Missing expected tensor names");
  Require(wf.Names().size() == 3, "Unexpected tensor count");
  for (const auto& name : wf.Names())
    Require(wf.Info(name).offset % 64 == 0, "Offset is not 64-byte aligned");

  ComputeStream stream;
  const OwnedTensor t0 = wf.Load("layer0.weight", stream.Handle());
  CheckMaxAbsDiff(t0.ToHostF32(stream.Handle()), ToDouble(w_f32), 0.0, "WeightFile F32 load");

  const OwnedTensor t0_cast = wf.Load("layer0.weight", stream.Handle(), DType::F16);
  Require(t0_cast.dtype == DType::F16, "Expected F16 cast dtype");
  CheckMaxAbsDiff(t0_cast.ToHostF32(stream.Handle()), ToDoubleRoundHalf(w_f32), 0.0,
                  "WeightFile F32->F16 cast");

  const OwnedTensor t1_cast = wf.Load("layer1.weight", stream.Handle(), DType::F32);
  Require(t1_cast.dtype == DType::F32, "Expected F32 cast dtype");
  CheckMaxAbsDiff(t1_cast.ToHostF32(stream.Handle()), ToDoubleRoundHalf(w_f16_src), 0.0,
                  "WeightFile F16->F32 cast");

  const OwnedTensor t2 = wf.Load("layer1.indices", stream.Handle());
  const auto got_i32 = t2.ToHostI32(stream.Handle());
  Require(got_i32 == w_i32, "WeightFile I32 load mismatch");

  // Validation error cases.
  {
    std::vector<uint8_t> bytes;
    std::ifstream in(path, std::ios::binary);
    bytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());

    const fs::path bad_magic = tmp.dir / "bad_magic.gsw";
    {
      auto b = bytes;
      b[0] = 'X';
      std::ofstream out(bad_magic, std::ios::binary);
      out.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
    }
    ExpectThrows([&] { (void)WeightFile::Open(bad_magic); }, "Should reject bad magic");

    const fs::path truncated = tmp.dir / "truncated.gsw";
    {
      std::ofstream out(truncated, std::ios::binary);
      out.write(reinterpret_cast<const char*>(bytes.data()),
                static_cast<std::streamsize>(bytes.size() - 4));
    }
    ExpectThrows([&] { (void)WeightFile::Open(truncated); }, "Should reject truncated payload");
  }

  // Unaligned offset & length mismatch in JSON header.
  {
    auto write_raw_gsw = [&](const fs::path& p, const Json& header, size_t payload_bytes) {
      const std::string js = header.dump();
      const uint32_t jlen = static_cast<uint32_t>(js.size());
      const uint64_t pay_off = ((8ULL + jlen + 63ULL) / 64ULL) * 64ULL;
      std::vector<uint8_t> buf(static_cast<size_t>(pay_off + payload_bytes), 0);
      std::memcpy(buf.data(), "GSW1", 4);
      std::memcpy(buf.data() + 4, &jlen, 4);
      std::memcpy(buf.data() + 8, js.data(), js.size());
      std::ofstream out(p, std::ios::binary);
      out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    };

    const fs::path unaligned = tmp.dir / "unaligned.gsw";
    write_raw_gsw(unaligned,
                  {{"format", "gsw"},
                   {"version", 1},
                   {"model", "bad"},
                   {"meta", Json::object()},
                   {"tensors", {{"a", {{"dtype", "f32"}, {"shape", {2}}, {"offset", 4}, {"length", 8}}}}}},
                  64);
    ExpectThrows([&] { (void)WeightFile::Open(unaligned); }, "Should reject unaligned offset");

    const fs::path bad_len = tmp.dir / "bad_len.gsw";
    write_raw_gsw(bad_len,
                  {{"format", "gsw"},
                   {"version", 1},
                   {"model", "bad"},
                   {"meta", Json::object()},
                   {"tensors", {{"a", {{"dtype", "f32"}, {"shape", {2}}, {"offset", 0}, {"length", 12}}}}}},
                  64);
    ExpectThrows([&] { (void)WeightFile::Open(bad_len); }, "Should reject length mismatch");
  }
}

// --- Test 2: ActivationArena ---

void TestNnActivationArenaScopesAndGrowth() {
  ActivationArena arena(1024);
  const NnTensor t1 = arena.Allocate({128}, DType::F32);  // 512 B in slab 0
  Require(reinterpret_cast<uintptr_t>(t1.data) % ActivationArena::kAlignment == 0,
          "Tensor not 256B aligned");
  const void* p1 = t1.data;

  {
    ArenaScope s1(arena);
    const NnTensor t2 = arena.Allocate({200}, DType::F32);  // 800 B -> slab 1
    Require(reinterpret_cast<uintptr_t>(t2.data) % ActivationArena::kAlignment == 0,
            "t2 not 256B aligned");
    {
      ArenaScope s2(arena);
      const NnTensor t3 = arena.Allocate({400}, DType::F32);  // 1600 B -> slab 2
      Require(t3.data != nullptr, "t3 allocation failed");
      Require(t1.data == p1, "Old pointer mutated on slab growth");
    }
  }
  const size_t cap_after = arena.AllocatedBytes();
  const size_t peak_after = arena.PeakBytes();
  Require(peak_after >= 512 + 800 + 1600, "PeakBytes did not record nested usage");

  // Reuse inside scope should not allocate additional CUDA slabs.
  {
    ArenaScope s(arena);
    const NnTensor r1 = arena.Allocate({200}, DType::F32);
    const NnTensor r2 = arena.Allocate({300}, DType::F32);
    Require(r1.data != nullptr && r2.data != nullptr, "Reuse allocation failed");
    Require(arena.AllocatedBytes() == cap_after, "Arena grew unexpectedly during reuse");
  }

  arena.Release();
  Require(arena.AllocatedBytes() == 0, "Release should free all CUDA slabs");
}

// --- Test 3: GEMM / Linear / Bmm ---

void RunGemmCase(ActivationArena& arena, StreamHandle stream, std::mt19937& rng, int M, int N,
                 int K, bool trans_a, bool trans_b, DType a_dt, DType b_dt, DType out_dt,
                 bool use_bias, Activation act, bool use_residual, float alpha, double tol,
                 const std::string& label) {
  ArenaScope scope(arena);
  const std::vector<int64_t> a_shape =
      trans_a ? std::vector<int64_t>{K, M} : std::vector<int64_t>{M, K};
  const std::vector<int64_t> b_shape =
      trans_b ? std::vector<int64_t>{N, K} : std::vector<int64_t>{K, N};
  const auto a_host = RandomFloats(rng, static_cast<size_t>(M) * K, -0.8f, 0.8f);
  const auto b_host = RandomFloats(rng, static_cast<size_t>(K) * N, -0.8f, 0.8f);
  const auto bias_host = RandomFloats(rng, static_cast<size_t>(N), -0.5f, 0.5f);
  const auto res_host = RandomFloats(rng, static_cast<size_t>(M) * N, -0.5f, 0.5f);

  const OwnedTensor a_dev = UploadAs(a_shape, a_host, a_dt, stream);
  const OwnedTensor b_dev = UploadAs(b_shape, b_host, b_dt, stream);
  OwnedTensor bias_dev, res_dev;
  if (use_bias)
    bias_dev = UploadAs({N}, bias_host, out_dt, stream);
  if (use_residual)
    res_dev = UploadAs({M, N}, res_host, out_dt, stream);

  const NnTensor bias_t = bias_dev.Tensor();
  const NnTensor res_t = res_dev.Tensor();
  const NnTensor c_dev = Gemm(arena, stream, a_dev.Tensor(), b_dev.Tensor(), trans_a, trans_b,
                              use_bias ? &bias_t : nullptr, act, use_residual ? &res_t : nullptr,
                              out_dt, alpha);
  const auto c_got = DownloadTensorF32(c_dev, stream);

  const auto a_ref = (a_dt == DType::F16 || b_dt == DType::F16) ? ToDoubleRoundHalf(a_host)
                                                                : ToDouble(a_host);
  const auto b_ref = (a_dt == DType::F16 || b_dt == DType::F16) ? ToDoubleRoundHalf(b_host)
                                                                : ToDouble(b_host);
  const auto bias_ref = (out_dt == DType::F16) ? ToDoubleRoundHalf(bias_host) : ToDouble(bias_host);
  const auto res_ref = (out_dt == DType::F16) ? ToDoubleRoundHalf(res_host) : ToDouble(res_host);

  std::vector<double> expected(static_cast<size_t>(M) * N, 0.0);
  for (int m = 0; m < M; ++m) {
    for (int n = 0; n < N; ++n) {
      double acc = 0.0;
      for (int k = 0; k < K; ++k) {
        const double va = trans_a ? a_ref[static_cast<size_t>(k) * M + m]
                                  : a_ref[static_cast<size_t>(m) * K + k];
        const double vb = trans_b ? b_ref[static_cast<size_t>(n) * K + k]
                                  : b_ref[static_cast<size_t>(k) * N + n];
        acc += va * vb;
      }
      double v = static_cast<double>(alpha) * acc;
      if (use_bias)
        v += bias_ref[static_cast<size_t>(n)];
      v = ActCpu(v, act);
      if (use_residual)
        v += res_ref[static_cast<size_t>(m) * N + n];
      if (out_dt == DType::F16)
        v = static_cast<double>(HalfBitsToFloat(FloatToHalfBits(static_cast<float>(v))));
      expected[static_cast<size_t>(m) * N + n] = v;
    }
  }
  CheckMaxAbsDiff(c_got, expected, tol, label);
}

void TestNnGemmLinearBmmParity() {
  std::mt19937 rng(42);
  ComputeStream stream;
  ActivationArena arena;

  const std::vector<std::array<int, 3>> shapes = {
      {1, 1, 1}, {1, 13, 15}, {7, 17, 73}, {65, 67, 33}, {257, 384, 512},
  };
  for (const auto& s : shapes) {
    const int M = s[0], N = s[1], K = s[2];
    const double fp32_tol = 1e-4 * std::sqrt(static_cast<double>(K));
    const double fp16_tol = 2e-2 * std::max(1.0, std::sqrt(static_cast<double>(K)) / 10.0);
    RunGemmCase(arena, stream.Handle(), rng, M, N, K, false, false, DType::F32, DType::F32,
                DType::F32, false, Activation::None, false, 1.0f, fp32_tol, "Gemm_F32_NN");
    RunGemmCase(arena, stream.Handle(), rng, M, N, K, false, true, DType::F16, DType::F16,
                DType::F32, true, Activation::GeluErf, true, 0.75f, fp16_tol, "Gemm_F16_NT");
    RunGemmCase(arena, stream.Handle(), rng, M, N, K, false, true, DType::F32, DType::F16,
                DType::F16, true, Activation::Silu, true, 1.0f, fp16_tol, "Gemm_Mixed_NT");
    RunGemmCase(arena, stream.Handle(), rng, M, N, K, false, false, DType::F16, DType::F32,
                DType::F32, true, Activation::Relu, true, 1.0f, fp16_tol, "Gemm_Mixed_F16xF32");
  }

  // All 4 transpose combos + remaining activations.
  const Activation acts[] = {Activation::Relu, Activation::GeluTanh, Activation::Sigmoid,
                             Activation::Exp};
  for (int i = 0; i < 4; ++i) {
    const bool ta = (i & 1) != 0;
    const bool tb = (i & 2) != 0;
    const Activation act = acts[i];
    RunGemmCase(arena, stream.Handle(), rng, 37, 29, 43, ta, tb, DType::F32, DType::F32,
                DType::F32, true, act, true, 1.25f, act == Activation::Exp ? 1e-3 : 1e-4,
                "Gemm_Trans_F32");
    RunGemmCase(arena, stream.Handle(), rng, 37, 29, 43, ta, tb, DType::F16, DType::F16,
                DType::F32, true, act, true, 1.25f, act == Activation::Exp ? 2e-1 : 2e-2,
                "Gemm_Trans_F16");
  }

  // 3D Linear: [2, 17, 45] x [33, 45]^T
  {
    ArenaScope scope(arena);
    const auto x_h = RandomFloats(rng, 2 * 17 * 45, -0.7f, 0.7f);
    const auto w_h = RandomFloats(rng, 33 * 45, -0.7f, 0.7f);
    const auto b_h = RandomFloats(rng, 33, -0.3f, 0.3f);
    const OwnedTensor x = UploadAs({2, 17, 45}, x_h, DType::F32, stream.Handle());
    const OwnedTensor w = UploadAs({33, 45}, w_h, DType::F16, stream.Handle());
    const OwnedTensor b = UploadAs({33}, b_h, DType::F32, stream.Handle());
    const NnTensor bt = b.Tensor();
    const NnTensor y =
        Linear(arena, stream.Handle(), x.Tensor(), w.Tensor(), &bt, Activation::Relu);
    Require(y.shape == std::vector<int64_t>({2, 17, 33}), "3D Linear shape mismatch");
    const auto got = DownloadTensorF32(y, stream.Handle());
    const auto xr = ToDoubleRoundHalf(x_h);
    const auto wr = ToDoubleRoundHalf(w_h);
    std::vector<double> exp(2 * 17 * 33, 0.0);
    for (int m = 0; m < 34; ++m) {
      for (int n = 0; n < 33; ++n) {
        double acc = b_h[n];
        for (int k = 0; k < 45; ++k)
          acc += xr[m * 45 + k] * wr[n * 45 + k];
        exp[m * 33 + n] = ActCpu(acc, Activation::Relu);
      }
    }
    CheckMaxAbsDiff(got, exp, 2e-2, "Linear_3D_Mixed");
  }

  // 3D Bmm: [3, 19, 37] x [3, 37, 29]
  {
    ArenaScope scope(arena);
    const int B = 3, M = 19, N = 29, K = 37;
    const auto a_h = RandomFloats(rng, B * M * K, -0.6f, 0.6f);
    const auto b_h = RandomFloats(rng, B * N * K, -0.6f, 0.6f);
    const OwnedTensor a = UploadAs({B, M, K}, a_h, DType::F16, stream.Handle());
    const OwnedTensor b = UploadAs({B, N, K}, b_h, DType::F16, stream.Handle());
    const NnTensor c = Bmm(arena, stream.Handle(), a.Tensor(), b.Tensor(), false, true, 0.5f);
    const auto got = DownloadTensorF32(c, stream.Handle());
    const auto ar = ToDoubleRoundHalf(a_h);
    const auto br = ToDoubleRoundHalf(b_h);
    std::vector<double> exp(B * M * N, 0.0);
    for (int bi = 0; bi < B; ++bi) {
      for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
          double acc = 0.0;
          for (int k = 0; k < K; ++k)
            acc += ar[(bi * M + m) * K + k] * br[(bi * N + n) * K + k];
          exp[(bi * M + m) * N + n] = 0.5 * acc;
        }
      }
    }
    CheckMaxAbsDiff(got, exp, 1e-2, "Bmm_F16_NT");
  }
}

// --- Test 4: FlashAttention ---

std::vector<double> CpuAttentionRef(const std::vector<float>& q, const std::vector<float>& k,
                                    const std::vector<float>& v, int B, int H, int Nq, int Nk,
                                    int D, float scale, const std::vector<float>* attn_mask,
                                    const std::vector<int64_t>* mask_shape,
                                    const std::vector<float>* kpm, bool fp16_round) {
  auto rd = [fp16_round](float x) -> double {
    return fp16_round ? static_cast<double>(HalfBitsToFloat(FloatToHalfBits(x)))
                      : static_cast<double>(x);
  };
  std::vector<double> out(static_cast<size_t>(B) * H * Nq * D, 0.0);
  int64_t ms[4] = {0, 0, 0, 0};
  if (attn_mask && mask_shape) {
    int64_t md[4] = {1, 1, 1, 1};
    const int off = 4 - static_cast<int>(mask_shape->size());
    for (size_t i = 0; i < mask_shape->size(); ++i)
      md[off + i] = (*mask_shape)[i];
    int64_t raw[4] = {md[1] * md[2] * md[3], md[2] * md[3], md[3], 1};
    for (int i = 0; i < 4; ++i)
      ms[i] = (md[i] == 1) ? 0 : raw[i];
  }

  for (int b = 0; b < B; ++b) {
    for (int h = 0; h < H; ++h) {
      const size_t q_base = (static_cast<size_t>(b) * H + h) * Nq * D;
      const size_t kv_base = (static_cast<size_t>(b) * H + h) * Nk * D;
      for (int i = 0; i < Nq; ++i) {
        std::vector<double> scores(Nk, -std::numeric_limits<double>::infinity());
        double mx = -std::numeric_limits<double>::infinity();
        for (int j = 0; j < Nk; ++j) {
          if (kpm && !((*kpm)[static_cast<size_t>(b) * Nk + j] > 0.0f))
            continue;
          double dot = 0.0;
          for (int d = 0; d < D; ++d)
            dot += rd(q[q_base + i * D + d]) * rd(k[kv_base + j * D + d]);
          dot *= scale;
          if (attn_mask) {
            const int64_t midx = b * ms[0] + h * ms[1] + i * ms[2] + j * ms[3];
            dot += static_cast<double>((*attn_mask)[static_cast<size_t>(midx)]);
          }
          scores[j] = dot;
          mx = std::max(mx, dot);
        }
        if (!std::isfinite(mx))
          continue;
        double sum = 0.0;
        std::vector<double> probs(Nk, 0.0);
        for (int j = 0; j < Nk; ++j) {
          if (std::isfinite(scores[j])) {
            probs[j] = std::exp(scores[j] - mx);
            sum += probs[j];
          }
        }
        for (int d = 0; d < D; ++d) {
          double acc = 0.0;
          for (int j = 0; j < Nk; ++j)
            acc += (probs[j] / sum) * rd(v[kv_base + j * D + d]);
          out[q_base + i * D + d] = acc;
        }
      }
    }
  }
  return out;
}

void TestNnAttentionParity() {
  std::mt19937 rng(123);
  ComputeStream stream;
  ActivationArena arena;

  for (int D : {32, 64, 96}) {
    for (bool fp16 : {false, true}) {
      ArenaScope scope(arena);
      const int B = 2, H = 3, Nq = 29, Nk = 41;
      const auto q_h = RandomFloats(rng, B * H * Nq * D, -0.8f, 0.8f);
      const auto k_h = RandomFloats(rng, B * H * Nk * D, -0.8f, 0.8f);
      const auto v_h = RandomFloats(rng, B * H * Nk * D, -0.8f, 0.8f);
      const DType dt = fp16 ? DType::F16 : DType::F32;
      const OwnedTensor q = UploadAs({B, H, Nq, D}, q_h, dt, stream.Handle());
      const OwnedTensor k = UploadAs({B, H, Nk, D}, k_h, dt, stream.Handle());
      const OwnedTensor v = UploadAs({B, H, Nk, D}, v_h, dt, stream.Handle());

      const NnTensor out =
          Attention(arena, stream.Handle(), q.Tensor(), k.Tensor(), v.Tensor(), nullptr, nullptr,
                    0.0f, fp16);
      const auto got = DownloadTensorF32(out, stream.Handle());
      const float scale = 1.0f / std::sqrt(static_cast<float>(D));
      const auto exp = CpuAttentionRef(q_h, k_h, v_h, B, H, Nq, Nk, D, scale, nullptr, nullptr,
                                       nullptr, fp16);
      CheckMaxAbsDiff(got, exp, fp16 ? 5e-3 : 1e-5, "Attention_D" + std::to_string(D));
    }
  }

  // key_padding_mask (with batch 1 completely masked out -> zero NaNs, zero output) + attn_mask.
  {
    ArenaScope scope(arena);
    const int B = 2, H = 2, Nq = 17, Nk = 35, D = 64;
    const auto q_h = RandomFloats(rng, B * H * Nq * D, -0.8f, 0.8f);
    const auto k_h = RandomFloats(rng, B * H * Nk * D, -0.8f, 0.8f);
    const auto v_h = RandomFloats(rng, B * H * Nk * D, -0.8f, 0.8f);
    const std::vector<int64_t> mshape = {1, 1, Nq, Nk};
    const auto m_h = RandomFloats(rng, Nq * Nk, -2.0f, 2.0f);
    std::vector<float> kpm_h(B * Nk, 0.0f);
    for (int j = 0; j < 20; ++j)
      kpm_h[j] = 1.0f;  // batch 0 partially valid; batch 1 all masked (0.0f)!

    const OwnedTensor q = UploadAs({B, H, Nq, D}, q_h, DType::F32, stream.Handle());
    const OwnedTensor k = UploadAs({B, H, Nk, D}, k_h, DType::F32, stream.Handle());
    const OwnedTensor v = UploadAs({B, H, Nk, D}, v_h, DType::F32, stream.Handle());
    const OwnedTensor mask = UploadAs(mshape, m_h, DType::F32, stream.Handle());
    const OwnedTensor kpm = UploadAs({B, Nk}, kpm_h, DType::F32, stream.Handle());
    const NnTensor mt = mask.Tensor();
    const NnTensor kpmt = kpm.Tensor();
    const NnTensor out = Attention(arena, stream.Handle(), q.Tensor(), k.Tensor(), v.Tensor(),
                                   &mt, &kpmt, 0.15f, false);
    const auto got = DownloadTensorF32(out, stream.Handle());
    const auto exp = CpuAttentionRef(q_h, k_h, v_h, B, H, Nq, Nk, D, 0.15f, &m_h, &mshape,
                                     &kpm_h, false);
    CheckMaxAbsDiff(got, exp, 1e-5, "Attention_Masks_AllMaskedRow");
  }

  // Large 1024x1024 sequence: verify FlashAttention never materializes [B, H, 1024, 1024] in arena.
  {
    ActivationArena bounded_arena(4ull << 20);
    const int B = 1, H = 2, N = 1024, D = 64;
    const auto q_h = RandomFloats(rng, B * H * N * D, -0.5f, 0.5f);
    const auto k_h = RandomFloats(rng, B * H * N * D, -0.5f, 0.5f);
    const auto v_h = RandomFloats(rng, B * H * N * D, -0.5f, 0.5f);
    const OwnedTensor q = UploadAs({B, H, N, D}, q_h, DType::F32, stream.Handle());
    const OwnedTensor k = UploadAs({B, H, N, D}, k_h, DType::F32, stream.Handle());
    const OwnedTensor v = UploadAs({B, H, N, D}, v_h, DType::F32, stream.Handle());
    const NnTensor out = Attention(bounded_arena, stream.Handle(), q.Tensor(), k.Tensor(),
                                   v.Tensor(), nullptr, nullptr, 0.0f, true);
    SynchronizeStream(stream.Handle());
    // Output alone is 1*2*1024*64*4 = 512 KiB; materializing 2*1024*1024 scores would be 8+ MiB.
    Require(bounded_arena.PeakBytes() < (1ull << 20),
            "Attention allocated unexpected score buffer in arena");
    const auto got = DownloadTensorF32(out, stream.Handle());
    Require(got.size() == static_cast<size_t>(B * H * N * D), "Unexpected 1024x1024 output size");
    for (float fv : got)
      Require(std::isfinite(fv), "Non-finite value in 1024x1024 attention");
  }

  // Multiple batches and a partial query tile exercise the packed QKV input and output strides.
  {
    ArenaScope scope(arena);
    constexpr int B = 2, H = 3, S = 133, D = 64;
    const auto values = RandomFloats(rng, B * S * 3 * H * D);
    const auto qkv = UploadAs({B, S, 3 * H * D}, values, DType::F16, stream.Handle());
    NnTensor q, k, v;
    SplitQkv(arena, stream.Handle(), qkv.Tensor(), H, D, nullptr, nullptr, q, k, v);
    const auto ref = Attention(arena, stream.Handle(), q, k, v, nullptr, nullptr, 0.0f, true);
    const auto ref_tokens = MergeHeads(arena, stream.Handle(), ref);
    const auto got = SelfAttentionPackedQkv(arena, stream.Handle(), qkv.Tensor(), H);
    Require(got.shape == ref_tokens.shape, "Packed self-attention output shape mismatch");
    CheckMaxAbsDiff(DownloadTensorF32(got, stream.Handle()),
                    ToDouble(DownloadTensorF32(ref_tokens, stream.Handle())), 0.0,
                    "Packed self-attention matches separate QKV");
  }
}

// --- Test 5: Conv2d / ConvTranspose2d / MaxPool2d ---

void TestNnConv2dTransposeMaxPoolParity() {
  std::mt19937 rng(777);
  ComputeStream stream;
  ActivationArena arena;

  auto run_conv = [&](int N, int Cin, int H, int W, int Cout, int Kh, int Kw, Conv2dConfig cfg,
                      bool with_bias, DType in_dt, DType w_dt, DType out_dt, double tol,
                      const std::string& label) {
    ArenaScope scope(arena);
    const int Cin_g = Cin / cfg.groups;
    const auto x_h = RandomFloats(rng, N * Cin * H * W, -0.7f, 0.7f);
    const auto w_h = RandomFloats(rng, Cout * Cin_g * Kh * Kw, -0.7f, 0.7f);
    const auto b_h = RandomFloats(rng, Cout, -0.3f, 0.3f);

    const OwnedTensor x = UploadAs({N, Cin, H, W}, x_h, in_dt, stream.Handle());
    const OwnedTensor w = UploadAs({Cout, Cin_g, Kh, Kw}, w_h, w_dt, stream.Handle());
    OwnedTensor b;
    if (with_bias)
      b = UploadAs({Cout}, b_h, out_dt, stream.Handle());
    const NnTensor bt = b.Tensor();
    const NnTensor y =
        Conv2d(arena, stream.Handle(), x.Tensor(), w.Tensor(), with_bias ? &bt : nullptr, cfg, out_dt);
    const auto got = DownloadTensorF32(y, stream.Handle());

    const int eff_kh = cfg.dilation_h * (Kh - 1) + 1;
    const int eff_kw = cfg.dilation_w * (Kw - 1) + 1;
    const int Hout = (H + 2 * cfg.pad_h - eff_kh) / cfg.stride_h + 1;
    const int Wout = (W + 2 * cfg.pad_w - eff_kw) / cfg.stride_w + 1;

    const auto xr = (in_dt == DType::F16 || w_dt == DType::F16) ? ToDoubleRoundHalf(x_h)
                                                                : ToDouble(x_h);
    const auto wr = (w_dt == DType::F16) ? ToDoubleRoundHalf(w_h) : ToDouble(w_h);
    const auto br = (out_dt == DType::F16) ? ToDoubleRoundHalf(b_h) : ToDouble(b_h);

    const int Cout_g = Cout / cfg.groups;
    std::vector<double> exp(static_cast<size_t>(N) * Cout * Hout * Wout, 0.0);
    for (int n = 0; n < N; ++n) {
      for (int oc = 0; oc < Cout; ++oc) {
        const int g = oc / Cout_g;
        for (int oh = 0; oh < Hout; ++oh) {
          for (int ow = 0; ow < Wout; ++ow) {
            double acc = 0.0;
            for (int ic_l = 0; ic_l < Cin_g; ++ic_l) {
              const int ic = g * Cin_g + ic_l;
              for (int kh = 0; kh < Kh; ++kh) {
                for (int kw = 0; kw < Kw; ++kw) {
                  int ih = oh * cfg.stride_h - cfg.pad_h + kh * cfg.dilation_h;
                  int iw = ow * cfg.stride_w - cfg.pad_w + kw * cfg.dilation_w;
                  double xv = 0.0;
                  if (cfg.pad_mode == PadMode::Replicate) {
                    ih = std::clamp(ih, 0, H - 1);
                    iw = std::clamp(iw, 0, W - 1);
                    xv = xr[((n * Cin + ic) * H + ih) * W + iw];
                  } else if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
                    xv = xr[((n * Cin + ic) * H + ih) * W + iw];
                  }
                  acc += xv * wr[((oc * Cin_g + ic_l) * Kh + kh) * Kw + kw];
                }
              }
            }
            if (with_bias)
              acc += br[oc];
            acc = ActCpu(acc, cfg.act);
            if (out_dt == DType::F16)
              acc = static_cast<double>(HalfBitsToFloat(FloatToHalfBits(static_cast<float>(acc))));
            exp[((n * Cout + oc) * Hout + oh) * Wout + ow] = acc;
          }
        }
      }
    }
    CheckMaxAbsDiff(got, exp, tol, label);
  };

  // 1x1 fast path (N=1 and N=3 batched)
  run_conv(1, 16, 11, 13, 24, 1, 1, {1, 1, 0, 0, 1, 1, 1, PadMode::Zeros, Activation::Relu}, true,
           DType::F32, DType::F32, DType::F32, 1e-5, "Conv_1x1_F32");
  run_conv(1, 16, 11, 13, 24, 1, 1, {1, 1, 0, 0, 1, 1, 1, PadMode::Zeros, Activation::Relu}, true,
           DType::F32, DType::F16, DType::F32, 1e-2, "Conv_1x1_Mixed");
  run_conv(3, 16, 11, 13, 24, 1, 1, {1, 1, 0, 0, 1, 1, 1, PadMode::Zeros, Activation::Relu}, true,
           DType::F32, DType::F16, DType::F32, 1e-2, "Conv_1x1_Batched_Mixed");
  // 3x3 stride 1, Replicate pad (MoGe-2 style)
  run_conv(2, 8, 9, 11, 12, 3, 3, {1, 1, 1, 1, 1, 1, 1, PadMode::Replicate, Activation::GeluErf},
           true, DType::F32, DType::F16, DType::F32, 1e-2, "Conv_3x3_Replicate");
  // 3x3 stride 2, dilation 2, Zeros
  run_conv(2, 6, 13, 15, 10, 3, 3, {2, 2, 2, 2, 2, 2, 1, PadMode::Zeros, Activation::Silu}, true,
           DType::F32, DType::F32, DType::F32, 1e-5, "Conv_3x3_Dilated_Stride2");
  // Grouped + Depthwise (3x3 F32 and 5x5 F16 ConvRefiner style)
  run_conv(2, 12, 8, 9, 16, 3, 3, {1, 1, 1, 1, 1, 1, 4, PadMode::Zeros, Activation::None}, false,
           DType::F32, DType::F32, DType::F32, 1e-5, "Conv_Groups4");
  run_conv(1, 8, 10, 10, 8, 3, 3, {1, 1, 1, 1, 1, 1, 8, PadMode::Zeros, Activation::None}, true,
           DType::F32, DType::F32, DType::F32, 1e-5, "Conv_Depthwise");
  run_conv(1, 64, 15, 17, 64, 5, 5, {1, 1, 2, 2, 1, 1, 64, PadMode::Zeros, Activation::Relu}, true,
           DType::F32, DType::F16, DType::F32, 1e-2, "Conv_Depthwise_5x5_F16");

  // ConvTranspose2d: 2x2 stride 2 and 3x3 stride 2 pad 1 output_pad 1
  for (int mode = 0; mode < 2; ++mode) {
    ArenaScope scope(arena);
    const int N = 2, Cin = 6, H = 5, W = 7, Cout = 8;
    const int Kh = (mode == 0) ? 2 : 3;
    const int Kw = Kh;
    const int sh = 2, sw = 2;
    const int ph = (mode == 0) ? 0 : 1;
    const int pw = ph;
    const int oph = (mode == 0) ? 0 : 1;
    const int opw = oph;
    const int Hout = (H - 1) * sh - 2 * ph + Kh + oph;
    const int Wout = (W - 1) * sw - 2 * pw + Kw + opw;

    const auto x_h = RandomFloats(rng, N * Cin * H * W, -0.7f, 0.7f);
    const auto w_h = RandomFloats(rng, Cin * Cout * Kh * Kw, -0.7f, 0.7f);
    const auto b_h = RandomFloats(rng, Cout, -0.3f, 0.3f);
    const OwnedTensor x = UploadAs({N, Cin, H, W}, x_h, DType::F32, stream.Handle());
    const OwnedTensor w = UploadAs({Cin, Cout, Kh, Kw}, w_h, mode == 0 ? DType::F32 : DType::F16,
                                   stream.Handle());
    const OwnedTensor b = UploadAs({Cout}, b_h, DType::F32, stream.Handle());
    const NnTensor bt = b.Tensor();
    const NnTensor y = ConvTranspose2d(arena, stream.Handle(), x.Tensor(), w.Tensor(), &bt, sh, sw,
                                       ph, pw, oph, opw, Activation::Silu);
    const auto got = DownloadTensorF32(y, stream.Handle());

    const auto xr = (mode == 0) ? ToDouble(x_h) : ToDoubleRoundHalf(x_h);
    const auto wr = (mode == 0) ? ToDouble(w_h) : ToDoubleRoundHalf(w_h);
    std::vector<double> exp(static_cast<size_t>(N) * Cout * Hout * Wout, 0.0);
    for (int n = 0; n < N; ++n) {
      for (int oc = 0; oc < Cout; ++oc) {
        for (int ih = 0; ih < H; ++ih) {
          for (int iw = 0; iw < W; ++iw) {
            for (int kh = 0; kh < Kh; ++kh) {
              for (int kw = 0; kw < Kw; ++kw) {
                const int oh = ih * sh - ph + kh;
                const int ow = iw * sw - pw + kw;
                if (oh >= 0 && oh < Hout && ow >= 0 && ow < Wout) {
                  double sum = 0.0;
                  for (int ic = 0; ic < Cin; ++ic) {
                    sum += xr[((n * Cin + ic) * H + ih) * W + iw] *
                           wr[((ic * Cout + oc) * Kh + kh) * Kw + kw];
                  }
                  exp[((n * Cout + oc) * Hout + oh) * Wout + ow] += sum;
                }
              }
            }
          }
        }
        for (int oh = 0; oh < Hout; ++oh) {
          for (int ow = 0; ow < Wout; ++ow) {
            const size_t idx = ((n * Cout + oc) * Hout + oh) * Wout + ow;
            exp[idx] = ActCpu(exp[idx] + b_h[oc], Activation::Silu);
          }
        }
      }
    }
    CheckMaxAbsDiff(got, exp, mode == 0 ? 1e-5 : 1e-2, "ConvTranspose2d");
  }

  // MaxPool2d: 3x3 stride 2 pad 1
  {
    ArenaScope scope(arena);
    const int N = 2, C = 4, H = 9, W = 11;
    const auto x_h = RandomFloats(rng, N * C * H * W, -5.0f, 5.0f);
    const OwnedTensor x = UploadAs({N, C, H, W}, x_h, DType::F32, stream.Handle());
    const NnTensor y = MaxPool2d(arena, stream.Handle(), x.Tensor(), 3, 3, 2, 2, 1, 1);
    const auto got = DownloadTensorF32(y, stream.Handle());
    const int Hout = (H + 2 - 3) / 2 + 1;
    const int Wout = (W + 2 - 3) / 2 + 1;
    std::vector<double> exp(N * C * Hout * Wout);
    for (int n = 0; n < N; ++n)
      for (int c = 0; c < C; ++c)
        for (int oh = 0; oh < Hout; ++oh)
          for (int ow = 0; ow < Wout; ++ow) {
            double best = -1e30;
            for (int kh = 0; kh < 3; ++kh)
              for (int kw = 0; kw < 3; ++kw) {
                const int ih = oh * 2 - 1 + kh;
                const int iw = ow * 2 - 1 + kw;
                if (ih >= 0 && ih < H && iw >= 0 && iw < W)
                  best = std::max(best, static_cast<double>(x_h[((n * C + c) * H + ih) * W + iw]));
              }
            exp[((n * C + c) * Hout + oh) * Wout + ow] = best;
          }
    CheckMaxAbsDiff(got, exp, 0.0, "MaxPool2d");
  }
}

void TestNnConv3x3ReplicateNhwcParity() {
  std::mt19937 rng(618);
  ComputeStream compute;
  const StreamHandle stream = compute.Handle();
  ActivationArena arena;
  constexpr int n = 2, h = 3, w = 67, cin = 128;
  const auto input = UploadAs({n, cin, h, w}, RandomFloats(rng, n * cin * h * w, -0.3f, 0.3f),
                               DType::F16, stream);
  const auto nhwc = Permute(arena, stream, input.Tensor(), {0, 2, 3, 1});

  for (int cout : {64, 96}) {
    ArenaScope scope(arena);
    const auto filters = UploadAs({cout, cin, 3, 3},
                                   RandomFloats(rng, cout * cin * 9, -0.1f, 0.1f), DType::F16,
                                   stream);
    const auto packed = Permute(arena, stream, filters.Tensor(), {2, 3, 0, 1});
    const auto bias = UploadAs({cout}, RandomFloats(rng, cout, -0.1f, 0.1f), DType::F32, stream);
    const auto b = bias.Tensor();
    const std::vector<int64_t> shape{n, h, w, cout};
    Conv2dConfig cfg{1, 1, 1, 1, 1, 1, 1, PadMode::Replicate, Activation::None};

    const auto residual = RandomFloats(rng, n * h * w * cout);
    const auto sum = UploadAs(shape, residual, DType::F32, stream);
    const auto direct = Conv2d(arena, stream, input.Tensor(), filters.Tensor(), &b, cfg);
    auto expected = ToDouble(DownloadTensorF32(Permute(arena, stream, direct, {0, 2, 3, 1}), stream));
    for (size_t i = 0; i < expected.size(); ++i)
      expected[i] += residual[i];
    Conv3x3ReplicateNhwc(stream, nhwc, packed, b, sum.Tensor(), Activation::None, true);
    CheckMaxAbsDiff(DownloadTensorF32(sum.Tensor(), stream), expected, 2e-5,
                    "NHWC conv with FP32 residual");

    cfg.act = Activation::Relu;
    const auto activated =
        Conv2d(arena, stream, input.Tensor(), filters.Tensor(), &b, cfg, DType::F16);
    const auto half = arena.Allocate(shape, DType::F16);
    Conv3x3ReplicateNhwc(stream, nhwc, packed, b, half, Activation::Relu);
    CheckMaxAbsDiff(DownloadTensorF32(half, stream),
                    ToDouble(DownloadTensorF32(Permute(arena, stream, activated, {0, 2, 3, 1}), stream)),
                    1e-3, "NHWC conv with FP16 ReLU");
  }
}

// --- Test 6: Elementwise / Norm / Resize / GridSample / RoPE / DualSoftmax / TopK ---

void TestNnElementwiseNormResizeGridSampleRopeMatchParity() {
  std::mt19937 rng(999);
  ComputeStream stream;
  ActivationArena arena;

  // Cast, Add (broadcast), Mul (broadcast), ScaleBias, ApplyActivation
  {
    ArenaScope scope(arena);
    const auto a_h = RandomFloats(rng, 2 * 4 * 5 * 6, -1.0f, 1.0f);
    const auto b_h = RandomFloats(rng, 4, -1.0f, 1.0f);
    const OwnedTensor a = UploadAs({2, 4, 5, 6}, a_h, DType::F32, stream.Handle());
    const OwnedTensor b = UploadAs({1, 4, 1, 1}, b_h, DType::F32, stream.Handle());
    const NnTensor sum = Add(arena, stream.Handle(), a.Tensor(), b.Tensor());
    const NnTensor prod = Mul(arena, stream.Handle(), sum, b.Tensor());
    const NnTensor sb = ScaleBias(arena, stream.Handle(), prod, 1.5f, -0.25f);
    const NnTensor act = ApplyActivation(arena, stream.Handle(), sb, Activation::GeluErf);
    const auto got = DownloadTensorF32(act, stream.Handle());

    std::vector<double> exp(a_h.size());
    for (int n = 0; n < 2; ++n)
      for (int c = 0; c < 4; ++c)
        for (int p = 0; p < 30; ++p) {
          const size_t idx = (n * 4 + c) * 30 + p;
          const double v = ((static_cast<double>(a_h[idx]) + b_h[c]) * b_h[c]) * 1.5 - 0.25;
          exp[idx] = ActCpu(v, Activation::GeluErf);
        }
    CheckMaxAbsDiff(got, exp, 1e-5, "AddMulScaleBiasAct");
  }

  // LayerNorm (+ residual), LayerNorm2d, GroupNorm, Softmax
  {
    ArenaScope scope(arena);
    const int R = 5, D = 73;
    const auto x_h = RandomFloats(rng, R * D, -2.0f, 2.0f);
    const auto r_h = RandomFloats(rng, R * D, -1.0f, 1.0f);
    const auto w_h = RandomFloats(rng, D, 0.5f, 1.5f);
    const auto b_h = RandomFloats(rng, D, -0.5f, 0.5f);
    const OwnedTensor x = UploadAs({R, D}, x_h, DType::F32, stream.Handle());
    const OwnedTensor r = UploadAs({R, D}, r_h, DType::F32, stream.Handle());
    const OwnedTensor w = UploadAs({D}, w_h, DType::F32, stream.Handle());
    const OwnedTensor b = UploadAs({D}, b_h, DType::F32, stream.Handle());
    const NnTensor rt = r.Tensor(), wt = w.Tensor(), bt = b.Tensor();
    const NnTensor ln = LayerNorm(arena, stream.Handle(), x.Tensor(), &wt, &bt, 1e-5f, &rt);
    const auto got = DownloadTensorF32(ln, stream.Handle());
    std::vector<double> exp(R * D);
    for (int row = 0; row < R; ++row) {
      double mean = 0.0;
      for (int d = 0; d < D; ++d)
        mean += x_h[row * D + d] + r_h[row * D + d];
      mean /= D;
      double var = 0.0;
      for (int d = 0; d < D; ++d) {
        const double df = (x_h[row * D + d] + r_h[row * D + d]) - mean;
        var += df * df;
      }
      var /= D;
      const double inv = 1.0 / std::sqrt(var + 1e-5);
      for (int d = 0; d < D; ++d)
        exp[row * D + d] = ((x_h[row * D + d] + r_h[row * D + d]) - mean) * inv * w_h[d] + b_h[d];
    }
    CheckMaxAbsDiff(got, exp, 1e-5, "LayerNorm_Residual");
  }

  {
    ArenaScope scope(arena);
    const int N = 2, C = 12, H = 4, W = 5;
    const auto x_h = RandomFloats(rng, N * C * H * W, -2.0f, 2.0f);
    const auto w_h = RandomFloats(rng, C, 0.5f, 1.5f);
    const auto b_h = RandomFloats(rng, C, -0.5f, 0.5f);
    const OwnedTensor x = UploadAs({N, C, H, W}, x_h, DType::F32, stream.Handle());
    const OwnedTensor w = UploadAs({C}, w_h, DType::F32, stream.Handle());
    const OwnedTensor b = UploadAs({C}, b_h, DType::F32, stream.Handle());
    const NnTensor wt = w.Tensor(), bt = b.Tensor();

    const NnTensor ln2d = LayerNorm2d(arena, stream.Handle(), x.Tensor(), wt, bt, 1e-6f);
    const auto got_ln2d = DownloadTensorF32(ln2d, stream.Handle());
    std::vector<double> exp_ln2d(x_h.size());
    const int spatial = H * W;
    for (int n = 0; n < N; ++n)
      for (int p = 0; p < spatial; ++p) {
        double mean = 0.0;
        for (int c = 0; c < C; ++c)
          mean += x_h[(n * C + c) * spatial + p];
        mean /= C;
        double var = 0.0;
        for (int c = 0; c < C; ++c) {
          const double df = x_h[(n * C + c) * spatial + p] - mean;
          var += df * df;
        }
        var /= C;
        const double inv = 1.0 / std::sqrt(var + 1e-6);
        for (int c = 0; c < C; ++c)
          exp_ln2d[(n * C + c) * spatial + p] =
              (x_h[(n * C + c) * spatial + p] - mean) * inv * w_h[c] + b_h[c];
      }
    CheckMaxAbsDiff(got_ln2d, exp_ln2d, 1e-5, "LayerNorm2d");

    const int G = 4;
    const NnTensor gn = GroupNorm(arena, stream.Handle(), x.Tensor(), &wt, &bt, G, 1e-5f);
    const auto got_gn = DownloadTensorF32(gn, stream.Handle());
    std::vector<double> exp_gn(x_h.size());
    const int c_per_g = C / G;
    const int g_sz = c_per_g * spatial;
    for (int n = 0; n < N; ++n)
      for (int g = 0; g < G; ++g) {
        const int base = (n * C + g * c_per_g) * spatial;
        double mean = 0.0;
        for (int i = 0; i < g_sz; ++i)
          mean += x_h[base + i];
        mean /= g_sz;
        double var = 0.0;
        for (int i = 0; i < g_sz; ++i) {
          const double df = x_h[base + i] - mean;
          var += df * df;
        }
        var /= g_sz;
        const double inv = 1.0 / std::sqrt(var + 1e-5);
        for (int i = 0; i < g_sz; ++i) {
          const int c = g * c_per_g + i / spatial;
          exp_gn[base + i] = (x_h[base + i] - mean) * inv * w_h[c] + b_h[c];
        }
      }
    CheckMaxAbsDiff(got_gn, exp_gn, 1e-5, "GroupNorm");
  }

  // Softmax + Permute + Concat
  {
    ArenaScope scope(arena);
    const auto x_h = RandomFloats(rng, 2 * 3 * 5 * 7, -3.0f, 3.0f);
    const OwnedTensor x = UploadAs({2, 3, 5, 7}, x_h, DType::F32, stream.Handle());
    const NnTensor sm = Softmax(arena, stream.Handle(), x.Tensor());
    const auto got_sm = DownloadTensorF32(sm, stream.Handle());
    std::vector<double> exp_sm(x_h.size());
    for (int r = 0; r < 30; ++r) {
      double mx = -1e30;
      for (int d = 0; d < 7; ++d)
        mx = std::max(mx, static_cast<double>(x_h[r * 7 + d]));
      double s = 0.0;
      for (int d = 0; d < 7; ++d) {
        exp_sm[r * 7 + d] = std::exp(x_h[r * 7 + d] - mx);
        s += exp_sm[r * 7 + d];
      }
      for (int d = 0; d < 7; ++d)
        exp_sm[r * 7 + d] /= s;
    }
    CheckMaxAbsDiff(got_sm, exp_sm, 1e-6, "Softmax");

    const NnTensor perm = Permute(arena, stream.Handle(), x.Tensor(), {0, 2, 3, 1});
    Require(perm.shape == std::vector<int64_t>({2, 5, 7, 3}), "Permute shape mismatch");
    const auto got_p = DownloadTensorF32(perm, stream.Handle());
    std::vector<double> exp_p(x_h.size());
    for (int b = 0; b < 2; ++b)
      for (int c = 0; c < 3; ++c)
        for (int h = 0; h < 5; ++h)
          for (int w = 0; w < 7; ++w)
            exp_p[((b * 5 + h) * 7 + w) * 3 + c] = x_h[((b * 3 + c) * 5 + h) * 7 + w];
    CheckMaxAbsDiff(got_p, exp_p, 0.0, "Permute");

    const auto y_h = RandomFloats(rng, 2 * 4 * 5 * 7, -1.0f, 1.0f);
    const OwnedTensor y = UploadAs({2, 4, 5, 7}, y_h, DType::F32, stream.Handle());
    const NnTensor cat = Concat(arena, stream.Handle(), {x.Tensor(), y.Tensor()}, 1);
    Require(cat.shape == std::vector<int64_t>({2, 7, 5, 7}), "Concat shape mismatch");
    const auto got_cat = DownloadTensorF32(cat, stream.Handle());
    std::vector<double> exp_cat(2 * 7 * 5 * 7);
    for (int b = 0; b < 2; ++b) {
      for (int c = 0; c < 3; ++c)
        for (int p = 0; p < 35; ++p)
          exp_cat[(b * 7 + c) * 35 + p] = x_h[(b * 3 + c) * 35 + p];
      for (int c = 0; c < 4; ++c)
        for (int p = 0; p < 35; ++p)
          exp_cat[(b * 7 + 3 + c) * 35 + p] = y_h[(b * 4 + c) * 35 + p];
    }
    CheckMaxAbsDiff(got_cat, exp_cat, 0.0, "Concat");
  }

  // Resize2d (Nearest, Bilinear, Bicubic a=-0.75)
  {
    ArenaScope scope(arena);
    const int N = 1, C = 2, H = 5, W = 6, Hout = 9, Wout = 10;
    const auto x_h = RandomFloats(rng, N * C * H * W, -1.0f, 1.0f);
    const OwnedTensor x = UploadAs({N, C, H, W}, x_h, DType::F32, stream.Handle());

    for (auto mode : {ResizeMode::Nearest, ResizeMode::Bilinear, ResizeMode::Bicubic}) {
      const NnTensor r = Resize2d(arena, stream.Handle(), x.Tensor(), Hout, Wout, mode, false);
      const auto got = DownloadTensorF32(r, stream.Handle());
      std::vector<double> exp(N * C * Hout * Wout, 0.0);

      auto cc1 = [](double t) {
        constexpr double a = -0.75;
        return ((a + 2.0) * t - (a + 3.0)) * t * t + 1.0;
      };
      auto cc2 = [](double t) {
        constexpr double a = -0.75;
        return ((a * t - 5.0 * a) * t + 8.0 * a) * t - 4.0 * a;
      };

      for (int c = 0; c < C; ++c) {
        for (int oh = 0; oh < Hout; ++oh) {
          for (int ow = 0; ow < Wout; ++ow) {
            double out_v = 0.0;
            if (mode == ResizeMode::Nearest) {
              const int iy = std::min(static_cast<int>(std::floor(oh * (double(H) / Hout))), H - 1);
              const int ix = std::min(static_cast<int>(std::floor(ow * (double(W) / Wout))), W - 1);
              out_v = x_h[(c * H + iy) * W + ix];
            } else if (mode == ResizeMode::Bilinear) {
              const double ry = std::clamp((oh + 0.5) * (double(H) / Hout) - 0.5, 0.0, double(H - 1));
              const double rx = std::clamp((ow + 0.5) * (double(W) / Wout) - 0.5, 0.0, double(W - 1));
              const int y0 = static_cast<int>(std::floor(ry));
              const int x0 = static_cast<int>(std::floor(rx));
              const int y1 = std::min(y0 + 1, H - 1);
              const int x1 = std::min(x0 + 1, W - 1);
              const double wy1 = ry - y0, wx1 = rx - x0;
              out_v = (1.0 - wy1) * ((1.0 - wx1) * x_h[(c * H + y0) * W + x0] +
                                     wx1 * x_h[(c * H + y0) * W + x1]) +
                      wy1 * ((1.0 - wx1) * x_h[(c * H + y1) * W + x0] +
                             wx1 * x_h[(c * H + y1) * W + x1]);
            } else {
              const double ry = (oh + 0.5) * (double(H) / Hout) - 0.5;
              const double rx = (ow + 0.5) * (double(W) / Wout) - 0.5;
              const int by = static_cast<int>(std::floor(ry));
              const int bx = static_cast<int>(std::floor(rx));
              const double ty = ry - by, tx = rx - bx;
              const double wy[4] = {cc2(1.0 + ty), cc1(ty), cc1(1.0 - ty), cc2(2.0 - ty)};
              const double wx[4] = {cc2(1.0 + tx), cc1(tx), cc1(1.0 - tx), cc2(2.0 - tx)};
              for (int j = 0; j < 4; ++j) {
                const int iy = std::clamp(by - 1 + j, 0, H - 1);
                for (int i = 0; i < 4; ++i) {
                  const int ix = std::clamp(bx - 1 + i, 0, W - 1);
                  out_v += wy[j] * wx[i] * x_h[(c * H + iy) * W + ix];
                }
              }
            }
            exp[(c * Hout + oh) * Wout + ow] = out_v;
          }
        }
      }
      CheckMaxAbsDiff(got, exp, 1e-5, "Resize2d");
    }
  }

  // GridSample2d (including out-of-bounds zero pad)
  {
    ArenaScope scope(arena);
    const int N = 2, C = 3, H = 6, W = 7, Hout = 5, Wout = 8;
    const auto x_h = RandomFloats(rng, N * C * H * W, -1.0f, 1.0f);
    const auto g_h = RandomFloats(rng, N * Hout * Wout * 2, -1.4f, 1.4f);
    const OwnedTensor x = UploadAs({N, C, H, W}, x_h, DType::F32, stream.Handle());
    const OwnedTensor g = UploadAs({N, Hout, Wout, 2}, g_h, DType::F32, stream.Handle());
    for (bool ac : {false, true}) {
      const NnTensor y = GridSample2d(arena, stream.Handle(), x.Tensor(), g.Tensor(), ac);
      const auto got = DownloadTensorF32(y, stream.Handle());
      std::vector<double> exp(N * C * Hout * Wout, 0.0);
      for (int n = 0; n < N; ++n)
        for (int oh = 0; oh < Hout; ++oh)
          for (int ow = 0; ow < Wout; ++ow) {
            const double gx = g_h[((n * Hout + oh) * Wout + ow) * 2];
            const double gy = g_h[((n * Hout + oh) * Wout + ow) * 2 + 1];
            const double ix = ac ? ((gx + 1.0) * 0.5 * (W - 1)) : (((gx + 1.0) * W - 1.0) * 0.5);
            const double iy = ac ? ((gy + 1.0) * 0.5 * (H - 1)) : (((gy + 1.0) * H - 1.0) * 0.5);
            const int x0 = static_cast<int>(std::floor(ix));
            const int y0 = static_cast<int>(std::floor(iy));
            const double nw = (x0 + 1 - ix) * (y0 + 1 - iy);
            const double ne = (ix - x0) * (y0 + 1 - iy);
            const double sw = (x0 + 1 - ix) * (iy - y0);
            const double se = (ix - x0) * (iy - y0);
            for (int c = 0; c < C; ++c) {
              double v = 0.0;
              auto sample = [&](int yy, int xx, double wgt) {
                if (xx >= 0 && xx < W && yy >= 0 && yy < H)
                  v += wgt * x_h[((n * C + c) * H + yy) * W + xx];
              };
              sample(y0, x0, nw);
              sample(y0, x0 + 1, ne);
              sample(y0 + 1, x0, sw);
              sample(y0 + 1, x0 + 1, se);
              exp[((n * C + c) * Hout + oh) * Wout + ow] = v;
            }
          }
      CheckMaxAbsDiff(got, exp, 1e-5, "GridSample2d");
    }
  }

  // ApplyRopePaired
  {
    ArenaScope scope(arena);
    const int B = 2, H = 4, S = 17, D = 64;
    const auto x_h = RandomFloats(rng, B * H * S * D, -1.0f, 1.0f);
    const auto ang = RandomFloats(rng, S * (D / 2), -3.14f, 3.14f);
    std::vector<float> c_h(S * D), s_h(S * D);
    for (int s = 0; s < S; ++s)
      for (int p = 0; p < D / 2; ++p) {
        c_h[s * D + 2 * p] = c_h[s * D + 2 * p + 1] = std::cos(ang[s * (D / 2) + p]);
        s_h[s * D + 2 * p] = s_h[s * D + 2 * p + 1] = std::sin(ang[s * (D / 2) + p]);
      }
    const OwnedTensor x = UploadAs({B, H, S, D}, x_h, DType::F32, stream.Handle());
    const OwnedTensor cb = UploadAs({1, 1, S, D}, c_h, DType::F32, stream.Handle());
    const OwnedTensor sb = UploadAs({1, 1, S, D}, s_h, DType::F32, stream.Handle());
    const NnTensor y = ApplyRopePaired(arena, stream.Handle(), x.Tensor(), cb.Tensor(), sb.Tensor());
    const auto got = DownloadTensorF32(y, stream.Handle());
    std::vector<double> exp(x_h.size());
    for (int b = 0; b < B; ++b)
      for (int h = 0; h < H; ++h)
        for (int s = 0; s < S; ++s)
          for (int p = 0; p < D / 2; ++p) {
            const size_t xi = ((b * H + h) * S + s) * D + 2 * p;
            const size_t ci = s * D + 2 * p;
            exp[xi] = double(x_h[xi]) * c_h[ci] - double(x_h[xi + 1]) * s_h[ci];
            exp[xi + 1] = double(x_h[xi + 1]) * c_h[ci + 1] + double(x_h[xi]) * s_h[ci + 1];
          }
    CheckMaxAbsDiff(got, exp, 1e-6, "ApplyRopePaired");
  }

  // CosSinInterleave
  {
    ArenaScope scope(arena);
    const int B = 2, S = 19, F = 32;
    const auto p_h = RandomFloats(rng, B * S * F, -3.14f, 3.14f);
    const OwnedTensor p = UploadAs({B, S, F}, p_h, DType::F32, stream.Handle());
    NnTensor c_out, s_out;
    CosSinInterleave(arena, stream.Handle(), p.Tensor(), c_out, s_out);
    Require(c_out.shape == std::vector<int64_t>({B, 1, S, 2 * F}) &&
                s_out.shape == std::vector<int64_t>({B, 1, S, 2 * F}),
            "CosSinInterleave output shape mismatch");
    const auto got_c = DownloadTensorF32(c_out, stream.Handle());
    const auto got_s = DownloadTensorF32(s_out, stream.Handle());
    std::vector<double> exp_c(B * S * 2 * F), exp_s(B * S * 2 * F);
    for (size_t i = 0; i < p_h.size(); ++i) {
      exp_c[2 * i] = exp_c[2 * i + 1] = std::cos(static_cast<double>(p_h[i]));
      exp_s[2 * i] = exp_s[2 * i + 1] = std::sin(static_cast<double>(p_h[i]));
    }
    CheckMaxAbsDiff(got_c, exp_c, 1e-6, "CosSinInterleave_Cos");
    CheckMaxAbsDiff(got_s, exp_s, 1e-6, "CosSinInterleave_Sin");
  }

  // DualSoftmaxMatch + padding invariance
  {
    ArenaScope scope(arena);
    const int B = 2, Na = 17, Nb = 23;
    auto sim_h = RandomFloats(rng, B * Na * Nb, -2.0f, 2.0f);
    // Boost diagonal pairs so several mutual matches exceed min_confidence=0.1.
    for (int b = 0; b < B; ++b)
      for (int i = 0; i < 8; ++i)
        sim_h[(b * Na + i) * Nb + i] = 5.0f;
    std::vector<float> ma_h(B * Na, 0.0f), mb_h(B * Nb, 0.0f);
    for (int b = 0; b < B; ++b) {
      for (int i = 0; i < 12; ++i)
        ma_h[b * Na + i] = 1.0f;
      for (int j = 0; j < 15; ++j)
        mb_h[b * Nb + j] = 1.0f;
    }

    const OwnedTensor sim1 = UploadAs({B, Na, Nb}, sim_h, DType::F32, stream.Handle());
    const OwnedTensor ma = UploadAs({B, Na}, ma_h, DType::F32, stream.Handle());
    const OwnedTensor mb = UploadAs({B, Nb}, mb_h, DType::F32, stream.Handle());
    const NnTensor mat = ma.Tensor(), mbt = mb.Tensor();

    NnTensor m1, c1;
    DualSoftmaxMatch(arena, stream.Handle(), sim1.Tensor(), &mat, &mbt, 0.1f, m1, c1);
    const auto got_m1 = DownloadTensorI32(m1, stream.Handle());
    const auto got_c1 = DownloadTensorF32(c1, stream.Handle());

    // CPU FP64 reference.
    std::vector<int32_t> exp_m(B * Na, -1);
    std::vector<double> exp_c(B * Na, 0.0);
    for (int b = 0; b < B; ++b) {
      std::vector<double> scores(Na * Nb, 0.0);
      std::vector<double> pa(Na * Nb, 0.0), pb(Na * Nb, 0.0);
      for (int i = 0; i < Na; ++i) {
        double mx = -1e30;
        for (int j = 0; j < Nb; ++j)
          mx = std::max(mx, mb_h[b * Nb + j] > 0 ? double(sim_h[(b * Na + i) * Nb + j]) : -10000.0);
        double s = 0.0;
        for (int j = 0; j < Nb; ++j) {
          const double v = mb_h[b * Nb + j] > 0 ? double(sim_h[(b * Na + i) * Nb + j]) : -10000.0;
          pa[i * Nb + j] = std::exp(v - mx);
          s += pa[i * Nb + j];
        }
        for (int j = 0; j < Nb; ++j)
          pa[i * Nb + j] /= s;
      }
      for (int j = 0; j < Nb; ++j) {
        double mx = -1e30;
        for (int i = 0; i < Na; ++i)
          mx = std::max(mx, ma_h[b * Na + i] > 0 ? double(sim_h[(b * Na + i) * Nb + j]) : -10000.0);
        double s = 0.0;
        for (int i = 0; i < Na; ++i) {
          const double v = ma_h[b * Na + i] > 0 ? double(sim_h[(b * Na + i) * Nb + j]) : -10000.0;
          pb[i * Nb + j] = std::exp(v - mx);
          s += pb[i * Nb + j];
        }
        for (int i = 0; i < Na; ++i)
          pb[i * Nb + j] /= s;
      }
      for (int i = 0; i < Na; ++i)
        for (int j = 0; j < Nb; ++j)
          scores[i * Nb + j] = pa[i * Nb + j] * pb[i * Nb + j] * ma_h[b * Na + i] * mb_h[b * Nb + j];
      std::vector<int> col_arg(Nb, 0);
      for (int j = 0; j < Nb; ++j) {
        double bv = -1.0;
        for (int i = 0; i < Na; ++i)
          if (scores[i * Nb + j] > bv) {
            bv = scores[i * Nb + j];
            col_arg[j] = i;
          }
      }
      for (int i = 0; i < Na; ++i) {
        double bv = -1.0;
        int bi = 0;
        for (int j = 0; j < Nb; ++j)
          if (scores[i * Nb + j] > bv) {
            bv = scores[i * Nb + j];
            bi = j;
          }
        const bool mutual = (col_arg[bi] == i);
        const bool valid = mutual && (bv > 0.1) && (ma_h[b * Na + i] > 0) && (mb_h[b * Nb + bi] > 0);
        exp_m[b * Na + i] = valid ? bi : -1;
        exp_c[b * Na + i] = mutual ? bv : 0.0;
      }
    }
    Require(got_m1 == exp_m, "DualSoftmaxMatch indices mismatch");
    CheckMaxAbsDiff(got_c1, exp_c, 1e-6, "DualSoftmaxMatch confidence");

    // Mutate padded elements (where mask == 0) and confirm identical outputs!
    for (int b = 0; b < B; ++b)
      for (int i = 0; i < Na; ++i)
        for (int j = 0; j < Nb; ++j)
          if (i >= 12 || j >= 15)
            sim_h[(b * Na + i) * Nb + j] = 999.0f;
    const OwnedTensor sim2 = UploadAs({B, Na, Nb}, sim_h, DType::F32, stream.Handle());
    NnTensor m2, c2;
    DualSoftmaxMatch(arena, stream.Handle(), sim2.Tensor(), &mat, &mbt, 0.1f, m2, c2);
    Require(DownloadTensorI32(m2, stream.Handle()) == got_m1,
            "DualSoftmaxMatch padding invariance violated (matches)");
    CheckMaxAbsDiff(DownloadTensorF32(c2, stream.Handle()), ToDouble(got_c1), 1e-6,
                    "DualSoftmaxMatch padding invariance (confidence)");
  }

  // TopKRows (with duplicate tie-breaking & negative values)
  {
    ArenaScope scope(arena);
    const int R = 4, C = 200, k = 20;
    auto s_h = RandomFloats(rng, R * C, -10.0f, 10.0f);
    s_h[0 * C + 5] = 15.0f;
    s_h[0 * C + 120] = 15.0f;  // tie: index 5 must come before 120
    const OwnedTensor s = UploadAs({R, C}, s_h, DType::F32, stream.Handle());
    NnTensor vals, idxs;
    TopKRows(arena, stream.Handle(), s.Tensor(), k, vals, idxs);
    const auto got_v = DownloadTensorF32(vals, stream.Handle());
    const auto got_i = DownloadTensorI32(idxs, stream.Handle());

    for (int r = 0; r < R; ++r) {
      std::vector<int32_t> order(C);
      std::iota(order.begin(), order.end(), 0);
      std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
        return s_h[r * C + a] > s_h[r * C + b];
      });
      for (int j = 0; j < k; ++j) {
        Require(got_i[r * k + j] == order[j], "TopKRows index mismatch");
        Require(got_v[r * k + j] == s_h[r * C + order[j]], "TopKRows value mismatch");
      }
    }
  }

  // Activation::Exp, RemapPointsExp, L2NormalizeLastDim
  {
    ArenaScope scope(arena);
    const auto e_h = RandomFloats(rng, 2 * 32, -2.0f, 2.0f);
    const OwnedTensor e_in = UploadAs({2, 32}, e_h, DType::F32, stream.Handle());
    const NnTensor e_out = ApplyActivation(arena, stream.Handle(), e_in.Tensor(), Activation::Exp);
    const auto got_e = DownloadTensorF32(e_out, stream.Handle());
    std::vector<double> exp_e(e_h.size());
    for (size_t i = 0; i < e_h.size(); ++i)
      exp_e[i] = std::exp(static_cast<double>(e_h[i]));
    CheckMaxAbsDiff(got_e, exp_e, 1e-5, "Activation_Exp");

    const int B = 2, H = 7, W = 9;
    const auto p_h = RandomFloats(rng, B * H * W * 3, -1.5f, 1.5f);
    const OwnedTensor p_in = UploadAs({B, H, W, 3}, p_h, DType::F32, stream.Handle());
    const NnTensor p_out = RemapPointsExp(arena, stream.Handle(), p_in.Tensor());
    const auto got_p = DownloadTensorF32(p_out, stream.Handle());
    std::vector<double> exp_p(p_h.size());
    for (int i = 0; i < B * H * W; ++i) {
      const double z = std::exp(static_cast<double>(p_h[3 * i + 2]));
      exp_p[3 * i + 0] = static_cast<double>(p_h[3 * i + 0]) * z;
      exp_p[3 * i + 1] = static_cast<double>(p_h[3 * i + 1]) * z;
      exp_p[3 * i + 2] = z;
    }
    CheckMaxAbsDiff(got_p, exp_p, 1e-5, "RemapPointsExp");

    auto n_h = RandomFloats(rng, B * H * W * 3, -2.0f, 2.0f);
    // Row 0 near-zero to verify eps clamp behavior matching F.normalize.
    n_h[0] = 1e-20f;
    n_h[1] = -1e-20f;
    n_h[2] = 0.0f;
    const OwnedTensor n_in = UploadAs({B, H, W, 3}, n_h, DType::F32, stream.Handle());
    const NnTensor n_out = L2NormalizeLastDim(arena, stream.Handle(), n_in.Tensor(), 1e-12f);
    const auto got_n = DownloadTensorF32(n_out, stream.Handle());
    std::vector<double> exp_n(n_h.size());
    for (int i = 0; i < B * H * W; ++i) {
      const double x0 = n_h[3 * i + 0], x1 = n_h[3 * i + 1], x2 = n_h[3 * i + 2];
      const double inv = 1.0 / std::max(std::sqrt(x0 * x0 + x1 * x1 + x2 * x2), 1e-12);
      exp_n[3 * i + 0] = x0 * inv;
      exp_n[3 * i + 1] = x1 * inv;
      exp_n[3 * i + 2] = x2 * inv;
    }
    CheckMaxAbsDiff(got_n, exp_n, 1e-6, "L2NormalizeLastDim");
  }

  // SAM 3 helpers: Clamp, GatherRows, GenSineEmbedBox4, BuildBoxRpbDeltas,
  // AssembleBoxRpbMask, RefineBoxesInverseSigmoid.
  {
    ArenaScope scope(arena);
    const auto c_h = RandomFloats(rng, 2 * 32, -20.0f, 20.0f);
    const OwnedTensor c_in = UploadAs({2, 32}, c_h, DType::F32, stream.Handle());
    const NnTensor c_out = Clamp(arena, stream.Handle(), c_in.Tensor(), -12.0f, 12.0f);
    const auto got_c = DownloadTensorF32(c_out, stream.Handle());
    std::vector<double> exp_c(c_h.size());
    for (size_t i = 0; i < c_h.size(); ++i)
      exp_c[i] = std::clamp(static_cast<double>(c_h[i]), -12.0, 12.0);
    CheckMaxAbsDiff(got_c, exp_c, 0.0, "Clamp");

    const int B = 2, N = 15, K = 5, D = 7;
    const auto g_src_h = RandomFloats(rng, B * N * D, -3.0f, 3.0f);
    const std::vector<int32_t> g_idx_h = {0, 14, 7, 3, 9, 12, 1, 0, 8, 5};
    const OwnedTensor g_src = UploadAs({B, N, D}, g_src_h, DType::F32, stream.Handle());
    const OwnedTensor g_idx =
        OwnedTensor::FromHostRaw({B, K}, DType::I32, g_idx_h.data(),
                                 g_idx_h.size() * sizeof(int32_t), stream.Handle());
    const NnTensor g_out = GatherRows(arena, stream.Handle(), g_src.Tensor(), g_idx.Tensor());
    const auto got_g = DownloadTensorF32(g_out, stream.Handle());
    std::vector<double> exp_g(B * K * D);
    for (int b = 0; b < B; ++b)
      for (int k = 0; k < K; ++k)
        for (int d = 0; d < D; ++d)
          exp_g[(b * K + k) * D + d] = g_src_h[(b * N + g_idx_h[b * K + k]) * D + d];
    CheckMaxAbsDiff(got_g, exp_g, 0.0, "GatherRows");

    const int Q = 4, H = 5, W = 6, Hh = 3;
    const auto box_h = RandomFloats(rng, B * Q * 4, 0.05f, 0.95f);
    const OwnedTensor boxes = UploadAs({B, Q, 4}, box_h, DType::F32, stream.Handle());
    const NnTensor sine = GenSineEmbedBox4(arena, stream.Handle(), boxes.Tensor());
    const auto got_sine = DownloadTensorF32(sine, stream.Handle());
    std::vector<double> exp_sine(B * Q * 512);
    constexpr double kPi2 = 2.0 * 3.14159265358979323846;
    for (int i = 0; i < B * Q; ++i) {
      for (int c = 0; c < 512; ++c) {
        const int blk = c / 128;
        const int feat = c % 128;
        const int ci = (blk == 0) ? 1 : (blk == 1) ? 0 : blk;
        const double dim_t = std::pow(10000.0, 2.0 * (feat / 2) / 128.0);
        const double ang = (static_cast<double>(box_h[i * 4 + ci]) * kPi2) / dim_t;
        exp_sine[i * 512 + c] = (feat % 2 == 0) ? std::sin(ang) : std::cos(ang);
      }
    }
    CheckMaxAbsDiff(got_sine, exp_sine, 1e-5, "GenSineEmbedBox4");

    NnTensor dx, dy;
    BuildBoxRpbDeltas(arena, stream.Handle(), boxes.Tensor(), H, W, dx, dy);
    const auto got_dx = DownloadTensorF32(dx, stream.Handle());
    const auto got_dy = DownloadTensorF32(dy, stream.Handle());
    auto log_norm = [](double d) {
      const double s = d * 8.0;
      return s == 0.0 ? 0.0 : std::copysign(std::log2(std::abs(s) + 1.0) / 3.0, s);
    };
    std::vector<double> exp_dx(B * Q * W * 2), exp_dy(B * Q * H * 2);
    for (int i = 0; i < B * Q; ++i) {
      const double cx = box_h[i * 4 + 0], cy = box_h[i * 4 + 1], w = box_h[i * 4 + 2],
                   h = box_h[i * 4 + 3];
      for (int xw = 0; xw < W; ++xw) {
        const double cw = static_cast<double>(xw) / W;
        exp_dx[(i * W + xw) * 2 + 0] = log_norm(cw - (cx - 0.5 * w));
        exp_dx[(i * W + xw) * 2 + 1] = log_norm(cw - (cx + 0.5 * w));
      }
      for (int yh = 0; yh < H; ++yh) {
        const double ch = static_cast<double>(yh) / H;
        exp_dy[(i * H + yh) * 2 + 0] = log_norm(ch - (cy - 0.5 * h));
        exp_dy[(i * H + yh) * 2 + 1] = log_norm(ch - (cy + 0.5 * h));
      }
    }
    CheckMaxAbsDiff(got_dx, exp_dx, 1e-5, "BuildBoxRpbDeltas_X");
    CheckMaxAbsDiff(got_dy, exp_dy, 1e-5, "BuildBoxRpbDeltas_Y");

    const auto rx_h = RandomFloats(rng, B * Q * W * Hh, -2.0f, 2.0f);
    const auto ry_h = RandomFloats(rng, B * Q * H * Hh, -2.0f, 2.0f);
    const OwnedTensor rx = UploadAs({B, Q, W, Hh}, rx_h, DType::F32, stream.Handle());
    const OwnedTensor ry = UploadAs({B, Q, H, Hh}, ry_h, DType::F32, stream.Handle());
    const NnTensor mask = AssembleBoxRpbMask(arena, stream.Handle(), rx.Tensor(), ry.Tensor(), true);
    const auto got_mask = DownloadTensorF32(mask, stream.Handle());
    std::vector<double> exp_mask(B * Hh * (Q + 1) * H * W, 0.0);
    for (int b = 0; b < B; ++b)
      for (int h = 0; h < Hh; ++h)
        for (int q = 0; q < Q; ++q)
          for (int yh = 0; yh < H; ++yh)
            for (int xw = 0; xw < W; ++xw) {
              const size_t dst = (((b * Hh + h) * (Q + 1) + (q + 1)) * H + yh) * W + xw;
              const size_t sx = ((b * Q + q) * W + xw) * Hh + h;
              const size_t sy = ((b * Q + q) * H + yh) * Hh + h;
              exp_mask[dst] = static_cast<double>(ry_h[sy]) + static_cast<double>(rx_h[sx]);
            }
    CheckMaxAbsDiff(got_mask, exp_mask, 1e-6, "AssembleBoxRpbMask");

    const auto d_h = RandomFloats(rng, B * Q * 4, -1.5f, 1.5f);
    const OwnedTensor d_in = UploadAs({B, Q, 4}, d_h, DType::F32, stream.Handle());
    const NnTensor ref_out =
        RefineBoxesInverseSigmoid(arena, stream.Handle(), boxes.Tensor(), d_in.Tensor(), 1e-3f);
    const auto got_ref = DownloadTensorF32(ref_out, stream.Handle());
    std::vector<double> exp_ref(B * Q * 4);
    for (size_t i = 0; i < exp_ref.size(); ++i) {
      const double x = std::clamp(static_cast<double>(box_h[i]), 0.0, 1.0);
      const double inv = std::log(std::max(x, 1e-3) / std::max(1.0 - x, 1e-3));
      exp_ref[i] = 1.0 / (1.0 + std::exp(-(inv + d_h[i])));
    }
    CheckMaxAbsDiff(got_ref, exp_ref, 1e-6, "RefineBoxesInverseSigmoid");
  }
}

void TestNnFastKernelsParity() {
  ComputeStream stream;
  ActivationArena arena(16ull << 20);
  std::mt19937 rng(20261203u);

  // 1. Large F16xF16 GemmTcF16FastKernel (128x128 & 64x64) + GemmFp32FastKernel
  {
    auto run_gemm_case = [&](int M, int N, int K, bool trans_b, DType a_dt, DType b_dt,
                             DType out_dt, Activation act, double tol, const std::string& tag) {
      ArenaScope s(arena);
      const auto a_raw = RandomFloats(rng, static_cast<size_t>(M) * K, -0.5f, 0.5f);
      const auto b_raw = RandomFloats(rng, static_cast<size_t>(K) * N, -0.5f, 0.5f);
      const auto bias_raw = RandomFloats(rng, static_cast<size_t>(N), -0.3f, 0.3f);
      const auto res_raw = RandomFloats(rng, static_cast<size_t>(M) * N, -0.5f, 0.5f);

      const auto a_h = UploadAs({M, K}, a_raw, a_dt, stream.Handle());
      const auto b_shape = trans_b ? std::vector<int64_t>{N, K} : std::vector<int64_t>{K, N};
      const auto b_h = UploadAs(b_shape, b_raw, b_dt, stream.Handle());
      const auto bias_h = UploadAs({N}, bias_raw, DType::F32, stream.Handle());
      const auto res_h = UploadAs({M, N}, res_raw, out_dt, stream.Handle());

      const NnTensor bias_t = bias_h.Tensor();
      const NnTensor res_t = res_h.Tensor();
      const NnTensor out = Gemm(arena, stream.Handle(), a_h.Tensor(), b_h.Tensor(), false, trans_b,
                                &bias_t, act, &res_t, out_dt, 0.75f);
      const auto got = DownloadTensorF32(out, stream.Handle());

      const auto a_ref = (a_dt == DType::F16) ? ToDoubleRoundHalf(a_raw) : ToDouble(a_raw);
      const auto b_ref = (b_dt == DType::F16) ? ToDoubleRoundHalf(b_raw) : ToDouble(b_raw);
      const auto r_ref = (out_dt == DType::F16) ? ToDoubleRoundHalf(res_raw) : ToDouble(res_raw);
      std::vector<double> exp(static_cast<size_t>(M) * N, 0.0);
      for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
          double acc = 0.0;
          for (int k = 0; k < K; ++k) {
            const double bv = trans_b ? b_ref[n * K + k] : b_ref[k * N + n];
            acc += a_ref[m * K + k] * bv;
          }
          double v = ActCpu(0.75 * acc + bias_raw[n], act) + r_ref[m * N + n];
          if (out_dt == DType::F16)
            v = static_cast<double>(HalfBitsToFloat(FloatToHalfBits(static_cast<float>(v))));
          exp[m * N + n] = v;
        }
      }
      CheckMaxAbsDiff(got, exp, tol, tag);
    };

    run_gemm_case(160, 192, 72, true, DType::F16, DType::F16, DType::F16, Activation::GeluErf, 2e-2,
                  "FastGemmF16_TB1_128");
    run_gemm_case(144, 152, 64, false, DType::F16, DType::F16, DType::F32, Activation::Relu, 1e-2,
                  "FastGemmF16_TB0_128");
    run_gemm_case(40, 120, 40, false, DType::F16, DType::F16, DType::F16, Activation::None, 2e-2,
                  "FastGemmF16_TB0_64");
    run_gemm_case(140, 160, 64, true, DType::F32, DType::F32, DType::F32, Activation::None, 1e-4,
                  "FastGemmF32_TB1_128");
    run_gemm_case(140, 160, 64, false, DType::F32, DType::F32, DType::F32, Activation::Relu, 1e-4,
                  "FastGemmF32_TB0_128");
  }

  // 2. Depthwise 5x5 tiled conv + Batched 1x1 & 3x3 Conv2d
  {
    const int N = 2, C = 48, H = 24, W = 40;
    const auto x_raw = RandomFloats(rng, static_cast<size_t>(N) * C * H * W, -0.6f, 0.6f);
    const auto w_raw = RandomFloats(rng, static_cast<size_t>(C) * 25, -0.3f, 0.3f);
    const auto b_raw = RandomFloats(rng, static_cast<size_t>(C), -0.2f, 0.2f);
    const auto x_h = UploadAs({N, C, H, W}, x_raw, DType::F16, stream.Handle());
    const auto w_h = UploadAs({C, 1, 5, 5}, w_raw, DType::F16, stream.Handle());
    const auto b_h = UploadAs({C}, b_raw, DType::F32, stream.Handle());
    const NnTensor b_t = b_h.Tensor();
    const Conv2dConfig dw_cfg{1, 1, 2, 2, 1, 1, C, PadMode::Zeros, Activation::Relu};
    const NnTensor out = Conv2d(arena, stream.Handle(), x_h.Tensor(), w_h.Tensor(), &b_t, dw_cfg,
                                DType::F16);
    const auto got = DownloadTensorF32(out, stream.Handle());
    const auto xr = ToDoubleRoundHalf(x_raw);
    const auto wr = ToDoubleRoundHalf(w_raw);
    std::vector<double> exp(got.size(), 0.0);
    for (int n = 0; n < N; ++n) {
      for (int c = 0; c < C; ++c) {
        for (int oh = 0; oh < H; ++oh) {
          for (int ow = 0; ow < W; ++ow) {
            double acc = b_raw[c];
            for (int kh = 0; kh < 5; ++kh) {
              for (int kw = 0; kw < 5; ++kw) {
                const int ih = oh - 2 + kh, iw = ow - 2 + kw;
                if (ih >= 0 && ih < H && iw >= 0 && iw < W)
                  acc += xr[((n * C + c) * H + ih) * W + iw] * wr[(c * 5 + kh) * 5 + kw];
              }
            }
            exp[((n * C + c) * H + oh) * W + ow] =
                static_cast<double>(HalfBitsToFloat(FloatToHalfBits(static_cast<float>(
                    std::max(0.0, acc)))));
          }
        }
      }
    }
    CheckMaxAbsDiff(got, exp, 2e-2, "Depthwise5x5_F16");

    // Batched 1x1 conv
    const int Cout = 64, P_h = 16, P_w = 24;
    const auto x1_raw = RandomFloats(rng, static_cast<size_t>(N) * C * P_h * P_w, -0.5f, 0.5f);
    const auto w1_raw = RandomFloats(rng, static_cast<size_t>(Cout) * C, -0.3f, 0.3f);
    const auto b1_raw = RandomFloats(rng, static_cast<size_t>(Cout), -0.2f, 0.2f);
    const auto x1 = UploadAs({N, C, P_h, P_w}, x1_raw, DType::F16, stream.Handle());
    const auto w1 = UploadAs({Cout, C, 1, 1}, w1_raw, DType::F16, stream.Handle());
    const auto b1 = UploadAs({Cout}, b1_raw, DType::F32, stream.Handle());
    const NnTensor b1_t = b1.Tensor();
    const Conv2dConfig c1_cfg{1, 1, 0, 0, 1, 1, 1, PadMode::Zeros, Activation::GeluErf};
    const NnTensor y1 =
        Conv2d(arena, stream.Handle(), x1.Tensor(), w1.Tensor(), &b1_t, c1_cfg, DType::F16);
    const auto got1 = DownloadTensorF32(y1, stream.Handle());
    const auto x1r = ToDoubleRoundHalf(x1_raw);
    const auto w1r = ToDoubleRoundHalf(w1_raw);
    std::vector<double> exp1(got1.size(), 0.0);
    const int P = P_h * P_w;
    for (int n = 0; n < N; ++n) {
      for (int oc = 0; oc < Cout; ++oc) {
        for (int p = 0; p < P; ++p) {
          double acc = b1_raw[oc];
          for (int ic = 0; ic < C; ++ic)
            acc += w1r[oc * C + ic] * x1r[(n * C + ic) * P + p];
          exp1[(n * Cout + oc) * P + p] =
              static_cast<double>(HalfBitsToFloat(FloatToHalfBits(static_cast<float>(
                  ActCpu(acc, Activation::GeluErf)))));
        }
      }
    }
    CheckMaxAbsDiff(got1, exp1, 2e-2, "BatchedConv1x1_F16");
  }

  // 3. Fast LayerNorm with Activation + SplitQkv (with & without RoPE) + MergeHeads
  {
    const int B = 2, S = 17, H = 4, Dh = 64, D = H * Dh;
    const auto ln_x = RandomFloats(rng, static_cast<size_t>(B) * S * D, -1.0f, 1.0f);
    const auto ln_r = RandomFloats(rng, static_cast<size_t>(B) * S * D, -0.5f, 0.5f);
    const auto ln_w = RandomFloats(rng, static_cast<size_t>(D), 0.5f, 1.5f);
    const auto ln_b = RandomFloats(rng, static_cast<size_t>(D), -0.3f, 0.3f);
    const auto d_x = UploadAs({B, S, D}, ln_x, DType::F32, stream.Handle());
    const auto d_r = UploadAs({B, S, D}, ln_r, DType::F32, stream.Handle());
    const auto d_w = UploadAs({D}, ln_w, DType::F32, stream.Handle());
    const auto d_b = UploadAs({D}, ln_b, DType::F32, stream.Handle());
    const NnTensor wt = d_w.Tensor(), bt = d_b.Tensor(), rt = d_r.Tensor();
    const NnTensor ln_out = LayerNorm(arena, stream.Handle(), d_x.Tensor(), &wt, &bt, 1e-5f, &rt,
                                      DType::F16, Activation::GeluErf);
    const auto got_ln = DownloadTensorF32(ln_out, stream.Handle());
    std::vector<double> exp_ln(got_ln.size());
    for (int row = 0; row < B * S; ++row) {
      double mean = 0.0;
      for (int c = 0; c < D; ++c)
        mean += static_cast<double>(ln_x[row * D + c]) + ln_r[row * D + c];
      mean /= D;
      double var = 0.0;
      for (int c = 0; c < D; ++c) {
        const double diff = (static_cast<double>(ln_x[row * D + c]) + ln_r[row * D + c]) - mean;
        var += diff * diff;
      }
      var /= D;
      const double inv = 1.0 / std::sqrt(var + 1e-5);
      for (int c = 0; c < D; ++c) {
        const double norm =
            ((static_cast<double>(ln_x[row * D + c]) + ln_r[row * D + c]) - mean) * inv *
                ln_w[c] +
            ln_b[c];
        exp_ln[row * D + c] = ActCpu(norm, Activation::GeluErf);
      }
    }
    CheckMaxAbsDiff(got_ln, exp_ln, 5e-3, "LayerNormFastGelu_F16");

    const auto qkv_raw = RandomFloats(rng, static_cast<size_t>(B) * S * 3 * D, -1.0f, 1.0f);
    const auto qkv_d = UploadAs({B, S, 3 * D}, qkv_raw, DType::F16, stream.Handle());
    const auto proj_raw = RandomFloats(rng, static_cast<size_t>(B) * S * (Dh / 2), -2.0f, 2.0f);
    const auto proj_d = UploadAs({B, S, Dh / 2}, proj_raw, DType::F32, stream.Handle());
    NnTensor cos_t, sin_t, fq, fk, fv;
    CosSinInterleave(arena, stream.Handle(), proj_d.Tensor(), cos_t, sin_t);
    SplitQkv(arena, stream.Handle(), qkv_d.Tensor(), H, Dh, &cos_t, &sin_t, fq, fk, fv);

    const NnTensor qkv_p = Permute(arena, stream.Handle(), qkv_d.Tensor().View({B, S, 3, H, Dh}),
                                   {2, 0, 3, 1, 4});
    const NnTensor rq =
        ApplyRopePaired(arena, stream.Handle(), qkv_p.Slice0(0, 1).View({B, H, S, Dh}), cos_t, sin_t);
    const NnTensor rk =
        ApplyRopePaired(arena, stream.Handle(), qkv_p.Slice0(1, 1).View({B, H, S, Dh}), cos_t, sin_t);
    const NnTensor rv = qkv_p.Slice0(2, 1).View({B, H, S, Dh});
    CheckMaxAbsDiff(DownloadTensorF32(fq, stream.Handle()),
                    ToDouble(DownloadTensorF32(rq, stream.Handle())), 1e-3, "SplitQkv_Q");
    CheckMaxAbsDiff(DownloadTensorF32(fk, stream.Handle()),
                    ToDouble(DownloadTensorF32(rk, stream.Handle())), 1e-3, "SplitQkv_K");
    CheckMaxAbsDiff(DownloadTensorF32(fv, stream.Handle()),
                    ToDouble(DownloadTensorF32(rv, stream.Handle())), 0.0, "SplitQkv_V");

    const NnTensor merged = MergeHeads(arena, stream.Handle(), fq);
    const NnTensor ref_merged = Permute(arena, stream.Handle(), fq, {0, 2, 1, 3}).View({B, S, D});
    CheckMaxAbsDiff(DownloadTensorF32(merged, stream.Handle()),
                    ToDouble(DownloadTensorF32(ref_merged, stream.Handle())), 0.0, "MergeHeads_F16");
  }
}

}  // namespace

void RegisterNnTests(std::vector<std::pair<const char*, void (*)()>>& cases) {
  cases.push_back({"Nn_WeightFileRoundtripAndValidation", TestNnWeightFileRoundtripAndValidation});
  cases.push_back({"Nn_ActivationArenaScopesAndGrowth", TestNnActivationArenaScopesAndGrowth});
  cases.push_back({"Nn_GemmLinearBmmParity", TestNnGemmLinearBmmParity});
  cases.push_back({"Nn_AttentionParity", TestNnAttentionParity});
  cases.push_back({"Nn_Conv2dTransposeMaxPoolParity", TestNnConv2dTransposeMaxPoolParity});
  cases.push_back({"Nn_Conv3x3ReplicateNhwcParity", TestNnConv3x3ReplicateNhwcParity});
  cases.push_back({"Nn_ElementwiseNormResizeGridSampleRopeMatchParity",
                   TestNnElementwiseNormResizeGridSampleRopeMatchParity});
  cases.push_back({"Nn_FastKernelsParity", TestNnFastKernelsParity});
}

}  // namespace geosun::nn::tests
