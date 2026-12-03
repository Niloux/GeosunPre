#include "nn/models/conv_refiner.h"
#include "gpu/device_cuda.h"

namespace geosun::nn::models {

ConvWeights LoadConvWeights(const WeightFile& wf, const std::string& prefix, StreamHandle stream) {
  return ConvWeights{wf.Load(prefix + ".w", stream), wf.Load(prefix + ".b", stream)};
}

ConvRefinerWeights LoadConvRefiner(const WeightFile& wf, const std::string& prefix, int num_hidden,
                                   bool residual, StreamHandle stream) {
  ConvRefinerWeights out;
  out.residual = residual;
  out.b1_c1 = LoadConvWeights(wf, prefix + ".b1.c1", stream);
  out.b1_c2 = LoadConvWeights(wf, prefix + ".b1.c2", stream);
  out.hidden.reserve(static_cast<size_t>(num_hidden));
  for (int i = 0; i < num_hidden; ++i) {
    const std::string hp = prefix + ".hb." + std::to_string(i);
    out.hidden.emplace_back(LoadConvWeights(wf, hp + ".c1", stream),
                            LoadConvWeights(wf, hp + ".c2", stream));
  }
  out.out = LoadConvWeights(wf, prefix + ".out", stream);
  return out;
}

NnTensor RunConvRefiner(ActivationArena& arena, StreamHandle stream, const ConvRefinerWeights& w,
                        NnTensor feats) {
  const int64_t N = feats.shape[0];
  const int64_t hidden_dim = w.b1_c2.w.shape[0];
  const int64_t H = feats.shape[2];
  const int64_t W = feats.shape[3];

  const Conv2dConfig c1_relu{1, 1, 0, 0, 1, 1, 1, PadMode::Zeros, Activation::Relu};
  const Conv2dConfig c1_none{1, 1, 0, 0, 1, 1, 1, PadMode::Zeros, Activation::None};
  const Conv2dConfig dw_relu{1, 1, 2, 2, 1, 1, static_cast<int>(hidden_dim), PadMode::Zeros,
                             Activation::Relu};

  NnTensor x_cur = arena.Allocate({N, hidden_dim, H, W}, DType::F16);
  NnTensor x0_buf;
  if (w.residual)
    x0_buf = arena.Allocate({N, hidden_dim, H, W}, DType::F16);

  {
    ArenaScope b1_scope(arena);
    const NnTensor b1_b1 = w.b1_c1.b.Tensor();
    const NnTensor b1_b2 = w.b1_c2.b.Tensor();
    const NnTensor feats_f16 = Cast(arena, stream, feats, DType::F16);
    NnTensor x0 = Conv2d(arena, stream, feats_f16, w.b1_c1.w.Tensor(), &b1_b1, c1_relu, DType::F16);
    x0 = Conv2d(arena, stream, x0, w.b1_c2.w.Tensor(), &b1_b2, c1_none, DType::F16);
    CopyD2DAsync(x_cur.data, x0.data, x_cur.Bytes(), stream);
    if (w.residual)
      CopyD2DAsync(x0_buf.data, x0.data, x0_buf.Bytes(), stream);
  }

  for (const auto& hb : w.hidden) {
    ArenaScope hb_scope(arena);
    const NnTensor hb_b1 = hb.first.b.Tensor();
    const NnTensor hb_b2 = hb.second.b.Tensor();
    NnTensor x = Conv2d(arena, stream, x_cur, hb.first.w.Tensor(), &hb_b1, dw_relu, DType::F16);
    x = Conv2d(arena, stream, x, hb.second.w.Tensor(), &hb_b2, c1_none, DType::F16);
    CopyD2DAsync(x_cur.data, x.data, x_cur.Bytes(), stream);
  }

  if (w.residual) {
    ArenaScope res_scope(arena);
    NnTensor x_res = ScaleBias(arena, stream, Add(arena, stream, x_cur, x0_buf), 1.0f / 1.4f, 0.0f);
    CopyD2DAsync(x_cur.data, x_res.data, x_cur.Bytes(), stream);
  }

  const NnTensor out_b = w.out.b.Tensor();
  return Conv2d(arena, stream, x_cur, w.out.w.Tensor(), &out_b, c1_none, DType::F32);
}

}  // namespace geosun::nn::models
