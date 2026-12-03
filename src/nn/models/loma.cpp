#include "nn/models/loma.h"
#include "gpu/device_cuda.h"
#include "nn/ops.h"
#include <stdexcept>

namespace geosun::nn::models {
namespace {

void RunFfnResidualInto(ActivationArena& arena, StreamHandle stream, NnTensor x, NnTensor x_src,
                        NnTensor msg, const OwnedTensor& ffn0_w, const OwnedTensor& ffn0_b,
                        const OwnedTensor& ln_w, const OwnedTensor& ln_b,
                        const OwnedTensor& ffn1_w, const OwnedTensor& ffn1_b, DType act_dt,
                        NnTensor out) {
  const NnTensor cat = Concat(arena, stream, {x_src, msg}, -1);
  const NnTensor b0 = ffn0_b.Tensor();
  const NnTensor h0 =
      Linear(arena, stream, cat, ffn0_w.Tensor(), &b0, Activation::None, nullptr, act_dt);
  const NnTensor lw = ln_w.Tensor();
  const NnTensor lb = ln_b.Tensor();
  const NnTensor act =
      LayerNorm(arena, stream, h0, &lw, &lb, 1e-5f, nullptr, act_dt, Activation::GeluErf);
  const NnTensor b1 = ffn1_b.Tensor();
  LinearInto(arena, stream, act, ffn1_w.Tensor(), &b1, Activation::None, &x, out);
}

NnTensor RunSelfBlock(ActivationArena& arena, StreamHandle stream,
                      const LoMaMatcher::SelfBlockWeights& w, NnTensor x, NnTensor cos_buf,
                      NnTensor sin_buf, const NnTensor* mask, bool fp16_act) {
  const DType act_dt = fp16_act ? DType::F16 : DType::F32;
  const NnTensor x_src = fp16_act ? Cast(arena, stream, x, DType::F16) : x;
  const NnTensor qkv_b = w.qkv_b.Tensor();
  const NnTensor qkv =
      Linear(arena, stream, x_src, w.qkv_w.Tensor(), &qkv_b, Activation::None, nullptr, act_dt);
  NnTensor q, k, v;
  SplitQkv(arena, stream, qkv, LoMaMatcher::kNumHeads, LoMaMatcher::kHeadDim, &cos_buf, &sin_buf,
           q, k, v);

  const NnTensor ctx =
      Attention(arena, stream, q, k, v, nullptr, mask, 0.0f, /*fp16_compute=*/true);
  const NnTensor ctx_flat = MergeHeads(arena, stream, ctx);
  const NnTensor out_b = w.out_b.Tensor();
  const NnTensor msg = Linear(arena, stream, ctx_flat, w.out_w.Tensor(), &out_b, Activation::None,
                              nullptr, act_dt);
  NnTensor out = arena.Allocate(x.shape, DType::F32);
  RunFfnResidualInto(arena, stream, x, x_src, msg, w.ffn0_w, w.ffn0_b, w.ffn_ln_w, w.ffn_ln_b,
                     w.ffn1_w, w.ffn1_b, act_dt, out);
  return out;
}

void RunCrossBlock(ActivationArena& arena, StreamHandle stream,
                   const LoMaMatcher::CrossBlockWeights& w, NnTensor a, NnTensor b,
                   const NnTensor* mask_a, const NnTensor* mask_b, bool fp16_act, NnTensor out_a,
                   NnTensor out_b) {
  const int64_t B = a.shape[0];
  const int64_t Na = a.shape[1];
  const int64_t Nb = b.shape[1];

  const DType act_dt = fp16_act ? DType::F16 : DType::F32;
  const NnTensor a_src = fp16_act ? Cast(arena, stream, a, DType::F16) : a;
  const NnTensor b_src = fp16_act ? Cast(arena, stream, b, DType::F16) : b;
  const NnTensor qk_b = w.qk_b.Tensor();
  const NnTensor v_b = w.v_b.Tensor();
  const NnTensor qka =
      Permute(arena, stream,
              Linear(arena, stream, a_src, w.qk_w.Tensor(), &qk_b, Activation::None, nullptr,
                     act_dt)
                  .View({B, Na, LoMaMatcher::kNumHeads, LoMaMatcher::kHeadDim}),
              {0, 2, 1, 3});
  const NnTensor qkb =
      Permute(arena, stream,
              Linear(arena, stream, b_src, w.qk_w.Tensor(), &qk_b, Activation::None, nullptr,
                     act_dt)
                  .View({B, Nb, LoMaMatcher::kNumHeads, LoMaMatcher::kHeadDim}),
              {0, 2, 1, 3});
  const NnTensor va =
      Permute(arena, stream,
              Linear(arena, stream, a_src, w.v_w.Tensor(), &v_b, Activation::None, nullptr,
                     act_dt)
                  .View({B, Na, LoMaMatcher::kNumHeads, LoMaMatcher::kHeadDim}),
              {0, 2, 1, 3});
  const NnTensor vb =
      Permute(arena, stream,
              Linear(arena, stream, b_src, w.v_w.Tensor(), &v_b, Activation::None, nullptr,
                     act_dt)
                  .View({B, Nb, LoMaMatcher::kNumHeads, LoMaMatcher::kHeadDim}),
              {0, 2, 1, 3});

  const NnTensor ca =
      Attention(arena, stream, qka, qkb, vb, nullptr, mask_b, 0.0f, /*fp16_compute=*/true);
  const NnTensor cb =
      Attention(arena, stream, qkb, qka, va, nullptr, mask_a, 0.0f, /*fp16_compute=*/true);

  const NnTensor out_bias = w.out_b.Tensor();
  const NnTensor ma_msg = Linear(arena, stream, MergeHeads(arena, stream, ca), w.out_w.Tensor(),
                                 &out_bias, Activation::None, nullptr, act_dt);
  const NnTensor mb_msg = Linear(arena, stream, MergeHeads(arena, stream, cb), w.out_w.Tensor(),
                                 &out_bias, Activation::None, nullptr, act_dt);

  RunFfnResidualInto(arena, stream, a, a_src, ma_msg, w.ffn0_w, w.ffn0_b, w.ffn_ln_w, w.ffn_ln_b,
                     w.ffn1_w, w.ffn1_b, act_dt, out_a);
  RunFfnResidualInto(arena, stream, b, b_src, mb_msg, w.ffn0_w, w.ffn0_b, w.ffn_ln_w, w.ffn_ln_b,
                     w.ffn1_w, w.ffn1_b, act_dt, out_b);
}

}  // namespace

LoMaMatcher LoMaMatcher::Load(const fs::path& gsw_path, StreamHandle stream) {
  const WeightFile wf = WeightFile::Open(gsw_path);
  if (wf.ModelName() != "matcher")
    throw std::runtime_error("Expected matcher .gsw file, got: " + wf.ModelName());

  LoMaMatcher m;
  m.posenc_w_ = wf.Load("posenc.w", stream);
  m.layers_.resize(kNumLayers);
  for (int i = 0; i < kNumLayers; ++i) {
    const std::string lp = "l." + std::to_string(i);
    auto& sa = m.layers_[static_cast<size_t>(i)].self_attn;
    sa.qkv_w = wf.Load(lp + ".sa.qkv.w", stream);
    sa.qkv_b = wf.Load(lp + ".sa.qkv.b", stream);
    sa.out_w = wf.Load(lp + ".sa.out.w", stream);
    sa.out_b = wf.Load(lp + ".sa.out.b", stream);
    sa.ffn0_w = wf.Load(lp + ".sa.ffn0.w", stream);
    sa.ffn0_b = wf.Load(lp + ".sa.ffn0.b", stream);
    sa.ffn_ln_w = wf.Load(lp + ".sa.ffn_ln.w", stream);
    sa.ffn_ln_b = wf.Load(lp + ".sa.ffn_ln.b", stream);
    sa.ffn1_w = wf.Load(lp + ".sa.ffn1.w", stream);
    sa.ffn1_b = wf.Load(lp + ".sa.ffn1.b", stream);

    auto& ca = m.layers_[static_cast<size_t>(i)].cross_attn;
    ca.qk_w = wf.Load(lp + ".ca.qk.w", stream);
    ca.qk_b = wf.Load(lp + ".ca.qk.b", stream);
    ca.v_w = wf.Load(lp + ".ca.v.w", stream);
    ca.v_b = wf.Load(lp + ".ca.v.b", stream);
    ca.out_w = wf.Load(lp + ".ca.out.w", stream);
    ca.out_b = wf.Load(lp + ".ca.out.b", stream);
    ca.ffn0_w = wf.Load(lp + ".ca.ffn0.w", stream);
    ca.ffn0_b = wf.Load(lp + ".ca.ffn0.b", stream);
    ca.ffn_ln_w = wf.Load(lp + ".ca.ffn_ln.w", stream);
    ca.ffn_ln_b = wf.Load(lp + ".ca.ffn_ln.b", stream);
    ca.ffn1_w = wf.Load(lp + ".ca.ffn1.w", stream);
    ca.ffn1_b = wf.Load(lp + ".ca.ffn1.b", stream);
  }
  m.final_proj_w_ = wf.Load("final_proj.w", stream);
  m.final_proj_b_ = wf.Load("final_proj.b", stream);
  return m;
}

void LoMaMatcher::Forward(ActivationArena& arena, StreamHandle stream, NnTensor ka, NnTensor kb,
                          NnTensor da, NnTensor db, const NnTensor* mask_a,
                          const NnTensor* mask_b, NnTensor& out_matches_i32,
                          NnTensor& out_confidence_f32) const {
  if (ka.Rank() != 3 || kb.Rank() != 3 || da.Rank() != 3 || db.Rank() != 3)
    throw std::runtime_error("LoMaMatcher expects rank-3 inputs");
  const int64_t B = ka.shape[0];
  const int64_t Na = ka.shape[1];
  const int64_t Nb = kb.shape[1];
  if (kb.shape[0] != B || da.shape[0] != B || db.shape[0] != B ||
      da.shape[1] != Na || db.shape[1] != Nb || ka.shape[2] != 2 || kb.shape[2] != 2 ||
      da.shape[2] != kEmbedDim || db.shape[2] != kEmbedDim)
    throw std::runtime_error("LoMaMatcher input shape mismatch");

  if (B == 0 || Na == 0 || Nb == 0) {
    NnTensor empty_sim = arena.Allocate({B, Na, Nb}, DType::F32);
    DualSoftmaxMatch(arena, stream, empty_sim, mask_a, mask_b, kMinConfidence, out_matches_i32,
                     out_confidence_f32);
    return;
  }

  NnTensor cos_a, sin_a, cos_b, sin_b;
  {
    const NnTensor proj_a = Linear(arena, stream, ka, posenc_w_.Tensor());
    const NnTensor proj_b = Linear(arena, stream, kb, posenc_w_.Tensor());
    CosSinInterleave(arena, stream, proj_a, cos_a, sin_a);
    CosSinInterleave(arena, stream, proj_b, cos_b, sin_b);
  }

  NnTensor a_buf[2] = {arena.Allocate({B, Na, kEmbedDim}, DType::F32),
                       arena.Allocate({B, Na, kEmbedDim}, DType::F32)};
  NnTensor b_buf[2] = {arena.Allocate({B, Nb, kEmbedDim}, DType::F32),
                       arena.Allocate({B, Nb, kEmbedDim}, DType::F32)};
  CopyD2DAsync(a_buf[0].data, da.data, a_buf[0].Bytes(), stream);
  CopyD2DAsync(b_buf[0].data, db.data, b_buf[0].Bytes(), stream);
  int ping = 0;

  for (int i = 0; i < kNumLayers; ++i) {
    {
      ArenaScope layer_scope(arena);
      const bool fp16_act = false;
      const auto& layer = layers_[static_cast<size_t>(i)];
      const NnTensor a_sa = RunSelfBlock(arena, stream, layer.self_attn, a_buf[ping], cos_a, sin_a,
                                         mask_a, fp16_act);
      const NnTensor b_sa = RunSelfBlock(arena, stream, layer.self_attn, b_buf[ping], cos_b, sin_b,
                                         mask_b, fp16_act);
      RunCrossBlock(arena, stream, layer.cross_attn, a_sa, b_sa, mask_a, mask_b, fp16_act,
                    a_buf[1 - ping], b_buf[1 - ping]);
    }
    ping ^= 1;
  }

  const NnTensor fp_b = final_proj_b_.Tensor();
  const NnTensor pa = Linear(arena, stream, a_buf[ping], final_proj_w_.Tensor(), &fp_b);
  const NnTensor pb = Linear(arena, stream, b_buf[ping], final_proj_w_.Tensor(), &fp_b);
  const NnTensor sim = Bmm(arena, stream, pa, pb, false, true, 1.0f / 16.0f, DType::F32);
  DualSoftmaxMatch(arena, stream, sim, mask_a, mask_b, kMinConfidence, out_matches_i32,
                   out_confidence_f32);
}

}  // namespace geosun::nn::models
