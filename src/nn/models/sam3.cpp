#include "nn/models/sam3.h"
#include "gpu/device_cuda.h"
#include "nn/ops.h"
#include "nn/weight_file.h"
#include <array>
#include <stdexcept>
#include <string>
#include <vector>

namespace geosun::nn::models {
namespace {

Sam3Grounding::LinearW LoadLinear(const WeightFile& wf, const std::string& p, StreamHandle s) {
  return {wf.Load(p + ".w", s), wf.Load(p + ".b", s)};
}

Sam3Grounding::NormW LoadNorm(const WeightFile& wf, const std::string& p, StreamHandle s) {
  return {wf.Load(p + ".w", s), wf.Load(p + ".b", s)};
}

Sam3Grounding::MhaW LoadMha(const WeightFile& wf, const std::string& p, StreamHandle s) {
  return {LoadLinear(wf, p + ".q", s), LoadLinear(wf, p + ".k", s), LoadLinear(wf, p + ".v", s),
          LoadLinear(wf, p + ".out", s)};
}

std::vector<Sam3Grounding::LinearW> LoadMlp(const WeightFile& wf, const std::string& p,
                                            int num_layers, StreamHandle s) {
  std::vector<Sam3Grounding::LinearW> out;
  out.reserve(static_cast<size_t>(num_layers));
  for (int i = 0; i < num_layers; ++i)
    out.push_back(LoadLinear(wf, p + ".l" + std::to_string(i), s));
  return out;
}

Sam3Grounding::PreNormLayerW LoadPreNormLayer(const WeightFile& wf, const std::string& p,
                                              StreamHandle s) {
  Sam3Grounding::PreNormLayerW l;
  l.norm1 = LoadNorm(wf, p + ".norm1", s);
  l.sa = LoadMha(wf, p + ".sa", s);
  l.norm2 = LoadNorm(wf, p + ".norm2", s);
  l.ca = LoadMha(wf, p + ".ca", s);
  l.norm3 = LoadNorm(wf, p + ".norm3", s);
  l.fc1 = LoadLinear(wf, p + ".fc1", s);
  l.fc2 = LoadLinear(wf, p + ".fc2", s);
  return l;
}

NnTensor RepeatBatch0(ActivationArena& arena, StreamHandle stream, NnTensor t, int64_t batch) {
  if (t.shape.empty() || t.shape[0] != 1)
    throw std::runtime_error("RepeatBatch0 expects leading dim == 1");
  if (batch == 1)
    return t;
  std::vector<int64_t> out_shape = t.shape;
  out_shape[0] = batch;
  NnTensor out = arena.Allocate(out_shape, t.dtype);
  const size_t item_bytes = t.Bytes();
  for (int64_t b = 0; b < batch; ++b) {
    CopyD2DAsync(static_cast<uint8_t*>(out.data) + static_cast<size_t>(b) * item_bytes, t.data,
                 item_bytes, stream);
  }
  return out;
}

NnTensor RunMha(ActivationArena& arena, StreamHandle stream, const Sam3Grounding::MhaW& w,
                NnTensor q_in, NnTensor k_in, NnTensor v_in, int num_heads,
                const NnTensor* attn_mask, const NnTensor* key_padding_mask, bool fp16_compute,
                const NnTensor* residual) {
  const int64_t B = q_in.shape[0];
  const int64_t Nq = q_in.shape[1];
  const int64_t D = q_in.shape[2];
  const int64_t Nk = k_in.shape[1];
  const int64_t Dh = D / num_heads;

  const DType qkv_dt = fp16_compute ? DType::F16 : DType::F32;
  const NnTensor q_src = (fp16_compute && w.q.w.dtype == DType::F16)
                             ? Cast(arena, stream, q_in, DType::F16)
                             : q_in;
  const NnTensor k_src = (fp16_compute && w.k.w.dtype == DType::F16)
                             ? ((k_in.data == q_in.data) ? q_src : Cast(arena, stream, k_in, DType::F16))
                             : k_in;
  const NnTensor v_src = (fp16_compute && w.v.w.dtype == DType::F16)
                             ? ((v_in.data == q_in.data) ? q_src
                                : (v_in.data == k_in.data) ? k_src
                                                           : Cast(arena, stream, v_in, DType::F16))
                             : v_in;

  const NnTensor qb = w.q.b.Tensor(), kb = w.k.b.Tensor(), vb = w.v.b.Tensor(),
                 ob = w.out.b.Tensor();
  const NnTensor q =
      Permute(arena, stream,
              Linear(arena, stream, q_src, w.q.w.Tensor(), &qb, Activation::None, nullptr, qkv_dt)
                  .View({B, Nq, num_heads, Dh}),
              {0, 2, 1, 3});
  const NnTensor k =
      Permute(arena, stream,
              Linear(arena, stream, k_src, w.k.w.Tensor(), &kb, Activation::None, nullptr, qkv_dt)
                  .View({B, Nk, num_heads, Dh}),
              {0, 2, 1, 3});
  const NnTensor v =
      Permute(arena, stream,
              Linear(arena, stream, v_src, w.v.w.Tensor(), &vb, Activation::None, nullptr, qkv_dt)
                  .View({B, Nk, num_heads, Dh}),
              {0, 2, 1, 3});
  const NnTensor ctx =
      Attention(arena, stream, q, k, v, attn_mask, key_padding_mask, 0.0f, fp16_compute);
  const NnTensor flat = MergeHeads(arena, stream, ctx);
  return Linear(arena, stream, flat, w.out.w.Tensor(), &ob, Activation::None, residual, DType::F32);
}

NnTensor RunMlp(ActivationArena& arena, StreamHandle stream,
                const std::vector<Sam3Grounding::LinearW>& layers, NnTensor x, bool residual,
                const Sam3Grounding::NormW* out_norm) {
  NnTensor cur = x;
  for (size_t i = 0; i < layers.size(); ++i) {
    const NnTensor b = layers[i].b.Tensor();
    const Activation act = (i + 1 < layers.size()) ? Activation::Relu : Activation::None;
    cur = Linear(arena, stream, cur, layers[i].w.Tensor(), &b, act);
  }
  if (residual)
    cur = Add(arena, stream, cur, x);
  if (out_norm) {
    const NnTensor nw = out_norm->w.Tensor();
    const NnTensor nb = out_norm->b.Tensor();
    cur = LayerNorm(arena, stream, cur, &nw, &nb, 1e-5f);
  }
  return cur;
}

}  // namespace

Sam3Grounding Sam3Grounding::Load(const fs::path& gsw_path, StreamHandle stream) {
  const WeightFile wf = WeightFile::Open(gsw_path);
  if (wf.ModelName() != "grounding")
    throw std::runtime_error("Expected grounding .gsw file, got: " + wf.ModelName());

  Sam3Grounding m;
  m.lang_feat_ = wf.Load("lang_feat", stream);
  m.prompt_valid_mask_ = wf.Load("prompt_valid_mask", stream);
  m.prompt_pool_weights_ = wf.Load("prompt_pool_weights", stream);
  m.trunk_abs_pos_ = wf.Load("trunk.abs_pos", stream);
  m.rope_win_cos_ = wf.Load("trunk.rope_win_cos", stream);
  m.rope_win_sin_ = wf.Load("trunk.rope_win_sin", stream);
  m.rope_glb_cos_ = wf.Load("trunk.rope_glb_cos", stream);
  m.rope_glb_sin_ = wf.Load("trunk.rope_glb_sin", stream);
  m.fpn_pos_72_ = wf.Load("fpn.pos_72", stream);

  m.patch_w_ = wf.Load("trunk.patch.w", stream);
  m.ln_pre_ = LoadNorm(wf, "trunk.ln_pre", stream);
  m.trunk_blocks_.reserve(32);
  for (int i = 0; i < 32; ++i) {
    const std::string p = "trunk.b." + std::to_string(i);
    TrunkBlockW b;
    b.norm1 = LoadNorm(wf, p + ".norm1", stream);
    b.qkv = LoadLinear(wf, p + ".qkv", stream);
    b.proj = LoadLinear(wf, p + ".proj", stream);
    b.norm2 = LoadNorm(wf, p + ".norm2", stream);
    b.fc1 = LoadLinear(wf, p + ".fc1", stream);
    b.fc2 = LoadLinear(wf, p + ".fc2", stream);
    m.trunk_blocks_.push_back(std::move(b));
  }

  m.fpn0_dconv0_ = LoadConvWeights(wf, "fpn.0.dconv0", stream);
  m.fpn0_dconv1_ = LoadConvWeights(wf, "fpn.0.dconv1", stream);
  m.fpn0_c1_ = LoadConvWeights(wf, "fpn.0.c1", stream);
  m.fpn0_c3_ = LoadConvWeights(wf, "fpn.0.c3", stream);
  m.fpn1_dconv_ = LoadConvWeights(wf, "fpn.1.dconv", stream);
  m.fpn1_c1_ = LoadConvWeights(wf, "fpn.1.c1", stream);
  m.fpn1_c3_ = LoadConvWeights(wf, "fpn.1.c3", stream);
  m.fpn2_c1_ = LoadConvWeights(wf, "fpn.2.c1", stream);
  m.fpn2_c3_ = LoadConvWeights(wf, "fpn.2.c3", stream);

  m.geo_cls_embed_ = wf.Load("geo.cls_embed", stream);
  m.geo_final_proj_ = LoadLinear(wf, "geo.final_proj", stream);
  m.geo_norm_ = LoadNorm(wf, "geo.norm", stream);
  m.geo_encode_norm_ = LoadNorm(wf, "geo.encode_norm", stream);
  m.geo_layers_.reserve(3);
  for (int i = 0; i < 3; ++i)
    m.geo_layers_.push_back(LoadPreNormLayer(wf, "geo.l." + std::to_string(i), stream));

  m.enc_layers_.reserve(6);
  for (int i = 0; i < 6; ++i)
    m.enc_layers_.push_back(LoadPreNormLayer(wf, "enc.l." + std::to_string(i), stream));

  m.dec_query_embed_ = wf.Load("dec.query_embed", stream);
  m.dec_ref_boxes_init_ = wf.Load("dec.ref_boxes_init", stream);
  m.dec_presence_token_ = wf.Load("dec.presence_token", stream);
  m.dec_norm_ = LoadNorm(wf, "dec.norm", stream);
  m.dec_presence_norm_ = LoadNorm(wf, "dec.presence_norm", stream);
  m.dec_ref_head_ = LoadMlp(wf, "dec.ref_head", 2, stream);
  m.dec_rpb_x_ = LoadMlp(wf, "dec.rpb_x", 2, stream);
  m.dec_rpb_y_ = LoadMlp(wf, "dec.rpb_y", 2, stream);
  m.dec_bbox_ = LoadMlp(wf, "dec.bbox", 3, stream);
  m.dec_presence_head_ = LoadMlp(wf, "dec.presence_head", 3, stream);
  m.dec_layers_.reserve(6);
  for (int i = 0; i < 6; ++i) {
    const std::string p = "dec.l." + std::to_string(i);
    DecLayerW dl;
    dl.sa = LoadMha(wf, p + ".sa", stream);
    dl.norm2 = LoadNorm(wf, p + ".norm2", stream);
    dl.ca_text = LoadMha(wf, p + ".ca_text", stream);
    dl.catext_norm = LoadNorm(wf, p + ".catext_norm", stream);
    dl.ca_img = LoadMha(wf, p + ".ca_img", stream);
    dl.norm1 = LoadNorm(wf, p + ".norm1", stream);
    dl.fc1 = LoadLinear(wf, p + ".fc1", stream);
    dl.fc2 = LoadLinear(wf, p + ".fc2", stream);
    dl.norm3 = LoadNorm(wf, p + ".norm3", stream);
    m.dec_layers_.push_back(std::move(dl));
  }

  m.score_prompt_mlp_ = LoadMlp(wf, "score.prompt_mlp", 2, stream);
  m.score_prompt_mlp_norm_ = LoadNorm(wf, "score.prompt_mlp.norm", stream);
  m.score_prompt_proj_ = LoadLinear(wf, "score.prompt_proj", stream);
  m.score_hs_proj_ = LoadLinear(wf, "score.hs_proj", stream);

  m.seg_ca_norm_ = LoadNorm(wf, "seg.ca_norm", stream);
  m.seg_ca_ = LoadMha(wf, "seg.ca", stream);
  for (int i = 0; i < 2; ++i) {
    m.seg_pd_convs_[static_cast<size_t>(i)] =
        LoadConvWeights(wf, "seg.pd.c" + std::to_string(i), stream);
    m.seg_pd_gns_[static_cast<size_t>(i)] =
        LoadNorm(wf, "seg.pd.gn" + std::to_string(i), stream);
  }
  m.seg_inst_ = LoadConvWeights(wf, "seg.inst", stream);
  m.seg_sem_ = LoadConvWeights(wf, "seg.sem", stream);
  m.seg_mask_mlp_ = LoadMlp(wf, "seg.mask_mlp", 3, stream);
  return m;
}

Sam3Grounding::Output Sam3Grounding::Forward(ActivationArena& arena, StreamHandle stream,
                                             NnTensor image_nchw) const {
  if (image_nchw.Rank() != 4 || image_nchw.shape[0] != 1 || image_nchw.shape[1] != 3 ||
      image_nchw.shape[2] != kInputSize || image_nchw.shape[3] != kInputSize)
    throw std::runtime_error("Sam3Grounding expects [1, 3, 1008, 1008] input");
  if (image_nchw.dtype != DType::F32)
    throw std::runtime_error("Sam3Grounding expects F32 input");

  constexpr int64_t kDim = 256;
  constexpr int64_t kTrunkDim = 1024;
  constexpr int64_t kHw = kGridSize * kGridSize;  // 5184

  Output out;
  out.scores = arena.Allocate({kNumPrompts, kTopK}, DType::F32);
  out.boxes = arena.Allocate({kNumPrompts, kTopK, 4}, DType::F32);
  out.masks = arena.Allocate({kNumPrompts, kTopK, kMaskSize, kMaskSize}, DType::F32);
  out.semantic = arena.Allocate({kNumPrompts, 1, kMaskSize, kMaskSize}, DType::F32);

  {
    ArenaScope total_scope(arena);

    // Stage 1 & 2: Vision Trunk -> FPN neck (drop trunk buffer right after FPN).
    NnTensor fpn0 = arena.Allocate({1, kDim, 288, 288}, DType::F32);
    NnTensor fpn1 = arena.Allocate({1, kDim, 144, 144}, DType::F32);
    NnTensor fpn2 = arena.Allocate({1, kDim, kGridSize, kGridSize}, DType::F32);
    {
      ArenaScope vision_scope(arena);
      NnTensor x_buf[2] = {arena.Allocate({1, kGridSize, kGridSize, kTrunkDim}, DType::F32),
                           arena.Allocate({1, kGridSize, kGridSize, kTrunkDim}, DType::F32)};
      int trunk_ping = 0;
      {
        ArenaScope patch_scope(arena);
        const Conv2dConfig patch_cfg{14, 14, 0, 0, 1, 1, 1, PadMode::Zeros, Activation::None};
        const NnTensor pe = Conv2d(arena, stream, image_nchw, patch_w_.Tensor(), nullptr, patch_cfg,
                                   DType::F32);
        const NnTensor pe_nhwc = Permute(arena, stream, pe, {0, 2, 3, 1});
        const NnTensor x_pos = Add(arena, stream, pe_nhwc, trunk_abs_pos_.Tensor());
        const NnTensor lnw = ln_pre_.w.Tensor();
        const NnTensor lnb = ln_pre_.b.Tensor();
        const NnTensor x_ln = LayerNorm(arena, stream, x_pos, &lnw, &lnb, 1e-5f);
        CopyD2DAsync(x_buf[0].data, x_ln.data, x_buf[0].Bytes(), stream);
      }

      for (int i = 0; i < 32; ++i) {
        {
          ArenaScope blk_scope(arena);
          const auto& b = trunk_blocks_[static_cast<size_t>(i)];
          const NnTensor x_cur = x_buf[trunk_ping];
          const bool is_global = (i == 7 || i == 15 || i == 23 || i == 31);
          const int64_t Bw = is_global ? 1 : 9;
          const int64_t S = is_global ? kHw : 576;

          const NnTensor n1w = b.norm1.w.Tensor(), n1b = b.norm1.b.Tensor();
          const NnTensor h1 =
              LayerNorm(arena, stream, x_cur, &n1w, &n1b, 1e-5f, nullptr, DType::F16);
          NnTensor win;
          if (!is_global) {
            win = Permute(arena, stream, h1.View({3, 24, 3, 24, kTrunkDim}), {0, 2, 1, 3, 4})
                      .View({Bw, S, kTrunkDim});
          } else {
            win = h1.View({1, kHw, kTrunkDim});
          }

          const NnTensor qkv_b = b.qkv.b.Tensor();
          const NnTensor qkv = Linear(arena, stream, win, b.qkv.w.Tensor(), &qkv_b,
                                      Activation::None, nullptr, DType::F16);
          const NnTensor cos_t = is_global ? rope_glb_cos_.Tensor() : rope_win_cos_.Tensor();
          const NnTensor sin_t = is_global ? rope_glb_sin_.Tensor() : rope_win_sin_.Tensor();
          NnTensor q, k, v;
          SplitQkv(arena, stream, qkv, 16, 64, &cos_t, &sin_t, q, k, v);

          const NnTensor ctx =
              Attention(arena, stream, q, k, v, nullptr, nullptr, 0.0f, /*fp16_compute=*/true);
          const NnTensor ctx_flat = MergeHeads(arena, stream, ctx);
          const NnTensor proj_b = b.proj.b.Tensor();
          const NnTensor proj = Linear(arena, stream, ctx_flat, b.proj.w.Tensor(), &proj_b,
                                       Activation::None, nullptr,
                                       is_global ? DType::F32 : DType::F16);

          NnTensor attn_out;
          if (!is_global) {
            attn_out =
                Permute(arena, stream, proj.View({3, 3, 24, 24, kTrunkDim}), {0, 2, 1, 3, 4})
                    .View({1, kGridSize, kGridSize, kTrunkDim});
          } else {
            attn_out = proj.View({1, kGridSize, kGridSize, kTrunkDim});
          }
          const NnTensor x_mid = Add(arena, stream, x_cur, attn_out);
          const NnTensor n2w = b.norm2.w.Tensor(), n2b = b.norm2.b.Tensor();
          const NnTensor h2 =
              LayerNorm(arena, stream, x_mid, &n2w, &n2b, 1e-5f, nullptr, DType::F16);
          const NnTensor fc1_b = b.fc1.b.Tensor(), fc2_b = b.fc2.b.Tensor();
          const NnTensor mlp = Linear(arena, stream, h2, b.fc1.w.Tensor(), &fc1_b,
                                      Activation::GeluErf, nullptr, DType::F16);
          LinearInto(arena, stream, mlp, b.fc2.w.Tensor(), &fc2_b, Activation::None, &x_mid,
                     x_buf[1 - trunk_ping]);
        }
        trunk_ping ^= 1;
      }

      const NnTensor trunk_nchw = Permute(arena, stream, x_buf[trunk_ping], {0, 3, 1, 2});
      const Conv2dConfig conv1x1{1, 1, 0, 0, 1, 1, 1, PadMode::Zeros, Activation::None};
      const Conv2dConfig conv3x3{1, 1, 1, 1, 1, 1, 1, PadMode::Zeros, Activation::None};

      {
        ArenaScope f0_scope(arena);
        const NnTensor d0b = fpn0_dconv0_.b.Tensor(), d1b = fpn0_dconv1_.b.Tensor();
        const NnTensor c1b = fpn0_c1_.b.Tensor(), c3b = fpn0_c3_.b.Tensor();
        NnTensor t = ConvTranspose2d(arena, stream, trunk_nchw, fpn0_dconv0_.w.Tensor(), &d0b, 2, 2,
                                     0, 0, 0, 0, Activation::GeluErf, DType::F16);
        t = ConvTranspose2d(arena, stream, t, fpn0_dconv1_.w.Tensor(), &d1b, 2, 2, 0, 0, 0, 0,
                            Activation::None, DType::F16);
        t = Conv2d(arena, stream, t, fpn0_c1_.w.Tensor(), &c1b, conv1x1, DType::F16);
        t = Conv2d(arena, stream, t, fpn0_c3_.w.Tensor(), &c3b, conv3x3, DType::F32);
        CopyD2DAsync(fpn0.data, t.data, fpn0.Bytes(), stream);
      }
      {
        ArenaScope f1_scope(arena);
        const NnTensor db = fpn1_dconv_.b.Tensor();
        const NnTensor c1b = fpn1_c1_.b.Tensor(), c3b = fpn1_c3_.b.Tensor();
        NnTensor t = ConvTranspose2d(arena, stream, trunk_nchw, fpn1_dconv_.w.Tensor(), &db, 2, 2,
                                     0, 0, 0, 0, Activation::None, DType::F16);
        t = Conv2d(arena, stream, t, fpn1_c1_.w.Tensor(), &c1b, conv1x1, DType::F16);
        t = Conv2d(arena, stream, t, fpn1_c3_.w.Tensor(), &c3b, conv3x3, DType::F32);
        CopyD2DAsync(fpn1.data, t.data, fpn1.Bytes(), stream);
      }
      {
        ArenaScope f2_scope(arena);
        const NnTensor c1b = fpn2_c1_.b.Tensor(), c3b = fpn2_c3_.b.Tensor();
        NnTensor t = Conv2d(arena, stream, Cast(arena, stream, trunk_nchw, DType::F16),
                            fpn2_c1_.w.Tensor(), &c1b, conv1x1, DType::F16);
        t = Conv2d(arena, stream, t, fpn2_c3_.w.Tensor(), &c3b, conv3x3, DType::F32);
        CopyD2DAsync(fpn2.data, t.data, fpn2.Bytes(), stream);
      }
    }

    // Stage 3: TextOnlyGeometryEncoder -> prompt [4, 33, 256]
    const NnTensor img_flat1 = Permute(arena, stream, fpn2.View({1, kDim, kHw}), {0, 2, 1});
    NnTensor prompt = arena.Allocate({kNumPrompts, 33, kDim}, DType::F32);
    {
      ArenaScope geo_scope(arena);
      const NnTensor img_k1 = Add(arena, stream, img_flat1, fpn_pos_72_.Tensor());
      const NnTensor fpb = geo_final_proj_.b.Tensor();
      const NnTensor gnw = geo_norm_.w.Tensor(), gnb = geo_norm_.b.Tensor();
      NnTensor tok = LayerNorm(
          arena, stream,
          Linear(arena, stream, geo_cls_embed_.Tensor(), geo_final_proj_.w.Tensor(), &fpb), &gnw,
          &gnb, 1e-5f);
      for (const auto& gl : geo_layers_) {
        const NnTensor n1w = gl.norm1.w.Tensor(), n1b = gl.norm1.b.Tensor();
        const NnTensor h1 = LayerNorm(arena, stream, tok, &n1w, &n1b, 1e-5f);
        tok = RunMha(arena, stream, gl.sa, h1, h1, h1, 8, nullptr, nullptr, false, &tok);

        const NnTensor n2w = gl.norm2.w.Tensor(), n2b = gl.norm2.b.Tensor();
        const NnTensor h2 = LayerNorm(arena, stream, tok, &n2w, &n2b, 1e-5f);
        tok = RunMha(arena, stream, gl.ca, h2, img_k1, img_flat1, 8, nullptr, nullptr, false, &tok);

        const NnTensor n3w = gl.norm3.w.Tensor(), n3b = gl.norm3.b.Tensor();
        const NnTensor h3 = LayerNorm(arena, stream, tok, &n3w, &n3b, 1e-5f);
        const NnTensor fc1b = gl.fc1.b.Tensor(), fc2b = gl.fc2.b.Tensor();
        const NnTensor ffn = Linear(arena, stream, h3, gl.fc1.w.Tensor(), &fc1b, Activation::Relu);
        tok = Linear(arena, stream, ffn, gl.fc2.w.Tensor(), &fc2b, Activation::None, &tok);
      }
      const NnTensor enw = geo_encode_norm_.w.Tensor(), enb = geo_encode_norm_.b.Tensor();
      const NnTensor geo_tok = LayerNorm(arena, stream, tok, &enw, &enb, 1e-5f);
      const NnTensor geo_b = RepeatBatch0(arena, stream, geo_tok, kNumPrompts);
      const NnTensor cat = Concat(arena, stream, {lang_feat_.Tensor(), geo_b}, 1);
      CopyD2DAsync(prompt.data, cat.data, prompt.Bytes(), stream);
    }

    // Stage 4: DETR Transformer Encoder (6 pre-norm layers on [4, 5184, 256])
    NnTensor mem_buf[2] = {RepeatBatch0(arena, stream, img_flat1, kNumPrompts),
                           arena.Allocate({kNumPrompts, kHw, kDim}, DType::F32)};
    int mem_ping = 0;
    const NnTensor prompt_kpm = prompt_valid_mask_.Tensor();
    for (const auto& el : enc_layers_) {
      {
        ArenaScope enc_scope(arena);
        const NnTensor cur = mem_buf[mem_ping];
        const NnTensor n1w = el.norm1.w.Tensor(), n1b = el.norm1.b.Tensor();
        const NnTensor h1 =
            LayerNorm(arena, stream, cur, &n1w, &n1b, 1e-5f, nullptr, DType::F16);
        const NnTensor qp =
            Cast(arena, stream, Add(arena, stream, h1, fpn_pos_72_.Tensor()), DType::F16);
        NnTensor mem =
            RunMha(arena, stream, el.sa, qp, qp, h1, 8, nullptr, nullptr, /*fp16_compute=*/true,
                   &cur);

        const NnTensor n2w = el.norm2.w.Tensor(), n2b = el.norm2.b.Tensor();
        const NnTensor h2 = LayerNorm(arena, stream, mem, &n2w, &n2b, 1e-5f);
        mem = RunMha(arena, stream, el.ca, h2, prompt, prompt, 8, nullptr, &prompt_kpm, true, &mem);

        const NnTensor n3w = el.norm3.w.Tensor(), n3b = el.norm3.b.Tensor();
        const NnTensor h3 =
            LayerNorm(arena, stream, mem, &n3w, &n3b, 1e-5f, nullptr, DType::F16);
        const NnTensor fc1b = el.fc1.b.Tensor(), fc2b = el.fc2.b.Tensor();
        const NnTensor ffn =
            Linear(arena, stream, h3, el.fc1.w.Tensor(), &fc1b, Activation::Relu, nullptr,
                   DType::F16);
        LinearInto(arena, stream, ffn, el.fc2.w.Tensor(), &fc2b, Activation::None, &mem,
                   mem_buf[1 - mem_ping]);
      }
      mem_ping ^= 1;
    }
    const NnTensor mem_cur = mem_buf[mem_ping];

    // Stage 5: DETR Transformer Decoder (6 post-norm layers) + DotProductScoring + Top-20
    NnTensor top_queries = arena.Allocate({kNumPrompts, kTopK, kDim}, DType::F32);
    {
      ArenaScope dec_total_scope(arena);
      NnTensor q_cur = RepeatBatch0(arena, stream, dec_query_embed_.Tensor(), kNumPrompts);
      NnTensor p_cur = RepeatBatch0(arena, stream, dec_presence_token_.Tensor(), kNumPrompts);
      NnTensor ref_cur = RepeatBatch0(arena, stream, dec_ref_boxes_init_.Tensor(), kNumPrompts);
      const NnTensor mem_k = Add(arena, stream, mem_cur, fpn_pos_72_.Tensor());
      NnTensor final_hs = arena.Allocate({kNumPrompts, kNumQueries, kDim}, DType::F32);
      NnTensor zero_pos = arena.Allocate({kNumPrompts, 1, kDim}, DType::F32);
      MemsetDeviceAsync(zero_pos.data, 0, zero_pos.Bytes(), stream);

      const NnTensor dnw = dec_norm_.w.Tensor(), dnb = dec_norm_.b.Tensor();
      for (int l = 0; l < 6; ++l) {
        ArenaScope dec_scope(arena);
        const auto& dl = dec_layers_[static_cast<size_t>(l)];

        const NnTensor q_sine = GenSineEmbedBox4(arena, stream, ref_cur);
        const NnTensor q_pos = RunMlp(arena, stream, dec_ref_head_, q_sine, false, nullptr);

        NnTensor dx, dy;
        BuildBoxRpbDeltas(arena, stream, ref_cur, kGridSize, kGridSize, dx, dy);
        const NnTensor rpb_x = RunMlp(arena, stream, dec_rpb_x_, dx, false, nullptr);
        const NnTensor rpb_y = RunMlp(arena, stream, dec_rpb_y_, dy, false, nullptr);
        const NnTensor rpb_mask = AssembleBoxRpbMask(arena, stream, rpb_x, rpb_y, true);

        NnTensor tgt = Concat(arena, stream, {p_cur, q_cur}, 1);
        const NnTensor tgt_pos = Concat(arena, stream, {zero_pos, q_pos}, 1);

        {
          const NnTensor qp = Add(arena, stream, tgt, tgt_pos);
          const NnTensor t2 = RunMha(arena, stream, dl.sa, qp, qp, tgt, 8, nullptr, nullptr, false,
                                     nullptr);
          const NnTensor nw = dl.norm2.w.Tensor(), nb = dl.norm2.b.Tensor();
          tgt = LayerNorm(arena, stream, t2, &nw, &nb, 1e-5f, &tgt);
        }
        {
          const NnTensor qp = Add(arena, stream, tgt, tgt_pos);
          const NnTensor t2 = RunMha(arena, stream, dl.ca_text, qp, prompt, prompt, 8, nullptr,
                                     &prompt_kpm, false, nullptr);
          const NnTensor nw = dl.catext_norm.w.Tensor(), nb = dl.catext_norm.b.Tensor();
          tgt = LayerNorm(arena, stream, t2, &nw, &nb, 1e-5f, &tgt);
        }
        {
          const NnTensor qp = Add(arena, stream, tgt, tgt_pos);
          const NnTensor t2 = RunMha(arena, stream, dl.ca_img, qp, mem_k, mem_cur, 8, &rpb_mask,
                                     nullptr, /*fp16_compute=*/true, nullptr);
          const NnTensor nw = dl.norm1.w.Tensor(), nb = dl.norm1.b.Tensor();
          tgt = LayerNorm(arena, stream, t2, &nw, &nb, 1e-5f, &tgt);
        }
        {
          const NnTensor fc1b = dl.fc1.b.Tensor(), fc2b = dl.fc2.b.Tensor();
          const NnTensor ffn = Linear(arena, stream, tgt, dl.fc1.w.Tensor(), &fc1b, Activation::Relu);
          const NnTensor t2 = Linear(arena, stream, ffn, dl.fc2.w.Tensor(), &fc2b);
          const NnTensor nw = dl.norm3.w.Tensor(), nb = dl.norm3.b.Tensor();
          tgt = LayerNorm(arena, stream, t2, &nw, &nb, 1e-5f, &tgt);
        }

        const size_t p_bytes = static_cast<size_t>(kDim) * sizeof(float);
        const size_t q_bytes = static_cast<size_t>(kNumQueries * kDim) * sizeof(float);
        for (int b = 0; b < kNumPrompts; ++b) {
          const NnTensor row_b = tgt.Slice0(b, 1).View({1 + kNumQueries, kDim});
          CopyD2DAsync(p_cur.Slice0(b, 1).data, row_b.Slice0(0, 1).data, p_bytes, stream);
          CopyD2DAsync(q_cur.Slice0(b, 1).data, row_b.Slice0(1, kNumQueries).data, q_bytes, stream);
        }

        const NnTensor normed = LayerNorm(arena, stream, q_cur, &dnw, &dnb, 1e-5f);
        const NnTensor delta = RunMlp(arena, stream, dec_bbox_, normed, false, nullptr);
        const NnTensor new_ref = RefineBoxesInverseSigmoid(arena, stream, ref_cur, delta, 1e-3f);
        CopyD2DAsync(ref_cur.data, new_ref.data, ref_cur.Bytes(), stream);
        if (l == 5)
          CopyD2DAsync(final_hs.data, normed.data, final_hs.Bytes(), stream);
      }

      CopyD2DAsync(out.boxes.data,
                   GatherRows(arena, stream, ref_cur, [&]() {
                     const NnTensor pnw = dec_presence_norm_.w.Tensor(),
                                    pnb = dec_presence_norm_.b.Tensor();
                     const NnTensor p_norm = LayerNorm(arena, stream, p_cur, &pnw, &pnb, 1e-5f);
                     const NnTensor p_logit =
                         RunMlp(arena, stream, dec_presence_head_, p_norm, false, nullptr)
                             .View({kNumPrompts, 1});
                     const NnTensor p_mlp = RunMlp(arena, stream, score_prompt_mlp_, prompt, true,
                                                   &score_prompt_mlp_norm_);
                     const NnTensor pooled =
                         Bmm(arena, stream, prompt_pool_weights_.Tensor(), p_mlp, false, false)
                             .View({kNumPrompts, kDim});
                     const NnTensor ppb = score_prompt_proj_.b.Tensor(),
                                    hpb = score_hs_proj_.b.Tensor();
                     const NnTensor proj_p =
                         Linear(arena, stream, pooled, score_prompt_proj_.w.Tensor(), &ppb);
                     const NnTensor proj_h =
                         Linear(arena, stream, final_hs, score_hs_proj_.w.Tensor(), &hpb);
                     const NnTensor dots =
                         Bmm(arena, stream, proj_h, proj_p.View({kNumPrompts, kDim, 1}), false,
                             false, 0.0625f)
                             .View({kNumPrompts, kNumQueries});
                     const NnTensor logits = Clamp(arena, stream, dots, -12.0f, 12.0f);
                     const NnTensor scores_all =
                         Mul(arena, stream, ApplyActivation(arena, stream, logits, Activation::Sigmoid),
                             ApplyActivation(arena, stream, p_logit, Activation::Sigmoid));
                     NnTensor top_scores, top_idx;
                     TopKRows(arena, stream, scores_all, kTopK, top_scores, top_idx);
                     CopyD2DAsync(out.scores.data, top_scores.data, out.scores.Bytes(), stream);
                     const NnTensor tq = GatherRows(arena, stream, final_hs, top_idx);
                     CopyD2DAsync(top_queries.data, tq.data, top_queries.Bytes(), stream);
                     return top_idx;
                   }())
                       .data,
                   out.boxes.Bytes(), stream);
    }

    // Stage 6: UniversalSegmentationHead
    {
      ArenaScope seg_scope(arena);
      const NnTensor canw = seg_ca_norm_.w.Tensor(), canb = seg_ca_norm_.b.Tensor();
      const NnTensor h_seg = LayerNorm(arena, stream, mem_cur, &canw, &canb, 1e-5f);
      const NnTensor enc_vis = RunMha(arena, stream, seg_ca_, h_seg, prompt, prompt, 8, nullptr,
                                      &prompt_kpm, true, &mem_cur);
      NnTensor px =
          Permute(arena, stream, enc_vis, {0, 2, 1}).View({kNumPrompts, kDim, kGridSize, kGridSize});

      const Conv2dConfig conv3x3{1, 1, 1, 1, 1, 1, 1, PadMode::Zeros, Activation::None};
      const Conv2dConfig conv1x1{1, 1, 0, 0, 1, 1, 1, PadMode::Zeros, Activation::None};
      const std::array<NnTensor*, 2> pd_skips = {&fpn1, &fpn0};
      const std::array<int, 2> pd_sizes = {144, 288};
      for (int s = 0; s < 2; ++s) {
        const NnTensor up =
            Resize2d(arena, stream, px, pd_sizes[static_cast<size_t>(s)],
                     pd_sizes[static_cast<size_t>(s)], ResizeMode::Nearest, false);
        const NnTensor merged = Add(arena, stream, up, *pd_skips[static_cast<size_t>(s)]);
        const NnTensor cb = seg_pd_convs_[static_cast<size_t>(s)].b.Tensor();
        const NnTensor gw = seg_pd_gns_[static_cast<size_t>(s)].w.Tensor();
        const NnTensor gb = seg_pd_gns_[static_cast<size_t>(s)].b.Tensor();
        const NnTensor c = Conv2d(arena, stream, merged,
                                  seg_pd_convs_[static_cast<size_t>(s)].w.Tensor(), &cb, conv3x3,
                                  DType::F32);
        const NnTensor gn = GroupNorm(arena, stream, c, &gw, &gb, 8, 1e-5f);
        px = ApplyActivation(arena, stream, gn, Activation::Relu);
      }

      const NnTensor sem_b = seg_sem_.b.Tensor();
      const NnTensor sem =
          Conv2d(arena, stream, px, seg_sem_.w.Tensor(), &sem_b, conv1x1, DType::F32);
      CopyD2DAsync(out.semantic.data, sem.data, out.semantic.Bytes(), stream);

      const NnTensor inst_b = seg_inst_.b.Tensor();
      const NnTensor inst =
          Conv2d(arena, stream, px, seg_inst_.w.Tensor(), &inst_b, conv1x1, DType::F32);
      const NnTensor m_emb = RunMlp(arena, stream, seg_mask_mlp_, top_queries, false, nullptr);
      const NnTensor masks =
          Bmm(arena, stream, m_emb, inst.View({kNumPrompts, kDim, kMaskSize * kMaskSize}), false,
              false)
              .View({kNumPrompts, kTopK, kMaskSize, kMaskSize});
      CopyD2DAsync(out.masks.data, masks.data, out.masks.Bytes(), stream);
    }
  }

  return out;
}

}  // namespace geosun::nn::models
