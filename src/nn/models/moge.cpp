#include "nn/models/moge.h"
#include "gpu/device_cuda.h"
#include "nn/ops.h"
#include "nn/weight_file.h"
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace geosun::nn::models {
namespace {

MoGeGeometry::ConvStackWeights LoadConvStack(const WeightFile& wf, const std::string& prefix,
                                             const std::array<int, 5>& res_counts,
                                             bool has_out_conv, StreamHandle stream) {
  MoGeGeometry::ConvStackWeights s;
  for (int l = 0; l < 5; ++l) {
    s.in_blocks[static_cast<size_t>(l)] =
        LoadConvWeights(wf, prefix + ".in." + std::to_string(l), stream);
  }
  for (int l = 0; l < 4; ++l) {
    if (l < 3) {
      s.up_deconv[static_cast<size_t>(l)] =
          LoadConvWeights(wf, prefix + ".up." + std::to_string(l) + ".deconv", stream);
    }
    s.up_conv[static_cast<size_t>(l)] =
        LoadConvWeights(wf, prefix + ".up." + std::to_string(l) + ".conv", stream);
  }
  for (int l = 0; l < 5; ++l) {
    const int n_res = res_counts[static_cast<size_t>(l)];
    auto& vec = s.res_blocks[static_cast<size_t>(l)];
    vec.reserve(static_cast<size_t>(n_res));
    for (int r = 0; r < n_res; ++r) {
      const std::string rp =
          prefix + ".res." + std::to_string(l) + "." + std::to_string(r);
      MoGeGeometry::ResConvBlockWeights blk;
      blk.c1 = LoadConvWeights(wf, rp + ".c1", stream);
      blk.c2 = LoadConvWeights(wf, rp + ".c2", stream);
      vec.push_back(std::move(blk));
    }
  }
  s.has_out_conv = has_out_conv;
  if (has_out_conv)
    s.out_conv = LoadConvWeights(wf, prefix + ".out", stream);
  return s;
}

std::vector<NnTensor> RunConvStack(ActivationArena& arena, StreamHandle stream,
                                   const MoGeGeometry::ConvStackWeights& s,
                                   const std::vector<NnTensor>& in_features, bool return_all,
                                   int64_t batch) {
  if (in_features.size() != 5)
    throw std::runtime_error("RunConvStack expects 5 input feature levels");

  const Conv2dConfig conv1x1{1, 1, 0, 0, 1, 1, 1, PadMode::Zeros, Activation::None};
  const Conv2dConfig conv3x3_relu{1, 1, 1, 1, 1, 1, 1, PadMode::Replicate, Activation::Relu};
  const Conv2dConfig conv3x3_none{1, 1, 1, 1, 1, 1, 1, PadMode::Replicate, Activation::None};

  std::vector<NnTensor> out_features;
  if (return_all)
    out_features.resize(5);

  const int64_t c0 = s.in_blocks[0].w.shape[0];
  const int64_t h0 = in_features[0].shape[2];
  const int64_t w0 = in_features[0].shape[3];
  NnTensor x_cur = arena.Allocate({batch, c0, h0, w0}, DType::F32);
  NnTensor final_out;

  for (int l = 0; l < 5; ++l) {
    const int64_t c_lvl = s.in_blocks[static_cast<size_t>(l)].w.shape[0];
    const int64_t hl = MoGeGeometry::kBaseGrid << l;
    const int64_t wl = hl;
    if (x_cur.shape != std::vector<int64_t>({batch, c_lvl, hl, wl}))
      throw std::runtime_error("RunConvStack feature shape mismatch at level");

    {
      ArenaScope lvl_scope(arena);
      {
        ArenaScope in_scope(arena);
        const NnTensor ib = s.in_blocks[static_cast<size_t>(l)].b.Tensor();
        const NnTensor feat = Conv2d(arena, stream, in_features[static_cast<size_t>(l)],
                                     s.in_blocks[static_cast<size_t>(l)].w.Tensor(), &ib, conv1x1,
                                     DType::F32);
        if (l == 0) {
          CopyD2DAsync(x_cur.data, feat.data, x_cur.Bytes(), stream);
        } else {
          const NnTensor sum = Add(arena, stream, x_cur, feat);
          CopyD2DAsync(x_cur.data, sum.data, x_cur.Bytes(), stream);
        }
      }

      for (const auto& blk : s.res_blocks[static_cast<size_t>(l)]) {
        ArenaScope res_scope(arena);
        const NnTensor c1_b = blk.c1.b.Tensor();
        const NnTensor c2_b = blk.c2.b.Tensor();
        NnTensor h = ApplyActivation(arena, stream, x_cur, Activation::Relu);
        h = Conv2d(arena, stream, h, blk.c1.w.Tensor(), &c1_b, conv3x3_relu, DType::F16);
        h = Conv2d(arena, stream, h, blk.c2.w.Tensor(), &c2_b, conv3x3_none, DType::F32);
        const NnTensor sum = Add(arena, stream, x_cur, h);
        CopyD2DAsync(x_cur.data, sum.data, x_cur.Bytes(), stream);
      }
    }

    if (return_all) {
      if (l == 4 && s.has_out_conv) {
        const NnTensor ob = s.out_conv.b.Tensor();
        out_features[4] =
            Conv2d(arena, stream, x_cur, s.out_conv.w.Tensor(), &ob, conv1x1, DType::F32);
      } else {
        out_features[static_cast<size_t>(l)] = arena.Allocate(x_cur.shape, DType::F32);
        CopyD2DAsync(out_features[static_cast<size_t>(l)].data, x_cur.data, x_cur.Bytes(), stream);
      }
    } else if (l == 4) {
      if (s.has_out_conv) {
        const NnTensor ob = s.out_conv.b.Tensor();
        final_out = Conv2d(arena, stream, x_cur, s.out_conv.w.Tensor(), &ob, conv1x1, DType::F32);
      } else {
        final_out = arena.Allocate(x_cur.shape, DType::F32);
        CopyD2DAsync(final_out.data, x_cur.data, x_cur.Bytes(), stream);
      }
    }

    if (l < 4) {
      const int64_t next_c = s.up_conv[static_cast<size_t>(l)].w.shape[0];
      const int64_t next_h = hl * 2;
      const int64_t next_w = wl * 2;
      NnTensor x_next = arena.Allocate({batch, next_c, next_h, next_w}, DType::F32);
      {
        ArenaScope up_scope(arena);
        NnTensor u;
        if (l < 3) {
          const NnTensor db = s.up_deconv[static_cast<size_t>(l)].b.Tensor();
          u = ConvTranspose2d(arena, stream, x_cur,
                              s.up_deconv[static_cast<size_t>(l)].w.Tensor(), &db, 2, 2, 0, 0, 0, 0,
                              Activation::None, DType::F16);
        } else {
          u = Cast(arena, stream,
                   Resize2d(arena, stream, x_cur, static_cast<int>(next_h),
                            static_cast<int>(next_w), ResizeMode::Bilinear, false),
                   DType::F16);
        }
        const NnTensor cb = s.up_conv[static_cast<size_t>(l)].b.Tensor();
        const NnTensor refined = Conv2d(arena, stream, u,
                                        s.up_conv[static_cast<size_t>(l)].w.Tensor(), &cb,
                                        conv3x3_none, DType::F32);
        CopyD2DAsync(x_next.data, refined.data, x_next.Bytes(), stream);
      }
      x_cur = x_next;
    }
  }

  if (!return_all)
    return {final_out};
  return out_features;
}

OwnedTensor BuildNormalizedUvGrid(int size, StreamHandle stream) {
  const double span = 1.0 / std::sqrt(2.0);
  const double half = span * static_cast<double>(size - 1) / static_cast<double>(size);
  std::vector<float> buf(static_cast<size_t>(2) * size * size);
  const size_t plane = static_cast<size_t>(size) * size;
  for (int y = 0; y < size; ++y) {
    const double v = -half + (2.0 * half * y) / static_cast<double>(size - 1);
    for (int x = 0; x < size; ++x) {
      const double u = -half + (2.0 * half * x) / static_cast<double>(size - 1);
      const size_t idx = static_cast<size_t>(y) * size + x;
      buf[idx] = static_cast<float>(u);
      buf[plane + idx] = static_cast<float>(v);
    }
  }
  return OwnedTensor::FromHostF32({1, 2, size, size}, buf.data(), stream);
}

}  // namespace

MoGeGeometry MoGeGeometry::Load(const fs::path& gsw_path, StreamHandle stream) {
  const WeightFile wf = WeightFile::Open(gsw_path);
  if (wf.ModelName() != "geometry")
    throw std::runtime_error("Expected geometry .gsw file, got: " + wf.ModelName());

  MoGeGeometry g;
  g.vit_ = DinoV2ViT::Load(wf, "vit", stream);

  const float neg_mean[3] = {-0.485f, -0.456f, -0.406f};
  const float inv_std[3] = {1.0f / 0.229f, 1.0f / 0.224f, 1.0f / 0.225f};
  g.neg_mean_ = OwnedTensor::FromHostF32({1, 3, 1, 1}, neg_mean, stream);
  g.inv_std_ = OwnedTensor::FromHostF32({1, 3, 1, 1}, inv_std, stream);

  for (int l = 0; l < 5; ++l)
    g.uv_grids_[static_cast<size_t>(l)] = BuildNormalizedUvGrid(kBaseGrid << l, stream);

  for (int i = 0; i < 4; ++i)
    g.enc_proj_[static_cast<size_t>(i)] =
        LoadConvWeights(wf, "enc.proj." + std::to_string(i), stream);

  const std::array<int, 5> neck_res{0, 2, 2, 2, 0};
  const std::array<int, 5> head_res{0, 1, 1, 1, 0};
  g.neck_ = LoadConvStack(wf, "neck", neck_res, /*has_out_conv=*/false, stream);
  g.points_head_ = LoadConvStack(wf, "points", head_res, /*has_out_conv=*/true, stream);
  g.normal_head_ = LoadConvStack(wf, "normal", head_res, /*has_out_conv=*/true, stream);
  g.mask_head_ = LoadConvStack(wf, "mask", head_res, /*has_out_conv=*/true, stream);

  for (int i = 0; i < 3; ++i) {
    g.scale_head_[static_cast<size_t>(i)].w = wf.Load("scale." + std::to_string(i) + ".w", stream);
    g.scale_head_[static_cast<size_t>(i)].b = wf.Load("scale." + std::to_string(i) + ".b", stream);
  }
  return g;
}

MoGeGeometry::Output MoGeGeometry::Forward(ActivationArena& arena, StreamHandle stream,
                                           NnTensor image_nchw) const {
  if (image_nchw.Rank() != 4 || image_nchw.shape[0] < 1 || image_nchw.shape[1] != 3 ||
      image_nchw.shape[2] != kInputSize || image_nchw.shape[3] != kInputSize)
    throw std::runtime_error("MoGeGeometry expects [B, 3, 560, 560] input");
  if (image_nchw.dtype != DType::F32)
    throw std::runtime_error("MoGeGeometry expects F32 input");

  const int64_t B = image_nchw.shape[0];
  Output out;
  out.points = arena.Allocate({B, kInputSize, kInputSize, 3}, DType::F32);
  out.normal = arena.Allocate({B, kInputSize, kInputSize, 3}, DType::F32);
  out.mask = arena.Allocate({B, kInputSize, kInputSize}, DType::F32);
  out.metric_scale = arena.Allocate({B}, DType::F32);

  {
    ArenaScope total_scope(arena);

    NnTensor enc_feat = arena.Allocate({B, DinoV2ViT::kEmbedDim, kBaseGrid, kBaseGrid}, DType::F32);
    NnTensor cls_token = arena.Allocate({B, DinoV2ViT::kEmbedDim}, DType::F32);
    {
      ArenaScope enc_scope(arena);
      const NnTensor img_norm =
          Mul(arena, stream, Add(arena, stream, image_nchw, neg_mean_.Tensor()), inv_std_.Tensor());
      std::vector<NnTensor> taps;
      vit_.Forward(arena, stream, img_norm, {5, 11, 17, 23}, false, taps, nullptr);
      if (taps.size() != 4)
        throw std::runtime_error("MoGeGeometry expected 4 DINOv2 intermediate taps");

      constexpr int64_t kTokens = kBaseGrid * kBaseGrid;
      constexpr int64_t kSeq = 1 + kTokens;
      const Conv2dConfig conv1x1{1, 1, 0, 0, 1, 1, 1, PadMode::Zeros, Activation::None};
      for (int k = 0; k < 4; ++k) {
        ArenaScope tap_scope(arena);
        const NnTensor t_norm = vit_.ApplyFinalNorm(
            arena, stream, taps[static_cast<size_t>(k)], (k == 3) ? DType::F32 : DType::F16);
        if (k == 3) {
          const size_t cls_row_bytes = static_cast<size_t>(DinoV2ViT::kEmbedDim) * sizeof(float);
          for (int64_t b = 0; b < B; ++b) {
            CopyD2DAsync(static_cast<uint8_t*>(cls_token.data) +
                             static_cast<size_t>(b) * cls_row_bytes,
                         t_norm.Slice0(b, 1).data, cls_row_bytes, stream);
          }
        }

        const DType tap_dt = t_norm.dtype;
        NnTensor patches;
        if (B == 1) {
          patches = t_norm.View({kSeq, DinoV2ViT::kEmbedDim})
                        .Slice0(1, kTokens)
                        .View({1, kTokens, DinoV2ViT::kEmbedDim});
        } else {
          patches = arena.Allocate({B, kTokens, DinoV2ViT::kEmbedDim}, tap_dt);
          const size_t patch_bytes =
              static_cast<size_t>(kTokens * DinoV2ViT::kEmbedDim) * DTypeBytes(tap_dt);
          for (int64_t b = 0; b < B; ++b) {
            const NnTensor src_b =
                t_norm.Slice0(b, 1).View({kSeq, DinoV2ViT::kEmbedDim}).Slice0(1, kTokens);
            CopyD2DAsync(static_cast<uint8_t*>(patches.data) +
                             static_cast<size_t>(b) * patch_bytes,
                         src_b.data, patch_bytes, stream);
          }
        }

        const NnTensor grid = Cast(arena, stream,
                                   Permute(arena, stream, patches, {0, 2, 1})
                                       .View({B, DinoV2ViT::kEmbedDim, kBaseGrid, kBaseGrid}),
                                   DType::F16);
        const NnTensor pb = enc_proj_[static_cast<size_t>(k)].b.Tensor();
        const NnTensor proj = Conv2d(arena, stream, grid,
                                     enc_proj_[static_cast<size_t>(k)].w.Tensor(), &pb, conv1x1,
                                     DType::F32);
        if (k == 0) {
          CopyD2DAsync(enc_feat.data, proj.data, enc_feat.Bytes(), stream);
        } else {
          const NnTensor sum = Add(arena, stream, enc_feat, proj);
          CopyD2DAsync(enc_feat.data, sum.data, enc_feat.Bytes(), stream);
        }
      }
    }

    {
      ArenaScope scale_scope(arena);
      const NnTensor b0 = scale_head_[0].b.Tensor();
      const NnTensor b1 = scale_head_[1].b.Tensor();
      const NnTensor b2 = scale_head_[2].b.Tensor();
      NnTensor s =
          Linear(arena, stream, cls_token, scale_head_[0].w.Tensor(), &b0, Activation::Relu);
      s = Linear(arena, stream, s, scale_head_[1].w.Tensor(), &b1, Activation::Relu);
      s = Linear(arena, stream, s, scale_head_[2].w.Tensor(), &b2, Activation::Exp);
      CopyD2DAsync(out.metric_scale.data, s.View({B}).data, out.metric_scale.Bytes(), stream);
    }

    std::vector<NnTensor> neck_feats;
    {
      NnTensor uv0_b = uv_grids_[0].Tensor();
      if (B > 1) {
        uv0_b = arena.Allocate({B, 2, kBaseGrid, kBaseGrid}, DType::F32);
        const size_t item_bytes = uv_grids_[0].buffer->bytes;
        for (int64_t b = 0; b < B; ++b) {
          CopyD2DAsync(static_cast<uint8_t*>(uv0_b.data) + static_cast<size_t>(b) * item_bytes,
                       uv_grids_[0].buffer->data, item_bytes, stream);
        }
      }
      const NnTensor lvl0_in = Concat(arena, stream, {enc_feat, uv0_b}, 1);
      const std::vector<NnTensor> neck_inputs = {
          lvl0_in,
          uv_grids_[1].Tensor(),
          uv_grids_[2].Tensor(),
          uv_grids_[3].Tensor(),
          uv_grids_[4].Tensor(),
      };
      neck_feats = RunConvStack(arena, stream, neck_, neck_inputs, /*return_all=*/true, B);
    }

    {
      ArenaScope pts_scope(arena);
      const NnTensor raw =
          RunConvStack(arena, stream, points_head_, neck_feats, /*return_all=*/false, B)[0];
      const NnTensor resized =
          Resize2d(arena, stream, raw, kInputSize, kInputSize, ResizeMode::Bilinear, false);
      const NnTensor nhwc = Permute(arena, stream, resized, {0, 2, 3, 1});
      const NnTensor remapped = RemapPointsExp(arena, stream, nhwc);
      CopyD2DAsync(out.points.data, remapped.data, out.points.Bytes(), stream);
    }

    {
      ArenaScope norm_scope(arena);
      const NnTensor raw =
          RunConvStack(arena, stream, normal_head_, neck_feats, /*return_all=*/false, B)[0];
      const NnTensor resized =
          Resize2d(arena, stream, raw, kInputSize, kInputSize, ResizeMode::Bilinear, false);
      const NnTensor nhwc = Permute(arena, stream, resized, {0, 2, 3, 1});
      const NnTensor normed = L2NormalizeLastDim(arena, stream, nhwc, 1e-12f);
      CopyD2DAsync(out.normal.data, normed.data, out.normal.Bytes(), stream);
    }

    {
      ArenaScope mask_scope(arena);
      const NnTensor raw =
          RunConvStack(arena, stream, mask_head_, neck_feats, /*return_all=*/false, B)[0];
      const NnTensor resized =
          Resize2d(arena, stream, raw, kInputSize, kInputSize, ResizeMode::Bilinear, false);
      const NnTensor prob = ApplyActivation(arena, stream, resized, Activation::Sigmoid);
      CopyD2DAsync(out.mask.data, prob.data, out.mask.Bytes(), stream);
    }
  }

  return out;
}

}  // namespace geosun::nn::models
