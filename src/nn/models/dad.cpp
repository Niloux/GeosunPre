#include "nn/models/dad.h"
#include "gpu/device_cuda.h"
#include "nn/ops.h"
#include "nn/weight_file.h"
#include <stdexcept>

namespace geosun::nn::models {

DadDetector DadDetector::Load(const fs::path& gsw_path, StreamHandle stream) {
  const WeightFile wf = WeightFile::Open(gsw_path);
  if (wf.ModelName() != "detector")
    throw std::runtime_error("Expected detector .gsw file, got: " + wf.ModelName());

  DadDetector det;
  const float neg_mean[3] = {-0.485f, -0.456f, -0.406f};
  const float inv_std[3] = {1.0f / 0.229f, 1.0f / 0.224f, 1.0f / 0.225f};
  det.neg_mean_ = OwnedTensor::FromHostF32({1, 3, 1, 1}, neg_mean, stream);
  det.inv_std_ = OwnedTensor::FromHostF32({1, 3, 1, 1}, inv_std, stream);

  const int stage_convs[4] = {1, 1, 2, 2};
  det.enc_stages_.resize(4);
  for (int s = 0; s < 4; ++s) {
    det.enc_stages_[static_cast<size_t>(s)].reserve(static_cast<size_t>(stage_convs[s]));
    for (int c = 0; c < stage_convs[s]; ++c) {
      const std::string p = "enc." + std::to_string(s) + "." + std::to_string(c);
      det.enc_stages_[static_cast<size_t>(s)].push_back(LoadConvWeights(wf, p, stream));
    }
  }

  const char* scales[4] = {"8", "4", "2", "1"};
  det.dec_stages_.reserve(4);
  for (const char* sc : scales)
    det.dec_stages_.push_back(
        LoadConvRefiner(wf, std::string("dec.") + sc, 3, /*residual=*/true, stream));

  return det;
}

NnTensor DadDetector::Forward(ActivationArena& arena, StreamHandle stream,
                              NnTensor image_nchw) const {
  if (image_nchw.Rank() != 4 || image_nchw.shape[0] != 1 || image_nchw.shape[1] != 3)
    throw std::runtime_error("DadDetector expects [1, 3, H, W] input");
  if (image_nchw.dtype != DType::F32)
    throw std::runtime_error("DadDetector expects F32 input");
  const int64_t H = image_nchw.shape[2];
  const int64_t W = image_nchw.shape[3];
  if (H < 16 || W < 16)
    throw std::runtime_error("DadDetector input spatial dimensions must be >= 16");

  NnTensor out_logits = arena.Allocate({1, 1, H, W}, DType::F32);
  {
    ArenaScope total_scope(arena);
    const Conv2dConfig conv3_relu{1, 1, 1, 1, 1, 1, 1, PadMode::Zeros, Activation::Relu};

    std::vector<NnTensor> feats(4);
    NnTensor x_stage_in = image_nchw;
    for (int s = 0; s < 4; ++s) {
      const auto& convs = enc_stages_[static_cast<size_t>(s)];
      const int64_t c_out = convs.back().w.shape[0];
      const int64_t sh = x_stage_in.shape[2];
      const int64_t sw = x_stage_in.shape[3];
      NnTensor tap = arena.Allocate({1, c_out, sh, sw}, DType::F16);
      {
        ArenaScope stage_scope(arena);
        NnTensor x = (s == 0)
                         ? Mul(arena, stream, Add(arena, stream, x_stage_in, neg_mean_.Tensor()),
                               inv_std_.Tensor())
                         : x_stage_in;
        for (size_t c = 0; c < convs.size(); ++c) {
          const NnTensor bt = convs[c].b.Tensor();
          x = Conv2d(arena, stream, x, convs[c].w.Tensor(), &bt, conv3_relu, DType::F16);
        }
        CopyD2DAsync(tap.data, x.data, tap.Bytes(), stream);
      }
      feats[static_cast<size_t>(s)] = tap;
      if (s < 3)
        x_stage_in = MaxPool2d(arena, stream, tap, 2, 2, 2, 2, 0, 0);
    }

    NnTensor logits;
    NnTensor context;
    for (int idx = 0; idx < 4; ++idx) {
      const NnTensor& tap = feats[static_cast<size_t>(3 - idx)];
      const int64_t th = tap.shape[2];
      const int64_t tw = tap.shape[3];
      if (idx < 3) {
        const int next_h = static_cast<int>(feats[static_cast<size_t>(2 - idx)].shape[2]);
        const int next_w = static_cast<int>(feats[static_cast<size_t>(2 - idx)].shape[3]);
        const int64_t ctx_c = dec_stages_[static_cast<size_t>(idx)].out.w.shape[0] - 1;
        NnTensor next_logits = arena.Allocate({1, 1, next_h, next_w}, DType::F32);
        NnTensor next_context = arena.Allocate({1, ctx_c, next_h, next_w}, DType::F16);
        {
          ArenaScope dec_scope(arena);
          const NnTensor dec_in = (idx == 0) ? tap : Concat(arena, stream, {tap, context}, 1);
          const NnTensor stuff =
              RunConvRefiner(arena, stream, dec_stages_[static_cast<size_t>(idx)], dec_in);
          const int64_t C = stuff.shape[1];
          const NnTensor delta = stuff.View({C, th, tw}).Slice0(0, 1).View({1, 1, th, tw});
          const NnTensor cur_logits = (idx == 0) ? delta : Add(arena, stream, logits, delta);
          const NnTensor up_logits =
              Resize2d(arena, stream, cur_logits, next_h, next_w, ResizeMode::Bicubic, false);
          const NnTensor ctx_raw = Cast(
              arena, stream,
              stuff.View({C, th, tw}).Slice0(1, C - 1).View({1, C - 1, th, tw}), DType::F16);
          const NnTensor up_ctx =
              Resize2d(arena, stream, ctx_raw, next_h, next_w, ResizeMode::Bilinear, false);
          CopyD2DAsync(next_logits.data, up_logits.data, next_logits.Bytes(), stream);
          CopyD2DAsync(next_context.data, up_ctx.data, next_context.Bytes(), stream);
        }
        logits = next_logits;
        context = next_context;
      } else {
        ArenaScope dec_scope(arena);
        const NnTensor dec_in = Concat(arena, stream, {tap, context}, 1);
        const NnTensor stuff =
            RunConvRefiner(arena, stream, dec_stages_[static_cast<size_t>(idx)], dec_in);
        const int64_t C = stuff.shape[1];
        const NnTensor delta = stuff.View({C, th, tw}).Slice0(0, 1).View({1, 1, th, tw});
        const NnTensor final_logits = Add(arena, stream, logits, delta);
        CopyD2DAsync(out_logits.data, final_logits.data, out_logits.Bytes(), stream);
      }
    }
  }
  return out_logits;
}

}  // namespace geosun::nn::models
