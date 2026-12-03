#include "nn/models/dedode_g.h"
#include "gpu/device_cuda.h"
#include "nn/ops.h"
#include "nn/weight_file.h"
#include <stdexcept>

namespace geosun::nn::models {

DeDoDeGDescriptor DeDoDeGDescriptor::Load(const fs::path& gsw_path, StreamHandle stream) {
  const WeightFile wf = WeightFile::Open(gsw_path);
  if (wf.ModelName() != "descriptor")
    throw std::runtime_error("Expected descriptor .gsw file, got: " + wf.ModelName());

  DeDoDeGDescriptor desc;
  const int vgg_convs[4] = {2, 2, 4, 4};
  desc.vgg_stages_.resize(4);
  for (int s = 0; s < 4; ++s) {
    desc.vgg_stages_[static_cast<size_t>(s)].reserve(static_cast<size_t>(vgg_convs[s]));
    for (int c = 0; c < vgg_convs[s]; ++c) {
      const std::string p = "vgg." + std::to_string(s) + "." + std::to_string(c);
      desc.vgg_stages_[static_cast<size_t>(s)].push_back(LoadConvWeights(wf, p, stream));
    }
  }

  desc.vit_ = DinoV2ViT::Load(wf, "vit", stream);

  const char* scales[5] = {"14", "8", "4", "2", "1"};
  desc.dec_stages_.reserve(5);
  for (const char* sc : scales)
    desc.dec_stages_.push_back(
        LoadConvRefiner(wf, std::string("dec.") + sc, 5, /*residual=*/true, stream));

  return desc;
}

NnTensor DeDoDeGDescriptor::Forward(ActivationArena& arena, StreamHandle stream, NnTensor image_784,
                                    NnTensor keypoints_1xNx2) const {
  if (image_784.Rank() != 4 || image_784.shape[0] != 1 || image_784.shape[1] != 3 ||
      image_784.shape[2] != kInputSize || image_784.shape[3] != kInputSize)
    throw std::runtime_error("DeDoDeGDescriptor expects [1, 3, 784, 784] image");
  if (keypoints_1xNx2.Rank() != 3 || keypoints_1xNx2.shape[0] != 1 ||
      keypoints_1xNx2.shape[2] != 2)
    throw std::runtime_error("DeDoDeGDescriptor expects [1, N, 2] keypoints");
  if (image_784.dtype != DType::F32 || keypoints_1xNx2.dtype != DType::F32)
    throw std::runtime_error("DeDoDeGDescriptor expects F32 inputs");

  const int64_t N_kpts = keypoints_1xNx2.shape[1];
  NnTensor out_desc = arena.Allocate({1, N_kpts, kDescDim}, DType::F32);
  if (N_kpts == 0)
    return out_desc;

  {
    ArenaScope total_scope(arena);
    const Conv2dConfig conv3_relu{1, 1, 1, 1, 1, 1, 1, PadMode::Zeros, Activation::Relu};

    // Capture 5 multi-scale feature taps: [vgg_0(784), vgg_1(392), vgg_2(196), vgg_3(98), vit(56)].
    std::vector<NnTensor> feats(5);
    NnTensor x_stage_in = image_784;
    for (int s = 0; s < 4; ++s) {
      const auto& convs = vgg_stages_[static_cast<size_t>(s)];
      const int64_t c_out = convs.back().w.shape[0];
      const int64_t sh = x_stage_in.shape[2];
      const int64_t sw = x_stage_in.shape[3];
      NnTensor tap = arena.Allocate({1, c_out, sh, sw}, DType::F16);
      {
        ArenaScope stage_scope(arena);
        NnTensor x = x_stage_in;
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

    {
      const int vit_g = kInputSize / DinoV2ViT::kPatchSize;
      NnTensor vit_buf = arena.Allocate({1, DinoV2ViT::kEmbedDim, vit_g, vit_g}, DType::F16);
      {
        ArenaScope vit_scope(arena);
        std::vector<NnTensor> unused_taps;
        NnTensor vit_grid;
        vit_.Forward(arena, stream, image_784, {}, true, unused_taps, &vit_grid);
        CopyD2DAsync(vit_buf.data, vit_grid.data, vit_buf.Bytes(), stream);
      }
      feats[4] = vit_buf;
    }

    NnTensor descriptions;
    NnTensor context;
    for (int idx = 0; idx < 5; ++idx) {
      const NnTensor& tap = feats[static_cast<size_t>(4 - idx)];
      const int64_t th = tap.shape[2];
      const int64_t tw = tap.shape[3];
      if (idx < 4) {
        const int next_h = static_cast<int>(feats[static_cast<size_t>(3 - idx)].shape[2]);
        const int next_w = static_cast<int>(feats[static_cast<size_t>(3 - idx)].shape[3]);
        const int64_t ctx_c = dec_stages_[static_cast<size_t>(idx)].out.w.shape[0] - kDescDim;
        NnTensor next_desc = arena.Allocate({1, kDescDim, next_h, next_w}, DType::F32);
        NnTensor next_ctx = arena.Allocate({1, ctx_c, next_h, next_w}, DType::F16);
        {
          ArenaScope dec_scope(arena);
          const NnTensor dec_in = (idx == 0) ? tap : Concat(arena, stream, {tap, context}, 1);
          const NnTensor stuff =
              RunConvRefiner(arena, stream, dec_stages_[static_cast<size_t>(idx)], dec_in);
          const int64_t C = stuff.shape[1];
          const NnTensor delta =
              stuff.View({C, th, tw}).Slice0(0, kDescDim).View({1, kDescDim, th, tw});
          const NnTensor cur_desc = (idx == 0) ? delta : Add(arena, stream, descriptions, delta);
          const NnTensor up_desc =
              Resize2d(arena, stream, cur_desc, next_h, next_w, ResizeMode::Bilinear, false);
          const NnTensor ctx_raw = Cast(
              arena, stream,
              stuff.View({C, th, tw})
                  .Slice0(kDescDim, C - kDescDim)
                  .View({1, C - kDescDim, th, tw}),
              DType::F16);
          const NnTensor up_ctx =
              Resize2d(arena, stream, ctx_raw, next_h, next_w, ResizeMode::Bilinear, false);
          CopyD2DAsync(next_desc.data, up_desc.data, next_desc.Bytes(), stream);
          CopyD2DAsync(next_ctx.data, up_ctx.data, next_ctx.Bytes(), stream);
        }
        descriptions = next_desc;
        context = next_ctx;
      } else {
        ArenaScope dec_scope(arena);
        const NnTensor dec_in = Concat(arena, stream, {tap, context}, 1);
        const NnTensor stuff =
            RunConvRefiner(arena, stream, dec_stages_[static_cast<size_t>(idx)], dec_in);
        const int64_t C = stuff.shape[1];
        const NnTensor delta =
            stuff.View({C, th, tw}).Slice0(0, kDescDim).View({1, kDescDim, th, tw});
        const NnTensor final_desc = Add(arena, stream, descriptions, delta);
        const NnTensor sampled = GridSample2d(arena, stream, final_desc,
                                              keypoints_1xNx2.View({1, 1, N_kpts, 2}), false);
        const NnTensor out_tmp =
            Permute(arena, stream, sampled.View({1, kDescDim, N_kpts}), {0, 2, 1});
        CopyD2DAsync(out_desc.data, out_tmp.data, out_desc.Bytes(), stream);
      }
    }
  }
  return out_desc;
}

}  // namespace geosun::nn::models
