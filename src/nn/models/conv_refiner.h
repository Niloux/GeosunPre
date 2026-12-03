#pragma once

#include "nn/ops.h"
#include "nn/tensor.h"
#include "nn/weight_file.h"
#include <string>
#include <utility>
#include <vector>

namespace geosun::nn::models {

struct ConvWeights {
  OwnedTensor w;
  OwnedTensor b;
};

struct ConvRefinerWeights {
  ConvWeights b1_c1;
  ConvWeights b1_c2;
  std::vector<std::pair<ConvWeights, ConvWeights>> hidden;
  ConvWeights out;
  bool residual = true;
};

ConvWeights LoadConvWeights(const WeightFile& wf, const std::string& prefix, StreamHandle stream);

ConvRefinerWeights LoadConvRefiner(const WeightFile& wf, const std::string& prefix, int num_hidden,
                                   bool residual, StreamHandle stream);

NnTensor RunConvRefiner(ActivationArena& arena, StreamHandle stream, const ConvRefinerWeights& w,
                        NnTensor feats);

}  // namespace geosun::nn::models
