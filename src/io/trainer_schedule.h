#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <nlohmann/json.hpp>
#include <set>
#include <stdexcept>
#include <string>

namespace geosun {

inline void ScaleTrainerSchedule(nlohmann::json& config, uint64_t target_iters) {
  if (target_iters < 1) {
    throw std::runtime_error("Target training iterations must be >= 1");
  }
  if (!config.is_object() || !config.contains("optimization") ||
      !config.at("optimization").is_object()) {
    throw std::runtime_error("Trainer config must contain an optimization object");
  }
  auto& opt = config.at("optimization");
  if (!opt.contains("iterations") || !opt.at("iterations").is_number_integer() ||
      opt.at("iterations").get<int64_t>() < 1) {
    throw std::runtime_error("Trainer config must define positive integer optimization.iterations");
  }

  const uint64_t base_iters = opt.at("iterations").get<uint64_t>();
  const double ratio = static_cast<double>(target_iters) / static_cast<double>(base_iters);

  auto scale_step = [&](uint64_t value) -> uint64_t {
    if (value == base_iters)
      return target_iters;
    const long long scaled = std::llround(static_cast<double>(value) * ratio);
    return scaled > 0 ? static_cast<uint64_t>(scaled) : 0ULL;
  };
  auto scale_field = [&](const char* key, bool clamp_to_one) {
    if (!opt.contains(key))
      return;
    const int64_t raw = opt.at(key).get<int64_t>();
    if (raw < 0)
      return;
    uint64_t scaled = scale_step(static_cast<uint64_t>(raw));
    if (clamp_to_one)
      scaled = std::max<uint64_t>(1ULL, scaled);
    opt[key] = scaled;
  };
  auto scale_list = [&](const char* key) {
    if (!opt.contains(key) || !opt.at(key).is_array())
      return;
    std::set<uint64_t> unique;
    for (const auto& item : opt.at(key)) {
      if (!item.is_number_integer())
        continue;
      const int64_t raw = item.get<int64_t>();
      if (raw <= 0)
        continue;
      if (const uint64_t scaled = scale_step(static_cast<uint64_t>(raw)); scaled > 0)
        unique.insert(scaled);
    }
    nlohmann::json out = nlohmann::json::array();
    for (const uint64_t step : unique)
      out.push_back(step);
    opt[key] = std::move(out);
  };

  opt["iterations"] = target_iters;
  scale_field("start_refine", false);
  scale_field("stop_refine", false);
  scale_field("reset_every", true);
  scale_field("refine_every", true);
  scale_field("morton_reorder_interval", false);
  scale_field("sh_degree_interval", true);
  scale_field("grow_until_iter", false);
  scale_field("sb_start_iter", false);
  scale_field("color_variance_warmup_iters", false);
  scale_field("exposure_correction_grid_start_iter", false);
  scale_field("ppisp_warmup_steps", false);
  scale_list("eval_steps");
  scale_list("save_steps");
  opt["steps_scaler"] = 1.0;
  opt["image_count_scaler"] = 1.0;
  opt["image_count_scaler_total"] = 1.0;
}

}  // namespace geosun
