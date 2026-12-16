#pragma once
#include "io/scene.h"
#include <set>

namespace geosun {
size_t GrowRimPeopleFromSemantic(Image& people, Image& out_rim_person, Image& out_sem_weak,
                                 const float* sem_person, ImageView roi_domain_coarse,
                                 ImageView rim_zone, ImageView outer_band,
                                 ImageView robot_union, float hi_logit, float lo_logit,
                                 double max_grow_share);
bool ApplyRimTemporalFill(Image& transient, const Image& rim_curr, const Image& sem_weak,
                          const Image* rim_prev, double dt_prev_s,
                          const Image* rim_next, double dt_next_s,
                          ImageView outer_band, int margin_radius);
Json MakeMasks(const Scene& scene, const fs::path& work, const fs::path& models, int workers = 4);
Json MakeFeatures(const Scene& scene, const fs::path& work, const fs::path& models);
Json MakeMatches(const Scene& scene, const fs::path& work, const fs::path& models,
                 const std::set<uint32_t>& repair = {});
fs::path MaskPath(const fs::path& work, uint32_t image);
Json CheckModels(const fs::path& models, const fs::path& image);
}  // namespace geosun
