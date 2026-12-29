#pragma once
#include "core/image_ops.h"
#include "io/scene.h"
#include <set>

namespace geosun {
struct GroundingMaskStats {
  size_t person_frames = 0;
  size_t rim_grown_pixels = 0;
  size_t interior_grown_pixels = 0;
  size_t rim_temporal_filled_frames = 0;
  size_t accessory_bridges = 0;
  size_t filled_pockets = 0;
  size_t sky_images = 0;
  size_t movable_images = 0;
  size_t mirror_images = 0;
};

struct GroundingMaskResult {
  Image person_core_full, sky_full;        // content_w x content_h U8 {0, 255}
  Image movable_full, mirror_full;         // content_w x content_h U8 {0, 255}
  Image people_aux, rim_person, sem_weak;  // aux (aux_w x aux_h) U8 {0, 255}
};

size_t GrowRimPeopleFromProb(Image& people, Image& out_rim_person, Image& out_sem_weak,
                             const float* person_prob, ImageView roi_domain,
                             ImageView rim_zone, ImageView outer_band,
                             float seed_prob, float weak_prob, double max_grow_share);
GroundingMaskResult BuildGroundingMaskFromProbs(
    const float* probs_chw, int size, const SquareInputTransform& transform,
    ImageView roi_domain_full, ImageView roi_domain_aux,
    ImageView rim_zone_aux, ImageView outer_band_aux,
    GroundingMaskStats& stats);
Image FinalizeTransientFull(ImageView person_core_full, ImageView people_aux,
                            int margin_radius = 4);
void ComposeFullMaskAndEncodeGsmk(ImageView transient_full, ImageView sky_full,
                                  ImageView movable_full, ImageView mirror_full,
                                  const Image& domain, const Rect& roi,
                                  std::vector<uint8_t>& out_gsmk, const fs::path& path);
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
