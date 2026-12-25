#pragma once
#include <cstddef>
#include <cstdint>

namespace geosun {

struct GpuBaImageDesc {
  uint32_t orig_image_id = 0;
  int f_blk = -1;
  int tangent_pos = -1;
  int tangent_dim = 0;
  uint8_t pose_var = 0;
  uint8_t w_var = 0;
  uint8_t v_var = 0;
  uint8_t cam_id = 0;
};

struct GpuBaCamDesc {
  int f_blk = -1;
  int tangent_pos = -1;
  int tangent_dim = 0;
  int8_t ambient_to_tangent[9] = {-1, -1, -1, -1, -1, -1, -1, -1, -1};
};

struct GpuBaTrackMeta {
  uint64_t orig_point_id = 0;
  int obs_begin = 0;
  int obs_count = 0;
  int plane_begin = 0;
  int plane_count = 0;
  uint8_t is_fixed = 0;
  uint8_t bucket = 0;  // 0: <=8, 1: 9..32, 2: >32
};

struct GpuBaObs {
  int img_idx = 0;     // dense index into packed.images
  int img_f_blk = -1;  // cached f_blk for sorting & upper-triangle ordering
  double px = 0.0;
  double py = 0.0;
  double s = 0.0;
  double depth_min = 0.0;
  double depth_gain = 0.0;
};

struct GpuBaPlane {
  double ux = 0.0, uy = 0.0, uz = 0.0;
  double cx = 0.0, cy = 0.0, cz = 0.0;
  double weight = 0.0;
};

struct GpuBaFBlockInfo {
  enum Kind : uint8_t { Image = 0, Camera = 1, Rig = 2 };
  Kind kind = Image;
  int local_idx = 0;  // dense img_idx, cam_id (0..1), or 0 for rig
  int pos = 0;
  int size = 0;
};

struct GpuBaPriorHessianBlock {
  int rb = 0;
  int cb = 0;
  int r_size = 0;
  int c_size = 0;
  int data_offset = 0;
};

bool GpuBaCudaRuntimeReady();

}  // namespace geosun
