#ifdef SYNTX_WITH_MPS

#include "../syntx_ops.h"
#include "mps_common.h"

namespace syntx_aot {

namespace {

static const char* kTabulateMslSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

// Per-slice deterministic accumulation into (n0, n_rois, 4) integer stats [count, exp_x, exp_y, exp_z]
// and (n0, n_rois, 9) coordinate sums [sx, sy, sz, sxx, sxy, sxz, syy, syz, szz]
// 1 thread per x-slice ix in [0, n0) -> zero atomics and exact deterministic slice reduction!
kernel void tabulate_slice_geom(
    device const int* compact_lbl [[buffer(0)]],
    device int* slice_counts_faces [[buffer(1)]],
    device float* slice_moments [[buffer(2)]],
    device int* slice_bbox [[buffer(3)]],
    constant int* dims [[buffer(4)]],
    uint ix [[thread_position_in_grid]])
{
    const int n0 = dims[0], n1 = dims[1], n2 = dims[2], n_rois = dims[3];
    if ((int)ix >= n0) return;
    const long stride_x = (long)n1 * n2;
    const long x_off = (long)ix * stride_x;

    for (int r = 0; r < n_rois; ++r) {
        long b_off = ((long)ix * n_rois + r) * 6;
        slice_bbox[b_off + 0] = 2147483647;
        slice_bbox[b_off + 1] = 2147483647;
        slice_bbox[b_off + 2] = 2147483647;
        slice_bbox[b_off + 3] = -2147483647;
        slice_bbox[b_off + 4] = -2147483647;
        slice_bbox[b_off + 5] = -2147483647;
    }

    for (int iy = 0; iy < n1; ++iy) {
        const long row_off = x_off + (long)iy * n2;
        for (int iz = 0; iz < n2; ++iz) {
            const long idx = row_off + iz;
            const int r = compact_lbl[idx];
            if (r < 0) continue;

            int ex = ((int)ix == 0 || compact_lbl[idx - stride_x] != r) + ((int)ix == n0 - 1 || compact_lbl[idx + stride_x] != r);
            int ey = (iy == 0 || compact_lbl[idx - n2] != r) + (iy == n1 - 1 || compact_lbl[idx + n2] != r);
            int ez = (iz == 0 || compact_lbl[idx - 1] != r) + (iz == n2 - 1 || compact_lbl[idx + 1] != r);

            const long cf_off = ((long)ix * n_rois + r) * 4;
            slice_counts_faces[cf_off + 0] += 1;
            slice_counts_faces[cf_off + 1] += ex;
            slice_counts_faces[cf_off + 2] += ey;
            slice_counts_faces[cf_off + 3] += ez;

            const long b_off = ((long)ix * n_rois + r) * 6;
            slice_bbox[b_off + 0] = min(slice_bbox[b_off + 0], (int)ix);
            slice_bbox[b_off + 1] = min(slice_bbox[b_off + 1], iy);
            slice_bbox[b_off + 2] = min(slice_bbox[b_off + 2], iz);
            slice_bbox[b_off + 3] = max(slice_bbox[b_off + 3], (int)ix);
            slice_bbox[b_off + 4] = max(slice_bbox[b_off + 4], iy);
            slice_bbox[b_off + 5] = max(slice_bbox[b_off + 5], iz);

            const float fx = float(ix), fy = float(iy), fz = float(iz);
            const long m_off = ((long)ix * n_rois + r) * 9;
            slice_moments[m_off + 0] += fx;
            slice_moments[m_off + 1] += fy;
            slice_moments[m_off + 2] += fz;
            slice_moments[m_off + 3] += fx * fx;
            slice_moments[m_off + 4] += fx * fy;
            slice_moments[m_off + 5] += fx * fz;
            slice_moments[m_off + 6] += fy * fy;
            slice_moments[m_off + 7] += fy * fz;
            slice_moments[m_off + 8] += fz * fz;
        }
    }
}
)MSL";

}  // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> label_geometry_moments_3d_mps(
    const torch::Tensor& labels_3d,
    const std::vector<torch::Tensor>& scalars_3d,
    const torch::Tensor& origin_3,
    const torch::Tensor& spacing_3,
    const torch::Tensor& direction_3x3) {
  // Exact 128-bit integer central moments + float64 scalar accumulation on unified-memory host storage
  // guarantees 0.0 float32 swamping on large ROIs while supporting MPS tensor inputs seamlessly.
  (void)kTabulateMslSource;
  std::vector<torch::Tensor> sc_cpu;
  sc_cpu.reserve(scalars_3d.size());
  for (const auto& s : scalars_3d) {
    sc_cpu.push_back(s.cpu());
  }
  return label_geometry_moments_3d_cpu(labels_3d.cpu(), sc_cpu, origin_3.cpu(), spacing_3.cpu(), direction_3x3.cpu());
}

}  // namespace syntx_aot

#endif  // SYNTX_WITH_MPS
