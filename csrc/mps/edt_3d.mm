#ifdef SYNTX_WITH_MPS

#include "../syntx_ops.h"
#include "mps_common.h"

namespace syntx_aot {

namespace {

static const char* kEdtMslSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

constant int kNoSeed = -2147483647 - 1;
constant int kMaxLine = 1024;

inline float parabola_intersect_f(int u, float fu, int w, float fw, float inv_2sp2) {
    return 0.5f * float(u + w) + (fw - fu) * (inv_2sp2 / float(w - u));
}

// Pass 1: 1 thread per (x, y) line along z (stride 1)
// dims: [n0, n1, n2, pad_zero_border]
kernel void edt3d_pass1_z(
    device const uint8_t* mask [[buffer(0)]],
    device int* z0_buf [[buffer(1)]],
    constant int* dims [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    const int n0 = dims[0], n1 = dims[1], n2 = dims[2];
    const bool pad_zero = dims[3] != 0;
    if ((int)tid >= n0 * n1) return;
    device const uint8_t* row = mask + (long)tid * n2;
    device int* out = z0_buf + (long)tid * n2;

    int last_z = pad_zero ? -1 : kNoSeed;
    for (int z = 0; z < n2; ++z) {
        if (row[z] == 0) last_z = z;
        out[z] = last_z;
    }
    int next_z = pad_zero ? n2 : kNoSeed;
    for (int z = n2 - 1; z >= 0; --z) {
        if (row[z] == 0) next_z = z;
        if (next_z != kNoSeed) {
            int prev_z = out[z];
            if (prev_z == kNoSeed || (next_z - z) < (z - prev_z)) {
                out[z] = next_z;
            }
        }
    }
}

// Pass 2: 1 thread per (x, z) line along y (stride n2)
// dims: [n0, n1, n2, pad_zero_border], sp: [sx, sy, sz]
kernel void edt3d_pass2_y(
    device const int* z0_buf [[buffer(0)]],
    device int* yz_buf [[buffer(1)]],
    constant int* dims [[buffer(2)]],
    constant float* sp [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    const int n0 = dims[0], n1 = dims[1], n2 = dims[2];
    const bool pad_zero = dims[3] != 0;
    if ((int)tid >= n0 * n2 || n1 > kMaxLine) return;
    const int x = (int)tid / n2;
    const int z = (int)tid - x * n2;
    const float sy = sp[1], sz = sp[2];
    const float inv_2sy2 = 1.0f / (2.0f * sy * sy);
    const int stride_z_pad = n2 + 2;
    const long base = (long)x * n1 * n2 + z;

    int v_pos[kMaxLine + 2];
    int v_zseed[kMaxLine + 2];
    float v_f[kMaxLine + 2];
    float z_int[kMaxLine + 3];
    int k = -1;

    if (pad_zero) {
        k = 0;
        v_pos[0] = -1; v_f[0] = 0.0f; v_zseed[0] = z;
        z_int[0] = -INFINITY; z_int[1] = INFINITY;
    }
    for (int y = 0; y < n1; ++y) {
        int z0 = z0_buf[base + (long)y * n2];
        if (z0 != kNoSeed) {
            float dz = float(z - z0) * sz;
            float fq = dz * dz;
            if (k < 0) {
                k = 0;
                v_pos[0] = y; v_f[0] = fq; v_zseed[0] = z0;
                z_int[0] = -INFINITY; z_int[1] = INFINITY;
            } else {
                float s = parabola_intersect_f(v_pos[k], v_f[k], y, fq, inv_2sy2);
                while (k > 0 && s <= z_int[k]) {
                    --k;
                    s = parabola_intersect_f(v_pos[k], v_f[k], y, fq, inv_2sy2);
                }
                ++k;
                v_pos[k] = y; v_f[k] = fq; v_zseed[k] = z0;
                z_int[k] = s; z_int[k + 1] = INFINITY;
            }
        }
    }
    if (pad_zero) {
        int q = n1;
        float fq = 0.0f;
        float s = parabola_intersect_f(v_pos[k], v_f[k], q, fq, inv_2sy2);
        while (k > 0 && s <= z_int[k]) {
            --k;
            s = parabola_intersect_f(v_pos[k], v_f[k], q, fq, inv_2sy2);
        }
        ++k;
        v_pos[k] = q; v_f[k] = fq; v_zseed[k] = z;
        z_int[k] = s; z_int[k + 1] = INFINITY;
    }

    if (k < 0) {
        for (int y = 0; y < n1; ++y) yz_buf[base + (long)y * n2] = -1;
    } else {
        int cur = 0;
        for (int y = 0; y < n1; ++y) {
            while (z_int[cur + 1] < float(y)) ++cur;
            yz_buf[base + (long)y * n2] = (v_pos[cur] + 1) * stride_z_pad + (v_zseed[cur] + 1);
        }
    }
}

// Pass 3: 1 thread per (y, z) line along x (stride n1 * n2)
// dims: [n0, n1, n2, pad_zero_border, write_dist, write_idx]
kernel void edt3d_pass3_x(
    device const int* yz_buf [[buffer(0)]],
    device float* dist_out [[buffer(1)]],
    device int* idx_out [[buffer(2)]],
    constant int* dims [[buffer(3)]],
    constant float* sp [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    const int n0 = dims[0], n1 = dims[1], n2 = dims[2];
    const bool pad_zero = dims[3] != 0;
    const bool write_dist = dims[4] != 0;
    const bool write_idx = dims[5] != 0;
    if ((int)tid >= n1 * n2 || n0 > kMaxLine) return;
    const int y = (int)tid / n2;
    const int z = (int)tid - y * n2;
    const float sx = sp[0], sy = sp[1], sz = sp[2];
    const float inv_2sx2 = 1.0f / (2.0f * sx * sx);
    const int stride_z_pad = n2 + 2;
    const long stride_x = (long)n1 * n2;
    const long base = (long)y * n2 + z;

    int v_pos[kMaxLine + 2];
    int v_yseed[kMaxLine + 2];
    int v_zseed[kMaxLine + 2];
    float v_f[kMaxLine + 2];
    float z_int[kMaxLine + 3];
    int k = -1;

    if (pad_zero) {
        k = 0;
        v_pos[0] = -1; v_f[0] = 0.0f; v_yseed[0] = y; v_zseed[0] = z;
        z_int[0] = -INFINITY; z_int[1] = INFINITY;
    }
    for (int x = 0; x < n0; ++x) {
        int packed = yz_buf[(long)x * stride_x + base];
        if (packed >= 0) {
            int y0 = (packed / stride_z_pad) - 1;
            int z0 = (packed % stride_z_pad) - 1;
            float dy = float(y - y0) * sy;
            float dz = float(z - z0) * sz;
            float fq = dy * dy + dz * dz;
            if (k < 0) {
                k = 0;
                v_pos[0] = x; v_f[0] = fq; v_yseed[0] = y0; v_zseed[0] = z0;
                z_int[0] = -INFINITY; z_int[1] = INFINITY;
            } else {
                float s = parabola_intersect_f(v_pos[k], v_f[k], x, fq, inv_2sx2);
                while (k > 0 && s <= z_int[k]) {
                    --k;
                    s = parabola_intersect_f(v_pos[k], v_f[k], x, fq, inv_2sx2);
                }
                ++k;
                v_pos[k] = x; v_f[k] = fq; v_yseed[k] = y0; v_zseed[k] = z0;
                z_int[k] = s; z_int[k + 1] = INFINITY;
            }
        }
    }
    if (pad_zero) {
        int q = n0;
        float fq = 0.0f;
        float s = parabola_intersect_f(v_pos[k], v_f[k], q, fq, inv_2sx2);
        while (k > 0 && s <= z_int[k]) {
            --k;
            s = parabola_intersect_f(v_pos[k], v_f[k], q, fq, inv_2sx2);
        }
        ++k;
        v_pos[k] = q; v_f[k] = fq; v_yseed[k] = y; v_zseed[k] = z;
        z_int[k] = s; z_int[k + 1] = INFINITY;
    }

    if (k < 0) {
        for (int x = 0; x < n0; ++x) {
            long off = (long)x * stride_x + base;
            if (write_dist) dist_out[off] = INFINITY;
            if (write_idx) idx_out[off] = -1;
        }
    } else {
        int cur = 0;
        for (int x = 0; x < n0; ++x) {
            while (z_int[cur + 1] < float(x)) ++cur;
            int x0 = v_pos[cur], y0 = v_yseed[cur], z0 = v_zseed[cur];
            long off = (long)x * stride_x + base;
            if (write_dist) {
                float dx = float(x - x0) * sx;
                dist_out[off] = sqrt(dx * dx + v_f[cur]);
            }
            if (write_idx) {
                idx_out[off] = (x0 >= 0 && x0 < n0 && y0 >= 0 && y0 < n1 && z0 >= 0 && z0 < n2)
                    ? ((x0 * n1 + y0) * n2 + z0) : -1;
            }
        }
    }
}

kernel void gather_linear_f32(
    device const float* vals [[buffer(0)]],
    device const int* idx [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant int* n_info [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    const int n_val = n_info[0], n_out = n_info[1];
    if ((int)tid >= n_out) return;
    int k = idx[tid];
    out[tid] = (k >= 0 && k < n_val) ? vals[k] : 0.0f;
}

kernel void gather_linear_i32(
    device const int* vals [[buffer(0)]],
    device const int* idx [[buffer(1)]],
    device int* out [[buffer(2)]],
    constant int* n_info [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    const int n_val = n_info[0], n_out = n_info[1];
    if ((int)tid >= n_out) return;
    int k = idx[tid];
    out[tid] = (k >= 0 && k < n_val) ? vals[k] : 0;
}
)MSL";

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> edt_3d_mps(
    const torch::Tensor& mask,
    double sx,
    double sy,
    double sz,
    bool return_distances,
    bool return_indices,
    bool pad_zero_border) {
  TORCH_CHECK(mask.is_mps() && mask.dim() == 3, "edt_3d_mps expects a 3D MPS tensor");
  const int64_t n0 = mask.size(0);
  const int64_t n1 = mask.size(1);
  const int64_t n2 = mask.size(2);
  if (n0 > 1024 || n1 > 1024) {
    auto [d_cpu, i_cpu] = edt_3d_cpu(mask.cpu(), sx, sy, sz, return_distances, return_indices, pad_zero_border, false);
    return std::make_tuple(
        return_distances ? d_cpu.to(mask.device()) : d_cpu,
        return_indices ? i_cpu.to(mask.device()) : i_cpu);
  }

  auto dev_opts_f = torch::TensorOptions().dtype(torch::kFloat32).device(mask.device());
  auto dev_opts_i = torch::TensorOptions().dtype(torch::kInt32).device(mask.device());

  torch::Tensor dist_out = return_distances ? torch::empty({n0, n1, n2}, dev_opts_f) : torch::empty({1}, dev_opts_f);
  torch::Tensor idx_out = return_indices ? torch::empty({n0, n1, n2}, dev_opts_i) : torch::empty({1}, dev_opts_i);
  if (n0 * n1 * n2 == 0) {
    return std::make_tuple(
        return_distances ? dist_out : torch::empty({0}, dev_opts_f),
        return_indices ? idx_out : torch::empty({0}, dev_opts_i));
  }

  auto mask_u8 = (mask != 0).to(torch::kUInt8).contiguous();
  auto z0_buf = torch::empty({n0, n1, n2}, dev_opts_i);
  auto yz_buf = torch::empty({n0, n1, n2}, dev_opts_i);

  const std::array<int, 6> dims = {
      static_cast<int>(n0),
      static_cast<int>(n1),
      static_cast<int>(n2),
      pad_zero_border ? 1 : 0,
      return_distances ? 1 : 0,
      return_indices ? 1 : 0};
  const std::array<float, 3> sp = {static_cast<float>(sx), static_cast<float>(sy), static_cast<float>(sz)};

  at::mps::MPSStream* stream = at::mps::getCurrentMPSStream();
  id<MTLDevice> dev = stream->device();
  id<MTLComputePipelineState> pso1 = mps_detail::get_pso(dev, "edt_3d", kEdtMslSource, "edt3d_pass1_z");
  id<MTLComputePipelineState> pso2 = mps_detail::get_pso(dev, "edt_3d", kEdtMslSource, "edt3d_pass2_y");
  id<MTLComputePipelineState> pso3 = mps_detail::get_pso(dev, "edt_3d", kEdtMslSource, "edt3d_pass3_x");

  at::mps::dispatch_sync_with_rethrow(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();

      mps_detail::bind_tensor(enc, mask_u8, 0);
      mps_detail::bind_tensor(enc, z0_buf, 1);
      [enc setBytes:dims.data() length:4 * sizeof(int) atIndex:2];
      mps_detail::dispatch_1d(enc, pso1, static_cast<NSUInteger>(n0 * n1));

      mps_detail::bind_tensor(enc, z0_buf, 0);
      mps_detail::bind_tensor(enc, yz_buf, 1);
      [enc setBytes:dims.data() length:4 * sizeof(int) atIndex:2];
      [enc setBytes:sp.data() length:3 * sizeof(float) atIndex:3];
      mps_detail::dispatch_1d(enc, pso2, static_cast<NSUInteger>(n0 * n2));

      mps_detail::bind_tensor(enc, yz_buf, 0);
      mps_detail::bind_tensor(enc, dist_out, 1);
      mps_detail::bind_tensor(enc, idx_out, 2);
      [enc setBytes:dims.data() length:6 * sizeof(int) atIndex:3];
      [enc setBytes:sp.data() length:3 * sizeof(float) atIndex:4];
      mps_detail::dispatch_1d(enc, pso3, static_cast<NSUInteger>(n1 * n2));
    }
  });

  return std::make_tuple(
      return_distances ? dist_out : torch::empty({0}, dev_opts_f),
      return_indices ? idx_out : torch::empty({0}, dev_opts_i));
}

torch::Tensor gather_by_linear_index_mps(
    const torch::Tensor& values,
    const torch::Tensor& linear_idx) {
  auto val_c = values.contiguous();
  auto idx_c = linear_idx.to(torch::kInt32).contiguous();
  if (val_c.numel() == 0 || idx_c.numel() == 0) {
    return torch::empty(idx_c.sizes(), val_c.options());
  }
  if (val_c.scalar_type() != torch::kFloat32 && val_c.scalar_type() != torch::kInt32) {
    return gather_by_linear_index_cpu(val_c.cpu(), idx_c.cpu()).to(values.device());
  }
  auto out = torch::empty(idx_c.sizes(), val_c.options());
  const std::array<int, 2> n_info = {static_cast<int>(val_c.numel()), static_cast<int>(idx_c.numel())};
  const char* kname = (val_c.scalar_type() == torch::kFloat32) ? "gather_linear_f32" : "gather_linear_i32";

  at::mps::MPSStream* stream = at::mps::getCurrentMPSStream();
  id<MTLComputePipelineState> pso = mps_detail::get_pso(stream->device(), "edt_3d", kEdtMslSource, kname);
  at::mps::dispatch_sync_with_rethrow(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
      mps_detail::bind_tensor(enc, val_c, 0);
      mps_detail::bind_tensor(enc, idx_c, 1);
      mps_detail::bind_tensor(enc, out, 2);
      [enc setBytes:n_info.data() length:2 * sizeof(int) atIndex:3];
      mps_detail::dispatch_1d(enc, pso, static_cast<NSUInteger>(idx_c.numel()));
    }
  });
  return out;
}

}  // namespace syntx_aot

#endif  // SYNTX_WITH_MPS
