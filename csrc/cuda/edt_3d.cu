#ifdef SYNTX_WITH_CUDA

#include "../syntx_ops.h"
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace syntx_aot {

namespace {

constexpr int32_t kNoSeedCu = -2147483647 - 1;
constexpr int kMaxLineCu = 1024;

__device__ __forceinline__ double parabola_intersect_cu(int u, double fu, int w, double fw, double inv_2sp2) {
  return 0.5 * static_cast<double>(u + w) + (fw - fu) * (inv_2sp2 / static_cast<double>(w - u));
}

__global__ void edt3d_pass1_z_kernel(
    const uint8_t* __restrict__ mask,
    int32_t* __restrict__ z0_buf,
    int n0,
    int n1,
    int n2,
    bool pad_zero) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= n0 * n1) return;
  const uint8_t* row = mask + static_cast<int64_t>(tid) * n2;
  int32_t* out = z0_buf + static_cast<int64_t>(tid) * n2;

  int last_z = pad_zero ? -1 : kNoSeedCu;
  for (int z = 0; z < n2; ++z) {
    if (row[z] == 0) last_z = z;
    out[z] = last_z;
  }
  int next_z = pad_zero ? n2 : kNoSeedCu;
  for (int z = n2 - 1; z >= 0; --z) {
    if (row[z] == 0) next_z = z;
    if (next_z != kNoSeedCu) {
      const int prev_z = out[z];
      if (prev_z == kNoSeedCu || (next_z - z) < (z - prev_z)) {
        out[z] = next_z;
      }
    }
  }
}

__global__ void edt3d_pass2_y_kernel(
    const int32_t* __restrict__ z0_buf,
    int32_t* __restrict__ yz_buf,
    int n0,
    int n1,
    int n2,
    double sy,
    double sz,
    bool pad_zero) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= n0 * n2 || n1 > kMaxLineCu) return;
  const int x = tid / n2;
  const int z = tid - x * n2;
  const double inv_2sy2 = 1.0 / (2.0 * sy * sy);
  const int stride_z_pad = n2 + 2;
  const int64_t base = static_cast<int64_t>(x) * n1 * n2 + z;

  int v_pos[kMaxLineCu + 2];
  int v_zseed[kMaxLineCu + 2];
  double v_f[kMaxLineCu + 2];
  double z_int[kMaxLineCu + 3];
  int k = -1;

  auto push = [&](int q, double fq, int z_seed) {
    if (k < 0) {
      k = 0;
      v_pos[0] = q; v_f[0] = fq; v_zseed[0] = z_seed;
      z_int[0] = -1e30; z_int[1] = 1e30;
      return;
    }
    double s = parabola_intersect_cu(v_pos[k], v_f[k], q, fq, inv_2sy2);
    while (k > 0 && s <= z_int[k]) {
      --k;
      s = parabola_intersect_cu(v_pos[k], v_f[k], q, fq, inv_2sy2);
    }
    ++k;
    v_pos[k] = q; v_f[k] = fq; v_zseed[k] = z_seed;
    z_int[k] = s; z_int[k + 1] = 1e30;
  };

  if (pad_zero) push(-1, 0.0, z);
  for (int y = 0; y < n1; ++y) {
    const int z0 = z0_buf[base + static_cast<int64_t>(y) * n2];
    if (z0 != kNoSeedCu) {
      const double dz = static_cast<double>(z - z0) * sz;
      push(y, dz * dz, z0);
    }
  }
  if (pad_zero) push(n1, 0.0, z);

  if (k < 0) {
    for (int y = 0; y < n1; ++y) yz_buf[base + static_cast<int64_t>(y) * n2] = -1;
  } else {
    int cur = 0;
    for (int y = 0; y < n1; ++y) {
      while (z_int[cur + 1] < static_cast<double>(y)) ++cur;
      yz_buf[base + static_cast<int64_t>(y) * n2] = (v_pos[cur] + 1) * stride_z_pad + (v_zseed[cur] + 1);
    }
  }
}

template <typename dist_t>
__global__ void edt3d_pass3_x_kernel(
    const int32_t* __restrict__ yz_buf,
    dist_t* __restrict__ dist_out,
    int32_t* __restrict__ idx_out,
    int n0,
    int n1,
    int n2,
    double sx,
    double sy,
    double sz,
    bool pad_zero,
    bool write_dist,
    bool write_idx) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= n1 * n2 || n0 > kMaxLineCu) return;
  const int y = tid / n2;
  const int z = tid - y * n2;
  const double inv_2sx2 = 1.0 / (2.0 * sx * sx);
  const int stride_z_pad = n2 + 2;
  const int64_t stride_x = static_cast<int64_t>(n1) * n2;
  const int64_t base = static_cast<int64_t>(y) * n2 + z;

  int v_pos[kMaxLineCu + 2];
  int v_yseed[kMaxLineCu + 2];
  int v_zseed[kMaxLineCu + 2];
  double v_f[kMaxLineCu + 2];
  double z_int[kMaxLineCu + 3];
  int k = -1;

  auto push = [&](int q, double fq, int y0, int z0) {
    if (k < 0) {
      k = 0;
      v_pos[0] = q; v_f[0] = fq; v_yseed[0] = y0; v_zseed[0] = z0;
      z_int[0] = -1e30; z_int[1] = 1e30;
      return;
    }
    double s = parabola_intersect_cu(v_pos[k], v_f[k], q, fq, inv_2sx2);
    while (k > 0 && s <= z_int[k]) {
      --k;
      s = parabola_intersect_cu(v_pos[k], v_f[k], q, fq, inv_2sx2);
    }
    ++k;
    v_pos[k] = q; v_f[k] = fq; v_yseed[k] = y0; v_zseed[k] = z0;
    z_int[k] = s; z_int[k + 1] = 1e30;
  };

  if (pad_zero) push(-1, 0.0, y, z);
  for (int x = 0; x < n0; ++x) {
    const int packed = yz_buf[static_cast<int64_t>(x) * stride_x + base];
    if (packed >= 0) {
      const int y0 = (packed / stride_z_pad) - 1;
      const int z0 = (packed % stride_z_pad) - 1;
      const double dy = static_cast<double>(y - y0) * sy;
      const double dz = static_cast<double>(z - z0) * sz;
      push(x, dy * dy + dz * dz, y0, z0);
    }
  }
  if (pad_zero) push(n0, 0.0, y, z);

  if (k < 0) {
    for (int x = 0; x < n0; ++x) {
      const int64_t off = static_cast<int64_t>(x) * stride_x + base;
      if (write_dist) dist_out[off] = static_cast<dist_t>(INFINITY);
      if (write_idx) idx_out[off] = -1;
    }
  } else {
    int cur = 0;
    for (int x = 0; x < n0; ++x) {
      while (z_int[cur + 1] < static_cast<double>(x)) ++cur;
      const int x0 = v_pos[cur], y0 = v_yseed[cur], z0 = v_zseed[cur];
      const int64_t off = static_cast<int64_t>(x) * stride_x + base;
      if (write_dist) {
        const double dx = static_cast<double>(x - x0) * sx;
        dist_out[off] = static_cast<dist_t>(sqrt(dx * dx + v_f[cur]));
      }
      if (write_idx) {
        idx_out[off] = (x0 >= 0 && x0 < n0 && y0 >= 0 && y0 < n1 && z0 >= 0 && z0 < n2)
            ? ((x0 * n1 + y0) * n2 + z0) : -1;
      }
    }
  }
}

template <typename T>
__global__ void gather_linear_cu_kernel(
    const T* __restrict__ vals,
    const int32_t* __restrict__ idx,
    T* __restrict__ out,
    int64_t n_val,
    int64_t n_out) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n_out) return;
  const int32_t k = idx[i];
  out[i] = (k >= 0 && static_cast<int64_t>(k) < n_val) ? vals[k] : static_cast<T>(0);
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> edt_3d_cuda(
    const torch::Tensor& mask,
    double sx,
    double sy,
    double sz,
    bool return_distances,
    bool return_indices,
    bool pad_zero_border,
    bool out_float64) {
  const int64_t n0 = mask.size(0), n1 = mask.size(1), n2 = mask.size(2);
  if (n0 > kMaxLineCu || n1 > kMaxLineCu) {
    auto [d_c, i_c] = edt_3d_cpu(mask.cpu(), sx, sy, sz, return_distances, return_indices, pad_zero_border, out_float64);
    return std::make_tuple(
        return_distances ? d_c.to(mask.device()) : d_c,
        return_indices ? i_c.to(mask.device()) : i_c);
  }
  auto dist_dtype = out_float64 ? torch::kFloat64 : torch::kFloat32;
  auto opts_d = torch::TensorOptions().dtype(dist_dtype).device(mask.device());
  auto opts_i = torch::TensorOptions().dtype(torch::kInt32).device(mask.device());
  auto dist_out = return_distances ? torch::empty({n0, n1, n2}, opts_d) : torch::empty({0}, opts_d);
  auto idx_out = return_indices ? torch::empty({n0, n1, n2}, opts_i) : torch::empty({0}, opts_i);
  if (n0 * n1 * n2 == 0) return std::make_tuple(dist_out, idx_out);

  auto mask_u8 = (mask != 0).to(torch::kUInt8).contiguous();
  auto z0_buf = torch::empty({n0, n1, n2}, opts_i);
  auto yz_buf = torch::empty({n0, n1, n2}, opts_i);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  edt3d_pass1_z_kernel<<<(n0 * n1 + 255) / 256, 256, 0, stream>>>(
      mask_u8.data_ptr<uint8_t>(), z0_buf.data_ptr<int32_t>(),
      static_cast<int>(n0), static_cast<int>(n1), static_cast<int>(n2), pad_zero_border);
  edt3d_pass2_y_kernel<<<(n0 * n2 + 255) / 256, 256, 0, stream>>>(
      z0_buf.data_ptr<int32_t>(), yz_buf.data_ptr<int32_t>(),
      static_cast<int>(n0), static_cast<int>(n1), static_cast<int>(n2), sy, sz, pad_zero_border);
  if (out_float64) {
    edt3d_pass3_x_kernel<double><<<(n1 * n2 + 255) / 256, 256, 0, stream>>>(
        yz_buf.data_ptr<int32_t>(),
        return_distances ? dist_out.data_ptr<double>() : nullptr,
        return_indices ? idx_out.data_ptr<int32_t>() : nullptr,
        static_cast<int>(n0), static_cast<int>(n1), static_cast<int>(n2),
        sx, sy, sz, pad_zero_border, return_distances, return_indices);
  } else {
    edt3d_pass3_x_kernel<float><<<(n1 * n2 + 255) / 256, 256, 0, stream>>>(
        yz_buf.data_ptr<int32_t>(),
        return_distances ? dist_out.data_ptr<float>() : nullptr,
        return_indices ? idx_out.data_ptr<int32_t>() : nullptr,
        static_cast<int>(n0), static_cast<int>(n1), static_cast<int>(n2),
        sx, sy, sz, pad_zero_border, return_distances, return_indices);
  }
  return std::make_tuple(dist_out, idx_out);
}

torch::Tensor gather_by_linear_index_cuda(
    const torch::Tensor& values,
    const torch::Tensor& linear_idx) {
  auto val_c = values.contiguous();
  auto idx_c = linear_idx.to(torch::kInt32).contiguous();
  auto out = torch::empty(idx_c.sizes(), val_c.options());
  if (idx_c.numel() == 0) return out;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int64_t n_out = idx_c.numel();
  const int blocks = static_cast<int>((n_out + 255) / 256);
  AT_DISPATCH_ALL_TYPES_AND(torch::kBool, val_c.scalar_type(), "gather_linear_cuda", [&]() {
    gather_linear_cu_kernel<scalar_t><<<blocks, 256, 0, stream>>>(
        val_c.data_ptr<scalar_t>(), idx_c.data_ptr<int32_t>(), out.data_ptr<scalar_t>(), val_c.numel(), n_out);
  });
  return out;
}

}  // namespace syntx_aot

#endif  // SYNTX_WITH_CUDA
