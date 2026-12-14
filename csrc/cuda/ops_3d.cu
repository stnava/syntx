#ifdef SYNTX_WITH_CUDA

#include "../syntx_ops.h"
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace syntx_aot {

namespace {

__device__ __forceinline__ double fixed_scale_q62_cu(double vmax, int64_t n_terms) {
  const double two62 = ldexp(1.0, 62);
  const double e = floor(log2(two62 / fmax(vmax * static_cast<double>(n_terms > 0 ? n_terms : 1), 1e-30)));
  return ldexp(1.0, static_cast<int>(e));
}

template <typename scalar_t>
__global__ void gs3d_bwd_q64_cu_kernel(
    const scalar_t* __restrict__ inp,
    const scalar_t* __restrict__ grid,
    const scalar_t* __restrict__ gout,
    const scalar_t* __restrict__ vmax_buf,
    scalar_t* __restrict__ ggrid,
    unsigned long long* __restrict__ acc_u64,
    int B, int C, int D, int H, int W, int64_t N,
    bool border, bool need_in, bool need_grid) {
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= static_cast<int64_t>(B) * N) return;
  const int64_t b = tid / N;
  const int64_t p = tid - b * N;
  const double scale = fixed_scale_q62_cu(static_cast<double>(vmax_buf[0]), static_cast<int64_t>(B) * C * N * 8);

  auto unnorm = [&](scalar_t g, int sz, scalar_t& du) -> scalar_t {
    scalar_t u = (g + scalar_t(1)) * scalar_t(0.5) * scalar_t(sz - 1);
    du = scalar_t(0.5) * scalar_t(sz - 1);
    if (border) {
      if (!(u > scalar_t(0) && u < scalar_t(sz - 1))) du = scalar_t(0);
      u = fmin(fmax(u, scalar_t(0)), scalar_t(sz - 1));
    }
    return u;
  };

  scalar_t dux, duy, duz;
  const scalar_t ux = unnorm(grid[tid * 3 + 0], W, dux);
  const scalar_t uy = unnorm(grid[tid * 3 + 1], H, duy);
  const scalar_t uz = unnorm(grid[tid * 3 + 2], D, duz);
  const scalar_t fx0 = floor(ux), fy0 = floor(uy), fz0 = floor(uz);
  const int x0 = static_cast<int>(fx0), y0 = static_cast<int>(fy0), z0 = static_cast<int>(fz0);
  const scalar_t fx = ux - fx0, fy = uy - fy0, fz = uz - fz0;
  const int64_t HW = static_cast<int64_t>(H) * W, DHW = static_cast<int64_t>(D) * HW;

  scalar_t gx = 0, gy = 0, gz = 0;
  for (int c = 0; c < 8; ++c) {
    const int hx = c & 1, hy = (c >> 1) & 1, hz = (c >> 2) & 1;
    const int ix = x0 + hx, iy = y0 + hy, iz = z0 + hz;
    if (ix < 0 || ix >= W || iy < 0 || iy >= H || iz < 0 || iz >= D) continue;
    const scalar_t wx = hx ? fx : (scalar_t(1) - fx);
    const scalar_t wy = hy ? fy : (scalar_t(1) - fy);
    const scalar_t wz = hz ? fz : (scalar_t(1) - fz);
    const scalar_t sx = hx ? scalar_t(1) : scalar_t(-1);
    const scalar_t sy = hy ? scalar_t(1) : scalar_t(-1);
    const scalar_t sz = hz ? scalar_t(1) : scalar_t(-1);
    const scalar_t w = wx * wy * wz;
    const int64_t vox = static_cast<int64_t>(iz) * HW + static_cast<int64_t>(iy) * W + ix;
    scalar_t gv = 0;
    for (int ch = 0; ch < C; ++ch) {
      const int64_t bc = b * C + ch;
      const scalar_t go = gout[bc * N + p];
      if (need_grid) gv += go * inp[bc * DHW + vox];
      if (need_in) {
        const long long q = llrint(static_cast<double>(go * w) * scale);
        if (q != 0) {
          atomicAdd(&acc_u64[bc * DHW + vox], static_cast<unsigned long long>(q));
        }
      }
    }
    if (need_grid) {
      gx += gv * sx * wy * wz;
      gy += gv * wx * sy * wz;
      gz += gv * wx * wy * sz;
    }
  }
  if (need_grid) {
    ggrid[tid * 3 + 0] = gx * dux;
    ggrid[tid * 3 + 1] = gy * duy;
    ggrid[tid * 3 + 2] = gz * duz;
  }
}

template <typename scalar_t>
__global__ void q64_to_float_cu_kernel(
    const int64_t* __restrict__ acc,
    const scalar_t* __restrict__ vmax_buf,
    scalar_t* __restrict__ out,
    int64_t n_acc,
    int64_t n_terms) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n_acc) return;
  const double vmax = static_cast<double>(vmax_buf[0]);
  if (!isfinite(vmax)) {
    out[i] = static_cast<scalar_t>(NAN);
  } else if (vmax == 0.0) {
    out[i] = static_cast<scalar_t>(0);
  } else {
    const double scale = fixed_scale_q62_cu(vmax, n_terms);
    out[i] = static_cast<scalar_t>(static_cast<double>(acc[i]) / scale);
  }
}

}  // namespace

torch::Tensor separable_gaussian_3d_fwd_cuda(
    const torch::Tensor& grid,
    const c10::optional<torch::Tensor>& kz,
    const c10::optional<torch::Tensor>& ky,
    const c10::optional<torch::Tensor>& kx,
    bool channels_last,
    int64_t mode_code) {
  return separable_gaussian_3d_fwd_cpu(
             grid.cpu(),
             kz.has_value() && kz->defined() ? c10::optional<torch::Tensor>(kz->cpu()) : c10::nullopt,
             ky.has_value() && ky->defined() ? c10::optional<torch::Tensor>(ky->cpu()) : c10::nullopt,
             kx.has_value() && kx->defined() ? c10::optional<torch::Tensor>(kx->cpu()) : c10::nullopt,
             channels_last, mode_code)
      .to(grid.device());
}

torch::Tensor separable_gaussian_3d_bwd_cuda(
    const torch::Tensor& grad_out,
    const c10::optional<torch::Tensor>& kz,
    const c10::optional<torch::Tensor>& ky,
    const c10::optional<torch::Tensor>& kx,
    bool channels_last,
    int64_t mode_code) {
  return separable_gaussian_3d_bwd_cpu(
             grad_out.cpu(),
             kz.has_value() && kz->defined() ? c10::optional<torch::Tensor>(kz->cpu()) : c10::nullopt,
             ky.has_value() && ky->defined() ? c10::optional<torch::Tensor>(ky->cpu()) : c10::nullopt,
             kx.has_value() && kx->defined() ? c10::optional<torch::Tensor>(kx->cpu()) : c10::nullopt,
             channels_last, mode_code)
      .to(grad_out.device());
}

std::tuple<torch::Tensor, torch::Tensor> deterministic_grid_sample_bwd_cuda(
    const torch::Tensor& grad_out,
    const torch::Tensor& input,
    const torch::Tensor& grid,
    int64_t padding_mode,
    bool need_input,
    bool need_grid) {
  if (input.dim() != 5) {
    auto [gi, gg] = deterministic_grid_sample_bwd_cpu(
        grad_out.cpu(), input.cpu(), grid.cpu(), padding_mode, need_input, need_grid);
    return std::make_tuple(
        need_input ? gi.to(input.device()) : gi,
        need_grid ? gg.to(grid.device()) : gg);
  }
  auto inp = input.detach().contiguous();
  auto g = grid.detach().to(inp.scalar_type()).contiguous();
  auto go = grad_out.detach().to(inp.scalar_type()).contiguous();
  const int64_t B = inp.size(0), C = inp.size(1), D = inp.size(2), H = inp.size(3), W = inp.size(4);
  const int64_t n_pts = go.numel() / (B * C);
  const int64_t n_acc = B * C * D * H * W;

  auto vmax_buf = (go.numel() > 0) ? go.abs().amax().reshape({1}) : torch::zeros({1}, inp.options());
  auto ggrid = need_grid ? torch::empty_like(g) : torch::empty({1}, inp.options());
  auto acc = need_input
      ? torch::zeros({n_acc}, torch::TensorOptions().dtype(torch::kInt64).device(inp.device()))
      : torch::zeros({1}, torch::TensorOptions().dtype(torch::kInt64).device(inp.device()));
  torch::Tensor ginput = need_input ? torch::empty_like(inp) : torch::Tensor();

  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(inp.scalar_type(), "gs3d_bwd_q64_cuda", [&]() {
    if (B * n_pts > 0) {
      gs3d_bwd_q64_cu_kernel<scalar_t><<<(B * n_pts + 255) / 256, 256, 0, stream>>>(
          inp.data_ptr<scalar_t>(), g.data_ptr<scalar_t>(), go.data_ptr<scalar_t>(),
          vmax_buf.data_ptr<scalar_t>(), ggrid.data_ptr<scalar_t>(),
          reinterpret_cast<unsigned long long*>(acc.data_ptr<int64_t>()),
          static_cast<int>(B), static_cast<int>(C), static_cast<int>(D),
          static_cast<int>(H), static_cast<int>(W), n_pts,
          padding_mode == 1, need_input, need_grid);
    }
    if (need_input && n_acc > 0) {
      q64_to_float_cu_kernel<scalar_t><<<(n_acc + 255) / 256, 256, 0, stream>>>(
          acc.data_ptr<int64_t>(), vmax_buf.data_ptr<scalar_t>(), ginput.data_ptr<scalar_t>(),
          n_acc, B * C * n_pts * 8);
    }
  });
  return std::make_tuple(
      need_input ? ginput.to(grad_out.scalar_type()) : torch::Tensor(),
      need_grid ? ggrid.to(grid.scalar_type()) : torch::Tensor());
}

torch::Tensor bspline_prefilter_3d_iir_cuda(const torch::Tensor& t_bcdhw, bool mirror_pad_2) {
  return bspline_prefilter_3d_iir_cpu(t_bcdhw.cpu(), mirror_pad_2).to(t_bcdhw.device());
}

torch::Tensor bspline_sample_cidx_3d_cuda(
    const torch::Tensor& c_pad, const torch::Tensor& cidx_b,
    int64_t nx, int64_t ny, int64_t nz, bool check_inside, double defaultvalue,
    const c10::optional<torch::Tensor>& scales) {
  return bspline_sample_cidx_3d_cpu(
             c_pad.cpu(), cidx_b.cpu(), nx, ny, nz, check_inside, defaultvalue,
             scales.has_value() && scales->defined() ? c10::optional<torch::Tensor>(scales->cpu()) : c10::nullopt)
      .to(c_pad.device());
}

torch::Tensor windowed_sinc_sample_3d_cuda(
    const torch::Tensor& vol_bcdhw, const torch::Tensor& cidx,
    int64_t window_kind, int64_t radius, bool check_inside, double defaultvalue) {
  return windowed_sinc_sample_3d_cpu(vol_bcdhw.cpu(), cidx.cpu(), window_kind, radius, check_inside, defaultvalue)
      .to(vol_bcdhw.device());
}

torch::Tensor gaussian_sample_3d_cuda(
    const torch::Tensor& vol_bcdhw, const torch::Tensor& cidx, const torch::Tensor& sigma_vox_xyz,
    double alpha, bool check_inside, double defaultvalue) {
  return gaussian_sample_3d_cpu(vol_bcdhw.cpu(), cidx.cpu(), sigma_vox_xyz.cpu(), alpha, check_inside, defaultvalue)
      .to(vol_bcdhw.device());
}

torch::Tensor polar_decomp_3x3_cuda(const torch::Tensor& F) {
  return polar_decomp_3x3_cpu(F.cpu()).to(F.device());
}

torch::Tensor sym3x3_ppd_reorient_cuda(const torch::Tensor& sym6, const torch::Tensor& f_mat, bool from_log_domain) {
  return sym3x3_ppd_reorient_cpu(sym6.cpu(), f_mat.cpu(), from_log_domain).to(sym6.device());
}

std::tuple<torch::Tensor, torch::Tensor> jlf_local_patch_search_3d_cuda(
    const torch::Tensor& target_ext, const torch::Tensor& atlases_ext,
    const torch::Tensor& offsets_i32, const torch::Tensor& eval_idx,
    int64_t n0, int64_t n1, int64_t n2, int64_t margin, int64_t rad) {
  auto [sa, so] = jlf_local_patch_search_3d_cpu(
      target_ext.cpu(), atlases_ext.cpu(), offsets_i32.cpu(), eval_idx.cpu(), n0, n1, n2, margin, rad);
  return std::make_tuple(sa.to(target_ext.device()), so.to(target_ext.device()));
}

std::tuple<torch::Tensor, torch::Tensor> jlf_sparse_cov_shrink_cholesky_3d_cuda(
    const torch::Tensor& target_vol, const torch::Tensor& atlases_vol,
    const c10::optional<torch::Tensor>& off_ids_i32, const c10::optional<torch::Tensor>& offsets_i32,
    const torch::Tensor& xidx, int64_t n0, int64_t n1, int64_t n2, int64_t margin, int64_t rad,
    int64_t mode_code, double beta, double rho, bool nonnegative, bool patch_norm, double shrink_c) {
  auto [w, b] = jlf_sparse_cov_shrink_cholesky_3d_cpu(
      target_vol.cpu(), atlases_vol.cpu(),
      off_ids_i32.has_value() && off_ids_i32->defined() ? c10::optional<torch::Tensor>(off_ids_i32->cpu()) : c10::nullopt,
      offsets_i32.has_value() && offsets_i32->defined() ? c10::optional<torch::Tensor>(offsets_i32->cpu()) : c10::nullopt,
      xidx.cpu(), n0, n1, n2, margin, rad, mode_code, beta, rho, nonnegative, patch_norm, shrink_c);
  return std::make_tuple(w.to(target_vol.device()), b.to(target_vol.device()));
}

torch::Tensor jlf_overlapping_patch_vote_3d_cuda(
    const torch::Tensor& labels_ext, const torch::Tensor& off_ids_i32, const torch::Tensor& offsets_i32,
    const torch::Tensor& w_full_kn, const torch::Tensor& didx,
    int64_t num_classes, int64_t n0, int64_t n1, int64_t n2, int64_t margin, int64_t rad) {
  return jlf_overlapping_patch_vote_3d_cpu(
             labels_ext.cpu(), off_ids_i32.cpu(), offsets_i32.cpu(),
             w_full_kn.cpu(), didx.cpu(), num_classes, n0, n1, n2, margin, rad)
      .to(labels_ext.device());
}

}  // namespace syntx_aot

#endif  // SYNTX_WITH_CUDA
