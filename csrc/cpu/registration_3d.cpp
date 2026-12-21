#include "../syntx_ops.h"

#include <ATen/Parallel.h>
#include <ATen/cpu/vec/vec.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace syntx_aot {

namespace {

template <typename scalar_t>
inline void vec_fmadd_row(
    scalar_t* __restrict__ dst,
    const scalar_t* __restrict__ src,
    scalar_t weight,
    int64_t len) {
  using Vec = at::vec::Vectorized<scalar_t>;
  constexpr int64_t kV = Vec::size();
  const Vec vw(weight);
  int64_t i = 0;
  for (; i + kV <= len; i += kV) {
    Vec vd = Vec::loadu(dst + i);
    Vec vs = Vec::loadu(src + i);
    vd = at::vec::fmadd(vs, vw, vd);
    vd.store(dst + i);
  }
  for (; i < len; ++i) {
    dst[i] += weight * src[i];
  }
}

template <typename scalar_t>
inline void vec_scale_row(
    scalar_t* __restrict__ dst,
    const scalar_t* __restrict__ src,
    scalar_t weight,
    int64_t len) {
  using Vec = at::vec::Vectorized<scalar_t>;
  constexpr int64_t kV = Vec::size();
  const Vec vw(weight);
  int64_t i = 0;
  for (; i + kV <= len; i += kV) {
    (Vec::loadu(src + i) * vw).store(dst + i);
  }
  for (; i < len; ++i) {
    dst[i] = weight * src[i];
  }
}

// Gather effective (src_index, weight) taps for output position j along axis of length N.
// Forward: y[j] = sum_{k=-R}^R w[k+R] * x[idx(j + k)]
// Adjoint (backward):
//   - constant (mode_code == 1): symmetric -> identical to forward since w[-k] == w[k]!
//   - replicate (mode_code == 0):
//       non-clamped hits: k in [-R..R] with 0 <= j - k < N contribute w[k+R] * gy[j - k]
//       plus at j == 0: for 0 <= i < min(N, R), gy[i] * sum_{k=-R}^{-i-1} w[k+R]
//       plus at j == N-1: for max(0, N-R) <= i < N, gy[i] * sum_{k=N-i}^{R} w[k+R]
template <typename scalar_t>
int build_axis_taps(
    int64_t j,
    int64_t N,
    const scalar_t* __restrict__ kptr,
    int64_t ksize,
    int64_t mode_code,
    bool is_backward,
    int64_t* __restrict__ out_idx,
    scalar_t* __restrict__ out_w) {
  const int64_t R = ksize / 2;
  std::vector<scalar_t> dense_w;
  // Fast interior path (no clamping possible on forward or backward when R <= j < N - R)
  if (j >= R && j < N - R) {
    int cnt = 0;
    for (int64_t k = -R; k <= R; ++k) {
      const int64_t src_i = is_backward ? (j - k) : (j + k);
      out_idx[cnt] = src_i;
      out_w[cnt] = kptr[k + R];
      ++cnt;
    }
    return cnt;
  }

  // Boundary row: coalesce duplicate clamped source indices so each source row is read AT MOST ONCE!
  const int64_t win_lo = std::max<int64_t>(0, j - R);
  const int64_t win_hi = std::min<int64_t>(N - 1, std::max<int64_t>(j + R, R));
  const int64_t span_lo = (is_backward && mode_code == 0 && j == N - 1)
      ? std::min<int64_t>(win_lo, std::max<int64_t>(0, N - R))
      : ((is_backward && mode_code == 0 && j == 0) ? 0 : win_lo);
  const int64_t span_hi = (is_backward && mode_code == 0 && j == 0)
      ? std::max<int64_t>(win_hi, std::min<int64_t>(N, R) - 1)
      : win_hi;
  const int64_t span_len = span_hi - span_lo + 1;
  dense_w.assign(static_cast<size_t>(span_len), static_cast<scalar_t>(0));

  if (!is_backward || mode_code == 1) {
    for (int64_t k = -R; k <= R; ++k) {
      int64_t s = is_backward ? (j - k) : (j + k);
      if (mode_code == 0) {
        s = std::clamp<int64_t>(s, 0, N - 1);
        dense_w[s - span_lo] += kptr[k + R];
      } else if (s >= 0 && s < N) {
        dense_w[s - span_lo] += kptr[k + R];
      }
    }
  } else {
    // Exact adjoint of replicate padding
    for (int64_t k = -R; k <= R; ++k) {
      const int64_t i = j - k;
      if (i >= 0 && i < N) {
        dense_w[i - span_lo] += kptr[k + R];
      }
    }
    if (j == 0) {
      const int64_t imax = std::min<int64_t>(N, R);
      for (int64_t i = 0; i < imax; ++i) {
        scalar_t wsum = static_cast<scalar_t>(0);
        for (int64_t k = -R; k <= -i - 1; ++k) {
          wsum += kptr[k + R];
        }
        dense_w[i - span_lo] += wsum;
      }
    }
    if (j == N - 1) {
      const int64_t imin = std::max<int64_t>(0, N - R);
      for (int64_t i = imin; i < N; ++i) {
        scalar_t wsum = static_cast<scalar_t>(0);
        for (int64_t k = N - i; k <= R; ++k) {
          wsum += kptr[k + R];
        }
        dense_w[i - span_lo] += wsum;
      }
    }
  }

  int cnt = 0;
  for (int64_t s = span_lo; s <= span_hi; ++s) {
    const scalar_t w = dense_w[s - span_lo];
    if (w != static_cast<scalar_t>(0)) {
      out_idx[cnt] = s;
      out_w[cnt] = w;
      ++cnt;
    }
  }
  return cnt;
}

template <typename scalar_t>
torch::Tensor run_separable_gaussian_3d_cpu(
    const torch::Tensor& input_in,
    const c10::optional<torch::Tensor>& kz_opt,
    const c10::optional<torch::Tensor>& ky_opt,
    const c10::optional<torch::Tensor>& kx_opt,
    bool channels_last,
    int64_t mode_code,
    bool is_backward) {
  TORCH_CHECK(input_in.dim() == 5, "separable_gaussian_3d expects a 5D tensor");
  TORCH_CHECK(mode_code == 0 || mode_code == 1, "mode_code must be 0 (replicate) or 1 (constant)");

  auto cur = input_in.contiguous();
  const int64_t B_orig = cur.size(0);
  const int64_t B_eff = channels_last ? B_orig : (B_orig * cur.size(1));
  const int64_t Z = channels_last ? cur.size(1) : cur.size(2);
  const int64_t Y = channels_last ? cur.size(2) : cur.size(3);
  const int64_t X = channels_last ? cur.size(3) : cur.size(4);
  const int64_t C_eff = channels_last ? cur.size(4) : 1;

  if (cur.numel() == 0) {
    return cur.clone();
  }

  const int64_t row_w = X * C_eff;
  const int64_t slice_w = Y * row_w;
  const int64_t vol_w = Z * slice_w;

  torch::Tensor buf0 = torch::empty_like(cur);
  torch::Tensor buf1;

  auto filter_z = [&](const torch::Tensor& src_t, torch::Tensor& dst_t, const torch::Tensor& k_in) -> bool {
    auto k_c = k_in.to(src_t.scalar_type()).cpu().contiguous().view({-1});
    const int64_t ksz = k_c.numel();
    if (ksz <= 1 && (ksz == 0 || k_c.data_ptr<scalar_t>()[0] == static_cast<scalar_t>(1))) {
      return false;
    }
    const scalar_t* __restrict__ src = src_t.data_ptr<scalar_t>();
    scalar_t* __restrict__ dst = dst_t.data_ptr<scalar_t>();
    const scalar_t* __restrict__ kptr = k_c.data_ptr<scalar_t>();

    // Precompute taps per z index once!
    std::vector<std::vector<int64_t>> z_idx(static_cast<size_t>(Z));
    std::vector<std::vector<scalar_t>> z_w(static_cast<size_t>(Z));
    for (int64_t z = 0; z < Z; ++z) {
      z_idx[z].resize(static_cast<size_t>(ksz + 2));
      z_w[z].resize(static_cast<size_t>(ksz + 2));
      const int cnt = build_axis_taps<scalar_t>(z, Z, kptr, ksz, mode_code, is_backward, z_idx[z].data(), z_w[z].data());
      z_idx[z].resize(static_cast<size_t>(cnt));
      z_w[z].resize(static_cast<size_t>(cnt));
    }

    constexpr int64_t kYBlk = 16;
    const int64_t n_yblk = (Y + kYBlk - 1) / kYBlk;
    at::parallel_for(0, B_eff * Z * n_yblk, 2, [&](int64_t begin, int64_t end) {
      for (int64_t task = begin; task < end; ++task) {
        const int64_t bz = task / n_yblk;
        const int64_t yb = task - bz * n_yblk;
        const int64_t b = bz / Z;
        const int64_t z = bz - b * Z;
        const int64_t y0 = yb * kYBlk;
        const int64_t y1 = std::min<int64_t>(Y, y0 + kYBlk);
        const int64_t blk_w = (y1 - y0) * row_w;

        scalar_t* __restrict__ d_blk = dst + b * vol_w + z * slice_w + y0 * row_w;
        const scalar_t* __restrict__ b_base = src + b * vol_w + y0 * row_w;
        const auto& idxs = z_idx[z];
        const auto& ws = z_w[z];
        const size_t nt = idxs.size();
        if (nt == 0) {
          std::fill(d_blk, d_blk + blk_w, static_cast<scalar_t>(0));
        } else {
          // Stream<=4 taps at a time over L1-resident y-strip so hardware prefetcher never saturates!
          vec_scale_row<scalar_t>(d_blk, b_base + idxs[0] * slice_w, ws[0], blk_w);
          for (size_t t = 1; t < nt; ++t) {
            vec_fmadd_row<scalar_t>(d_blk, b_base + idxs[t] * slice_w, ws[t], blk_w);
          }
        }
      }
    });
    return true;
  };

  auto filter_y = [&](const torch::Tensor& src_t, torch::Tensor& dst_t, const torch::Tensor& k_in) -> bool {
    auto k_c = k_in.to(src_t.scalar_type()).cpu().contiguous().view({-1});
    const int64_t ksz = k_c.numel();
    if (ksz <= 1 && (ksz == 0 || k_c.data_ptr<scalar_t>()[0] == static_cast<scalar_t>(1))) {
      return false;
    }
    const scalar_t* __restrict__ src = src_t.data_ptr<scalar_t>();
    scalar_t* __restrict__ dst = dst_t.data_ptr<scalar_t>();
    const scalar_t* __restrict__ kptr = k_c.data_ptr<scalar_t>();

    std::vector<std::vector<int64_t>> y_idx(static_cast<size_t>(Y));
    std::vector<std::vector<scalar_t>> y_w(static_cast<size_t>(Y));
    for (int64_t y = 0; y < Y; ++y) {
      y_idx[y].resize(static_cast<size_t>(ksz + 2));
      y_w[y].resize(static_cast<size_t>(ksz + 2));
      const int cnt = build_axis_taps<scalar_t>(y, Y, kptr, ksz, mode_code, is_backward, y_idx[y].data(), y_w[y].data());
      y_idx[y].resize(static_cast<size_t>(cnt));
      y_w[y].resize(static_cast<size_t>(cnt));
    }

    at::parallel_for(0, B_eff * Z * Y, 64, [&](int64_t begin, int64_t end) {
      for (int64_t task = begin; task < end; ++task) {
        const int64_t bz = task / Y;
        const int64_t y = task - bz * Y;

        scalar_t* __restrict__ d_row = dst + bz * slice_w + y * row_w;
        const scalar_t* __restrict__ bz_base = src + bz * slice_w;
        const auto& idxs = y_idx[y];
        const auto& ws = y_w[y];
        const size_t nt = idxs.size();
        if (nt == 0) {
          std::fill(d_row, d_row + row_w, static_cast<scalar_t>(0));
        } else {
          vec_scale_row<scalar_t>(d_row, bz_base + idxs[0] * row_w, ws[0], row_w);
          for (size_t t = 1; t < nt; ++t) {
            vec_fmadd_row<scalar_t>(d_row, bz_base + idxs[t] * row_w, ws[t], row_w);
          }
        }
      }
    });
    return true;
  };

  auto filter_x = [&](const torch::Tensor& src_t, torch::Tensor& dst_t, const torch::Tensor& k_in) -> bool {
    auto k_c = k_in.to(src_t.scalar_type()).cpu().contiguous().view({-1});
    const int64_t ksz = k_c.numel();
    if (ksz <= 1 && (ksz == 0 || k_c.data_ptr<scalar_t>()[0] == static_cast<scalar_t>(1))) {
      return false;
    }
    const int64_t R = ksz / 2;
    const scalar_t* __restrict__ src = src_t.data_ptr<scalar_t>();
    scalar_t* __restrict__ dst = dst_t.data_ptr<scalar_t>();
    const scalar_t* __restrict__ kptr = k_c.data_ptr<scalar_t>();

    std::vector<std::vector<int64_t>> x_idx(static_cast<size_t>(X));
    std::vector<std::vector<scalar_t>> x_w(static_cast<size_t>(X));
    for (int64_t x = 0; x < X; ++x) {
      if (x >= R && x < X - R) {
        continue;  // interior uses fast SIMD sweep across all C_eff channels!
      }
      x_idx[x].resize(static_cast<size_t>(ksz + 2));
      x_w[x].resize(static_cast<size_t>(ksz + 2));
      const int cnt = build_axis_taps<scalar_t>(x, X, kptr, ksz, mode_code, is_backward, x_idx[x].data(), x_w[x].data());
      x_idx[x].resize(static_cast<size_t>(cnt));
      x_w[x].resize(static_cast<size_t>(cnt));
    }

    const int64_t int_lo = std::min<int64_t>(X, R);
    const int64_t int_hi = std::max<int64_t>(int_lo, X - R);
    const int64_t f_lo = int_lo * C_eff;
    const int64_t f_hi = int_hi * C_eff;

    at::parallel_for(0, B_eff * Z * Y, 64, [&](int64_t begin, int64_t end) {
      for (int64_t bzy = begin; bzy < end; ++bzy) {
        const scalar_t* __restrict__ s_row = src + bzy * row_w;
        scalar_t* __restrict__ d_row = dst + bzy * row_w;

        auto eval_border_x = [&](int64_t x) {
          const auto& idxs = x_idx[x];
          const auto& ws = x_w[x];
          scalar_t* __restrict__ out_p = d_row + x * C_eff;
          for (int64_t c = 0; c < C_eff; ++c) {
            scalar_t acc = static_cast<scalar_t>(0);
            for (size_t t = 0; t < idxs.size(); ++t) {
              acc += ws[t] * s_row[idxs[t] * C_eff + c];
            }
            out_p[c] = acc;
          }
        };

        for (int64_t x = 0; x < int_lo; ++x) {
          eval_border_x(x);
        }

        if (f_hi > f_lo) {
          // Unified SIMD sweep across [f_lo .. f_hi) for ANY C_eff (C=1, C=3, etc. are all unit-stride!)
          using Vec = at::vec::Vectorized<scalar_t>;
          constexpr int64_t kV = Vec::size();
          int64_t pos = f_lo;
          for (; pos + kV <= f_hi; pos += kV) {
            Vec acc(static_cast<scalar_t>(0));
            for (int64_t k = -R; k <= R; ++k) {
              const int64_t s_pos = pos + (is_backward ? (-k * C_eff) : (k * C_eff));
              acc = at::vec::fmadd(Vec::loadu(s_row + s_pos), Vec(kptr[k + R]), acc);
            }
            acc.store(d_row + pos);
          }
          for (; pos < f_hi; ++pos) {
            scalar_t acc = static_cast<scalar_t>(0);
            for (int64_t k = -R; k <= R; ++k) {
              const int64_t s_pos = pos + (is_backward ? (-k * C_eff) : (k * C_eff));
              acc += kptr[k + R] * s_row[s_pos];
            }
            d_row[pos] = acc;
          }
        }

        for (int64_t x = int_hi; x < X; ++x) {
          eval_border_x(x);
        }
      }
    });
    return true;
  };

  int steps_done = 0;
  auto next_dst = [&]() -> torch::Tensor& {
    if ((steps_done & 1) == 0) {
      return buf0;
    }
    if (!buf1.defined()) {
      buf1 = torch::empty_like(cur);
    }
    return buf1;
  };

  torch::Tensor active = cur;
  auto apply_step = [&](auto&& fn, const c10::optional<torch::Tensor>& k_opt) {
    if (k_opt.has_value() && k_opt->defined() && k_opt->numel() > 0) {
      torch::Tensor& dst = next_dst();
      if (fn(active, dst, *k_opt)) {
        active = dst;
        ++steps_done;
      }
    }
  };

  if (!is_backward) {
    apply_step(filter_z, kz_opt);
    apply_step(filter_y, ky_opt);
    apply_step(filter_x, kx_opt);
  } else {
    apply_step(filter_x, kx_opt);
    apply_step(filter_y, ky_opt);
    apply_step(filter_z, kz_opt);
  }
  return (steps_done > 0) ? active : cur.clone();
}

inline double fixed_point_scale_q62(double vmax, int64_t n_terms) {
  const double two62 = std::ldexp(1.0, 62);
  const double e = std::floor(std::log2(two62 / (vmax * static_cast<double>(std::max<int64_t>(n_terms, 1)))));
  return std::ldexp(1.0, static_cast<int>(e));
}

inline int64_t fast_rint_i64(double x) {
  return static_cast<int64_t>(__builtin_rint(x));
}

template <typename scalar_t>
std::tuple<torch::Tensor, torch::Tensor> grid_sample_bwd_cpu_typed(
    const torch::Tensor& grad_out_c,
    const torch::Tensor& input_c,
    const torch::Tensor& grid_c,
    int64_t padding_mode,
    bool need_input,
    bool need_grid) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const int64_t B = input_c.size(0);
  const int64_t C = input_c.size(1);
  const int64_t nd = input_c.dim() - 2;
  TORCH_CHECK(nd == 2 || nd == 3, "deterministic_grid_sample_bwd_cpu supports 2D and 3D");
  const bool border = (padding_mode == 1);

  const int64_t D = (nd == 3) ? input_c.size(2) : 1;
  const int64_t H = (nd == 3) ? input_c.size(3) : input_c.size(2);
  const int64_t W = (nd == 3) ? input_c.size(4) : input_c.size(3);
  const int64_t HW = H * W;
  const int64_t DHW = D * HW;
  const int64_t n_pts = grad_out_c.numel() / (B * C);
  const int64_t n_acc = B * C * DHW;

  torch::Tensor grad_input;
  torch::Tensor grad_grid;
  if (need_grid) {
    grad_grid = torch::empty_like(grid_c);
  }

  torch::Tensor acc_i64_t;
  int64_t n_workers = 1;
  bool use_worker_priv = false;
  double scale = 1.0;
  bool trivial_input = false;

  if (need_input) {
    const scalar_t* __restrict__ go_all = grad_out_c.data_ptr<scalar_t>();
    const int64_t n_go = grad_out_c.numel();
    constexpr int64_t kVmaxGrain = 65536;
    const int64_t n_vchunks = (n_go + kVmaxGrain - 1) / kVmaxGrain;
    std::vector<double> c_vmax(static_cast<size_t>(std::max<int64_t>(n_vchunks, 1)), 0.0);
    std::vector<uint8_t> c_bad(static_cast<size_t>(std::max<int64_t>(n_vchunks, 1)), 0);
    at::parallel_for(0, n_vchunks, 1, [&](int64_t cb, int64_t ce) {
      for (int64_t c = cb; c < ce; ++c) {
        const int64_t i0 = c * kVmaxGrain;
        const int64_t i1 = std::min<int64_t>(n_go, i0 + kVmaxGrain);
        double lm = 0.0;
        for (int64_t i = i0; i < i1; ++i) {
          const double v = std::abs(static_cast<double>(go_all[i]));
          if (!std::isfinite(v)) {
            c_bad[c] = 1;
            break;
          }
          if (v > lm) lm = v;
        }
        c_vmax[c] = lm;
      }
    });
    double vmax = 0.0;
    bool all_finite = true;
    for (int64_t c = 0; c < n_vchunks; ++c) {
      if (c_bad[c]) {
        all_finite = false;
        break;
      }
      if (c_vmax[c] > vmax) vmax = c_vmax[c];
    }

    if (!all_finite) {
      grad_input = torch::full_like(input_c, std::numeric_limits<scalar_t>::quiet_NaN());
      trivial_input = true;
    } else if (vmax == 0.0 || n_go == 0) {
      grad_input = torch::zeros_like(input_c);
      trivial_input = true;
    } else {
      scale = fixed_point_scale_q62(vmax, n_go * (1LL << nd));
      const int64_t th = std::max<int64_t>(1, std::min<int64_t>(at::get_num_threads(), 8));
      auto i64_opts = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU);
      if (th > 1 && n_acc * th <= 33554432LL) {  // <= 256 MiB via PyTorch CPU caching allocator: zero atomics & zero mmap faults!
        n_workers = th;
        use_worker_priv = true;
        acc_i64_t = torch::zeros({n_workers, n_acc}, i64_opts);
      } else {
        acc_i64_t = torch::zeros({n_acc}, i64_opts);
      }
    }
  }

  if ((!need_grid) && trivial_input) {
    return std::make_tuple(grad_input, grad_grid);
  }

  const scalar_t* __restrict__ inp_ptr = input_c.data_ptr<scalar_t>();
  const scalar_t* __restrict__ grid_ptr = grid_c.data_ptr<scalar_t>();
  const scalar_t* __restrict__ go_ptr = grad_out_c.data_ptr<scalar_t>();
  scalar_t* __restrict__ gg_ptr = need_grid ? grad_grid.data_ptr<scalar_t>() : nullptr;
  int64_t* __restrict__ acc_ptr = (!trivial_input && need_input) ? acc_i64_t.data_ptr<int64_t>() : nullptr;

  auto unnorm_coord = [&](scalar_t g, int64_t size, scalar_t& du_out) -> scalar_t {
    const scalar_t span = static_cast<scalar_t>(size - 1);
    scalar_t u = ((g + static_cast<scalar_t>(1)) * static_cast<scalar_t>(0.5)) * span;
    du_out = static_cast<scalar_t>(0.5 * static_cast<double>(size - 1));
    if (border) {
      if (!(u > static_cast<scalar_t>(0) && u < span)) {
        du_out = static_cast<scalar_t>(0);
      }
      u = std::clamp<scalar_t>(u, static_cast<scalar_t>(0), span);
    }
    return u;
  };

  const int64_t total_pts = B * n_pts;
  const int64_t par_tasks = use_worker_priv ? n_workers : total_pts;
  const int64_t par_grain = use_worker_priv ? 1 : 4096;

  if (nd == 3) {
    at::parallel_for(0, par_tasks, par_grain, [&](int64_t tb, int64_t te) {
      for (int64_t task = tb; task < te; ++task) {
        const int64_t t_start = use_worker_priv ? ((task * total_pts) / n_workers) : tb;
        const int64_t t_end = use_worker_priv ? (((task + 1) * total_pts) / n_workers) : te;
        int64_t* __restrict__ my_acc = (acc_ptr != nullptr && use_worker_priv) ? (acc_ptr + task * n_acc) : acc_ptr;

        for (int64_t tid = t_start; tid < t_end; ++tid) {
          const int64_t b = tid / n_pts;
          const int64_t p = tid - b * n_pts;

          scalar_t dux, duy, duz;
          const scalar_t ux = unnorm_coord(grid_ptr[tid * 3 + 0], W, dux);
          const scalar_t uy = unnorm_coord(grid_ptr[tid * 3 + 1], H, duy);
          const scalar_t uz = unnorm_coord(grid_ptr[tid * 3 + 2], D, duz);

          const scalar_t fx0 = std::floor(ux);
          const scalar_t fy0 = std::floor(uy);
          const scalar_t fz0 = std::floor(uz);
          const int64_t x0 = static_cast<int64_t>(fx0);
          const int64_t y0 = static_cast<int64_t>(fy0);
          const int64_t z0 = static_cast<int64_t>(fz0);
          const scalar_t fx = ux - fx0;
          const scalar_t fy = uy - fy0;
          const scalar_t fz = uz - fz0;

          scalar_t gx = 0, gy = 0, gz = 0;
          for (int c = 0; c < 8; ++c) {
            const int hx = c & 1;
            const int hy = (c >> 1) & 1;
            const int hz = (c >> 2) & 1;
            const int64_t ix = x0 + hx;
            const int64_t iy = y0 + hy;
            const int64_t iz = z0 + hz;
            if (ix < 0 || ix >= W || iy < 0 || iy >= H || iz < 0 || iz >= D) {
              continue;
            }
            const scalar_t wx = hx ? fx : (static_cast<scalar_t>(1) - fx);
            const scalar_t wy = hy ? fy : (static_cast<scalar_t>(1) - fy);
            const scalar_t wz = hz ? fz : (static_cast<scalar_t>(1) - fz);
            const scalar_t sx = hx ? static_cast<scalar_t>(1) : static_cast<scalar_t>(-1);
            const scalar_t sy = hy ? static_cast<scalar_t>(1) : static_cast<scalar_t>(-1);
            const scalar_t sz = hz ? static_cast<scalar_t>(1) : static_cast<scalar_t>(-1);
            const scalar_t w = (wx * wy) * wz;
            const int64_t vox = iz * HW + iy * W + ix;

            scalar_t gv = 0;
            if (use_worker_priv && my_acc != nullptr) {
              for (int64_t ch = 0; ch < C; ++ch) {
                const int64_t bc = b * C + ch;
                const scalar_t go = go_ptr[bc * n_pts + p];
                if (need_grid) {
                  gv += go * inp_ptr[bc * DHW + vox];
                }
                my_acc[bc * DHW + vox] += fast_rint_i64(static_cast<double>(go * w) * scale);
              }
            } else {
              for (int64_t ch = 0; ch < C; ++ch) {
                const int64_t bc = b * C + ch;
                const scalar_t go = go_ptr[bc * n_pts + p];
                if (need_grid) {
                  gv += go * inp_ptr[bc * DHW + vox];
                }
                if (my_acc != nullptr) {
                  const int64_t q = fast_rint_i64(static_cast<double>(go * w) * scale);
                  if (q != 0) {
                    __atomic_fetch_add(&my_acc[bc * DHW + vox], q, __ATOMIC_RELAXED);
                  }
                }
              }
            }
            if (need_grid) {
              const scalar_t dwx = (sx * wy) * wz;
              const scalar_t dwy = (sy * wx) * wz;
              const scalar_t dwz = (sz * wx) * wy;
              gx += gv * dwx;
              gy += gv * dwy;
              gz += gv * dwz;
            }
          }
          if (need_grid) {
            gg_ptr[tid * 3 + 0] = gx * dux;
            gg_ptr[tid * 3 + 1] = gy * duy;
            gg_ptr[tid * 3 + 2] = gz * duz;
          }
        }
        if (!use_worker_priv) {
          break;
        }
      }
    });
  } else {
    at::parallel_for(0, par_tasks, par_grain, [&](int64_t tb, int64_t te) {
      for (int64_t task = tb; task < te; ++task) {
        const int64_t t_start = use_worker_priv ? ((task * total_pts) / n_workers) : tb;
        const int64_t t_end = use_worker_priv ? (((task + 1) * total_pts) / n_workers) : te;
        int64_t* __restrict__ my_acc = (acc_ptr != nullptr && use_worker_priv) ? (acc_ptr + task * n_acc) : acc_ptr;

        for (int64_t tid = t_start; tid < t_end; ++tid) {
          const int64_t b = tid / n_pts;
          const int64_t p = tid - b * n_pts;

          scalar_t dux, duy;
          const scalar_t ux = unnorm_coord(grid_ptr[tid * 2 + 0], W, dux);
          const scalar_t uy = unnorm_coord(grid_ptr[tid * 2 + 1], H, duy);

          const scalar_t fx0 = std::floor(ux);
          const scalar_t fy0 = std::floor(uy);
          const int64_t x0 = static_cast<int64_t>(fx0);
          const int64_t y0 = static_cast<int64_t>(fy0);
          const scalar_t fx = ux - fx0;
          const scalar_t fy = uy - fy0;

          scalar_t gx = 0, gy = 0;
          for (int c = 0; c < 4; ++c) {
            const int hx = c & 1;
            const int hy = (c >> 1) & 1;
            const int64_t ix = x0 + hx;
            const int64_t iy = y0 + hy;
            if (ix < 0 || ix >= W || iy < 0 || iy >= H) {
              continue;
            }
            const scalar_t wx = hx ? fx : (static_cast<scalar_t>(1) - fx);
            const scalar_t wy = hy ? fy : (static_cast<scalar_t>(1) - fy);
            const scalar_t sx = hx ? static_cast<scalar_t>(1) : static_cast<scalar_t>(-1);
            const scalar_t sy = hy ? static_cast<scalar_t>(1) : static_cast<scalar_t>(-1);
            const scalar_t w = wx * wy;
            const int64_t vox = iy * W + ix;

            scalar_t gv = 0;
            for (int64_t ch = 0; ch < C; ++ch) {
              const int64_t bc = b * C + ch;
              const scalar_t go = go_ptr[bc * n_pts + p];
              if (need_grid) {
                gv += go * inp_ptr[bc * HW + vox];
              }
              if (my_acc != nullptr) {
                const int64_t q = fast_rint_i64(static_cast<double>(go * w) * scale);
                if (use_worker_priv) {
                  my_acc[bc * HW + vox] += q;
                } else if (q != 0) {
                  __atomic_fetch_add(&my_acc[bc * HW + vox], q, __ATOMIC_RELAXED);
                }
              }
            }
            if (need_grid) {
              const scalar_t dwx = sx * wy;
              const scalar_t dwy = sy * wx;
              gx += gv * dwx;
              gy += gv * dwy;
            }
          }
          if (need_grid) {
            gg_ptr[tid * 2 + 0] = gx * dux;
            gg_ptr[tid * 2 + 1] = gy * duy;
          }
        }
        if (!use_worker_priv) {
          break;
        }
      }
    });
  }

  if (acc_ptr != nullptr) {
    grad_input = torch::empty_like(input_c);
    scalar_t* __restrict__ gi_ptr = grad_input.data_ptr<scalar_t>();
    const double inv_scale = 1.0 / scale;
    if (use_worker_priv) {
      at::parallel_for(0, n_acc, 32768, [&](int64_t begin, int64_t end) {
        for (int64_t i = begin; i < end; ++i) {
          int64_t s = 0;
          for (int64_t w = 0; w < n_workers; ++w) {
            s += acc_ptr[w * n_acc + i];
          }
          gi_ptr[i] = static_cast<scalar_t>(static_cast<double>(s) * inv_scale);
        }
      });
    } else {
      at::parallel_for(0, n_acc, 32768, [&](int64_t begin, int64_t end) {
        for (int64_t i = begin; i < end; ++i) {
          gi_ptr[i] = static_cast<scalar_t>(static_cast<double>(acc_ptr[i]) * inv_scale);
        }
      });
    }
  }

  return std::make_tuple(grad_input, grad_grid);
}

// O(1)-per-voxel 3-pass sliding prefix-sum box mean in double precision
template <typename scalar_t>
torch::Tensor box_mean_3d_typed(
    const torch::Tensor& x_in,
    int64_t window_size,
    bool count_include_pad) {
  TORCH_CHECK(x_in.dim() == 5, "box_mean_3d_cpu expects 5D (B, C, D, H, W)");
  if (window_size <= 1) {
    return x_in.clone();
  }
  auto x_c = x_in.contiguous();
  const int64_t BC = x_c.size(0) * x_c.size(1);
  const int64_t D = x_c.size(2);
  const int64_t H = x_c.size(3);
  const int64_t W = x_c.size(4);
  if (x_c.numel() == 0) {
    return x_c.clone();
  }

  const int64_t pad = window_size / 2;
  const double inv_k = 1.0 / static_cast<double>(window_size);
  const int64_t HW = H * W;
  const int64_t DHW = D * HW;

  auto make_inv_den = [&](int64_t N) {
    std::vector<double> inv_d(static_cast<size_t>(N));
    for (int64_t i = 0; i < N; ++i) {
      if (count_include_pad) {
        inv_d[i] = inv_k;
      } else {
        const int64_t lo = std::max<int64_t>(0, i - pad);
        const int64_t hi = std::min<int64_t>(N - 1, i + pad);
        inv_d[i] = 1.0 / static_cast<double>(hi - lo + 1);
      }
    }
    return inv_d;
  };
  const auto inv_w = make_inv_den(W);
  const auto inv_h = make_inv_den(H);
  const auto inv_d = make_inv_den(D);

  auto tmp1 = torch::empty_like(x_c);
  auto tmp2 = torch::empty_like(x_c);

  // Pass 1: along W (stride 1) via O(1) prefix sum in thread-local L1 double buffer
  {
    const scalar_t* __restrict__ src = x_c.data_ptr<scalar_t>();
    scalar_t* __restrict__ dst = tmp1.data_ptr<scalar_t>();
    at::parallel_for(0, BC * D * H, 64, [&](int64_t begin, int64_t end) {
      std::vector<double> pref(static_cast<size_t>(W + 1), 0.0);
      for (int64_t line = begin; line < end; ++line) {
        const scalar_t* __restrict__ r_in = src + line * W;
        scalar_t* __restrict__ r_out = dst + line * W;
        double s = 0.0;
        pref[0] = 0.0;
        for (int64_t x = 0; x < W; ++x) {
          s += static_cast<double>(r_in[x]);
          pref[x + 1] = s;
        }
        for (int64_t x = 0; x < W; ++x) {
          const int64_t lo = std::max<int64_t>(0, x - pad);
          const int64_t hi = std::min<int64_t>(W - 1, x + pad);
          r_out[x] = static_cast<scalar_t>((pref[hi + 1] - pref[lo]) * inv_w[x]);
        }
      }
    });
  }

  // Pass 2: along H (stride W), processing 32 W-columns at a time in L1
  {
    const scalar_t* __restrict__ src = tmp1.data_ptr<scalar_t>();
    scalar_t* __restrict__ dst = tmp2.data_ptr<scalar_t>();
    constexpr int64_t kCol = 32;
    const int64_t num_wt = (W + kCol - 1) / kCol;
    at::parallel_for(0, BC * D * num_wt, 4, [&](int64_t begin, int64_t end) {
      std::vector<double> pref(static_cast<size_t>((H + 1) * kCol), 0.0);
      for (int64_t task = begin; task < end; ++task) {
        const int64_t bcd = task / num_wt;
        const int64_t wt = task - bcd * num_wt;
        const int64_t x0 = wt * kCol;
        const int64_t xw = std::min<int64_t>(kCol, W - x0);
        const scalar_t* __restrict__ sl_in = src + bcd * HW + x0;
        scalar_t* __restrict__ sl_out = dst + bcd * HW + x0;

        std::fill(pref.begin(), pref.begin() + xw, 0.0);
        for (int64_t y = 0; y < H; ++y) {
          const scalar_t* __restrict__ row = sl_in + y * W;
          const double* __restrict__ p_prev = pref.data() + y * kCol;
          double* __restrict__ p_cur = pref.data() + (y + 1) * kCol;
          for (int64_t dx = 0; dx < xw; ++dx) {
            p_cur[dx] = p_prev[dx] + static_cast<double>(row[dx]);
          }
        }
        for (int64_t y = 0; y < H; ++y) {
          const int64_t lo = std::max<int64_t>(0, y - pad);
          const int64_t hi = std::min<int64_t>(H - 1, y + pad);
          const double inv = inv_h[y];
          const double* __restrict__ p_hi = pref.data() + (hi + 1) * kCol;
          const double* __restrict__ p_lo = pref.data() + lo * kCol;
          scalar_t* __restrict__ row_o = sl_out + y * W;
          for (int64_t dx = 0; dx < xw; ++dx) {
            row_o[dx] = static_cast<scalar_t>((p_hi[dx] - p_lo[dx]) * inv);
          }
        }
      }
    });
  }

  // Pass 3: along D (stride HW), reusing tmp1 as output, processing 32 columns of HW at a time in L1
  {
    const scalar_t* __restrict__ src = tmp2.data_ptr<scalar_t>();
    scalar_t* __restrict__ dst = tmp1.data_ptr<scalar_t>();
    constexpr int64_t kCol = 32;
    const int64_t num_hwt = (HW + kCol - 1) / kCol;
    at::parallel_for(0, BC * num_hwt, 4, [&](int64_t begin, int64_t end) {
      std::vector<double> pref(static_cast<size_t>((D + 1) * kCol), 0.0);
      for (int64_t task = begin; task < end; ++task) {
        const int64_t bc = task / num_hwt;
        const int64_t ht = task - bc * num_hwt;
        const int64_t c0 = ht * kCol;
        const int64_t cw = std::min<int64_t>(kCol, HW - c0);
        const scalar_t* __restrict__ v_in = src + bc * DHW + c0;
        scalar_t* __restrict__ v_out = dst + bc * DHW + c0;

        std::fill(pref.begin(), pref.begin() + cw, 0.0);
        for (int64_t z = 0; z < D; ++z) {
          const scalar_t* __restrict__ row = v_in + z * HW;
          const double* __restrict__ p_prev = pref.data() + z * kCol;
          double* __restrict__ p_cur = pref.data() + (z + 1) * kCol;
          for (int64_t dc = 0; dc < cw; ++dc) {
            p_cur[dc] = p_prev[dc] + static_cast<double>(row[dc]);
          }
        }
        for (int64_t z = 0; z < D; ++z) {
          const int64_t lo = std::max<int64_t>(0, z - pad);
          const int64_t hi = std::min<int64_t>(D - 1, z + pad);
          const double inv = inv_d[z];
          const double* __restrict__ p_hi = pref.data() + (hi + 1) * kCol;
          const double* __restrict__ p_lo = pref.data() + lo * kCol;
          scalar_t* __restrict__ row_o = v_out + z * HW;
          for (int64_t dc = 0; dc < cw; ++dc) {
            row_o[dc] = static_cast<scalar_t>((p_hi[dc] - p_lo[dc]) * inv);
          }
        }
      }
    });
  }
  return tmp1;
}

inline void eval_4tap_bspline_1d(
    double v_raw,
    int num_bins,
    double min_val,
    double max_val,
    double pad,
    double scale,
    int b_out[4],
    double w_out[4],
    double* dw_out) {
  const bool fin = std::isfinite(v_raw);
  const double v_clean = fin ? std::clamp(v_raw, min_val, max_val) : std::clamp(0.0, min_val, max_val);
  const double u = pad + (v_clean - min_val) * scale;
  const double u_fl = std::floor(u);
  const int k0 = static_cast<int>(u_fl);
  const double d = u - u_fl;
  const double d2 = d * d;
  const double d3 = d2 * d;
  const double omd = 1.0 - d;

  b_out[0] = std::clamp(k0 - 1, 0, num_bins - 1);
  b_out[1] = std::clamp(k0, 0, num_bins - 1);
  b_out[2] = std::clamp(k0 + 1, 0, num_bins - 1);
  b_out[3] = std::clamp(k0 + 2, 0, num_bins - 1);

  if (fin) {
    w_out[0] = (1.0 / 6.0) * (omd * omd * omd);
    w_out[1] = (2.0 / 3.0) - d2 + 0.5 * d3;
    w_out[2] = (1.0 / 6.0) + 0.5 * (d + d2 - d3);
    w_out[3] = (1.0 / 6.0) * d3;
  } else {
    w_out[0] = w_out[1] = w_out[2] = w_out[3] = 0.0;
  }

  if (dw_out != nullptr) {
    const bool in_range = fin && (v_raw >= min_val) && (v_raw <= max_val);
    if (in_range) {
      dw_out[0] = (-0.5 * (omd * omd)) * scale;
      dw_out[1] = (-2.0 * d + 1.5 * d2) * scale;
      dw_out[2] = (0.5 + d - 1.5 * d2) * scale;
      dw_out[3] = (0.5 * d2) * scale;
    } else {
      dw_out[0] = dw_out[1] = dw_out[2] = dw_out[3] = 0.0;
    }
  }
}

template <typename scalar_t>
inline void sample_trilinear_border_3d(
    const scalar_t* __restrict__ u_grid,
    int64_t Z,
    int64_t Y,
    int64_t X,
    scalar_t nx,
    scalar_t ny,
    scalar_t nz,
    scalar_t out_u[3]) {
  const scalar_t ux = std::clamp<scalar_t>(
      (nx + static_cast<scalar_t>(1)) * static_cast<scalar_t>(0.5) * static_cast<scalar_t>(X - 1),
      static_cast<scalar_t>(0),
      static_cast<scalar_t>(std::max<int64_t>(X - 1, 0)));
  const scalar_t uy = std::clamp<scalar_t>(
      (ny + static_cast<scalar_t>(1)) * static_cast<scalar_t>(0.5) * static_cast<scalar_t>(Y - 1),
      static_cast<scalar_t>(0),
      static_cast<scalar_t>(std::max<int64_t>(Y - 1, 0)));
  const scalar_t uz = std::clamp<scalar_t>(
      (nz + static_cast<scalar_t>(1)) * static_cast<scalar_t>(0.5) * static_cast<scalar_t>(Z - 1),
      static_cast<scalar_t>(0),
      static_cast<scalar_t>(std::max<int64_t>(Z - 1, 0)));

  const int64_t ix0 = std::clamp<int64_t>(static_cast<int64_t>(std::floor(ux)), 0, std::max<int64_t>(X - 2, 0));
  const int64_t iy0 = std::clamp<int64_t>(static_cast<int64_t>(std::floor(uy)), 0, std::max<int64_t>(Y - 2, 0));
  const int64_t iz0 = std::clamp<int64_t>(static_cast<int64_t>(std::floor(uz)), 0, std::max<int64_t>(Z - 2, 0));
  const int64_t ix1 = std::min<int64_t>(ix0 + 1, std::max<int64_t>(X - 1, 0));
  const int64_t iy1 = std::min<int64_t>(iy0 + 1, std::max<int64_t>(Y - 1, 0));
  const int64_t iz1 = std::min<int64_t>(iz0 + 1, std::max<int64_t>(Z - 1, 0));

  const scalar_t tx = ux - static_cast<scalar_t>(ix0);
  const scalar_t ty = uy - static_cast<scalar_t>(iy0);
  const scalar_t tz = uz - static_cast<scalar_t>(iz0);
  const scalar_t omx = static_cast<scalar_t>(1) - tx;
  const scalar_t omy = static_cast<scalar_t>(1) - ty;
  const scalar_t omz = static_cast<scalar_t>(1) - tz;

  const int64_t sy = X * 3;
  const int64_t sz = Y * sy;
  const scalar_t* p000 = u_grid + iz0 * sz + iy0 * sy + ix0 * 3;
  const scalar_t* p001 = u_grid + iz0 * sz + iy0 * sy + ix1 * 3;
  const scalar_t* p010 = u_grid + iz0 * sz + iy1 * sy + ix0 * 3;
  const scalar_t* p011 = u_grid + iz0 * sz + iy1 * sy + ix1 * 3;
  const scalar_t* p100 = u_grid + iz1 * sz + iy0 * sy + ix0 * 3;
  const scalar_t* p101 = u_grid + iz1 * sz + iy0 * sy + ix1 * 3;
  const scalar_t* p110 = u_grid + iz1 * sz + iy1 * sy + ix0 * 3;
  const scalar_t* p111 = u_grid + iz1 * sz + iy1 * sy + ix1 * 3;

  for (int c = 0; c < 3; ++c) {
    const scalar_t c00 = p000[c] * omx + p001[c] * tx;
    const scalar_t c01 = p010[c] * omx + p011[c] * tx;
    const scalar_t c10 = p100[c] * omx + p101[c] * tx;
    const scalar_t c11 = p110[c] * omx + p111[c] * tx;
    const scalar_t c0 = c00 * omy + c01 * ty;
    const scalar_t c1 = c10 * omy + c11 * ty;
    out_u[c] = c0 * omz + c1 * tz;
  }
}

template <typename scalar_t>
inline void trilinear_val_and_jac_3d(
    const scalar_t* __restrict__ u_grid,
    int64_t Z,
    int64_t Y,
    int64_t X,
    scalar_t vz,
    scalar_t vy,
    scalar_t vx,
    const scalar_t R_mat[9],
    scalar_t out_u[3],
    scalar_t* out_grad_u /* 3x3 row-major or nullptr */) {
  const scalar_t in_z = (vz >= static_cast<scalar_t>(0) && vz <= static_cast<scalar_t>(Z - 1))
      ? static_cast<scalar_t>(1) : static_cast<scalar_t>(0);
  const scalar_t in_y = (vy >= static_cast<scalar_t>(0) && vy <= static_cast<scalar_t>(Y - 1))
      ? static_cast<scalar_t>(1) : static_cast<scalar_t>(0);
  const scalar_t in_x = (vx >= static_cast<scalar_t>(0) && vx <= static_cast<scalar_t>(X - 1))
      ? static_cast<scalar_t>(1) : static_cast<scalar_t>(0);

  const scalar_t vz_c = std::clamp<scalar_t>(vz, 0, static_cast<scalar_t>(std::max<int64_t>(Z - 1, 0)));
  const scalar_t vy_c = std::clamp<scalar_t>(vy, 0, static_cast<scalar_t>(std::max<int64_t>(Y - 1, 0)));
  const scalar_t vx_c = std::clamp<scalar_t>(vx, 0, static_cast<scalar_t>(std::max<int64_t>(X - 1, 0)));

  const int64_t iz0 = std::clamp<int64_t>(static_cast<int64_t>(std::floor(vz_c)), 0, std::max<int64_t>(Z - 2, 0));
  const int64_t iy0 = std::clamp<int64_t>(static_cast<int64_t>(std::floor(vy_c)), 0, std::max<int64_t>(Y - 2, 0));
  const int64_t ix0 = std::clamp<int64_t>(static_cast<int64_t>(std::floor(vx_c)), 0, std::max<int64_t>(X - 2, 0));
  const int64_t iz1 = std::min<int64_t>(iz0 + 1, std::max<int64_t>(Z - 1, 0));
  const int64_t iy1 = std::min<int64_t>(iy0 + 1, std::max<int64_t>(Y - 1, 0));
  const int64_t ix1 = std::min<int64_t>(ix0 + 1, std::max<int64_t>(X - 1, 0));

  const scalar_t tz = vz_c - static_cast<scalar_t>(iz0);
  const scalar_t ty = vy_c - static_cast<scalar_t>(iy0);
  const scalar_t tx = vx_c - static_cast<scalar_t>(ix0);
  const scalar_t omz = static_cast<scalar_t>(1) - tz;
  const scalar_t omy = static_cast<scalar_t>(1) - ty;
  const scalar_t omx = static_cast<scalar_t>(1) - tx;

  const int64_t sy = X * 3;
  const int64_t sz = Y * sy;
  const scalar_t* p000 = u_grid + iz0 * sz + iy0 * sy + ix0 * 3;
  const scalar_t* p001 = u_grid + iz0 * sz + iy0 * sy + ix1 * 3;
  const scalar_t* p010 = u_grid + iz0 * sz + iy1 * sy + ix0 * 3;
  const scalar_t* p011 = u_grid + iz0 * sz + iy1 * sy + ix1 * 3;
  const scalar_t* p100 = u_grid + iz1 * sz + iy0 * sy + ix0 * 3;
  const scalar_t* p101 = u_grid + iz1 * sz + iy0 * sy + ix1 * 3;
  const scalar_t* p110 = u_grid + iz1 * sz + iy1 * sy + ix0 * 3;
  const scalar_t* p111 = u_grid + iz1 * sz + iy1 * sy + ix1 * 3;

  scalar_t du_dvox[3][3];
  for (int c = 0; c < 3; ++c) {
    const scalar_t c00 = p000[c] * omx + p001[c] * tx;
    const scalar_t c01 = p010[c] * omx + p011[c] * tx;
    const scalar_t c10 = p100[c] * omx + p101[c] * tx;
    const scalar_t c11 = p110[c] * omx + p111[c] * tx;
    const scalar_t c0 = c00 * omy + c01 * ty;
    const scalar_t c1 = c10 * omy + c11 * ty;
    out_u[c] = c0 * omz + c1 * tz;

    if (out_grad_u != nullptr) {
      du_dvox[c][0] = (c1 - c0) * in_z;
      du_dvox[c][1] = ((c01 - c00) * omz + (c11 - c10) * tz) * in_y;
      du_dvox[c][2] = (
          ((p001[c] - p000[c]) * omy + (p011[c] - p010[c]) * ty) * omz +
          ((p101[c] - p100[c]) * omy + (p111[c] - p110[c]) * ty) * tz) * in_x;
    }
  }

  if (out_grad_u != nullptr) {
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        out_grad_u[i * 3 + j] =
            du_dvox[i][0] * R_mat[0 * 3 + j] +
            du_dvox[i][1] * R_mat[1 * 3 + j] +
            du_dvox[i][2] * R_mat[2 * 3 + j];
      }
    }
  }
}

template <typename scalar_t>
inline void solve_spd_lm_3x3(
    const scalar_t JTJ[3][3],
    const scalar_t rhs[3],
    scalar_t lam,
    scalar_t dv_out[3]) {
  const double d0 = static_cast<double>(JTJ[0][0]);
  const double d1 = static_cast<double>(JTJ[1][1]);
  const double d2 = static_cast<double>(JTJ[2][2]);
  const double diag_scale = std::max({1.0, d0, d1, d2});
  const double mu = std::max(static_cast<double>(lam) * diag_scale, 1e-6);

  const double s0 = std::sqrt(std::max(d0 + mu, 1e-12));
  const double s1 = std::sqrt(std::max(d1 + mu, 1e-12));
  const double s2 = std::sqrt(std::max(d2 + mu, 1e-12));

  const double h10 = static_cast<double>(JTJ[1][0]) / (s1 * s0);
  const double h20 = static_cast<double>(JTJ[2][0]) / (s2 * s0);
  const double h21 = static_cast<double>(JTJ[2][1]) / (s2 * s1);
  const double b0 = static_cast<double>(rhs[0]) / s0;
  const double b1 = static_cast<double>(rhs[1]) / s1;
  const double b2 = static_cast<double>(rhs[2]) / s2;

  const double l11 = std::sqrt(std::max(1.0 - h10 * h10, 1e-7));
  const double l21 = (h21 - h20 * h10) / l11;
  const double l22 = std::sqrt(std::max(1.0 - h20 * h20 - l21 * l21, 1e-7));

  const double y0 = b0;
  const double y1 = (b1 - h10 * y0) / l11;
  const double y2 = (b2 - h20 * y0 - l21 * y1) / l22;

  const double z2 = y2 / l22;
  const double z1 = (y1 - l21 * z2) / l11;
  const double z0 = y0 - h10 * z1 - h20 * z2;

  dv_out[0] = static_cast<scalar_t>(z0 / s0);
  dv_out[1] = static_cast<scalar_t>(z1 / s1);
  dv_out[2] = static_cast<scalar_t>(z2 / s2);
}

}  // namespace

torch::Tensor separable_gaussian_3d_fwd_cpu(
    const torch::Tensor& grid,
    const c10::optional<torch::Tensor>& kz,
    const c10::optional<torch::Tensor>& ky,
    const c10::optional<torch::Tensor>& kx,
    bool channels_last,
    int64_t mode_code) {
  torch::Tensor out;
  AT_DISPATCH_FLOATING_TYPES(grid.scalar_type(), "separable_gaussian_3d_fwd_cpu", [&]() {
    out = run_separable_gaussian_3d_cpu<scalar_t>(grid, kz, ky, kx, channels_last, mode_code, false);
  });
  return out;
}

torch::Tensor separable_gaussian_3d_bwd_cpu(
    const torch::Tensor& grad_out,
    const c10::optional<torch::Tensor>& kz,
    const c10::optional<torch::Tensor>& ky,
    const c10::optional<torch::Tensor>& kx,
    bool channels_last,
    int64_t mode_code) {
  torch::Tensor out;
  AT_DISPATCH_FLOATING_TYPES(grad_out.scalar_type(), "separable_gaussian_3d_bwd_cpu", [&]() {
    out = run_separable_gaussian_3d_cpu<scalar_t>(grad_out, kz, ky, kx, channels_last, mode_code, true);
  });
  return out;
}

std::tuple<torch::Tensor, torch::Tensor> deterministic_grid_sample_bwd_cpu(
    const torch::Tensor& grad_out,
    const torch::Tensor& input,
    const torch::Tensor& grid,
    int64_t padding_mode,
    bool need_input,
    bool need_grid) {
  auto go_c = grad_out.contiguous();
  auto in_c = input.contiguous();
  auto gr_c = grid.to(in_c.scalar_type()).contiguous();
  std::tuple<torch::Tensor, torch::Tensor> res;
  AT_DISPATCH_FLOATING_TYPES(in_c.scalar_type(), "deterministic_grid_sample_bwd_cpu", [&]() {
    res = grid_sample_bwd_cpu_typed<scalar_t>(
        go_c.to(in_c.scalar_type()).contiguous(), in_c, gr_c, padding_mode, need_input, need_grid);
  });
  auto [gi, gg] = res;
  if (need_input && gi.defined() && gi.scalar_type() != grad_out.scalar_type()) {
    gi = gi.to(grad_out.scalar_type());
  }
  if (need_grid && gg.defined() && gg.scalar_type() != grid.scalar_type()) {
    gg = gg.to(grid.scalar_type());
  }
  return std::make_tuple(gi, gg);
}

torch::Tensor box_mean_3d_cpu(
    const torch::Tensor& x,
    int64_t window_size,
    bool count_include_pad) {
  torch::Tensor out;
  AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "box_mean_3d_cpu", [&]() {
    out = box_mean_3d_typed<scalar_t>(x, window_size, count_include_pad);
  });
  return out;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
lncc_3d_moments_cpu(
    const torch::Tensor& I,
    const torch::Tensor& J,
    int64_t window_size) {
  TORCH_CHECK(I.dim() == 5 && J.sizes() == I.sizes(), "lncc_3d_moments_cpu expects matching 5D tensors");
  const int64_t C = I.size(1);
  auto ij_mean = box_mean_3d_cpu(torch::cat({I, J}, 1), window_size, false);
  auto F_c = I - ij_mean.slice(1, 0, C);
  auto M_c = J - ij_mean.slice(1, C, 2 * C);
  auto sec = box_mean_3d_cpu(torch::cat({F_c.square(), M_c.square(), F_c * M_c}, 1), window_size, false);
  auto I_var = torch::clamp_min(sec.slice(1, 0, C), 0.0);
  auto J_var = torch::clamp_min(sec.slice(1, C, 2 * C), 0.0);
  auto IJ_cov = sec.slice(1, 2 * C, 3 * C).clone();
  return std::make_tuple(F_c, M_c, I_var, J_var, IJ_cov);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> mattes_mi_parzen_fwd_cpu(
    const torch::Tensor& x,
    const torch::Tensor& y,
    const c10::optional<torch::Tensor>& fixed_weights,
    int64_t num_bins,
    double min_val,
    double max_val,
    double pad,
    int64_t chunk_size) {
  const int64_t N = x.numel();
  const int nb = static_cast<int>(num_bins);
  const double scale = (static_cast<double>(nb - 1) - 2.0 * pad) / (max_val - min_val);
  const auto work_dtype = (x.scalar_type() == torch::kFloat64) ? torch::kFloat64 : torch::kFloat32;

  auto x_f64 = x.reshape({-1}).to(torch::kFloat64).cpu().contiguous();
  const double* __restrict__ xp = x_f64.data_ptr<double>();

  const bool has_fw = fixed_weights.has_value() && fixed_weights->defined();
  torch::Tensor y_f64, fw_f64;
  const double* __restrict__ yp = nullptr;
  const double* __restrict__ fwp = nullptr;
  if (has_fw) {
    fw_f64 = fixed_weights->to(torch::kFloat64).cpu().contiguous();
    TORCH_CHECK(fw_f64.size(0) == N && fw_f64.size(1) == num_bins, "fixed_weights shape mismatch");
    fwp = fw_f64.data_ptr<double>();
  } else {
    y_f64 = y.reshape({-1}).to(torch::kFloat64).cpu().contiguous();
    TORCH_CHECK(y_f64.numel() == N, "x and y numel mismatch");
    yp = y_f64.data_ptr<double>();
  }

  const int64_t csz = std::max<int64_t>(1024, chunk_size);
  const int64_t num_chunks = std::max<int64_t>(1, (N + csz - 1) / csz);
  const int64_t nb2 = num_bins * num_bins;
  std::vector<double> chunk_h(static_cast<size_t>(num_chunks * nb2), 0.0);

  at::parallel_for(0, num_chunks, 1, [&](int64_t cb, int64_t ce) {
    for (int64_t c = cb; c < ce; ++c) {
      const int64_t s0 = c * csz;
      const int64_t s1 = std::min<int64_t>(N, s0 + csz);
      double* __restrict__ Hc = chunk_h.data() + c * nb2;
      int bx[4], by[4];
      double wx[4], wy[4];

      if (!has_fw) {
        for (int64_t i = s0; i < s1; ++i) {
          eval_4tap_bspline_1d(xp[i], nb, min_val, max_val, pad, scale, bx, wx, nullptr);
          eval_4tap_bspline_1d(yp[i], nb, min_val, max_val, pad, scale, by, wy, nullptr);
          for (int a = 0; a < 4; ++a) {
            const double wxa = wx[a];
            double* __restrict__ h_row = Hc + bx[a] * nb;
            for (int b = 0; b < 4; ++b) {
              h_row[by[b]] += wxa * wy[b];
            }
          }
        }
      } else {
        for (int64_t i = s0; i < s1; ++i) {
          eval_4tap_bspline_1d(xp[i], nb, min_val, max_val, pad, scale, bx, wx, nullptr);
          const double* __restrict__ fw_row = fwp + i * nb;
          for (int a = 0; a < 4; ++a) {
            const double wxa = wx[a];
            double* __restrict__ h_row = Hc + bx[a] * nb;
            for (int b = 0; b < nb; ++b) {
              h_row[b] += wxa * fw_row[b];
            }
          }
        }
      }
    }
  });

  auto H = torch::zeros({num_bins, num_bins}, torch::TensorOptions().dtype(work_dtype).device(torch::kCPU));
  if (work_dtype == torch::kFloat64) {
    double* __restrict__ hp = H.data_ptr<double>();
    for (int64_t c = 0; c < num_chunks; ++c) {
      const double* __restrict__ hc = chunk_h.data() + c * nb2;
      for (int64_t k = 0; k < nb2; ++k) {
        hp[k] += hc[k];
      }
    }
  } else {
    float* __restrict__ hp = H.data_ptr<float>();
    for (int64_t k = 0; k < nb2; ++k) {
      double acc = 0.0;
      for (int64_t c = 0; c < num_chunks; ++c) {
        acc += chunk_h[c * nb2 + k];
      }
      hp[k] = static_cast<float>(acc);
    }
  }

  auto total_sum = H.sum() + 1e-12;
  auto pxy = H / total_sum;
  auto px = pxy.sum(1, true);
  auto py = pxy.sum(0, true);
  auto ratio = pxy / (px * py + 1e-12);
  auto loss = -torch::sum(pxy * torch::log(torch::clamp_min(ratio, 1e-12)));
  if (x.scalar_type() != torch::kFloat16 && x.scalar_type() != torch::kBFloat16) {
    loss = loss.to(x.scalar_type());
  }
  return std::make_tuple(loss, ratio, total_sum);
}

std::tuple<torch::Tensor, torch::Tensor> mattes_mi_parzen_bwd_cpu(
    const torch::Tensor& grad_out,
    const torch::Tensor& x,
    const torch::Tensor& y,
    const c10::optional<torch::Tensor>& fixed_weights,
    const torch::Tensor& ratio,
    const torch::Tensor& total_sum,
    int64_t num_bins,
    double min_val,
    double max_val,
    double pad,
    bool need_x,
    bool need_y) {
  const int64_t N = x.numel();
  const int nb = static_cast<int>(num_bins);
  const double scale = (static_cast<double>(nb - 1) - 2.0 * pad) / (max_val - min_val);
  const auto work_dtype = (x.scalar_type() == torch::kFloat64) ? torch::kFloat64 : torch::kFloat32;

  auto M_t = (-(1.0 + torch::log(torch::clamp_min(ratio, 1e-12))) / total_sum) * grad_out.to(work_dtype);
  auto M_f64 = M_t.to(torch::kFloat64).cpu().contiguous();
  const double* __restrict__ Mp = M_f64.data_ptr<double>();

  auto x_f64 = x.reshape({-1}).to(torch::kFloat64).cpu().contiguous();
  const double* __restrict__ xp = x_f64.data_ptr<double>();

  const bool has_fw = fixed_weights.has_value() && fixed_weights->defined();
  torch::Tensor y_f64, fw_f64;
  const double* __restrict__ yp = nullptr;
  const double* __restrict__ fwp = nullptr;
  if (has_fw) {
    fw_f64 = fixed_weights->to(torch::kFloat64).cpu().contiguous();
    fwp = fw_f64.data_ptr<double>();
  } else {
    y_f64 = y.reshape({-1}).to(torch::kFloat64).cpu().contiguous();
    yp = y_f64.data_ptr<double>();
  }

  torch::Tensor gx_f64 = need_x ? torch::empty({N}, torch::kFloat64) : torch::Tensor();
  torch::Tensor gy_f64 = need_y ? torch::empty({N}, torch::kFloat64) : torch::Tensor();
  double* __restrict__ gxp = need_x ? gx_f64.data_ptr<double>() : nullptr;
  double* __restrict__ gyp = need_y ? gy_f64.data_ptr<double>() : nullptr;

  at::parallel_for(0, N, 8192, [&](int64_t begin, int64_t end) {
    int bx[4], by[4];
    double wx[4], dwx[4], wy[4], dwy[4];
    for (int64_t i = begin; i < end; ++i) {
      eval_4tap_bspline_1d(xp[i], nb, min_val, max_val, pad, scale, bx, wx, need_x ? dwx : nullptr);
      if (!has_fw) {
        eval_4tap_bspline_1d(yp[i], nb, min_val, max_val, pad, scale, by, wy, need_y ? dwy : nullptr);
        if (need_x) {
          double acc_x = 0.0;
          for (int a = 0; a < 4; ++a) {
            const double* __restrict__ m_row = Mp + bx[a] * nb;
            double wy_m = 0.0;
            for (int b = 0; b < 4; ++b) {
              wy_m += wy[b] * m_row[by[b]];
            }
            acc_x += dwx[a] * wy_m;
          }
          gxp[i] = acc_x;
        }
        if (need_y) {
          double acc_y = 0.0;
          for (int b = 0; b < 4; ++b) {
            const int col = by[b];
            double wx_m = 0.0;
            for (int a = 0; a < 4; ++a) {
              wx_m += wx[a] * Mp[bx[a] * nb + col];
            }
            acc_y += dwy[b] * wx_m;
          }
          gyp[i] = acc_y;
        }
      } else {
        const double* __restrict__ fw_row = fwp + i * nb;
        if (need_x) {
          double acc_x = 0.0;
          for (int a = 0; a < 4; ++a) {
            const double* __restrict__ m_row = Mp + bx[a] * nb;
            double wy_m = 0.0;
            for (int b = 0; b < nb; ++b) {
              wy_m += fw_row[b] * m_row[b];
            }
            acc_x += dwx[a] * wy_m;
          }
          gxp[i] = acc_x;
        }
      }
    }
  });

  torch::Tensor grad_x = need_x ? gx_f64.to(x.scalar_type()) : torch::Tensor();
  torch::Tensor grad_y = need_y ? gy_f64.to(y.scalar_type()) : torch::Tensor();
  return std::make_tuple(grad_x, grad_y);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> batched_mattes_mi_parzen_fwd_cpu(
    const torch::Tensor& x_batch,
    const torch::Tensor& fixed_weights,
    int64_t num_bins,
    double min_val,
    double max_val,
    double pad,
    int64_t chunk_size) {
  TORCH_CHECK(x_batch.dim() == 2 && fixed_weights.dim() == 2, "batched_mattes_mi_parzen_fwd_cpu expects 2D tensors");
  const int64_t M_sz = x_batch.size(0);
  const int64_t N = x_batch.size(1);
  const int nb = static_cast<int>(num_bins);
  const double scale = (static_cast<double>(nb - 1) - 2.0 * pad) / (max_val - min_val);
  const auto work_dtype = (x_batch.scalar_type() == torch::kFloat64) ? torch::kFloat64 : torch::kFloat32;

  auto xb_f64 = x_batch.to(torch::kFloat64).cpu().contiguous();
  auto fw_f64 = fixed_weights.to(torch::kFloat64).cpu().contiguous();
  const double* __restrict__ xp = xb_f64.data_ptr<double>();
  const double* __restrict__ fwp = fw_f64.data_ptr<double>();

  // Pre-extract <= 4 non-zero taps per fixed sample once so inner loop is 4x4=16 FMAs instead of 4*nb!
  std::vector<int> fy_idx(static_cast<size_t>(N * 4), 0);
  std::vector<double> fy_w(static_cast<size_t>(N * 4), 0.0);
  std::vector<int> fy_cnt(static_cast<size_t>(N), 0);
  bool all_sparse4 = true;
  for (int64_t i = 0; i < N; ++i) {
    const double* row = fwp + i * nb;
    int cnt = 0;
    for (int b = 0; b < nb; ++b) {
      if (row[b] != 0.0) {
        if (cnt < 4) {
          fy_idx[i * 4 + cnt] = b;
          fy_w[i * 4 + cnt] = row[b];
        }
        ++cnt;
      }
    }
    if (cnt > 4) {
      all_sparse4 = false;
      break;
    }
    fy_cnt[i] = cnt;
  }

  auto H = torch::zeros({M_sz, num_bins, num_bins}, torch::TensorOptions().dtype(work_dtype).device(torch::kCPU));
  const int64_t nb2 = num_bins * num_bins;

  // Parallelize over M_sz frames (each frame visits 0..N-1 in exact deterministic chunk order)
  (void)chunk_size;
  at::parallel_for(0, M_sz, 1, [&](int64_t mb, int64_t me) {
    std::vector<double> h_loc(static_cast<size_t>(nb2));
    int bx[4];
    double wx[4];
    for (int64_t m = mb; m < me; ++m) {
      std::fill(h_loc.begin(), h_loc.end(), 0.0);
      const double* __restrict__ xm = xp + m * N;
      if (all_sparse4) {
        for (int64_t i = 0; i < N; ++i) {
          eval_4tap_bspline_1d(xm[i], nb, min_val, max_val, pad, scale, bx, wx, nullptr);
          const int cnt = fy_cnt[i];
          const int* __restrict__ bi = fy_idx.data() + i * 4;
          const double* __restrict__ bw = fy_w.data() + i * 4;
          for (int a = 0; a < 4; ++a) {
            double* __restrict__ hr = h_loc.data() + bx[a] * nb;
            const double wxa = wx[a];
            for (int b = 0; b < cnt; ++b) {
              hr[bi[b]] += wxa * bw[b];
            }
          }
        }
      } else {
        for (int64_t i = 0; i < N; ++i) {
          eval_4tap_bspline_1d(xm[i], nb, min_val, max_val, pad, scale, bx, wx, nullptr);
          const double* __restrict__ fw_row = fwp + i * nb;
          for (int a = 0; a < 4; ++a) {
            double* __restrict__ hr = h_loc.data() + bx[a] * nb;
            const double wxa = wx[a];
            for (int b = 0; b < nb; ++b) {
              hr[b] += wxa * fw_row[b];
            }
          }
        }
      }
      if (work_dtype == torch::kFloat64) {
        double* dst = H.data_ptr<double>() + m * nb2;
        std::copy(h_loc.begin(), h_loc.end(), dst);
      } else {
        float* dst = H.data_ptr<float>() + m * nb2;
        for (int64_t k = 0; k < nb2; ++k) {
          dst[k] = static_cast<float>(h_loc[k]);
        }
      }
    }
  });

  auto total_sum = H.sum(at::IntArrayRef({1, 2}), true) + 1e-12;
  auto pxy = H / total_sum;
  auto px = pxy.sum(2, true);
  auto py = pxy.sum(1, true);
  auto ratio = pxy / (px * py + 1e-12);
  auto losses = -torch::sum(pxy * torch::log(torch::clamp_min(ratio, 1e-12)), at::IntArrayRef({1, 2}));
  if (x_batch.scalar_type() != torch::kFloat16 && x_batch.scalar_type() != torch::kBFloat16) {
    losses = losses.to(x_batch.scalar_type());
  }
  return std::make_tuple(losses, ratio, total_sum);
}

torch::Tensor batched_mattes_mi_parzen_bwd_cpu(
    const torch::Tensor& grad_out,
    const torch::Tensor& x_batch,
    const torch::Tensor& fixed_weights,
    const torch::Tensor& ratio,
    const torch::Tensor& total_sum,
    int64_t num_bins,
    double min_val,
    double max_val,
    double pad) {
  const int64_t M_sz = x_batch.size(0);
  const int64_t N = x_batch.size(1);
  const int nb = static_cast<int>(num_bins);
  const double scale = (static_cast<double>(nb - 1) - 2.0 * pad) / (max_val - min_val);
  const auto work_dtype = (x_batch.scalar_type() == torch::kFloat64) ? torch::kFloat64 : torch::kFloat32;

  auto M_mat = (-(1.0 + torch::log(torch::clamp_min(ratio, 1e-12))) / total_sum) *
               grad_out.to(work_dtype).view({M_sz, 1, 1});
  auto M_f64 = M_mat.to(torch::kFloat64).cpu().contiguous();
  auto xb_f64 = x_batch.to(torch::kFloat64).cpu().contiguous();
  auto fw_f64 = fixed_weights.to(torch::kFloat64).cpu().contiguous();

  const double* __restrict__ Mp = M_f64.data_ptr<double>();
  const double* __restrict__ xp = xb_f64.data_ptr<double>();
  const double* __restrict__ fwp = fw_f64.data_ptr<double>();

  auto gx_f64 = torch::empty({M_sz, N}, torch::kFloat64);
  double* __restrict__ gxp = gx_f64.data_ptr<double>();
  const int64_t nb2 = num_bins * num_bins;

  at::parallel_for(0, M_sz * N, 8192, [&](int64_t begin, int64_t end) {
    int bx[4];
    double wx[4], dwx[4];
    for (int64_t idx = begin; idx < end; ++idx) {
      const int64_t m = idx / N;
      const int64_t i = idx - m * N;
      eval_4tap_bspline_1d(xp[idx], nb, min_val, max_val, pad, scale, bx, wx, dwx);
      const double* __restrict__ fw_row = fwp + i * nb;
      const double* __restrict__ Mm = Mp + m * nb2;
      double acc = 0.0;
      for (int a = 0; a < 4; ++a) {
        const double* __restrict__ m_row = Mm + bx[a] * nb;
        double wy_m = 0.0;
        for (int b = 0; b < nb; ++b) {
          wy_m += fw_row[b] * m_row[b];
        }
        acc += dwx[a] * wy_m;
      }
      gxp[idx] = acc;
    }
  });

  return gx_f64.to(x_batch.scalar_type());
}

std::tuple<torch::Tensor, int64_t, bool> fixed_point_invert_loop_3d_cpu(
    const torch::Tensor& w_disp,
    const c10::optional<torch::Tensor>& w_inv_init,
    const torch::Tensor& x_base,
    const torch::Tensor& inv_scale_vec3,
    const c10::optional<torch::Tensor>& m_norm,
    const c10::optional<torch::Tensor>& b_norm,
    bool use_physical,
    int64_t steps,
    double relaxation,
    double max_error_threshold,
    double mean_error_threshold,
    int64_t check_interval,
    int64_t check_after,
    bool stationary_boundary) {
  TORCH_CHECK(w_disp.dim() == 5 && w_disp.size(4) == 3, "fixed_point_invert_loop_3d_cpu expects (B, Z, Y, X, 3)");
  auto u_c = w_disp.contiguous();
  auto v_k = (w_inv_init.has_value() && w_inv_init->defined()) ? w_inv_init->contiguous().clone() : (-u_c);
  if (steps <= 0 || u_c.numel() == 0) {
    return std::make_tuple(v_k, 0, false);
  }

  const int64_t B = u_c.size(0);
  const int64_t Z = u_c.size(1);
  const int64_t Y = u_c.size(2);
  const int64_t X = u_c.size(3);
  const int64_t n_vox = Z * Y * X;
  const int64_t xb_batch = x_base.size(0);

  auto xb_c = x_base.to(u_c.scalar_type()).contiguous();
  auto sc_c = inv_scale_vec3.to(torch::kFloat64).cpu().contiguous();
  const double sc0 = sc_c.data_ptr<double>()[0];
  const double sc1 = sc_c.data_ptr<double>()[1];
  const double sc2 = sc_c.data_ptr<double>()[2];

  double Mn[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  double bn[3] = {0, 0, 0};
  if (use_physical) {
    TORCH_CHECK(m_norm.has_value() && b_norm.has_value(), "use_physical requires m_norm and b_norm");
    auto mc = m_norm->to(torch::kFloat64).cpu().contiguous();
    auto bc = b_norm->to(torch::kFloat64).cpu().contiguous();
    std::copy(mc.data_ptr<double>(), mc.data_ptr<double>() + 9, Mn);
    std::copy(bc.data_ptr<double>(), bc.data_ptr<double>() + 3, bn);
  }

  const bool can_converge = (max_error_threshold >= 0.0 && mean_error_threshold >= 0.0);
  const int64_t first_check = (check_after > 0) ? std::min<int64_t>(std::max<int64_t>(check_after, 1), steps) : -1;

  std::vector<uint8_t> done(static_cast<size_t>(B), 0);
  std::vector<int64_t> conv_step(static_cast<size_t>(B), steps);
  int64_t steps_taken = steps;
  bool converged = false;

  std::vector<float> err_buf_f32;
  std::vector<double> err_buf_f64;

  AT_DISPATCH_FLOATING_TYPES(u_c.scalar_type(), "fixed_point_invert_loop_3d_cpu", [&]() {
    std::vector<scalar_t> err_all(static_cast<size_t>(B * n_vox * 3));
    std::vector<scalar_t> sn_all(static_cast<size_t>(B * n_vox));
    const scalar_t* __restrict__ u_ptr = u_c.data_ptr<scalar_t>();
    scalar_t* __restrict__ v_ptr = v_k.data_ptr<scalar_t>();
    const scalar_t* __restrict__ xb_ptr = xb_c.data_ptr<scalar_t>();

    for (int64_t iter = 0; iter < steps; ++iter) {
      const bool checks_on = can_converge && (check_interval > 0);
      bool should_check = false;
      if (can_converge) {
        if (first_check < 0) {
          should_check = checks_on && (((iter + 1) % check_interval == 0) || (iter == steps - 1));
        } else {
          should_check =
              (iter + 1 == first_check) ||
              (checks_on && iter + 1 > first_check && ((iter + 1 - first_check) % check_interval == 0)) ||
              (iter == steps - 1);
        }
      }

      std::vector<double> max_err(static_cast<size_t>(B), 0.0);
      std::vector<double> mean_err(static_cast<size_t>(B), 0.0);

      for (int64_t b = 0; b < B; ++b) {
        if (done[b]) {
          continue;
        }
        const scalar_t* __restrict__ ub = u_ptr + b * n_vox * 3;
        const scalar_t* __restrict__ vb = v_ptr + b * n_vox * 3;
        const scalar_t* __restrict__ xbb = xb_ptr + ((xb_batch == 1) ? 0 : (b * n_vox * 3));
        scalar_t* __restrict__ eb = err_all.data() + b * n_vox * 3;
        scalar_t* __restrict__ snb = sn_all.data() + b * n_vox;

        constexpr int64_t kChunk = 8192;
        const int64_t n_ch = (n_vox + kChunk - 1) / kChunk;
        std::vector<double> ch_max(static_cast<size_t>(n_ch), 0.0);
        std::vector<double> ch_sum(static_cast<size_t>(n_ch), 0.0);

        at::parallel_for(0, n_ch, 1, [&](int64_t cb, int64_t ce) {
          for (int64_t c = cb; c < ce; ++c) {
            const int64_t i0 = c * kChunk;
            const int64_t i1 = std::min<int64_t>(n_vox, i0 + kChunk);
            double loc_max = 0.0;
            double loc_sum = 0.0;
            for (int64_t i = i0; i < i1; ++i) {
              const double vx = static_cast<double>(vb[i * 3 + 0]);
              const double vy = static_cast<double>(vb[i * 3 + 1]);
              const double vz = static_cast<double>(vb[i * 3 + 2]);
              const double px = static_cast<double>(xbb[i * 3 + 0]) + vx;
              const double py = static_cast<double>(xbb[i * 3 + 1]) + vy;
              const double pz = static_cast<double>(xbb[i * 3 + 2]) + vz;

              scalar_t nx, ny, nz;
              if (use_physical) {
                nx = static_cast<scalar_t>(px * Mn[0] + py * Mn[3] + pz * Mn[6] + bn[0]);
                ny = static_cast<scalar_t>(px * Mn[1] + py * Mn[4] + pz * Mn[7] + bn[1]);
                nz = static_cast<scalar_t>(px * Mn[2] + py * Mn[5] + pz * Mn[8] + bn[2]);
              } else {
                nx = static_cast<scalar_t>(px);
                ny = static_cast<scalar_t>(py);
                nz = static_cast<scalar_t>(pz);
              }

              scalar_t u_s[3];
              sample_trilinear_border_3d<scalar_t>(ub, Z, Y, X, nx, ny, nz, u_s);
              const double ex = static_cast<double>(u_s[0]) + vx;
              const double ey = static_cast<double>(u_s[1]) + vy;
              const double ez = static_cast<double>(u_s[2]) + vz;
              eb[i * 3 + 0] = static_cast<scalar_t>(ex);
              eb[i * 3 + 1] = static_cast<scalar_t>(ey);
              eb[i * 3 + 2] = static_cast<scalar_t>(ez);

              const double d0 = ex * sc0;
              const double d1 = ey * sc1;
              const double d2 = ez * sc2;
              const double sn = std::sqrt(d0 * d0 + d1 * d1 + d2 * d2);
              snb[i] = static_cast<scalar_t>(sn);
              if (sn > loc_max) loc_max = sn;
              loc_sum += sn;
            }
            ch_max[c] = loc_max;
            ch_sum[c] = loc_sum;
          }
        });

        double b_max = 0.0, b_sum = 0.0;
        for (int64_t c = 0; c < n_ch; ++c) {
          if (ch_max[c] > b_max) b_max = ch_max[c];
          b_sum += ch_sum[c];
        }
        max_err[b] = b_max;
        mean_err[b] = b_sum / static_cast<double>(n_vox);
      }

      bool all_done = true;
      int64_t max_cs = 0;
      for (int64_t b = 0; b < B; ++b) {
        if (can_converge && !done[b]) {
          if (max_err[b] <= max_error_threshold && mean_err[b] <= mean_error_threshold) {
            done[b] = 1;
            conv_step[b] = iter;
          }
        }
        if (!done[b]) all_done = false;
        if (conv_step[b] > max_cs) max_cs = conv_step[b];
      }

      if (should_check && all_done) {
        converged = true;
        steps_taken = max_cs;
        break;
      }

      const double eps = (iter == 0) ? 0.75 : 0.5;
      const double step_mul = relaxation * eps;
      const int64_t YX = Y * X;

      for (int64_t b = 0; b < B; ++b) {
        if (done[b]) continue;
        scalar_t* __restrict__ vb = v_ptr + b * n_vox * 3;
        const scalar_t* __restrict__ eb = err_all.data() + b * n_vox * 3;
        const scalar_t* __restrict__ snb = sn_all.data() + b * n_vox;
        const double clip_thr = eps * max_err[b];

        at::parallel_for(0, Z, 2, [&](int64_t zb, int64_t ze) {
          for (int64_t iz = zb; iz < ze; ++iz) {
            const bool z_rim = stationary_boundary && (Z > 2) && (iz == 0 || iz == Z - 1);
            for (int64_t iy = 0; iy < Y; ++iy) {
              const bool y_rim = stationary_boundary && (Y > 2) && (iy == 0 || iy == Y - 1);
              const int64_t row_off = iz * YX + iy * X;
              for (int64_t ix = 0; ix < X; ++ix) {
                const int64_t i = row_off + ix;
                const bool x_rim = stationary_boundary && (X > 2) && (ix == 0 || ix == X - 1);
                if (z_rim || y_rim || x_rim) {
                  vb[i * 3 + 0] = static_cast<scalar_t>(0);
                  vb[i * 3 + 1] = static_cast<scalar_t>(0);
                  vb[i * 3 + 2] = static_cast<scalar_t>(0);
                } else {
                  const double sn = static_cast<double>(snb[i]);
                  const double cs = (sn > clip_thr) ? (clip_thr / std::max(sn, 1e-10)) : 1.0;
                  const double fac = step_mul * cs;
                  vb[i * 3 + 0] = static_cast<scalar_t>(static_cast<double>(vb[i * 3 + 0]) - fac * static_cast<double>(eb[i * 3 + 0]));
                  vb[i * 3 + 1] = static_cast<scalar_t>(static_cast<double>(vb[i * 3 + 1]) - fac * static_cast<double>(eb[i * 3 + 1]));
                  vb[i * 3 + 2] = static_cast<scalar_t>(static_cast<double>(vb[i * 3 + 2]) - fac * static_cast<double>(eb[i * 3 + 2]));
                }
              }
            }
          }
        });
      }
    }
  });

  return std::make_tuple(v_k, steps_taken, converged);
}

std::tuple<torch::Tensor, int64_t, bool> hybrid_lm_inverse_3d_cpu(
    const torch::Tensor& w_disp,
    const c10::optional<torch::Tensor>& w_inv_init,
    const torch::Tensor& x_base,
    const torch::Tensor& a_to_vox,
    const torch::Tensor& b_to_vox,
    const torch::Tensor& right_mat,
    const torch::Tensor& err_to_vox_scale,
    int64_t steps,
    double relaxation,
    double damping_factor,
    double max_step_unit,
    double max_error_threshold,
    double mean_error_threshold,
    bool stationary_boundary) {
  TORCH_CHECK(w_disp.dim() == 5 && w_disp.size(4) == 3, "hybrid_lm_inverse_3d_cpu expects (B, Z, Y, X, 3)");
  auto u_c = w_disp.contiguous();
  const int64_t B = u_c.size(0);
  const int64_t Z = u_c.size(1);
  const int64_t Y = u_c.size(2);
  const int64_t X = u_c.size(3);
  const int64_t n_vox = Z * Y * X;
  const int64_t xb_batch = x_base.size(0);

  auto xb_c = x_base.to(u_c.scalar_type()).contiguous();
  auto A_c = a_to_vox.to(u_c.scalar_type()).cpu().contiguous();
  auto bv_c = b_to_vox.to(u_c.scalar_type()).cpu().contiguous();
  auto R_c = right_mat.to(u_c.scalar_type()).cpu().contiguous();
  auto sc_c = err_to_vox_scale.to(u_c.scalar_type()).cpu().contiguous();

  auto is_rim_fn = [&](int64_t iz, int64_t iy, int64_t ix) -> bool {
    if (!stationary_boundary) return false;
    if (Z > 2 && (iz == 0 || iz == Z - 1)) return true;
    if (Y > 2 && (iy == 0 || iy == Y - 1)) return true;
    if (X > 2 && (ix == 0 || ix == X - 1)) return true;
    return false;
  };

  torch::Tensor v_out;
  int64_t max_steps_used = 0;
  bool all_converged = true;

  AT_DISPATCH_FLOATING_TYPES(u_c.scalar_type(), "hybrid_lm_inverse_3d_cpu", [&]() {
    const scalar_t* __restrict__ A = A_c.data_ptr<scalar_t>();
    const scalar_t* __restrict__ bv = bv_c.data_ptr<scalar_t>();
    const scalar_t* __restrict__ Rm = R_c.data_ptr<scalar_t>();
    const scalar_t* __restrict__ sc = sc_c.data_ptr<scalar_t>();
    const scalar_t* __restrict__ u_all = u_c.data_ptr<scalar_t>();
    const scalar_t* __restrict__ xb_all = xb_c.data_ptr<scalar_t>();

    if (w_inv_init.has_value() && w_inv_init->defined()) {
      v_out = w_inv_init->to(u_c.scalar_type()).contiguous().clone();
    } else {
      v_out = torch::zeros_like(u_c);
    }
    scalar_t* __restrict__ v_all = v_out.data_ptr<scalar_t>();

    // Cold-start multi-alpha line search {0.0, 0.25, 0.5, 1.0} matching update_inverse_field_nd_hybrid_lm
    const bool has_warm = w_inv_init.has_value() && w_inv_init->defined();
    const int64_t YX = Y * X;

    for (int64_t b = 0; b < B; ++b) {
      const scalar_t* __restrict__ ub = u_all + b * n_vox * 3;
      const scalar_t* __restrict__ xbb = xb_all + ((xb_batch == 1) ? 0 : (b * n_vox * 3));
      scalar_t* __restrict__ vb = v_all + b * n_vox * 3;

      std::vector<double> r_sq_init(static_cast<size_t>(n_vox), 0.0);
      at::parallel_for(0, Z, 2, [&](int64_t zb, int64_t ze) {
        for (int64_t iz = zb; iz < ze; ++iz) {
          for (int64_t iy = 0; iy < Y; ++iy) {
            const int64_t row = iz * YX + iy * X;
            for (int64_t ix = 0; ix < X; ++ix) {
              const int64_t i = row + ix;
              if (is_rim_fn(iz, iy, ix)) {
                vb[i * 3 + 0] = vb[i * 3 + 1] = vb[i * 3 + 2] = 0;
                r_sq_init[i] = 0.0;
                continue;
              }
              if (!has_warm) {
                const scalar_t u0 = ub[i * 3 + 0], u1 = ub[i * 3 + 1], u2 = ub[i * 3 + 2];
                scalar_t best_v[3] = {0, 0, 0};
                double best_rsq =
                    static_cast<double>(u0 * sc[0]) * static_cast<double>(u0 * sc[0]) +
                    static_cast<double>(u1 * sc[1]) * static_cast<double>(u1 * sc[1]) +
                    static_cast<double>(u2 * sc[2]) * static_cast<double>(u2 * sc[2]);
                const scalar_t alphas[3] = {static_cast<scalar_t>(0.25), static_cast<scalar_t>(0.5), static_cast<scalar_t>(1.0)};
                for (int ai = 0; ai < 3; ++ai) {
                  const scalar_t vc0 = -alphas[ai] * u0;
                  const scalar_t vc1 = -alphas[ai] * u1;
                  const scalar_t vc2 = -alphas[ai] * u2;
                  const scalar_t px = xbb[i * 3 + 0] + vc0;
                  const scalar_t py = xbb[i * 3 + 1] + vc1;
                  const scalar_t pz = xbb[i * 3 + 2] + vc2;
                  const scalar_t vz = px * A[0] + py * A[3] + pz * A[6] + bv[0];
                  const scalar_t vy = px * A[1] + py * A[4] + pz * A[7] + bv[1];
                  const scalar_t vx = px * A[2] + py * A[5] + pz * A[8] + bv[2];
                  scalar_t us[3];
                  trilinear_val_and_jac_3d<scalar_t>(ub, Z, Y, X, vz, vy, vx, Rm, us, nullptr);
                  const double rx = static_cast<double>((vc0 + us[0]) * sc[0]);
                  const double ry = static_cast<double>((vc1 + us[1]) * sc[1]);
                  const double rz = static_cast<double>((vc2 + us[2]) * sc[2]);
                  const double rsq = rx * rx + ry * ry + rz * rz;
                  if (rsq < best_rsq) {
                    best_rsq = rsq;
                    best_v[0] = vc0; best_v[1] = vc1; best_v[2] = vc2;
                  }
                }
                vb[i * 3 + 0] = best_v[0];
                vb[i * 3 + 1] = best_v[1];
                vb[i * 3 + 2] = best_v[2];
                r_sq_init[i] = best_rsq;
              } else {
                const scalar_t px = xbb[i * 3 + 0] + vb[i * 3 + 0];
                const scalar_t py = xbb[i * 3 + 1] + vb[i * 3 + 1];
                const scalar_t pz = xbb[i * 3 + 2] + vb[i * 3 + 2];
                const scalar_t vz = px * A[0] + py * A[3] + pz * A[6] + bv[0];
                const scalar_t vy = px * A[1] + py * A[4] + pz * A[7] + bv[1];
                const scalar_t vx = px * A[2] + py * A[5] + pz * A[8] + bv[2];
                scalar_t us[3];
                trilinear_val_and_jac_3d<scalar_t>(ub, Z, Y, X, vz, vy, vx, Rm, us, nullptr);
                const double rx = static_cast<double>((vb[i * 3 + 0] + us[0]) * sc[0]);
                const double ry = static_cast<double>((vb[i * 3 + 1] + us[1]) * sc[1]);
                const double rz = static_cast<double>((vb[i * 3 + 2] + us[2]) * sc[2]);
                r_sq_init[i] = rx * rx + ry * ry + rz * rz;
              }
            }
          }
        }
      });

      if (steps <= 0) {
        all_converged = false;
        continue;
      }

      double max_err_b = 0.0;
      double sum_err_b = 0.0;
      int64_t n_dom = 0;
      for (int64_t iz = 0; iz < Z; ++iz) {
        for (int64_t iy = 0; iy < Y; ++iy) {
          const int64_t row = iz * YX + iy * X;
          for (int64_t ix = 0; ix < X; ++ix) {
            if (is_rim_fn(iz, iy, ix)) continue;
            ++n_dom;
            const double e = std::sqrt(r_sq_init[row + ix]);
            if (e > max_err_b) max_err_b = e;
            sum_err_b += e;
          }
        }
      }
      if (n_dom == 0) continue;
      const double mean_err_b = sum_err_b / static_cast<double>(n_dom);
      if (max_err_b <= max_error_threshold && mean_err_b <= mean_error_threshold) {
        continue;
      }

      const double active_tol = (mean_err_b <= mean_error_threshold)
          ? max_error_threshold
          : std::min(max_error_threshold, std::max(mean_error_threshold * 0.8, 1e-6));
      const double active_tol_sq = active_tol * active_tol;
      const double target_vox_sq = std::max((0.25 * active_tol) * (0.25 * active_tol), 1e-12);
      const double max_thr_sq = max_error_threshold * max_error_threshold;
      const scalar_t lam_init = static_cast<scalar_t>(1e-3 * std::max(damping_factor, 1e-6));
      const scalar_t step_scale = static_cast<scalar_t>(relaxation < 1.0 ? relaxation : 1.0);
      const scalar_t max_step = static_cast<scalar_t>(max_step_unit);

      std::vector<int64_t> active_vox;
      for (int64_t iz = 0; iz < Z; ++iz) {
        for (int64_t iy = 0; iy < Y; ++iy) {
          const int64_t row = iz * YX + iy * X;
          for (int64_t ix = 0; ix < X; ++ix) {
            if (!is_rim_fn(iz, iy, ix) && r_sq_init[row + ix] > active_tol_sq) {
              active_vox.push_back(row + ix);
            }
          }
        }
      }

      const int64_t n_act = static_cast<int64_t>(active_vox.size());
      if (n_act == 0) continue;

      std::vector<int64_t> vox_steps(static_cast<size_t>(n_act), 0);
      std::vector<uint8_t> vox_unconv(static_cast<size_t>(n_act), 0);

      at::parallel_for(0, n_act, 256, [&](int64_t ab, int64_t ae) {
        for (int64_t ai = ab; ai < ae; ++ai) {
          const int64_t i = active_vox[ai];
          scalar_t va[3] = {vb[i * 3 + 0], vb[i * 3 + 1], vb[i * 3 + 2]};
          const scalar_t xa[3] = {xbb[i * 3 + 0], xbb[i * 3 + 1], xbb[i * 3 + 2]};

          scalar_t px = xa[0] + va[0], py = xa[1] + va[1], pz = xa[2] + va[2];
          scalar_t vz = px * A[0] + py * A[3] + pz * A[6] + bv[0];
          scalar_t vy = px * A[1] + py * A[4] + pz * A[7] + bv[1];
          scalar_t vx = px * A[2] + py * A[5] + pz * A[8] + bv[2];

          scalar_t ua[3], grad_u[9];
          trilinear_val_and_jac_3d<scalar_t>(ub, Z, Y, X, vz, vy, vx, Rm, ua, grad_u);
          scalar_t ra[3] = {va[0] + ua[0], va[1] + ua[1], va[2] + ua[2]};
          double rsq =
              static_cast<double>(ra[0] * sc[0]) * static_cast<double>(ra[0] * sc[0]) +
              static_cast<double>(ra[1] * sc[1]) * static_cast<double>(ra[1] * sc[1]) +
              static_cast<double>(ra[2] * sc[2]) * static_cast<double>(ra[2] * sc[2]);

          scalar_t lam = lam_init;
          int64_t s_used = 0;

          for (int64_t it = 0; it < steps; ++it) {
            if (!(rsq > target_vox_sq && static_cast<double>(lam) < 1e7)) {
              break;
            }
            s_used = it + 1;
            if (it > 0) {
              px = xa[0] + va[0]; py = xa[1] + va[1]; pz = xa[2] + va[2];
              vz = px * A[0] + py * A[3] + pz * A[6] + bv[0];
              vy = px * A[1] + py * A[4] + pz * A[7] + bv[1];
              vx = px * A[2] + py * A[5] + pz * A[8] + bv[2];
              trilinear_val_and_jac_3d<scalar_t>(ub, Z, Y, X, vz, vy, vx, Rm, ua, grad_u);
            }

            scalar_t J[3][3] = {
                {static_cast<scalar_t>(1) + grad_u[0], grad_u[1], grad_u[2]},
                {grad_u[3], static_cast<scalar_t>(1) + grad_u[4], grad_u[5]},
                {grad_u[6], grad_u[7], static_cast<scalar_t>(1) + grad_u[8]}};
            scalar_t JTJ[3][3];
            scalar_t rhs[3];
            for (int r = 0; r < 3; ++r) {
              rhs[r] = -(J[0][r] * ra[0] + J[1][r] * ra[1] + J[2][r] * ra[2]);
              for (int c = 0; c < 3; ++c) {
                JTJ[r][c] = J[0][r] * J[0][c] + J[1][r] * J[1][c] + J[2][r] * J[2][c];
              }
            }

            scalar_t dv[3];
            solve_spd_lm_3x3<scalar_t>(JTJ, rhs, lam, dv);
            dv[0] *= step_scale; dv[1] *= step_scale; dv[2] *= step_scale;
            const scalar_t dv_norm = std::sqrt(dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2]);
            if (dv_norm > max_step) {
              const scalar_t s_cap = max_step / std::max<scalar_t>(dv_norm, static_cast<scalar_t>(1e-12));
              dv[0] *= s_cap; dv[1] *= s_cap; dv[2] *= s_cap;
            }

            const scalar_t vt[3] = {va[0] + dv[0], va[1] + dv[1], va[2] + dv[2]};
            const scalar_t ptx = xa[0] + vt[0], pty = xa[1] + vt[1], ptz = xa[2] + vt[2];
            const scalar_t vtz = ptx * A[0] + pty * A[3] + ptz * A[6] + bv[0];
            const scalar_t vty = ptx * A[1] + pty * A[4] + ptz * A[7] + bv[1];
            const scalar_t vtx = ptx * A[2] + pty * A[5] + ptz * A[8] + bv[2];
            scalar_t ut[3];
            trilinear_val_and_jac_3d<scalar_t>(ub, Z, Y, X, vtz, vty, vtx, Rm, ut, nullptr);
            const scalar_t rt[3] = {vt[0] + ut[0], vt[1] + ut[1], vt[2] + ut[2]};
            const double rsq_t =
                static_cast<double>(rt[0] * sc[0]) * static_cast<double>(rt[0] * sc[0]) +
                static_cast<double>(rt[1] * sc[1]) * static_cast<double>(rt[1] * sc[1]) +
                static_cast<double>(rt[2] * sc[2]) * static_cast<double>(rt[2] * sc[2]);

            if (rsq_t < rsq) {
              va[0] = vt[0]; va[1] = vt[1]; va[2] = vt[2];
              ra[0] = rt[0]; ra[1] = rt[1]; ra[2] = rt[2];
              rsq = rsq_t;
              lam = std::max<scalar_t>(lam * static_cast<scalar_t>(0.25), static_cast<scalar_t>(1e-6));
            } else {
              lam = std::min<scalar_t>(lam * static_cast<scalar_t>(8.0), static_cast<scalar_t>(1e8));
            }
          }

          vb[i * 3 + 0] = va[0];
          vb[i * 3 + 1] = va[1];
          vb[i * 3 + 2] = va[2];
          vox_steps[ai] = s_used;
          if (rsq > max_thr_sq) {
            vox_unconv[ai] = 1;
          }
        }
      });

      for (int64_t ai = 0; ai < n_act; ++ai) {
        if (vox_steps[ai] > max_steps_used) max_steps_used = vox_steps[ai];
        if (vox_unconv[ai]) all_converged = false;
      }
    }
  });

  return std::make_tuple(v_out, max_steps_used, all_converged);
}

std::tuple<torch::Tensor, int64_t, bool> anderson_invert_loop_3d_cpu(
    const torch::Tensor& w_disp,
    const c10::optional<torch::Tensor>& w_inv_init,
    const torch::Tensor& x_base,
    const torch::Tensor& inv_scale_vec3,
    const c10::optional<torch::Tensor>& m_norm,
    const c10::optional<torch::Tensor>& b_norm,
    bool use_physical,
    int64_t steps,
    int64_t m,
    double max_error_threshold,
    double mean_error_threshold,
    int64_t check_interval,
    int64_t check_after,
    bool stationary_boundary) {
  TORCH_CHECK(w_disp.dim() == 5 && w_disp.size(4) == 3, "anderson_invert_loop_3d_cpu expects (B, Z, Y, X, 3)");
  TORCH_CHECK(m >= 1 && m <= 5, "anderson_invert_loop_3d_cpu expects 1 <= m <= 5");
  auto u_c = w_disp.contiguous();
  auto v_out = (w_inv_init.has_value() && w_inv_init->defined())
                   ? w_inv_init->to(u_c.scalar_type()).contiguous().clone()
                   : (-u_c);
  if (steps <= 0 || u_c.numel() == 0) {
    return std::make_tuple(v_out, static_cast<int64_t>(0), false);
  }

  const int64_t B = u_c.size(0);
  const int64_t Z = u_c.size(1);
  const int64_t Y = u_c.size(2);
  const int64_t X = u_c.size(3);
  const int64_t n_vox = Z * Y * X;
  const int64_t n_elem = n_vox * 3;
  const int64_t YX = Y * X;
  const int64_t xb_batch = x_base.size(0);

  auto xb_c = x_base.to(u_c.scalar_type()).contiguous();
  auto sc_c = inv_scale_vec3.to(torch::kFloat64).cpu().contiguous();
  const double sc0 = sc_c.data_ptr<double>()[0];
  const double sc1 = sc_c.data_ptr<double>()[1];
  const double sc2 = sc_c.data_ptr<double>()[2];

  double Mn[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  double bn[3] = {0, 0, 0};
  if (use_physical) {
    TORCH_CHECK(m_norm.has_value() && b_norm.has_value(), "use_physical requires m_norm and b_norm");
    auto mc = m_norm->to(torch::kFloat64).cpu().contiguous();
    auto bc = b_norm->to(torch::kFloat64).cpu().contiguous();
    std::copy(mc.data_ptr<double>(), mc.data_ptr<double>() + 9, Mn);
    std::copy(bc.data_ptr<double>(), bc.data_ptr<double>() + 3, bn);
  }

  const bool can_converge = (max_error_threshold >= 0.0 && mean_error_threshold >= 0.0);
  const bool need_mean = can_converge && std::isfinite(mean_error_threshold);
  const int64_t first_check =
      (check_after > 0) ? std::min<int64_t>(std::max<int64_t>(check_after, 1), steps) : -1;

  auto should_check_at = [&](int64_t iter) -> bool {
    if (!can_converge) return false;
    const bool checks_on = (check_interval > 0);
    if (first_check < 0) {
      return checks_on && (((iter + 1) % check_interval == 0) || (iter == steps - 1));
    }
    return (iter + 1 == first_check) ||
           (checks_on && iter + 1 > first_check && ((iter + 1 - first_check) % check_interval == 0)) ||
           (iter == steps - 1);
  };

  std::vector<uint8_t> done_b(static_cast<size_t>(B), 0);
  std::vector<int64_t> conv_step_b(static_cast<size_t>(B), steps);

  AT_DISPATCH_FLOATING_TYPES(u_c.scalar_type(), "anderson_invert_loop_3d_cpu", [&]() {
    const scalar_t* __restrict__ u_all = u_c.data_ptr<scalar_t>();
    scalar_t* __restrict__ v_all = v_out.data_ptr<scalar_t>();
    const scalar_t* __restrict__ xb_all = xb_c.data_ptr<scalar_t>();

    constexpr int64_t kChunk = 8192;
    const int64_t n_ch = (n_vox + kChunk - 1) / kChunk;
    const int64_t kElemChunk = 16384;
    const int64_t n_ech = (n_elem + kElemChunk - 1) / kElemChunk;
    const int64_t max_hist = m + 1;

    // Uninitialized raw buffers avoid ~1.5-2 GB of redundant zero-fill page faults per call.
    auto alloc_raw = [](int64_t count) {
      return std::unique_ptr<scalar_t[]>(new scalar_t[static_cast<size_t>(count)]);
    };
    auto err_cur = alloc_raw(n_elem);
    auto sn_cur = alloc_raw(n_vox);
    auto err_cand = alloc_raw(n_elem);
    auto sn_cand = alloc_raw(n_vox);
    auto v_buf_a = alloc_raw(n_elem);
    auto v_buf_b = alloc_raw(n_elem);

    std::vector<std::unique_ptr<scalar_t[]>> R_ring(static_cast<size_t>(max_hist));
    std::vector<std::unique_ptr<scalar_t[]>> G_ring(static_cast<size_t>(max_hist));
    std::vector<double> ch_max(static_cast<size_t>(n_ch), 0.0);
    std::vector<double> ch_sum(static_cast<size_t>(n_ch), 0.0);
    std::vector<double> ch_rsq(static_cast<size_t>(n_ch), 0.0);
    std::vector<double> ch_gram(static_cast<size_t>(n_ech * 20), 0.0);

    const scalar_t s_sc0 = static_cast<scalar_t>(sc0);
    const scalar_t s_sc1 = static_cast<scalar_t>(sc1);
    const scalar_t s_sc2 = static_cast<scalar_t>(sc2);
    const scalar_t s_Mn0 = static_cast<scalar_t>(Mn[0]), s_Mn1 = static_cast<scalar_t>(Mn[1]), s_Mn2 = static_cast<scalar_t>(Mn[2]);
    const scalar_t s_Mn3 = static_cast<scalar_t>(Mn[3]), s_Mn4 = static_cast<scalar_t>(Mn[4]), s_Mn5 = static_cast<scalar_t>(Mn[5]);
    const scalar_t s_Mn6 = static_cast<scalar_t>(Mn[6]), s_Mn7 = static_cast<scalar_t>(Mn[7]), s_Mn8 = static_cast<scalar_t>(Mn[8]);
    const scalar_t s_bn0 = static_cast<scalar_t>(bn[0]), s_bn1 = static_cast<scalar_t>(bn[1]), s_bn2 = static_cast<scalar_t>(bn[2]);

    auto zero_faces_vec3 = [&](scalar_t* __restrict__ ptr, const scalar_t* __restrict__ v_for_r, scalar_t* __restrict__ r_out) {
      if (!stationary_boundary) return;
      auto z_voxel = [&](int64_t i) {
        ptr[i * 3 + 0] = static_cast<scalar_t>(0);
        ptr[i * 3 + 1] = static_cast<scalar_t>(0);
        ptr[i * 3 + 2] = static_cast<scalar_t>(0);
        if (r_out != nullptr) {
          r_out[i * 3 + 0] = -v_for_r[i * 3 + 0];
          r_out[i * 3 + 1] = -v_for_r[i * 3 + 1];
          r_out[i * 3 + 2] = -v_for_r[i * 3 + 2];
        }
      };
      // z = 0 and z = Z - 1
      for (int64_t i = 0; i < YX; ++i) z_voxel(i);
      if (Z > 1) {
        const int64_t base = (Z - 1) * YX;
        for (int64_t i = 0; i < YX; ++i) z_voxel(base + i);
      }
      // y = 0, Y - 1 and x = 0, X - 1 for interior z
      if (Z > 2) {
        at::parallel_for(1, Z - 1, 4, [&](int64_t zb, int64_t ze) {
          for (int64_t iz = zb; iz < ze; ++iz) {
            const int64_t zoff = iz * YX;
            for (int64_t ix = 0; ix < X; ++ix) z_voxel(zoff + ix);
            if (Y > 1) {
              const int64_t yhi = zoff + (Y - 1) * X;
              for (int64_t ix = 0; ix < X; ++ix) z_voxel(yhi + ix);
            }
            for (int64_t iy = 1; iy < Y - 1; ++iy) {
              const int64_t row = zoff + iy * X;
              z_voxel(row);
              if (X > 1) z_voxel(row + X - 1);
            }
          }
        });
      }
    };

    auto eval_residual = [&](const scalar_t* __restrict__ ub,
                             const scalar_t* __restrict__ vb,
                             const scalar_t* __restrict__ xbb,
                             scalar_t* __restrict__ eb,
                             scalar_t* __restrict__ snb,
                             double& out_max,
                             double& out_mean,
                             double& out_rsq) {
      at::parallel_for(0, n_ch, 1, [&](int64_t cb, int64_t ce) {
        for (int64_t c = cb; c < ce; ++c) {
          const int64_t i0 = c * kChunk;
          const int64_t i1 = std::min<int64_t>(n_vox, i0 + kChunk);
          double loc_max = 0.0;
          double loc_sum = 0.0;
          double loc_rsq = 0.0;
          for (int64_t i = i0; i < i1; ++i) {
            const scalar_t vx = vb[i * 3 + 0];
            const scalar_t vy = vb[i * 3 + 1];
            const scalar_t vz = vb[i * 3 + 2];
            const scalar_t px = xbb[i * 3 + 0] + vx;
            const scalar_t py = xbb[i * 3 + 1] + vy;
            const scalar_t pz = xbb[i * 3 + 2] + vz;

            scalar_t nx, ny, nz;
            if (use_physical) {
              nx = px * s_Mn0 + py * s_Mn3 + pz * s_Mn6 + s_bn0;
              ny = px * s_Mn1 + py * s_Mn4 + pz * s_Mn7 + s_bn1;
              nz = px * s_Mn2 + py * s_Mn5 + pz * s_Mn8 + s_bn2;
            } else {
              nx = px;
              ny = py;
              nz = pz;
            }

            scalar_t u_s[3];
            sample_trilinear_border_3d<scalar_t>(ub, Z, Y, X, nx, ny, nz, u_s);
            const scalar_t ex = u_s[0] + vx;
            const scalar_t ey = u_s[1] + vy;
            const scalar_t ez = u_s[2] + vz;
            eb[i * 3 + 0] = ex;
            eb[i * 3 + 1] = ey;
            eb[i * 3 + 2] = ez;

            const scalar_t d0 = ex * s_sc0;
            const scalar_t d1 = ey * s_sc1;
            const scalar_t d2 = ez * s_sc2;
            const scalar_t sq = d0 * d0 + d1 * d1 + d2 * d2;
            const scalar_t sn = std::sqrt(sq);
            snb[i] = sn;
            const double snd = static_cast<double>(sn);
            if (snd > loc_max) loc_max = snd;
            loc_sum += snd;
            loc_rsq += static_cast<double>(sq);
          }
          ch_max[c] = loc_max;
          ch_sum[c] = loc_sum;
          ch_rsq[c] = loc_rsq;
        }
      });

      double b_max = 0.0, b_sum = 0.0, b_rsq = 0.0;
      for (int64_t c = 0; c < n_ch; ++c) {
        if (ch_max[c] > b_max) b_max = ch_max[c];
        b_sum += ch_sum[c];
        b_rsq += ch_rsq[c];
      }
      out_max = b_max;
      out_mean = b_sum / static_cast<double>(n_vox);
      out_rsq = b_rsq;
    };

    for (int64_t b = 0; b < B; ++b) {
      const scalar_t* __restrict__ ub = u_all + b * n_elem;
      scalar_t* __restrict__ vb_out = v_all + b * n_elem;
      const scalar_t* __restrict__ xbb = xb_all + ((xb_batch == 1) ? 0 : (b * n_elem));

      // Work in ping-pong buffers (v_cur, v_nxt) to eliminate full-volume memcpy on accepted steps.
      scalar_t* v_cur = v_buf_a.get();
      scalar_t* v_nxt = v_buf_b.get();
      std::memcpy(v_cur, vb_out, static_cast<size_t>(n_elem) * sizeof(scalar_t));

      std::vector<int64_t> hist_order;
      hist_order.reserve(static_cast<size_t>(max_hist));

      bool cached_valid = false;
      double cur_max = 0.0, cur_mean = 0.0, cur_rsq = 0.0;

      for (int64_t iter = 0; iter < steps; ++iter) {
        if (!cached_valid) {
          eval_residual(ub, v_cur, xbb, err_cur.get(), sn_cur.get(), cur_max, cur_mean, cur_rsq);
        }
        cached_valid = false;

        if (can_converge) {
          const bool conv_now =
              (cur_max <= max_error_threshold) && (!need_mean || (cur_mean <= mean_error_threshold));
          if (conv_now) {
            done_b[b] = 1;
            conv_step_b[b] = iter;
            break;
          }
        }

        // Select ring buffer slot for (r_k, g_k)
        int64_t slot = 0;
        if (static_cast<int64_t>(hist_order.size()) == max_hist) {
          slot = hist_order.front();
          hist_order.erase(hist_order.begin());
        } else {
          slot = static_cast<int64_t>(hist_order.size());
          if (!R_ring[slot]) {
            R_ring[slot] = alloc_raw(n_elem);
            G_ring[slot] = alloc_raw(n_elem);
          }
        }
        hist_order.push_back(slot);

        scalar_t* __restrict__ rk_ptr = R_ring[slot].get();
        scalar_t* __restrict__ gk_ptr = G_ring[slot].get();
        const scalar_t* __restrict__ eb = err_cur.get();
        const scalar_t* __restrict__ snb = sn_cur.get();
        const scalar_t eps = static_cast<scalar_t>((iter == 0) ? 0.75 : 0.5);
        const scalar_t clip_thr = eps * static_cast<scalar_t>(cur_max);
        const scalar_t min_sn = static_cast<scalar_t>(1e-10);

        // Flat branch-free clipped FP step + r_k = g_k - v_k (SIMD friendly), then face-only zeroing
        at::parallel_for(0, n_vox, 8192, [&](int64_t i0, int64_t i1) {
          for (int64_t i = i0; i < i1; ++i) {
            const scalar_t sn = snb[i];
            const scalar_t cs = (sn > clip_thr) ? (clip_thr / (sn > min_sn ? sn : min_sn)) : static_cast<scalar_t>(1);
            const scalar_t fac = eps * cs;
            const int64_t j = i * 3;
            const scalar_t d0 = -fac * eb[j + 0];
            const scalar_t d1 = -fac * eb[j + 1];
            const scalar_t d2 = -fac * eb[j + 2];
            gk_ptr[j + 0] = v_cur[j + 0] + d0;
            gk_ptr[j + 1] = v_cur[j + 1] + d1;
            gk_ptr[j + 2] = v_cur[j + 2] + d2;
            rk_ptr[j + 0] = d0;
            rk_ptr[j + 1] = d1;
            rk_ptr[j + 2] = d2;
          }
        });
        zero_faces_vec3(gk_ptr, v_cur, rk_ptr);

        const int64_t m_k = static_cast<int64_t>(hist_order.size());
        if (m_k < 2) {
          std::memcpy(v_cur, gk_ptr, static_cast<size_t>(n_elem) * sizeof(scalar_t));
          continue;
        }

        const int n_cols = static_cast<int>(m_k - 1);
        const scalar_t* __restrict__ r0 = R_ring[hist_order[0]].get();
        const scalar_t* __restrict__ r1 = (n_cols > 1) ? R_ring[hist_order[1]].get() : r0;
        const scalar_t* __restrict__ r2 = (n_cols > 2) ? R_ring[hist_order[2]].get() : r0;
        const scalar_t* __restrict__ r3 = (n_cols > 3) ? R_ring[hist_order[3]].get() : r0;
        const scalar_t* __restrict__ r4 = (n_cols > 4) ? R_ring[hist_order[4]].get() : r0;
        const scalar_t* __restrict__ g0 = G_ring[hist_order[0]].get();
        const scalar_t* __restrict__ g1 = (n_cols > 1) ? G_ring[hist_order[1]].get() : g0;
        const scalar_t* __restrict__ g2 = (n_cols > 2) ? G_ring[hist_order[2]].get() : g0;
        const scalar_t* __restrict__ g3 = (n_cols > 3) ? G_ring[hist_order[3]].get() : g0;
        const scalar_t* __restrict__ g4 = (n_cols > 4) ? G_ring[hist_order[4]].get() : g0;
        const scalar_t* __restrict__ rn = rk_ptr;
        const scalar_t* __restrict__ gn = gk_ptr;

        // Specialized unrolled SIMD-vectorizable blocked Gram + RHS accumulation
        at::parallel_for(0, n_ech, 1, [&](int64_t cb, int64_t ce) {
          for (int64_t c = cb; c < ce; ++c) {
            const int64_t i0 = c * kElemChunk;
            const int64_t i1 = std::min<int64_t>(n_elem, i0 + kElemChunk);
            double* dst = ch_gram.data() + c * 20;
            if (n_cols == 1) {
              double s_rhs0 = 0.0, s_g00 = 0.0;
              for (int64_t idx = i0; idx < i1; ++idx) {
                const scalar_t rv = rn[idx];
                const scalar_t d0 = rv - r0[idx];
                s_rhs0 += static_cast<double>(d0 * rv);
                s_g00 += static_cast<double>(d0 * d0);
              }
              dst[0] = s_rhs0;
              dst[5] = s_g00;
            } else if (n_cols == 2) {
              double s_r0 = 0.0, s_r1 = 0.0, g00 = 0.0, g01 = 0.0, g11 = 0.0;
              for (int64_t idx = i0; idx < i1; ++idx) {
                const scalar_t rv = rn[idx];
                const scalar_t d0 = rv - r0[idx], d1 = rv - r1[idx];
                s_r0 += static_cast<double>(d0 * rv);
                s_r1 += static_cast<double>(d1 * rv);
                g00 += static_cast<double>(d0 * d0);
                g01 += static_cast<double>(d0 * d1);
                g11 += static_cast<double>(d1 * d1);
              }
              dst[0] = s_r0; dst[1] = s_r1;
              dst[5] = g00; dst[6] = g01; dst[7] = g11;
            } else if (n_cols == 3) {
              double s_r0 = 0.0, s_r1 = 0.0, s_r2 = 0.0;
              double g00 = 0.0, g01 = 0.0, g02 = 0.0, g11 = 0.0, g12 = 0.0, g22 = 0.0;
              for (int64_t idx = i0; idx < i1; ++idx) {
                const scalar_t rv = rn[idx];
                const scalar_t d0 = rv - r0[idx], d1 = rv - r1[idx], d2 = rv - r2[idx];
                s_r0 += static_cast<double>(d0 * rv);
                s_r1 += static_cast<double>(d1 * rv);
                s_r2 += static_cast<double>(d2 * rv);
                g00 += static_cast<double>(d0 * d0); g01 += static_cast<double>(d0 * d1); g02 += static_cast<double>(d0 * d2);
                g11 += static_cast<double>(d1 * d1); g12 += static_cast<double>(d1 * d2); g22 += static_cast<double>(d2 * d2);
              }
              dst[0] = s_r0; dst[1] = s_r1; dst[2] = s_r2;
              dst[5] = g00; dst[6] = g01; dst[7] = g02; dst[8] = g11; dst[9] = g12; dst[10] = g22;
            } else if (n_cols == 4) {
              double s_r0 = 0.0, s_r1 = 0.0, s_r2 = 0.0, s_r3 = 0.0;
              double g00 = 0.0, g01 = 0.0, g02 = 0.0, g03 = 0.0;
              double g11 = 0.0, g12 = 0.0, g13 = 0.0, g22 = 0.0, g23 = 0.0, g33 = 0.0;
              for (int64_t idx = i0; idx < i1; ++idx) {
                const scalar_t rv = rn[idx];
                const scalar_t d0 = rv - r0[idx], d1 = rv - r1[idx], d2 = rv - r2[idx], d3 = rv - r3[idx];
                s_r0 += static_cast<double>(d0 * rv); s_r1 += static_cast<double>(d1 * rv);
                s_r2 += static_cast<double>(d2 * rv); s_r3 += static_cast<double>(d3 * rv);
                g00 += static_cast<double>(d0 * d0); g01 += static_cast<double>(d0 * d1); g02 += static_cast<double>(d0 * d2); g03 += static_cast<double>(d0 * d3);
                g11 += static_cast<double>(d1 * d1); g12 += static_cast<double>(d1 * d2); g13 += static_cast<double>(d1 * d3);
                g22 += static_cast<double>(d2 * d2); g23 += static_cast<double>(d2 * d3); g33 += static_cast<double>(d3 * d3);
              }
              dst[0] = s_r0; dst[1] = s_r1; dst[2] = s_r2; dst[3] = s_r3;
              dst[5] = g00; dst[6] = g01; dst[7] = g02; dst[8] = g03;
              dst[9] = g11; dst[10] = g12; dst[11] = g13; dst[12] = g22; dst[13] = g23; dst[14] = g33;
            } else {
              double s_r0 = 0.0, s_r1 = 0.0, s_r2 = 0.0, s_r3 = 0.0, s_r4 = 0.0;
              double g00 = 0.0, g01 = 0.0, g02 = 0.0, g03 = 0.0, g04 = 0.0;
              double g11 = 0.0, g12 = 0.0, g13 = 0.0, g14 = 0.0;
              double g22 = 0.0, g23 = 0.0, g24 = 0.0, g33 = 0.0, g34 = 0.0, g44 = 0.0;
              for (int64_t idx = i0; idx < i1; ++idx) {
                const scalar_t rv = rn[idx];
                const scalar_t d0 = rv - r0[idx], d1 = rv - r1[idx], d2 = rv - r2[idx], d3 = rv - r3[idx], d4 = rv - r4[idx];
                s_r0 += static_cast<double>(d0 * rv); s_r1 += static_cast<double>(d1 * rv);
                s_r2 += static_cast<double>(d2 * rv); s_r3 += static_cast<double>(d3 * rv); s_r4 += static_cast<double>(d4 * rv);
                g00 += static_cast<double>(d0 * d0); g01 += static_cast<double>(d0 * d1); g02 += static_cast<double>(d0 * d2); g03 += static_cast<double>(d0 * d3); g04 += static_cast<double>(d0 * d4);
                g11 += static_cast<double>(d1 * d1); g12 += static_cast<double>(d1 * d2); g13 += static_cast<double>(d1 * d3); g14 += static_cast<double>(d1 * d4);
                g22 += static_cast<double>(d2 * d2); g23 += static_cast<double>(d2 * d3); g24 += static_cast<double>(d2 * d4);
                g33 += static_cast<double>(d3 * d3); g34 += static_cast<double>(d3 * d4); g44 += static_cast<double>(d4 * d4);
              }
              dst[0] = s_r0; dst[1] = s_r1; dst[2] = s_r2; dst[3] = s_r3; dst[4] = s_r4;
              dst[5] = g00; dst[6] = g01; dst[7] = g02; dst[8] = g03; dst[9] = g04;
              dst[10] = g11; dst[11] = g12; dst[12] = g13; dst[13] = g14;
              dst[14] = g22; dst[15] = g23; dst[16] = g24; dst[17] = g33; dst[18] = g34; dst[19] = g44;
            }
          }
        });

        double rhs_v[5] = {0, 0, 0, 0, 0};
        double gram[5][5] = {{0}};
        const int n_tri = (n_cols * (n_cols + 1)) / 2;
        double tri_sum[15] = {0};
        for (int64_t c = 0; c < n_ech; ++c) {
          const double* src = ch_gram.data() + c * 20;
          for (int col = 0; col < n_cols; ++col) rhs_v[col] += src[col];
          for (int t = 0; t < n_tri; ++t) tri_sum[t] += src[5 + t];
        }
        {
          int tri = 0;
          for (int ic = 0; ic < n_cols; ++ic) {
            for (int jc = ic; jc < n_cols; ++jc) {
              const double v = tri_sum[tri++];
              gram[ic][jc] = v;
              gram[jc][ic] = v;
            }
            gram[ic][ic] += 1e-10;
          }
        }

        // Jacobi-equilibrated Gauss-Jordan solve for <= 5x5 SPD system
        double d_inv[5];
        double M_aug[5][6];
        for (int ic = 0; ic < n_cols; ++ic) {
          d_inv[ic] = 1.0 / std::sqrt(std::max(gram[ic][ic], 1e-30));
        }
        for (int ic = 0; ic < n_cols; ++ic) {
          for (int jc = 0; jc < n_cols; ++jc) {
            M_aug[ic][jc] = gram[ic][jc] * d_inv[ic] * d_inv[jc];
          }
          M_aug[ic][n_cols] = rhs_v[ic] * d_inv[ic];
        }
        for (int piv = 0; piv < n_cols; ++piv) {
          const double diag = M_aug[piv][piv];
          const double inv_diag = (std::abs(diag) > 1e-30) ? (1.0 / diag) : 0.0;
          for (int jc = 0; jc <= n_cols; ++jc) M_aug[piv][jc] *= inv_diag;
          for (int ic = 0; ic < n_cols; ++ic) {
            if (ic == piv) continue;
            const double fac = M_aug[ic][piv];
            for (int jc = 0; jc <= n_cols; ++jc) {
              M_aug[ic][jc] -= fac * M_aug[piv][jc];
            }
          }
        }
        scalar_t gam[5] = {0, 0, 0, 0, 0};
        for (int ic = 0; ic < n_cols; ++ic) {
          gam[ic] = static_cast<scalar_t>(M_aug[ic][n_cols] * d_inv[ic]);
        }

        // Flat SIMD-vectorizable linear combination -> v_nxt, then face-only zeroing
        const scalar_t g_sum = gam[0] + (n_cols > 1 ? gam[1] : static_cast<scalar_t>(0))
                             + (n_cols > 2 ? gam[2] : static_cast<scalar_t>(0))
                             + (n_cols > 3 ? gam[3] : static_cast<scalar_t>(0))
                             + (n_cols > 4 ? gam[4] : static_cast<scalar_t>(0));
        const scalar_t w_gn = static_cast<scalar_t>(1) - g_sum;
        const scalar_t w_rn = -g_sum;
        at::parallel_for(0, n_elem, 16384, [&](int64_t i0, int64_t i1) {
          if (n_cols == 1) {
            const scalar_t c0 = gam[0];
            for (int64_t idx = i0; idx < i1; ++idx) {
              v_nxt[idx] = w_gn * gn[idx] + w_rn * rn[idx] + c0 * (g0[idx] + r0[idx]);
            }
          } else if (n_cols == 2) {
            const scalar_t c0 = gam[0], c1 = gam[1];
            for (int64_t idx = i0; idx < i1; ++idx) {
              v_nxt[idx] = w_gn * gn[idx] + w_rn * rn[idx]
                         + c0 * (g0[idx] + r0[idx]) + c1 * (g1[idx] + r1[idx]);
            }
          } else if (n_cols == 3) {
            const scalar_t c0 = gam[0], c1 = gam[1], c2 = gam[2];
            for (int64_t idx = i0; idx < i1; ++idx) {
              v_nxt[idx] = w_gn * gn[idx] + w_rn * rn[idx]
                         + c0 * (g0[idx] + r0[idx]) + c1 * (g1[idx] + r1[idx]) + c2 * (g2[idx] + r2[idx]);
            }
          } else if (n_cols == 4) {
            const scalar_t c0 = gam[0], c1 = gam[1], c2 = gam[2], c3 = gam[3];
            for (int64_t idx = i0; idx < i1; ++idx) {
              v_nxt[idx] = w_gn * gn[idx] + w_rn * rn[idx]
                         + c0 * (g0[idx] + r0[idx]) + c1 * (g1[idx] + r1[idx])
                         + c2 * (g2[idx] + r2[idx]) + c3 * (g3[idx] + r3[idx]);
            }
          } else {
            const scalar_t c0 = gam[0], c1 = gam[1], c2 = gam[2], c3 = gam[3], c4 = gam[4];
            for (int64_t idx = i0; idx < i1; ++idx) {
              v_nxt[idx] = w_gn * gn[idx] + w_rn * rn[idx]
                         + c0 * (g0[idx] + r0[idx]) + c1 * (g1[idx] + r1[idx])
                         + c2 * (g2[idx] + r2[idx]) + c3 * (g3[idx] + r3[idx]) + c4 * (g4[idx] + r4[idx]);
            }
          }
        });
        zero_faces_vec3(v_nxt, nullptr, nullptr);

        // Evaluate candidate residual (and reuse directly on next iteration if accepted!)
        double cand_max = 0.0, cand_mean = 0.0, cand_rsq = 0.0;
        eval_residual(ub, v_nxt, xbb, err_cand.get(), sn_cand.get(), cand_max, cand_mean, cand_rsq);

        if (cand_rsq <= cur_rsq * 1.21) {
          std::swap(v_cur, v_nxt);
          err_cur.swap(err_cand);
          sn_cur.swap(sn_cand);
          cur_max = cand_max;
          cur_mean = cand_mean;
          cur_rsq = cand_rsq;
          cached_valid = true;
        } else {
          std::memcpy(v_cur, gk_ptr, static_cast<size_t>(n_elem) * sizeof(scalar_t));
          cached_valid = false;
        }
      }

      std::memcpy(vb_out, v_cur, static_cast<size_t>(n_elem) * sizeof(scalar_t));
    }
  });

  // Reconstruct exact batched convergence metadata matching update_inverse_field_nd_anderson
  bool all_done = true;
  int64_t max_cs = 0;
  for (int64_t b = 0; b < B; ++b) {
    if (!done_b[b]) all_done = false;
    if (conv_step_b[b] > max_cs) max_cs = conv_step_b[b];
  }
  bool converged = false;
  int64_t steps_taken = steps;
  if (all_done && can_converge) {
    for (int64_t it = max_cs; it < steps; ++it) {
      if (should_check_at(it)) {
        converged = true;
        steps_taken = max_cs;
        break;
      }
    }
  }

  return std::make_tuple(v_out, steps_taken, converged);
}

torch::Tensor dilate_mask_l1_3d_cpu(const torch::Tensor& mask, int64_t radius) {
  TORCH_CHECK(mask.dim() == 4, "dilate_mask_l1_3d_cpu expects (B, Z, Y, X) tensor");
  if (radius <= 0 || mask.numel() == 0) {
    return mask.to(torch::kBool).clone();
  }
  auto cur = mask.to(torch::kUInt8).contiguous();
  const int64_t B = cur.size(0);
  const int64_t Z = cur.size(1);
  const int64_t Y = cur.size(2);
  const int64_t X = cur.size(3);
  const int64_t YX = Y * X;
  const int64_t ZYX = Z * YX;

  auto nxt = torch::empty_like(cur);

  // Single-pass Manhattan |dz|+|dy|+|dx| <= r for r <= 2; iterate r=2/1 passes for larger r.
  int64_t rem = radius;
  while (rem > 0) {
    const int r_step = (rem >= 2) ? 2 : 1;
    const uint8_t* __restrict__ src_all = cur.data_ptr<uint8_t>();
    uint8_t* __restrict__ dst_all = nxt.data_ptr<uint8_t>();

    for (int64_t b = 0; b < B; ++b) {
      const uint8_t* __restrict__ src = src_all + b * ZYX;
      uint8_t* __restrict__ dst = dst_all + b * ZYX;

      // Track non-empty z-slices to skip all-zero slabs in O(1)
      std::vector<uint8_t> z_has(static_cast<size_t>(Z), 0);
      at::parallel_for(0, Z, 1, [&](int64_t zb, int64_t ze) {
        for (int64_t iz = zb; iz < ze; ++iz) {
          const uint8_t* p = src + iz * YX;
          uint8_t any_nz = 0;
          for (int64_t k = 0; k < YX; ++k) {
            if (p[k]) {
              any_nz = 1;
              break;
            }
          }
          z_has[static_cast<size_t>(iz)] = any_nz;
        }
      });

      at::parallel_for(0, Z, 2, [&](int64_t zb, int64_t ze) {
        for (int64_t iz = zb; iz < ze; ++iz) {
          uint8_t* __restrict__ d_slice = dst + iz * YX;
          bool near_active = false;
          const int64_t z_lo = std::max<int64_t>(0, iz - r_step);
          const int64_t z_hi = std::min<int64_t>(Z - 1, iz + r_step);
          for (int64_t zz = z_lo; zz <= z_hi; ++zz) {
            if (z_has[static_cast<size_t>(zz)]) {
              near_active = true;
              break;
            }
          }
          if (!near_active) {
            std::memset(d_slice, 0, static_cast<size_t>(YX));
            continue;
          }

          if (r_step == 1) {
            const uint8_t* __restrict__ s0 = src + iz * YX;
            const uint8_t* __restrict__ szm = (iz > 0) ? (src + (iz - 1) * YX) : nullptr;
            const uint8_t* __restrict__ szp = (iz + 1 < Z) ? (src + (iz + 1) * YX) : nullptr;
            for (int64_t iy = 0; iy < Y; ++iy) {
              const int64_t row = iy * X;
              const uint8_t* __restrict__ r0 = s0 + row;
              const uint8_t* __restrict__ rym = (iy > 0) ? (s0 + (iy - 1) * X) : nullptr;
              const uint8_t* __restrict__ ryp = (iy + 1 < Y) ? (s0 + (iy + 1) * X) : nullptr;
              const uint8_t* __restrict__ rzm = szm ? (szm + row) : nullptr;
              const uint8_t* __restrict__ rzp = szp ? (szp + row) : nullptr;
              uint8_t* __restrict__ dr = d_slice + row;
              for (int64_t ix = 0; ix < X; ++ix) {
                uint8_t v = r0[ix];
                if (!v && ix > 0) v = r0[ix - 1];
                if (!v && ix + 1 < X) v = r0[ix + 1];
                if (!v && rym) v = rym[ix];
                if (!v && ryp) v = ryp[ix];
                if (!v && rzm) v = rzm[ix];
                if (!v && rzp) v = rzp[ix];
                dr[ix] = v ? 1 : 0;
              }
            }
          } else {
            // Exact single-pass Manhattan L1 radius = 2 (25-point diamond)
            for (int64_t iy = 0; iy < Y; ++iy) {
              uint8_t* __restrict__ dr = d_slice + iy * X;
              for (int64_t ix = 0; ix < X; ++ix) {
                uint8_t hit = 0;
                for (int dz = -2; dz <= 2 && !hit; ++dz) {
                  const int64_t zz = iz + dz;
                  if (zz < 0 || zz >= Z || !z_has[static_cast<size_t>(zz)]) continue;
                  const int rem_y = 2 - std::abs(dz);
                  const uint8_t* __restrict__ sz_p = src + zz * YX;
                  for (int dy = -rem_y; dy <= rem_y && !hit; ++dy) {
                    const int64_t yy = iy + dy;
                    if (yy < 0 || yy >= Y) continue;
                    const int rem_x = rem_y - std::abs(dy);
                    const int64_t x0 = std::max<int64_t>(0, ix - rem_x);
                    const int64_t x1 = std::min<int64_t>(X - 1, ix + rem_x);
                    const uint8_t* __restrict__ rp = sz_p + yy * X;
                    for (int64_t xx = x0; xx <= x1; ++xx) {
                      if (rp[xx]) {
                        hit = 1;
                        break;
                      }
                    }
                  }
                }
                dr[ix] = hit;
              }
            }
          }
        }
      });
    }

    std::swap(cur, nxt);
    rem -= r_step;
  }

  return cur.to(torch::kBool);
}

}  // namespace syntx_aot
