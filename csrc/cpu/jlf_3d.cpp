#include "../syntx_ops.h"

#include <ATen/Parallel.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace syntx_aot {

namespace {

constexpr int kMaxJlfK = 64;

// Solve M_reg * w = 1 via Cholesky for K x K symmetric matrix (K <= 64).
// Returns true if all pivots > 1e-12, false otherwise.
inline bool solve_cholesky_ones_kxk(
    const double* __restrict__ M_reg,
    int K,
    double* __restrict__ w_out) {
  double L[kMaxJlfK * kMaxJlfK];
  for (int j = 0; j < K; ++j) {
    double s = M_reg[j * K + j];
    for (int k = 0; k < j; ++k) {
      const double ljk = L[j * K + k];
      s -= ljk * ljk;
    }
    if (!(s > 1e-12)) {
      return false;
    }
    const double d = std::sqrt(s);
    L[j * K + j] = d;
    const double inv_d = 1.0 / d;
    for (int i = j + 1; i < K; ++i) {
      double si = M_reg[i * K + j];
      for (int k = 0; k < j; ++k) {
        si -= L[i * K + k] * L[j * K + k];
      }
      L[i * K + j] = si * inv_d;
    }
  }

  double y[kMaxJlfK];
  for (int i = 0; i < K; ++i) {
    double s = 1.0;
    for (int k = 0; k < i; ++k) {
      s -= L[i * K + k] * y[k];
    }
    y[i] = s / L[i * K + i];
  }

  for (int i = K - 1; i >= 0; --i) {
    double s = y[i];
    for (int k = i + 1; k < K; ++k) {
      s -= L[k * K + i] * w_out[k];
    }
    w_out[i] = s / L[i * K + i];
  }
  return true;
}

inline bool wang_weights_from_gram(
    double* __restrict__ G,  // K x K symmetric in-place
    int K,
    double beta,
    double rho,
    bool nonnegative,
    double p_eff,
    double shrink_c,
    float* __restrict__ w_km_out,
    int64_t mx_stride,
    int64_t m_col) {
  // 1. Empirical-Bayes shrinkage toward equal atlases when p_eff > 0 and K >= 2
  if (p_eff > 0.0 && K >= 2) {
    double d_sum = 0.0;
    for (int i = 0; i < K; ++i) {
      d_sum += G[i * K + i];
    }
    const double d_mean = d_sum / static_cast<double>(K);
    double var_sum = 0.0;
    for (int i = 0; i < K; ++i) {
      const double diff = G[i * K + i] - d_mean;
      var_sum += diff * diff;
    }
    const double obs_var = var_sum / static_cast<double>(K - 1);
    const double samp_var = (2.0 / p_eff) * d_mean * d_mean;
    const double lam = std::clamp(shrink_c * samp_var / std::max(obs_var, 1e-30), 0.0, 1.0);

    double tot_sum = 0.0;
    for (int i = 0; i < K * K; ++i) {
      tot_sum += G[i];
    }
    const double off_mean = (tot_sum - d_sum) / static_cast<double>(K * (K - 1));
    const double om_lam = 1.0 - lam;
    for (int i = 0; i < K; ++i) {
      for (int j = 0; j < K; ++j) {
        const double tgt = (i == j) ? d_mean : off_mean;
        G[i * K + j] = om_lam * G[i * K + j] + lam * tgt;
      }
    }
  }

  // 2. M = clamp_min(G, 1e-12)^beta, scaled by mean diagonal + (rho + 1e-6) * I
  double Mp[kMaxJlfK * kMaxJlfK];
  double diag_sum = 0.0;
  for (int i = 0; i < K; ++i) {
    for (int j = i; j < K; ++j) {
      const double g_clamped = std::max(G[i * K + j], 1e-12);
      const double val = std::pow(g_clamped, beta);
      Mp[i * K + j] = val;
      Mp[j * K + i] = val;
    }
    diag_sum += Mp[i * K + i];
  }
  const double inv_dm = 1.0 / std::max(diag_sum / static_cast<double>(K), 1e-30);
  const double ridge = rho + 1e-6;
  for (int i = 0; i < K; ++i) {
    for (int j = 0; j < K; ++j) {
      Mp[i * K + j] = Mp[i * K + j] * inv_dm + ((i == j) ? ridge : 0.0);
    }
  }

  double w[kMaxJlfK];
  if (!solve_cholesky_ones_kxk(Mp, K, w)) {
    const float u_val = 1.0f / static_cast<float>(K);
    for (int i = 0; i < K; ++i) {
      w_km_out[i * mx_stride + m_col] = u_val;
    }
    return false;
  }

  double w_sum = 0.0;
  for (int i = 0; i < K; ++i) {
    if (nonnegative && w[i] < 0.0) {
      w[i] = 0.0;
    }
    w_sum += w[i];
  }
  if (w_sum < 1e-6) {
    const float u_val = 1.0f / static_cast<float>(K);
    for (int i = 0; i < K; ++i) {
      w_km_out[i * mx_stride + m_col] = u_val;
    }
  } else {
    const double inv_s = 1.0 / std::max(w_sum, 1e-7);
    for (int i = 0; i < K; ++i) {
      w_km_out[i * mx_stride + m_col] = static_cast<float>(w[i] * inv_s);
    }
  }
  return true;
}

// Fast O(1)-per-voxel 3D box sum with zero padding on (n0, n1, n2) float buffer
void box_sum_3d_zero_pad_f64(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int64_t n0,
    int64_t n1,
    int64_t n2,
    int64_t rad,
    std::vector<double>& tmp1,
    std::vector<double>& tmp2) {
  const int64_t n_tot = n0 * n1 * n2;
  tmp1.resize(static_cast<size_t>(n_tot));
  tmp2.resize(static_cast<size_t>(n_tot));
  const int64_t s12 = n1 * n2;

  // Pass 1: along axis 2 (stride 1)
  std::vector<double> pref(static_cast<size_t>(std::max({n0, n1, n2}) + 1));
  for (int64_t i01 = 0; i01 < n0 * n1; ++i01) {
    const float* r_in = src + i01 * n2;
    double* r_out = tmp1.data() + i01 * n2;
    pref[0] = 0.0;
    for (int64_t z = 0; z < n2; ++z) {
      pref[z + 1] = pref[z] + static_cast<double>(r_in[z]);
    }
    for (int64_t z = 0; z < n2; ++z) {
      const int64_t lo = std::max<int64_t>(0, z - rad);
      const int64_t hi = std::min<int64_t>(n2 - 1, z + rad);
      r_out[z] = pref[hi + 1] - pref[lo];
    }
  }

  // Pass 2: along axis 1 (stride n2)
  std::vector<double> p2(static_cast<size_t>((n1 + 1) * n2), 0.0);
  for (int64_t x = 0; x < n0; ++x) {
    const double* sl_in = tmp1.data() + x * s12;
    double* sl_out = tmp2.data() + x * s12;
    std::fill(p2.begin(), p2.begin() + n2, 0.0);
    for (int64_t y = 0; y < n1; ++y) {
      const double* row = sl_in + y * n2;
      const double* pp = p2.data() + y * n2;
      double* pc = p2.data() + (y + 1) * n2;
      for (int64_t z = 0; z < n2; ++z) {
        pc[z] = pp[z] + row[z];
      }
    }
    for (int64_t y = 0; y < n1; ++y) {
      const int64_t lo = std::max<int64_t>(0, y - rad);
      const int64_t hi = std::min<int64_t>(n1 - 1, y + rad);
      const double* phi = p2.data() + (hi + 1) * n2;
      const double* plo = p2.data() + lo * n2;
      double* row_o = sl_out + y * n2;
      for (int64_t z = 0; z < n2; ++z) {
        row_o[z] = phi[z] - plo[z];
      }
    }
  }

  // Pass 3: along axis 0 (stride n1 * n2), tiled 64 columns in L1
  constexpr int64_t kCol = 64;
  std::vector<double> p3(static_cast<size_t>((n0 + 1) * kCol), 0.0);
  for (int64_t c0 = 0; c0 < s12; c0 += kCol) {
    const int64_t cw = std::min<int64_t>(kCol, s12 - c0);
    std::fill(p3.begin(), p3.begin() + cw, 0.0);
    for (int64_t x = 0; x < n0; ++x) {
      const double* row = tmp2.data() + x * s12 + c0;
      const double* pp = p3.data() + x * kCol;
      double* pc = p3.data() + (x + 1) * kCol;
      for (int64_t dc = 0; dc < cw; ++dc) {
        pc[dc] = pp[dc] + row[dc];
      }
    }
    for (int64_t x = 0; x < n0; ++x) {
      const int64_t lo = std::max<int64_t>(0, x - rad);
      const int64_t hi = std::min<int64_t>(n0 - 1, x + rad);
      const double* phi = p3.data() + (hi + 1) * kCol;
      const double* plo = p3.data() + lo * kCol;
      float* row_o = dst + x * s12 + c0;
      for (int64_t dc = 0; dc < cw; ++dc) {
        row_o[dc] = static_cast<float>(phi[dc] - plo[dc]);
      }
    }
  }
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> jlf_local_patch_search_3d_cpu(
    const torch::Tensor& target_ext,
    const torch::Tensor& atlases_ext,
    const torch::Tensor& offsets_i32,
    const torch::Tensor& eval_idx,
    int64_t n0,
    int64_t n1,
    int64_t n2,
    int64_t margin,
    int64_t rad) {
  TORCH_CHECK(target_ext.dim() == 3 && atlases_ext.dim() == 4, "jlf_local_patch_search_3d_cpu expects 3D target and 4D atlases");
  TORCH_CHECK(offsets_i32.dim() == 2 && offsets_i32.size(1) == 3, "offsets_i32 must be (N_off, 3)");

  auto t_c = target_ext.to(torch::kFloat32).cpu().contiguous();
  auto a_c = atlases_ext.to(torch::kFloat32).cpu().contiguous();
  auto off_c = offsets_i32.to(torch::kInt32).cpu().contiguous();
  auto eidx_c = eval_idx.to(torch::kInt64).cpu().contiguous();

  const int64_t K = a_c.size(0);
  const int64_t E0 = t_c.size(0);
  const int64_t E1 = t_c.size(1);
  const int64_t E2 = t_c.size(2);
  const int64_t n_off = off_c.size(0);
  const int64_t n_sub = n0 * n1 * n2;
  const int64_t m_eval = eidx_c.numel();

  auto sel_a = torch::empty({K, n0, n1, n2}, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU));
  auto sel_o = torch::zeros({K, n0, n1, n2}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU));
  if (K == 0 || n_sub == 0) {
    return std::make_tuple(sel_a, sel_o);
  }

  const float* __restrict__ tp = t_c.data_ptr<float>();
  const float* __restrict__ ap = a_c.data_ptr<float>();
  const int32_t* __restrict__ offp = off_c.data_ptr<int32_t>();
  const int64_t* __restrict__ eidp = eidx_c.data_ptr<int64_t>();
  float* __restrict__ sel_ap = sel_a.data_ptr<float>();
  int32_t* __restrict__ sel_op = sel_o.data_ptr<int32_t>();

  const int64_t e_s0 = E1 * E2;
  const int64_t e_vol = E0 * e_s0;
  const int64_t s_s0 = n1 * n2;

  // Initialize sel_a to unshifted (0,0,0) crop so consensus voxels outside eval_idx have exact intensity
  at::parallel_for(0, K * n0, 4, [&](int64_t begin, int64_t end) {
    for (int64_t kx = begin; kx < end; ++kx) {
      const int64_t k = kx / n0;
      const int64_t x0 = kx - k * n0;
      for (int64_t x1 = 0; x1 < n1; ++x1) {
        const float* src = ap + k * e_vol + (x0 + margin) * e_s0 + (x1 + margin) * E2 + margin;
        float* dst = sel_ap + k * n_sub + x0 * s_s0 + x1 * n2;
        std::copy(src, src + n2, dst);
      }
    }
  });

  if (m_eval == 0 || n_off <= 1) {
    return std::make_tuple(sel_a, sel_o);
  }

  const int64_t P = (2 * rad + 1) * (2 * rad + 1) * (2 * rad + 1);
  std::vector<int64_t> shift_flat(static_cast<size_t>(n_off));
  for (int64_t oi = 0; oi < n_off; ++oi) {
    shift_flat[oi] =
        static_cast<int64_t>(offp[oi * 3 + 0]) * e_s0 +
        static_cast<int64_t>(offp[oi * 3 + 1]) * E2 +
        static_cast<int64_t>(offp[oi * 3 + 2]);
  }

  if (m_eval * P <= 3 * n_sub) {
    // Sparse xidx/ROI direct SIMD patch search: evaluates ONLY the m_eval candidate indices!
    at::parallel_for(0, m_eval, 64, [&](int64_t mb, int64_t me) {
      std::vector<float> t_patch(static_cast<size_t>(P));
      std::vector<int64_t> rel_off(static_cast<size_t>(P));

      for (int64_t m = mb; m < me; ++m) {
        const int64_t v = eidp[m];
        const int64_t x0 = v / s_s0;
        const int64_t rem = v - x0 * s_s0;
        const int64_t x1 = rem / n2;
        const int64_t x2 = rem - x1 * n2;
        const int64_t base = (x0 + margin) * e_s0 + (x1 + margin) * E2 + (x2 + margin);

        // Gather in-bounds sub_shape patch taps (matching zero-padded _box_sum on sub_shape!)
        int p_cnt = 0;
        for (int64_t d0 = -rad; d0 <= rad; ++d0) {
          const int64_t y0 = x0 + d0;
          if (y0 < 0 || y0 >= n0) continue;
          for (int64_t d1 = -rad; d1 <= rad; ++d1) {
            const int64_t y1 = x1 + d1;
            if (y1 < 0 || y1 >= n1) continue;
            for (int64_t d2 = -rad; d2 <= rad; ++d2) {
              const int64_t y2 = x2 + d2;
              if (y2 < 0 || y2 >= n2) continue;
              const int64_t ro = d0 * e_s0 + d1 * E2 + d2;
              rel_off[p_cnt] = ro;
              t_patch[p_cnt] = tp[base + ro];
              ++p_cnt;
            }
          }
        }

        for (int64_t k = 0; k < K; ++k) {
          const float* __restrict__ ak = ap + k * e_vol;
          float best_ssd = std::numeric_limits<float>::infinity();
          int32_t best_oi = 0;

          for (int64_t oi = 0; oi < n_off; ++oi) {
            const float* __restrict__ a_center = ak + base + shift_flat[oi];
            float ssd = 0.0f;
            for (int p = 0; p < p_cnt; ++p) {
              const float d = a_center[rel_off[p]] - t_patch[p];
              ssd += d * d;
            }
            if (ssd < best_ssd) {
              best_ssd = ssd;
              best_oi = static_cast<int32_t>(oi);
            }
          }

          sel_op[k * n_sub + v] = best_oi;
          sel_ap[k * n_sub + v] = ak[base + shift_flat[best_oi]];
        }
      }
    });
  } else {
    // Dense ROI O(1)-per-voxel 3D sliding box-sum search parallelized across atlases K
    std::vector<float> t_sub(static_cast<size_t>(n_sub));
    for (int64_t x0 = 0; x0 < n0; ++x0) {
      for (int64_t x1 = 0; x1 < n1; ++x1) {
        const float* src = tp + (x0 + margin) * e_s0 + (x1 + margin) * E2 + margin;
        std::copy(src, src + n2, t_sub.data() + x0 * s_s0 + x1 * n2);
      }
    }

    at::parallel_for(0, K, 1, [&](int64_t kb, int64_t ke) {
      std::vector<float> sq_diff(static_cast<size_t>(n_sub));
      std::vector<float> ssd_vol(static_cast<size_t>(n_sub));
      std::vector<float> best_ssd(static_cast<size_t>(m_eval));
      std::vector<double> tmp1, tmp2;

      for (int64_t k = kb; k < ke; ++k) {
        const float* __restrict__ ak = ap + k * e_vol;
        float* __restrict__ sk_a = sel_ap + k * n_sub;
        int32_t* __restrict__ sk_o = sel_op + k * n_sub;
        std::fill(best_ssd.begin(), best_ssd.end(), std::numeric_limits<float>::infinity());

        for (int64_t oi = 0; oi < n_off; ++oi) {
          const int64_t o0 = offp[oi * 3 + 0];
          const int64_t o1 = offp[oi * 3 + 1];
          const int64_t o2 = offp[oi * 3 + 2];

          for (int64_t x0 = 0; x0 < n0; ++x0) {
            for (int64_t x1 = 0; x1 < n1; ++x1) {
              const float* a_row = ak + (x0 + margin + o0) * e_s0 + (x1 + margin + o1) * E2 + (margin + o2);
              const float* t_row = t_sub.data() + x0 * s_s0 + x1 * n2;
              float* d_row = sq_diff.data() + x0 * s_s0 + x1 * n2;
              for (int64_t x2 = 0; x2 < n2; ++x2) {
                const float diff = a_row[x2] - t_row[x2];
                d_row[x2] = diff * diff;
              }
            }
          }

          box_sum_3d_zero_pad_f64(sq_diff.data(), ssd_vol.data(), n0, n1, n2, rad, tmp1, tmp2);

          const int64_t sf = shift_flat[oi];
          for (int64_t m = 0; m < m_eval; ++m) {
            const int64_t v = eidp[m];
            const float s = ssd_vol[v];
            if (s < best_ssd[m]) {
              best_ssd[m] = s;
              sk_o[v] = static_cast<int32_t>(oi);
              const int64_t x0 = v / s_s0;
              const int64_t rem = v - x0 * s_s0;
              const int64_t x1 = rem / n2;
              const int64_t x2 = rem - x1 * n2;
              const int64_t base = (x0 + margin) * e_s0 + (x1 + margin) * E2 + (x2 + margin);
              sk_a[v] = ak[base + sf];
            }
          }
        }
      }
    });
  }

  return std::make_tuple(sel_a, sel_o);
}

std::tuple<torch::Tensor, torch::Tensor> jlf_sparse_cov_shrink_cholesky_3d_cpu(
    const torch::Tensor& target_vol,
    const torch::Tensor& atlases_vol,
    const c10::optional<torch::Tensor>& off_ids_i32,
    const c10::optional<torch::Tensor>& offsets_i32,
    const torch::Tensor& xidx,
    int64_t n0,
    int64_t n1,
    int64_t n2,
    int64_t margin,
    int64_t rad,
    int64_t mode_code,
    double beta,
    double rho,
    bool nonnegative,
    bool patch_norm,
    double shrink_c) {
  TORCH_CHECK(target_vol.dim() == 3 && atlases_vol.dim() == 4, "jlf_sparse_cov_shrink_cholesky_3d_cpu expects 3D and 4D tensors");
  const int64_t K = atlases_vol.size(0);
  TORCH_CHECK(K >= 1 && K <= kMaxJlfK, "jlf_sparse_cov_shrink_cholesky_3d_cpu supports 1 <= K <= 64, got ", K);

  auto t_c = target_vol.to(torch::kFloat32).cpu().contiguous();
  auto a_c = atlases_vol.to(torch::kFloat32).cpu().contiguous();
  auto xi_c = xidx.to(torch::kInt64).cpu().contiguous();

  const int64_t MX = xi_c.numel();
  auto w_km = torch::empty({K, MX}, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU));
  auto bad_mask = torch::zeros({MX}, torch::TensorOptions().dtype(torch::kBool).device(torch::kCPU));
  if (MX == 0) {
    return std::make_tuple(w_km, bad_mask);
  }

  const int64_t E0 = t_c.size(0);
  const int64_t E1 = t_c.size(1);
  const int64_t E2 = t_c.size(2);
  const int64_t e_s0 = E1 * E2;
  const int64_t e_vol = E0 * e_s0;
  const int64_t s_s0 = n1 * n2;
  const int64_t n_sub = n0 * s_s0;
  const int64_t w_dim = 2 * rad + 1;
  const int64_t P_full = w_dim * w_dim * w_dim;
  const double kernel_vol = static_cast<double>(P_full);

  const bool has_offsets =
      (margin > 0) &&
      off_ids_i32.has_value() && off_ids_i32->defined() &&
      offsets_i32.has_value() && offsets_i32->defined();

  torch::Tensor oid_c, off_c;
  const int32_t* __restrict__ oid_ptr = nullptr;
  std::vector<int64_t> shift_flat;
  if (has_offsets) {
    oid_c = off_ids_i32->to(torch::kInt32).cpu().contiguous();
    off_c = offsets_i32->to(torch::kInt32).cpu().contiguous();
    TORCH_CHECK(oid_c.numel() == K * n_sub, "off_ids_i32 numel mismatch");
    oid_ptr = oid_c.data_ptr<int32_t>();
    const int64_t n_off = off_c.size(0);
    const int32_t* op = off_c.data_ptr<int32_t>();
    shift_flat.resize(static_cast<size_t>(n_off));
    for (int64_t oi = 0; oi < n_off; ++oi) {
      shift_flat[oi] =
          static_cast<int64_t>(op[oi * 3 + 0]) * e_s0 +
          static_cast<int64_t>(op[oi * 3 + 1]) * E2 +
          static_cast<int64_t>(op[oi * 3 + 2]);
    }
  }

  std::vector<int64_t> full_patch_off(static_cast<size_t>(P_full));
  {
    int idx = 0;
    for (int64_t d0 = -rad; d0 <= rad; ++d0) {
      for (int64_t d1 = -rad; d1 <= rad; ++d1) {
        for (int64_t d2 = -rad; d2 <= rad; ++d2) {
          full_patch_off[idx++] = d0 * e_s0 + d1 * E2 + d2;
        }
      }
    }
  }

  const float* __restrict__ tp = t_c.data_ptr<float>();
  const float* __restrict__ ap = a_c.data_ptr<float>();
  const int64_t* __restrict__ xip = xi_c.data_ptr<int64_t>();
  float* __restrict__ wp = w_km.data_ptr<float>();
  bool* __restrict__ bp = bad_mask.data_ptr<bool>();

  at::parallel_for(0, MX, 128, [&](int64_t mb, int64_t me) {
    std::vector<double> t_buf(static_cast<size_t>(P_full));
    std::vector<double> a_buf(static_cast<size_t>(K * P_full));
    std::vector<int64_t> valid_off(static_cast<size_t>(P_full));
    double G[kMaxJlfK * kMaxJlfK];

    for (int64_t m = mb; m < me; ++m) {
      const int64_t v = xip[m];
      const int64_t x0 = v / s_s0;
      const int64_t rem = v - x0 * s_s0;
      const int64_t x1 = rem / n2;
      const int64_t x2 = rem - x1 * n2;

      if (has_offsets) {
        // Shifted-patch r_search > 0 regime (_gather_weights): all P_full taps in ext_shape are valid
        const int64_t base = (x0 + margin) * e_s0 + (x1 + margin) * E2 + (x2 + margin);
        for (int64_t p = 0; p < P_full; ++p) {
          t_buf[p] = static_cast<double>(tp[base + full_patch_off[p]]);
        }
        for (int64_t k = 0; k < K; ++k) {
          const int32_t oi = oid_ptr[k * n_sub + v];
          const float* __restrict__ ak_src = ap + k * e_vol + base + shift_flat[oi];
          double* __restrict__ ak_dst = a_buf.data() + k * P_full;
          for (int64_t p = 0; p < P_full; ++p) {
            ak_dst[p] = static_cast<double>(ak_src[full_patch_off[p]]);
          }
        }

        if (mode_code == 1) {  // "patch" LNCC
          double ts = 0.0, t2s = 0.0;
          for (int64_t p = 0; p < P_full; ++p) {
            ts += t_buf[p];
            t2s += t_buf[p] * t_buf[p];
          }
          const double t_var = std::max(t2s - ts * ts / kernel_vol, 1e-4);
          double w_loc[kMaxJlfK];
          double w_sum = 0.0;
          for (int64_t k = 0; k < K; ++k) {
            const double* ak = a_buf.data() + k * P_full;
            double as = 0.0, a2s = 0.0, tas = 0.0;
            for (int64_t p = 0; p < P_full; ++p) {
              as += ak[p];
              a2s += ak[p] * ak[p];
              tas += ak[p] * t_buf[p];
            }
            const double p_var = std::max(a2s - as * as / kernel_vol, 1e-4);
            const double ncc = std::max(0.0, (tas - as * ts / kernel_vol) / (std::sqrt(t_var * p_var) + 1e-4));
            w_loc[k] = std::pow(ncc, beta) + 1e-6;
            w_sum += w_loc[k];
          }
          for (int64_t k = 0; k < K; ++k) {
            wp[k * MX + m] = static_cast<float>(w_loc[k] / w_sum);
          }
        } else {  // "joint" Wang et al.
          if (patch_norm) {
            double tm = 0.0;
            for (int64_t p = 0; p < P_full; ++p) tm += t_buf[p];
            tm /= kernel_vol;
            double tss = 0.0;
            for (int64_t p = 0; p < P_full; ++p) {
              t_buf[p] -= tm;
              tss += t_buf[p] * t_buf[p];
            }
            const double tinv = 1.0 / std::sqrt(std::max(tss, 1e-4));
            for (int64_t p = 0; p < P_full; ++p) t_buf[p] *= tinv;

            for (int64_t k = 0; k < K; ++k) {
              double* ak = a_buf.data() + k * P_full;
              double am = 0.0;
              for (int64_t p = 0; p < P_full; ++p) am += ak[p];
              am /= kernel_vol;
              double ass = 0.0;
              for (int64_t p = 0; p < P_full; ++p) {
                ak[p] -= am;
                ass += ak[p] * ak[p];
              }
              const double ainv = 1.0 / std::sqrt(std::max(ass, 1e-4));
              for (int64_t p = 0; p < P_full; ++p) {
                ak[p] = ak[p] * ainv - t_buf[p];
              }
            }
            for (int i = 0; i < K; ++i) {
              const double* ei = a_buf.data() + i * P_full;
              for (int j = i; j < K; ++j) {
                const double* ej = a_buf.data() + j * P_full;
                double dot = 0.0;
                for (int64_t p = 0; p < P_full; ++p) dot += ei[p] * ej[p];
                G[i * K + j] = dot;
                G[j * K + i] = dot;
              }
            }
            if (!wang_weights_from_gram(G, static_cast<int>(K), beta, rho, nonnegative, -1.0, shrink_c, wp, MX, m)) {
              bp[m] = true;
            }
          } else {
            for (int64_t k = 0; k < K; ++k) {
              double* ak = a_buf.data() + k * P_full;
              for (int64_t p = 0; p < P_full; ++p) {
                ak[p] = std::abs(ak[p] - t_buf[p]);
              }
            }
            const double inv_p = 1.0 / kernel_vol;
            for (int i = 0; i < K; ++i) {
              const double* ei = a_buf.data() + i * P_full;
              for (int j = i; j < K; ++j) {
                const double* ej = a_buf.data() + j * P_full;
                double dot = 0.0;
                for (int64_t p = 0; p < P_full; ++p) dot += ei[p] * ej[p];
                const double val = dot * inv_p;
                G[i * K + j] = val;
                G[j * K + i] = val;
              }
            }
            if (!wang_weights_from_gram(G, static_cast<int>(K), beta, rho, nonnegative, kernel_vol, shrink_c, wp, MX, m)) {
              bp[m] = true;
            }
          }
        }
      } else {
        // r_search == 0 regime (zero-padded sub_shape _box_sum semantics!)
        const int64_t base = (x0 + margin) * e_s0 + (x1 + margin) * E2 + (x2 + margin);
        int64_t p_valid = 0;
        for (int64_t d0 = -rad; d0 <= rad; ++d0) {
          const int64_t y0 = x0 + d0;
          if (y0 < 0 || y0 >= n0) continue;
          for (int64_t d1 = -rad; d1 <= rad; ++d1) {
            const int64_t y1 = x1 + d1;
            if (y1 < 0 || y1 >= n1) continue;
            for (int64_t d2 = -rad; d2 <= rad; ++d2) {
              const int64_t y2 = x2 + d2;
              if (y2 < 0 || y2 >= n2) continue;
              const int64_t ro = base + d0 * e_s0 + d1 * E2 + d2;
              valid_off[p_valid] = ro;
              t_buf[p_valid] = static_cast<double>(tp[ro]);
              ++p_valid;
            }
          }
        }

        for (int64_t k = 0; k < K; ++k) {
          const float* __restrict__ ak_vol = ap + k * e_vol;
          double* __restrict__ ak_dst = a_buf.data() + k * P_full;
          for (int64_t p = 0; p < p_valid; ++p) {
            ak_dst[p] = static_cast<double>(ak_vol[valid_off[p]]);
          }
        }

        if (mode_code == 1) {  // "patch" LNCC with zero-padded kernel_vol
          double ts = 0.0, t2s = 0.0;
          for (int64_t p = 0; p < p_valid; ++p) {
            ts += t_buf[p];
            t2s += t_buf[p] * t_buf[p];
          }
          const double t_var = std::max(t2s - ts * ts / kernel_vol, 1e-4);
          double w_loc[kMaxJlfK];
          double w_sum = 0.0;
          for (int64_t k = 0; k < K; ++k) {
            const double* ak = a_buf.data() + k * P_full;
            double as = 0.0, a2s = 0.0, tas = 0.0;
            for (int64_t p = 0; p < p_valid; ++p) {
              as += ak[p];
              a2s += ak[p] * ak[p];
              tas += ak[p] * t_buf[p];
            }
            const double p_var = std::max(a2s - as * as / kernel_vol, 1e-4);
            const double ncc = std::max(0.0, (tas - as * ts / kernel_vol) / (std::sqrt(t_var * p_var) + 1e-4));
            w_loc[k] = std::pow(ncc, beta) + 1e-6;
            w_sum += w_loc[k];
          }
          for (int64_t k = 0; k < K; ++k) {
            wp[k * MX + m] = static_cast<float>(w_loc[k] / w_sum);
          }
        } else if (patch_norm) {
          double st = 0.0, stt = 0.0;
          for (int64_t p = 0; p < p_valid; ++p) {
            st += t_buf[p];
            stt += t_buf[p] * t_buf[p];
          }
          const double ctt = stt - st * st / kernel_vol;
          const double s_t = std::sqrt(std::max(ctt, 1e-4));
          const double r_tt = ctt / (s_t * s_t);

          double sa[kMaxJlfK], s_a[kMaxJlfK], r_t[kMaxJlfK];
          for (int64_t k = 0; k < K; ++k) {
            const double* ak = a_buf.data() + k * P_full;
            double s1 = 0.0, s2 = 0.0, sat = 0.0;
            for (int64_t p = 0; p < p_valid; ++p) {
              s1 += ak[p];
              s2 += ak[p] * ak[p];
              sat += ak[p] * t_buf[p];
            }
            sa[k] = s1;
            const double caa = s2 - s1 * s1 / kernel_vol;
            s_a[k] = std::sqrt(std::max(caa, 1e-4));
            r_t[k] = (sat - s1 * st / kernel_vol) / (s_a[k] * s_t);
          }
          for (int i = 0; i < K; ++i) {
            const double* ai = a_buf.data() + i * P_full;
            for (int j = i; j < K; ++j) {
              const double* aj = a_buf.data() + j * P_full;
              double pij = 0.0;
              for (int64_t p = 0; p < p_valid; ++p) pij += ai[p] * aj[p];
              const double rij = (pij - sa[i] * sa[j] / kernel_vol) / (s_a[i] * s_a[j]);
              const double gval = rij - r_t[i] - r_t[j] + r_tt;
              G[i * K + j] = gval;
              G[j * K + i] = gval;
            }
          }
          if (!wang_weights_from_gram(G, static_cast<int>(K), beta, rho, nonnegative, -1.0, shrink_c, wp, MX, m)) {
            bp[m] = true;
          }
        } else {
          for (int64_t k = 0; k < K; ++k) {
            double* ak = a_buf.data() + k * P_full;
            for (int64_t p = 0; p < p_valid; ++p) {
              ak[p] = std::abs(ak[p] - t_buf[p]);
            }
          }
          const double inv_kv = 1.0 / kernel_vol;
          for (int i = 0; i < K; ++i) {
            const double* ei = a_buf.data() + i * P_full;
            for (int j = i; j < K; ++j) {
              const double* ej = a_buf.data() + j * P_full;
              double dot = 0.0;
              for (int64_t p = 0; p < p_valid; ++p) dot += ei[p] * ej[p];
              const double val = dot * inv_kv;
              G[i * K + j] = val;
              G[j * K + i] = val;
            }
          }
          const double p_eff_val = static_cast<double>(p_valid);
          if (!wang_weights_from_gram(G, static_cast<int>(K), beta, rho, nonnegative, p_eff_val, shrink_c, wp, MX, m)) {
            bp[m] = true;
          }
        }
      }
    }
  });

  return std::make_tuple(w_km, bad_mask);
}

torch::Tensor jlf_overlapping_patch_vote_3d_cpu(
    const torch::Tensor& labels_ext,
    const torch::Tensor& off_ids_i32,
    const torch::Tensor& offsets_i32,
    const torch::Tensor& w_full_kn,
    const torch::Tensor& didx,
    int64_t num_classes,
    int64_t n0,
    int64_t n1,
    int64_t n2,
    int64_t margin,
    int64_t rad) {
  TORCH_CHECK(labels_ext.dim() == 4, "labels_ext must be (K, E0, E1, E2)");
  const int64_t K = labels_ext.size(0);
  const int64_t E0 = labels_ext.size(1);
  const int64_t E1 = labels_ext.size(2);
  const int64_t E2 = labels_ext.size(3);

  auto lbl_c = labels_ext.to(torch::kInt32).cpu().contiguous();
  auto oid_c = off_ids_i32.to(torch::kInt32).cpu().contiguous();
  auto off_c = offsets_i32.to(torch::kInt32).cpu().contiguous();
  auto wf_c = w_full_kn.to(torch::kFloat32).cpu().contiguous();
  auto di_c = didx.to(torch::kInt64).cpu().contiguous();

  const int64_t M = di_c.numel();
  auto P_out = torch::zeros({M, num_classes}, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU));
  if (M == 0 || K == 0 || num_classes == 0) {
    return P_out;
  }

  const int64_t e_s0 = E1 * E2;
  const int64_t e_vol = E0 * e_s0;
  const int64_t s_s0 = n1 * n2;
  const int64_t n_sub = n0 * s_s0;
  const int64_t n_off = off_c.size(0);

  const int32_t* __restrict__ op = off_c.data_ptr<int32_t>();
  std::vector<int64_t> shift_flat(static_cast<size_t>(n_off));
  for (int64_t oi = 0; oi < n_off; ++oi) {
    shift_flat[oi] =
        static_cast<int64_t>(op[oi * 3 + 0]) * e_s0 +
        static_cast<int64_t>(op[oi * 3 + 1]) * E2 +
        static_cast<int64_t>(op[oi * 3 + 2]);
  }

  const int32_t* __restrict__ lp = lbl_c.data_ptr<int32_t>();
  const int32_t* __restrict__ oidp = oid_c.data_ptr<int32_t>();
  const float* __restrict__ wp = wf_c.data_ptr<float>();
  const int64_t* __restrict__ dip = di_c.data_ptr<int64_t>();
  float* __restrict__ pp = P_out.data_ptr<float>();

  // Atomic-free pull-gather: thread m exclusively owns P_out[m, 0..num_classes-1]!
  at::parallel_for(0, M, 128, [&](int64_t mb, int64_t me) {
    for (int64_t m = mb; m < me; ++m) {
      const int64_t v = dip[m];
      const int64_t x0 = v / s_s0;
      const int64_t rem = v - x0 * s_s0;
      const int64_t x1 = rem / n2;
      const int64_t x2 = rem - x1 * n2;
      const int64_t base = (x0 + margin) * e_s0 + (x1 + margin) * E2 + (x2 + margin);
      float* __restrict__ p_row = pp + m * num_classes;

      const int64_t d0_lo = std::max<int64_t>(-rad, -x0);
      const int64_t d0_hi = std::min<int64_t>(rad, n0 - 1 - x0);
      const int64_t d1_lo = std::max<int64_t>(-rad, -x1);
      const int64_t d1_hi = std::min<int64_t>(rad, n1 - 1 - x1);
      const int64_t d2_lo = std::max<int64_t>(-rad, -x2);
      const int64_t d2_hi = std::min<int64_t>(rad, n2 - 1 - x2);

      for (int64_t d0 = d0_lo; d0 <= d0_hi; ++d0) {
        const int64_t xf0 = (x0 + d0) * s_s0;
        for (int64_t d1 = d1_lo; d1 <= d1_hi; ++d1) {
          const int64_t xf01 = xf0 + (x1 + d1) * n2;
          for (int64_t d2 = d2_lo; d2 <= d2_hi; ++d2) {
            const int64_t xf = xf01 + (x2 + d2);
            for (int64_t k = 0; k < K; ++k) {
              const float w = wp[k * n_sub + xf];
              const int32_t oi = oidp[k * n_sub + xf];
              const int32_t cls = lp[k * e_vol + base + shift_flat[oi]];
              if (cls >= 0 && cls < num_classes) {
                p_row[cls] += w;
              }
            }
          }
        }
      }
    }
  });

  return P_out;
}

}  // namespace syntx_aot
