#include "../syntx_ops.h"

#include <ATen/Parallel.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <vector>

namespace syntx_aot {

namespace {

constexpr double kPi = 3.14159265358979323846264338327950288;

inline void sym3x3_cardano_eigenvalues(const double A[3][3], double eigs_asc[3]) {
  const double p1 = A[0][1] * A[0][1] + A[0][2] * A[0][2] + A[1][2] * A[1][2];
  const double q = (A[0][0] + A[1][1] + A[2][2]) / 3.0;
  if (p1 <= 1e-30) {
    eigs_asc[0] = A[0][0];
    eigs_asc[1] = A[1][1];
    eigs_asc[2] = A[2][2];
    std::sort(eigs_asc, eigs_asc + 3);
    return;
  }
  const double d0 = A[0][0] - q;
  const double d1 = A[1][1] - q;
  const double d2 = A[2][2] - q;
  const double p2 = d0 * d0 + d1 * d1 + d2 * d2 + 2.0 * p1;
  const double p = std::sqrt(p2 / 6.0);
  if (p <= 1e-18) {
    eigs_asc[0] = eigs_asc[1] = eigs_asc[2] = q;
    return;
  }

  const double inv_p = 1.0 / p;
  const double b00 = d0 * inv_p, b01 = A[0][1] * inv_p, b02 = A[0][2] * inv_p;
  const double b11 = d1 * inv_p, b12 = A[1][2] * inv_p, b22 = d2 * inv_p;

  const double detB =
      b00 * (b11 * b22 - b12 * b12) -
      b01 * (b01 * b22 - b12 * b02) +
      b02 * (b01 * b12 - b11 * b02);
  const double r = std::clamp(0.5 * detB, -1.0, 1.0);
  const double phi = std::acos(r) / 3.0;

  const double eig2 = q + 2.0 * p * std::cos(phi);
  const double eig0 = q + 2.0 * p * std::cos(phi + (2.0 * kPi / 3.0));
  const double eig1 = 3.0 * q - eig0 - eig2;

  eigs_asc[0] = eig0;
  eigs_asc[1] = eig1;
  eigs_asc[2] = eig2;
  std::sort(eigs_asc, eigs_asc + 3);
}

struct GeomAccum {
  int64_t count = 0;
  int64_t exp_x = 0;
  int64_t exp_y = 0;
  int64_t exp_z = 0;
  int32_t min_x = std::numeric_limits<int32_t>::max();
  int32_t min_y = std::numeric_limits<int32_t>::max();
  int32_t min_z = std::numeric_limits<int32_t>::max();
  int32_t max_x = std::numeric_limits<int32_t>::min();
  int32_t max_y = std::numeric_limits<int32_t>::min();
  int32_t max_z = std::numeric_limits<int32_t>::min();
  int64_t sx = 0, sy = 0, sz = 0;
  int64_t sxx = 0, sxy = 0, sxz = 0, syy = 0, syz = 0, szz = 0;

  void merge(const GeomAccum& o) {
    if (o.count == 0) {
      return;
    }
    count += o.count;
    exp_x += o.exp_x;
    exp_y += o.exp_y;
    exp_z += o.exp_z;
    min_x = std::min(min_x, o.min_x);
    min_y = std::min(min_y, o.min_y);
    min_z = std::min(min_z, o.min_z);
    max_x = std::max(max_x, o.max_x);
    max_y = std::max(max_y, o.max_y);
    max_z = std::max(max_z, o.max_z);
    sx += o.sx;
    sy += o.sy;
    sz += o.sz;
    sxx += o.sxx;
    sxy += o.sxy;
    sxz += o.sxz;
    syy += o.syy;
    syz += o.syz;
    szz += o.szz;
  }
};

// Build sorted positive label table + dense per-voxel compact index (-1 for <= 0, 0..R-1 for positive)
std::pair<std::vector<int64_t>, std::vector<int32_t>> build_compact_labels(
    const int64_t* __restrict__ lbl_ptr,
    int64_t n_vox,
    std::vector<int64_t>* counts_out = nullptr) {
  std::vector<int64_t> chunk_max(64, 0);
  at::parallel_for(0, n_vox, 131072, [&](int64_t begin, int64_t end) {
    int64_t local_max = 0;
    for (int64_t i = begin; i < end; ++i) {
      const int64_t v = lbl_ptr[i];
      if (v > local_max) {
        local_max = v;
      }
    }
    if (local_max > 0) {
      const size_t slot = static_cast<size_t>((begin / 131072) & 63);
      int64_t prev = __atomic_load_n(&chunk_max[slot], __ATOMIC_RELAXED);
      while (local_max > prev &&
             !__atomic_compare_exchange_n(&chunk_max[slot], &prev, local_max, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
      }
    }
  });
  int64_t max_lbl = 0;
  for (int64_t v : chunk_max) {
    if (v > max_lbl) {
      max_lbl = v;
    }
  }
  if (max_lbl <= 0) {
    return {{}, {}};
  }

  std::vector<int64_t> roi_ids;
  std::vector<int32_t> compact(static_cast<size_t>(n_vox), -1);

  if (max_lbl <= 1000000) {
    std::vector<uint8_t> seen(static_cast<size_t>(max_lbl + 1), 0);
    at::parallel_for(0, n_vox, 131072, [&](int64_t begin, int64_t end) {
      for (int64_t i = begin; i < end; ++i) {
        const int64_t v = lbl_ptr[i];
        if (v > 0 && !seen[v]) {
          __atomic_store_n(&seen[v], static_cast<uint8_t>(1), __ATOMIC_RELAXED);
        }
      }
    });
    std::vector<int32_t> lut(static_cast<size_t>(max_lbl + 1), -1);
    for (int64_t l = 1; l <= max_lbl; ++l) {
      if (seen[l]) {
        lut[l] = static_cast<int32_t>(roi_ids.size());
        roi_ids.push_back(l);
      }
    }
    const int64_t n_rois = static_cast<int64_t>(roi_ids.size());
    if (counts_out) {
      counts_out->assign(static_cast<size_t>(n_rois), 0);
    }
    at::parallel_for(0, n_vox, 131072, [&](int64_t begin, int64_t end) {
      for (int64_t i = begin; i < end; ++i) {
        const int64_t v = lbl_ptr[i];
        compact[i] = (v > 0) ? lut[v] : -1;
      }
    });
    if (counts_out) {
      for (int64_t i = 0; i < n_vox; ++i) {
        const int32_t c = compact[i];
        if (c >= 0) {
          (*counts_out)[c] += 1;
        }
      }
    }
  } else {
    std::unordered_map<int64_t, int32_t> mp;
    for (int64_t i = 0; i < n_vox; ++i) {
      const int64_t v = lbl_ptr[i];
      if (v > 0 && mp.find(v) == mp.end()) {
        mp.emplace(v, 0);
        roi_ids.push_back(v);
      }
    }
    std::sort(roi_ids.begin(), roi_ids.end());
    for (size_t r = 0; r < roi_ids.size(); ++r) {
      mp[roi_ids[r]] = static_cast<int32_t>(r);
    }
    if (counts_out) {
      counts_out->assign(roi_ids.size(), 0);
    }
    for (int64_t i = 0; i < n_vox; ++i) {
      const int64_t v = lbl_ptr[i];
      if (v > 0) {
        const int32_t c = mp[v];
        compact[i] = c;
        if (counts_out) {
          (*counts_out)[c] += 1;
        }
      }
    }
  }
  return {std::move(roi_ids), std::move(compact)};
}

template <typename scalar_t>
void accumulate_timeseries_typed(
    const scalar_t* __restrict__ ts_ptr,
    const int32_t* __restrict__ compact_lbl,
    const int64_t* __restrict__ counts,
    double* __restrict__ mean_out,  // shape (n_t, n_rois) row-major
    int64_t n_vox,
    int64_t n_t,
    int64_t n_rois) {
  if (n_t == 0 || n_rois == 0) {
    return;
  }

  // Pre-extract foreground (voxel_index, compact_roi) pairs once so timepoint tiles skip all background
  std::vector<int64_t> fg_vox;
  std::vector<int32_t> fg_roi;
  fg_vox.reserve(static_cast<size_t>(n_vox / 4 + 16));
  fg_roi.reserve(static_cast<size_t>(n_vox / 4 + 16));
  for (int64_t v = 0; v < n_vox; ++v) {
    const int32_t r = compact_lbl[v];
    if (r >= 0) {
      fg_vox.push_back(v);
      fg_roi.push_back(r);
    }
  }
  const int64_t n_fg = static_cast<int64_t>(fg_vox.size());

  if (n_t >= 64) {
    // Parallelize across disjoint timepoint tiles [t0, t1): every thread visits fg_vox in
    // identical 0..n_fg-1 order -> bitwise 0.0 thread-count drift and zero cross-thread reduction!
    constexpr int64_t kTTile = 32;
    const int64_t num_t_tiles = (n_t + kTTile - 1) / kTTile;
    at::parallel_for(0, num_t_tiles, 1, [&](int64_t tb_begin, int64_t tb_end) {
      std::vector<double> tile_acc;
      for (int64_t tb = tb_begin; tb < tb_end; ++tb) {
        const int64_t t0 = tb * kTTile;
        const int64_t tw = std::min<int64_t>(kTTile, n_t - t0);
        tile_acc.assign(static_cast<size_t>(n_rois * tw), 0.0);

        for (int64_t idx = 0; idx < n_fg; ++idx) {
          const int64_t v = fg_vox[idx];
          const int32_t r = fg_roi[idx];
          const scalar_t* __restrict__ src = ts_ptr + v * n_t + t0;
          double* __restrict__ dst = tile_acc.data() + static_cast<int64_t>(r) * tw;
          for (int64_t dt = 0; dt < tw; ++dt) {
            dst[dt] += static_cast<double>(src[dt]);
          }
        }

        for (int64_t r = 0; r < n_rois; ++r) {
          const double inv_cnt = 1.0 / static_cast<double>(counts[r]);
          const double* __restrict__ acc_r = tile_acc.data() + r * tw;
          for (int64_t dt = 0; dt < tw; ++dt) {
            mean_out[(t0 + dt) * n_rois + r] = acc_r[dt] * inv_cnt;
          }
        }
      }
    });
  } else {
    // Fixed deterministic spatial chunks of 16384 foreground voxels -> 0.0 thread-count drift even for T=1..63!
    constexpr int64_t kVChunk = 16384;
    const int64_t num_chunks = std::max<int64_t>(1, (n_fg + kVChunk - 1) / kVChunk);
    const int64_t rt = n_rois * n_t;
    std::vector<double> chunk_sums(static_cast<size_t>(num_chunks * rt), 0.0);

    at::parallel_for(0, num_chunks, 1, [&](int64_t cb, int64_t ce) {
      for (int64_t c = cb; c < ce; ++c) {
        const int64_t i0 = c * kVChunk;
        const int64_t i1 = std::min<int64_t>(n_fg, i0 + kVChunk);
        double* __restrict__ c_buf = chunk_sums.data() + c * rt;
        for (int64_t idx = i0; idx < i1; ++idx) {
          const int64_t v = fg_vox[idx];
          const int32_t r = fg_roi[idx];
          const scalar_t* __restrict__ src = ts_ptr + v * n_t;
          double* __restrict__ dst = c_buf + static_cast<int64_t>(r) * n_t;
          for (int64_t t = 0; t < n_t; ++t) {
            dst[t] += static_cast<double>(src[t]);
          }
        }
      }
    });

    for (int64_t r = 0; r < n_rois; ++r) {
      const double inv_cnt = 1.0 / static_cast<double>(counts[r]);
      for (int64_t t = 0; t < n_t; ++t) {
        double s = 0.0;
        const int64_t off = r * n_t + t;
        for (int64_t c = 0; c < num_chunks; ++c) {
          s += chunk_sums[c * rt + off];
        }
        mean_out[t * n_rois + r] = s * inv_cnt;
      }
    }
  }
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> label_geometry_moments_3d_cpu(
    const torch::Tensor& labels_3d,
    const std::vector<torch::Tensor>& scalars_3d,
    const torch::Tensor& origin_3,
    const torch::Tensor& spacing_3,
    const torch::Tensor& direction_3x3) {
  TORCH_CHECK(labels_3d.dim() == 3, "label_geometry_moments_3d_cpu expects a 3D label tensor");
  const int64_t n0 = labels_3d.size(0);
  const int64_t n1 = labels_3d.size(1);
  const int64_t n2 = labels_3d.size(2);
  const int64_t n_vox = n0 * n1 * n2;
  const int64_t n_scalars = static_cast<int64_t>(scalars_3d.size());

  for (int64_t m = 0; m < n_scalars; ++m) {
    TORCH_CHECK(
        scalars_3d[m].sizes() == labels_3d.sizes(),
        "scalar_images[",
        m,
        "] shape does not match label_image shape");
  }

  auto orig_c = origin_3.to(torch::kFloat64).cpu().contiguous();
  auto spc_c = spacing_3.to(torch::kFloat64).cpu().contiguous();
  auto dir_c = direction_3x3.to(torch::kFloat64).cpu().contiguous();
  TORCH_CHECK(orig_c.numel() == 3 && spc_c.numel() == 3 && dir_c.numel() == 9, "Invalid physical header tensors");

  if (n_vox == 0) {
    return std::make_tuple(
        torch::empty({0}, torch::kInt64),
        torch::empty({0, 19}, torch::kFloat64),
        torch::empty({0, n_scalars}, torch::kFloat64));
  }

  // Fast templated compact-label builder avoiding 134 MB int64 conversion on uint8/int16/int32/uint32 volumes!
  std::vector<int64_t> roi_ids;
  std::vector<int32_t> compact;
  auto lbl_cpu = labels_3d.cpu().contiguous();
  auto build_typed = [&](auto dummy) {
    using L = decltype(dummy);
    const L* __restrict__ lp = static_cast<const L*>(lbl_cpu.data_ptr());
    std::vector<int64_t> cmax(64, 0);
    at::parallel_for(0, n_vox, 131072, [&](int64_t begin, int64_t end) {
      int64_t lm = 0;
      for (int64_t i = begin; i < end; ++i) {
        const L raw = lp[i];
        if (raw > static_cast<L>(0)) {
          const int64_t v = static_cast<int64_t>(raw);
          if (v > lm) lm = v;
        }
      }
      if (lm > 0) {
        const size_t slot = static_cast<size_t>((begin / 131072) & 63);
        int64_t prev = __atomic_load_n(&cmax[slot], __ATOMIC_RELAXED);
        while (lm > prev &&
               !__atomic_compare_exchange_n(&cmax[slot], &prev, lm, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
        }
      }
    });
    int64_t max_l = 0;
    for (int64_t v : cmax) {
      if (v > max_l) max_l = v;
    }
    if (max_l <= 0) {
      return;
    }
    if (max_l <= 1000000) {
      compact.resize(static_cast<size_t>(n_vox));
      std::vector<uint8_t> seen(static_cast<size_t>(max_l + 1), 0);
      at::parallel_for(0, n_vox, 131072, [&](int64_t begin, int64_t end) {
        for (int64_t i = begin; i < end; ++i) {
          const L raw = lp[i];
          if (raw > static_cast<L>(0)) {
            const int64_t v = static_cast<int64_t>(raw);
            if (!seen[v]) __atomic_store_n(&seen[v], static_cast<uint8_t>(1), __ATOMIC_RELAXED);
          }
        }
      });
      std::vector<int32_t> lut(static_cast<size_t>(max_l + 1), -1);
      for (int64_t l = 1; l <= max_l; ++l) {
        if (seen[l]) {
          lut[l] = static_cast<int32_t>(roi_ids.size());
          roi_ids.push_back(l);
        }
      }
      at::parallel_for(0, n_vox, 131072, [&](int64_t begin, int64_t end) {
        for (int64_t i = begin; i < end; ++i) {
          const L raw = lp[i];
          compact[i] = (raw > static_cast<L>(0)) ? lut[static_cast<int64_t>(raw)] : -1;
        }
      });
    } else {
      auto lbl_i64 = lbl_cpu.to(torch::kInt64);
      std::tie(roi_ids, compact) = build_compact_labels(lbl_i64.data_ptr<int64_t>(), n_vox);
    }
  };

  switch (lbl_cpu.scalar_type()) {
    case torch::kUInt8:
      build_typed(uint8_t{});
      break;
    case torch::kInt8:
      build_typed(int8_t{});
      break;
    case torch::kInt16:
      build_typed(int16_t{});
      break;
    case torch::kUInt16:
      build_typed(uint16_t{});
      break;
    case torch::kInt32:
      build_typed(int32_t{});
      break;
    case torch::kUInt32:
      build_typed(uint32_t{});
      break;
    case torch::kInt64:
      build_typed(int64_t{});
      break;
    default: {
      auto lbl_i64 = lbl_cpu.to(torch::kInt64);
      std::tie(roi_ids, compact) = build_compact_labels(lbl_i64.data_ptr<int64_t>(), n_vox);
      break;
    }
  }
  const int64_t n_rois = static_cast<int64_t>(roi_ids.size());
  if (n_rois == 0) {
    return std::make_tuple(
        torch::empty({0}, torch::kInt64),
        torch::empty({0, 19}, torch::kFloat64),
        torch::empty({0, n_scalars}, torch::kFloat64));
  }

  std::vector<torch::Tensor> sc_contig;
  sc_contig.reserve(static_cast<size_t>(n_scalars));
  std::vector<const float*> sc_f32(static_cast<size_t>(n_scalars), nullptr);
  std::vector<const double*> sc_f64(static_cast<size_t>(n_scalars), nullptr);
  for (int64_t m = 0; m < n_scalars; ++m) {
    if (scalars_3d[m].scalar_type() == torch::kFloat32 && scalars_3d[m].device().is_cpu()) {
      auto t = scalars_3d[m].contiguous();
      sc_contig.push_back(t);
      sc_f32[m] = t.data_ptr<float>();
    } else {
      auto t = scalars_3d[m].to(torch::kFloat64).cpu().contiguous();
      sc_contig.push_back(t);
      sc_f64[m] = t.data_ptr<double>();
    }
  }

  // Deterministic x-slab chunks (chunk_x = 8 slices, independent of OMP_NUM_THREADS!)
  constexpr int64_t kXSlab = 8;
  const int64_t num_chunks = (n0 + kXSlab - 1) / kXSlab;
  std::vector<GeomAccum> chunk_geom(static_cast<size_t>(num_chunks * n_rois));
  std::vector<double> chunk_sc(static_cast<size_t>(num_chunks * n_rois * std::max<int64_t>(n_scalars, 1)), 0.0);

  const int32_t* __restrict__ c_ptr = compact.data();
  const int64_t stride_x = n1 * n2;

  at::parallel_for(0, num_chunks, 1, [&](int64_t cb, int64_t ce) {
    for (int64_t c = cb; c < ce; ++c) {
      const int64_t x0 = c * kXSlab;
      const int64_t x1 = std::min<int64_t>(n0, x0 + kXSlab);
      GeomAccum* __restrict__ g_arr = chunk_geom.data() + c * n_rois;
      double* __restrict__ s_arr = chunk_sc.data() + c * n_rois * std::max<int64_t>(n_scalars, 1);

      for (int64_t ix = x0; ix < x1; ++ix) {
        const int32_t ix32 = static_cast<int32_t>(ix);
        for (int64_t iy = 0; iy < n1; ++iy) {
          const int32_t iy32 = static_cast<int32_t>(iy);
          const int64_t row_base = ix * stride_x + iy * n2;
          for (int64_t iz = 0; iz < n2; ++iz) {
            const int64_t idx = row_base + iz;
            const int32_t r = c_ptr[idx];
            if (r < 0) {
              continue;
            }
            const int32_t iz32 = static_cast<int32_t>(iz);
            GeomAccum& g = g_arr[r];
            g.count += 1;

            // 6-neighbor exposed face counts
            int64_t ex = 0, ey = 0, ez = 0;
            ex += (ix == 0 || c_ptr[idx - stride_x] != r) ? 1 : 0;
            ex += (ix == n0 - 1 || c_ptr[idx + stride_x] != r) ? 1 : 0;
            ey += (iy == 0 || c_ptr[idx - n2] != r) ? 1 : 0;
            ey += (iy == n1 - 1 || c_ptr[idx + n2] != r) ? 1 : 0;
            ez += (iz == 0 || c_ptr[idx - 1] != r) ? 1 : 0;
            ez += (iz == n2 - 1 || c_ptr[idx + 1] != r) ? 1 : 0;
            g.exp_x += ex;
            g.exp_y += ey;
            g.exp_z += ez;

            if (ix32 < g.min_x) g.min_x = ix32;
            if (iy32 < g.min_y) g.min_y = iy32;
            if (iz32 < g.min_z) g.min_z = iz32;
            if (ix32 > g.max_x) g.max_x = ix32;
            if (iy32 > g.max_y) g.max_y = iy32;
            if (iz32 > g.max_z) g.max_z = iz32;

            g.sx += ix;
            g.sy += iy;
            g.sz += iz;
            g.sxx += ix * ix;
            g.sxy += ix * iy;
            g.sxz += ix * iz;
            g.syy += iy * iy;
            g.syz += iy * iz;
            g.szz += iz * iz;

            if (n_scalars > 0) {
              double* __restrict__ sr = s_arr + static_cast<int64_t>(r) * n_scalars;
              for (int64_t m = 0; m < n_scalars; ++m) {
                sr[m] += sc_f32[m] ? static_cast<double>(sc_f32[m][idx]) : sc_f64[m][idx];
              }
            }
          }
        }
      }
    }
  });

  // Deterministic sequential chunk reduction
  std::vector<GeomAccum> total_geom(static_cast<size_t>(n_rois));
  std::vector<double> total_sc(static_cast<size_t>(n_rois * std::max<int64_t>(n_scalars, 1)), 0.0);
  for (int64_t c = 0; c < num_chunks; ++c) {
    const GeomAccum* g_arr = chunk_geom.data() + c * n_rois;
    const double* s_arr = chunk_sc.data() + c * n_rois * std::max<int64_t>(n_scalars, 1);
    for (int64_t r = 0; r < n_rois; ++r) {
      total_geom[r].merge(g_arr[r]);
      for (int64_t m = 0; m < n_scalars; ++m) {
        total_sc[r * n_scalars + m] += s_arr[r * n_scalars + m];
      }
    }
  }

  // Physical transform M = D @ diag(spacing)
  const double* O = orig_c.data_ptr<double>();
  const double* S = spc_c.data_ptr<double>();
  const double* D = dir_c.data_ptr<double>();
  double M[3][3];
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      M[i][j] = D[i * 3 + j] * S[j];
    }
  }

  // Column cross products for exposed physical face areas and voxel volume
  auto cross_norm = [](double ax, double ay, double az, double bx, double by, double bz) {
    const double cx = ay * bz - az * by;
    const double cy = az * bx - ax * bz;
    const double cz = ax * by - ay * bx;
    return std::sqrt(cx * cx + cy * cy + cz * cz);
  };
  const double area_x = cross_norm(M[0][1], M[1][1], M[2][1], M[0][2], M[1][2], M[2][2]);
  const double area_y = cross_norm(M[0][2], M[1][2], M[2][2], M[0][0], M[1][0], M[2][0]);
  const double area_z = cross_norm(M[0][0], M[1][0], M[2][0], M[0][1], M[1][1], M[2][1]);
  const double detM =
      M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) -
      M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0]) +
      M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]);
  const double voxel_vol = std::abs(detM);

  auto ids_t = torch::empty({n_rois}, torch::kInt64);
  auto geom_t = torch::empty({n_rois, 19}, torch::kFloat64);
  auto sc_t = torch::empty({n_rois, n_scalars}, torch::kFloat64);

  int64_t* ids_out = ids_t.data_ptr<int64_t>();
  double* geom_out = geom_t.data_ptr<double>();
  double* sc_out = (n_scalars > 0) ? sc_t.data_ptr<double>() : nullptr;

  for (int64_t r = 0; r < n_rois; ++r) {
    ids_out[r] = roi_ids[r];
    const GeomAccum& g = total_geom[r];
    const double cnt_d = static_cast<double>(g.count);
    const double vol_mm3 = cnt_d * voxel_vol;
    const double surf_mm2 =
        static_cast<double>(g.exp_x) * area_x +
        static_cast<double>(g.exp_y) * area_y +
        static_cast<double>(g.exp_z) * area_z;

    const double roundness =
        (surf_mm2 > 0.0) ? (std::cbrt(36.0 * kPi * vol_mm3 * vol_mm3) / surf_mm2) : 0.0;

    const double mx = static_cast<double>(g.sx) / cnt_d;
    const double my = static_cast<double>(g.sy) / cnt_d;
    const double mz = static_cast<double>(g.sz) / cnt_d;
    const double cx = O[0] + M[0][0] * mx + M[0][1] * my + M[0][2] * mz;
    const double cy = O[1] + M[1][0] * mx + M[1][1] * my + M[1][2] * mz;
    const double cz = O[2] + M[2][0] * mx + M[2][1] * my + M[2][2] * mz;

    // Exact central second moments via 128-bit integer numerator (zero catastrophic cancellation)
    const double inv_n2 = 1.0 / (cnt_d * cnt_d);
    auto cov_term = [&](int64_t sab, int64_t sa, int64_t sb) -> double {
      const __int128 num =
          static_cast<__int128>(g.count) * static_cast<__int128>(sab) -
          static_cast<__int128>(sa) * static_cast<__int128>(sb);
      return static_cast<double>(num) * inv_n2;
    };

    double C_vox[3][3];
    C_vox[0][0] = cov_term(g.sxx, g.sx, g.sx);
    C_vox[0][1] = C_vox[1][0] = cov_term(g.sxy, g.sx, g.sy);
    C_vox[0][2] = C_vox[2][0] = cov_term(g.sxz, g.sx, g.sz);
    C_vox[1][1] = cov_term(g.syy, g.sy, g.sy);
    C_vox[1][2] = C_vox[2][1] = cov_term(g.syz, g.sy, g.sz);
    C_vox[2][2] = cov_term(g.szz, g.sz, g.sz);

    // C_lps = M @ C_vox @ M^T
    double MC[3][3];
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        MC[i][j] = M[i][0] * C_vox[0][j] + M[i][1] * C_vox[1][j] + M[i][2] * C_vox[2][j];
      }
    }
    double C_lps[3][3];
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        C_lps[i][j] = MC[i][0] * M[j][0] + MC[i][1] * M[j][1] + MC[i][2] * M[j][2];
      }
    }

    double eigs[3];
    sym3x3_cardano_eigenvalues(C_lps, eigs);
    const double lam0 = std::max(0.0, eigs[0]);
    const double lam1 = std::max(0.0, eigs[1]);
    const double lam2 = std::max(0.0, eigs[2]);

    const double ax_x = 4.0 * std::sqrt(lam0);
    const double ax_y = 4.0 * std::sqrt(lam1);
    const double ax_z = 4.0 * std::sqrt(lam2);
    const double flatness = (lam0 > 1e-15) ? std::sqrt(lam1 / lam0) : 0.0;
    const double elongation = (lam1 > 1e-15) ? std::sqrt(lam2 / lam1) : 0.0;
    const double eccentricity =
        (lam2 > 1e-15) ? std::sqrt(std::max(0.0, 1.0 - (lam1 * lam1) / (lam2 * lam2))) : 0.0;

    double* row = geom_out + r * 19;
    row[0] = cnt_d;
    row[1] = vol_mm3;
    row[2] = surf_mm2;
    row[3] = eccentricity;
    row[4] = elongation;
    row[5] = roundness;
    row[6] = flatness;
    row[7] = cx;
    row[8] = cy;
    row[9] = cz;
    row[10] = ax_x;
    row[11] = ax_y;
    row[12] = ax_z;
    row[13] = static_cast<double>(g.min_x);
    row[14] = static_cast<double>(g.min_y);
    row[15] = static_cast<double>(g.min_z);
    row[16] = static_cast<double>(g.max_x);
    row[17] = static_cast<double>(g.max_y);
    row[18] = static_cast<double>(g.max_z);

    if (n_scalars > 0) {
      for (int64_t m = 0; m < n_scalars; ++m) {
        sc_out[r * n_scalars + m] = total_sc[r * n_scalars + m] / cnt_d;
      }
    }
  }

  return std::make_tuple(ids_t, geom_t, sc_t);
}

std::tuple<torch::Tensor, torch::Tensor> segmented_label_means_2d_cpu(
    const torch::Tensor& values_2d,
    const torch::Tensor& labels_1d) {
  TORCH_CHECK(values_2d.dim() == 2 && labels_1d.dim() == 1, "segmented_label_means_2d_cpu expects (V, T) and (V,)");
  TORCH_CHECK(values_2d.size(0) == labels_1d.size(0), "Voxel count mismatch between values_2d and labels_1d");

  const int64_t n_vox = values_2d.size(0);
  const int64_t n_t = values_2d.size(1);
  if (n_vox == 0) {
    return std::make_tuple(torch::zeros({n_t, 0}, torch::kFloat64), torch::empty({0}, torch::kInt64));
  }

  auto lbl_i64 = labels_1d.to(torch::kInt64).cpu().contiguous();
  std::vector<int64_t> counts;
  auto [roi_ids, compact] = build_compact_labels(lbl_i64.data_ptr<int64_t>(), n_vox, &counts);
  const int64_t n_rois = static_cast<int64_t>(roi_ids.size());
  if (n_rois == 0) {
    return std::make_tuple(torch::zeros({n_t, 0}, torch::kFloat64), torch::empty({0}, torch::kInt64));
  }

  auto mean_out = torch::empty({n_t, n_rois}, torch::kFloat64);
  auto ids_out = torch::empty({n_rois}, torch::kInt64);
  std::copy(roi_ids.begin(), roi_ids.end(), ids_out.data_ptr<int64_t>());

  auto val_cpu = values_2d.cpu().contiguous();
  if (val_cpu.scalar_type() == torch::kFloat32) {
    accumulate_timeseries_typed<float>(
        val_cpu.data_ptr<float>(), compact.data(), counts.data(),
        mean_out.data_ptr<double>(), n_vox, n_t, n_rois);
  } else {
    auto val_f64 = val_cpu.to(torch::kFloat64).contiguous();
    accumulate_timeseries_typed<double>(
        val_f64.data_ptr<double>(), compact.data(), counts.data(),
        mean_out.data_ptr<double>(), n_vox, n_t, n_rois);
  }

  return std::make_tuple(mean_out, ids_out);
}

std::tuple<torch::Tensor, torch::Tensor> roi_mean_timeseries_4d_cpu(
    const torch::Tensor& ts_4d,
    const torch::Tensor& labels_3d) {
  TORCH_CHECK(ts_4d.dim() == 4 && labels_3d.dim() == 3, "roi_mean_timeseries_4d_cpu expects 4D and 3D tensors");
  TORCH_CHECK(
      ts_4d.size(0) == labels_3d.size(0) &&
      ts_4d.size(1) == labels_3d.size(1) &&
      ts_4d.size(2) == labels_3d.size(2),
      "Spatial grid mismatch between ts_4d and labels_3d");

  const int64_t n_vox = labels_3d.numel();
  const int64_t n_t = ts_4d.size(3);
  auto ts_2d = ts_4d.contiguous().view({n_vox, n_t});
  auto lbl_1d = labels_3d.contiguous().view({n_vox});
  return segmented_label_means_2d_cpu(ts_2d, lbl_1d);
}

}  // namespace syntx_aot
