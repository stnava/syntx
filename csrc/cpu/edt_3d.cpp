#include "../syntx_ops.h"

#include <ATen/Parallel.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace syntx_aot {

namespace {

constexpr int32_t kNoSeed = std::numeric_limits<int32_t>::min();
constexpr int kTile = 32;

inline double parabola_intersect(int u, double fu, int w, double fw, double inv_2sp2) {
  return 0.5 * static_cast<double>(u + w) + (fw - fu) * (inv_2sp2 / static_cast<double>(w - u));
}

template <typename scalar_t>
void pass1_z_typed(
    const scalar_t* __restrict__ mask_ptr,
    int32_t* __restrict__ z0_buf,
    int64_t n0,
    int64_t n1,
    int64_t n2,
    bool pad_zero_border) {
  const int64_t n_lines = n0 * n1;
  at::parallel_for(0, n_lines, 64, [&](int64_t begin, int64_t end) {
    for (int64_t line = begin; line < end; ++line) {
      const scalar_t* __restrict__ row = mask_ptr + line * n2;
      int32_t* __restrict__ out = z0_buf + line * n2;

      int32_t last_z = pad_zero_border ? -1 : kNoSeed;
      for (int32_t z = 0; z < static_cast<int32_t>(n2); ++z) {
        if (row[z] == static_cast<scalar_t>(0)) {
          last_z = z;
        }
        out[z] = last_z;
      }

      int32_t next_z = pad_zero_border ? static_cast<int32_t>(n2) : kNoSeed;
      for (int32_t z = static_cast<int32_t>(n2) - 1; z >= 0; --z) {
        if (row[z] == static_cast<scalar_t>(0)) {
          next_z = z;
        }
        if (next_z != kNoSeed) {
          const int32_t prev_z = out[z];
          if (prev_z == kNoSeed || (next_z - z) < (z - prev_z)) {
            out[z] = next_z;
          }
        }
      }
    }
  });
}

struct alignas(8) GeoHeapNode {
  float dist;
  int32_t idx;
};
static_assert(sizeof(GeoHeapNode) == 8, "GeoHeapNode must be 8 bytes");

class MinHeap4Geo {
 public:
  void reserve(size_t cap) { data_.reserve(cap); }
  bool empty() const { return data_.empty(); }

  void push(float dist, int32_t idx) {
    size_t i = data_.size();
    data_.push_back(GeoHeapNode{dist, idx});
    while (i > 0) {
      const size_t parent = (i - 1) >> 2;
      if (data_[parent].dist <= dist) {
        break;
      }
      data_[i] = data_[parent];
      i = parent;
    }
    data_[i] = GeoHeapNode{dist, idx};
  }

  GeoHeapNode pop() {
    const GeoHeapNode top = data_[0];
    const GeoHeapNode last = data_.back();
    data_.pop_back();
    if (!data_.empty()) {
      const size_t n = data_.size();
      size_t i = 0;
      while (true) {
        const size_t c0 = (i << 2) + 1;
        if (c0 >= n) {
          break;
        }
        size_t best = c0;
        float best_d = data_[c0].dist;
        const size_t c_end = std::min(c0 + 4, n);
        for (size_t c = c0 + 1; c < c_end; ++c) {
          if (data_[c].dist < best_d) {
            best_d = data_[c].dist;
            best = c;
          }
        }
        if (last.dist <= best_d) {
          break;
        }
        data_[i] = data_[best];
        i = best;
      }
      data_[i] = last;
    }
    return top;
  }

 private:
  std::vector<GeoHeapNode> data_;
};

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> edt_3d_cpu(
    const torch::Tensor& mask,
    double sx,
    double sy,
    double sz,
    bool return_distances,
    bool return_indices,
    bool pad_zero_border,
    bool out_float64) {
  TORCH_CHECK(mask.dim() == 3, "edt_3d_cpu expects a 3D tensor, got dim=", mask.dim());
  TORCH_CHECK(sx > 0.0 && sy > 0.0 && sz > 0.0, "edt_3d_cpu expects positive voxel spacing");

  const int64_t n0 = mask.size(0);
  const int64_t n1 = mask.size(1);
  const int64_t n2 = mask.size(2);
  const int64_t n_total = n0 * n1 * n2;

  auto dist_dtype = out_float64 ? torch::kFloat64 : torch::kFloat32;
  torch::Tensor dist_out = return_distances
      ? torch::empty({n0, n1, n2}, torch::TensorOptions().dtype(dist_dtype).device(torch::kCPU))
      : torch::empty({0}, torch::TensorOptions().dtype(dist_dtype).device(torch::kCPU));
  torch::Tensor idx_out = return_indices
      ? torch::empty({n0, n1, n2}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU))
      : torch::empty({0}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU));

  if (n_total == 0) {
    return std::make_tuple(dist_out, idx_out);
  }

  TORCH_CHECK(
      (n1 + 2) * (n2 + 2) <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
      "edt_3d_cpu: (N1+2)*(N2+2) exceeds int32 packing capacity");
  if (return_indices) {
    TORCH_CHECK(
        n_total <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
        "edt_3d_cpu: total voxels exceed int32 linear index range");
  }

  auto mask_c = mask.contiguous();
  std::vector<int32_t> buf(static_cast<size_t>(n_total));

  // Pass 1: exact 1D nearest-zero scan along z (unit stride, zero divisions)
  if (at::isFloatingType(mask_c.scalar_type())) {
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half, at::ScalarType::BFloat16, mask_c.scalar_type(), "edt_3d_pass1_cpu", [&]() {
          pass1_z_typed<scalar_t>(mask_c.data_ptr<scalar_t>(), buf.data(), n0, n1, n2, pad_zero_border);
        });
  } else {
    switch (mask_c.element_size()) {
      case 1:
        pass1_z_typed<uint8_t>(static_cast<const uint8_t*>(mask_c.data_ptr()), buf.data(), n0, n1, n2, pad_zero_border);
        break;
      case 2:
        pass1_z_typed<uint16_t>(static_cast<const uint16_t*>(mask_c.data_ptr()), buf.data(), n0, n1, n2, pad_zero_border);
        break;
      case 4:
        pass1_z_typed<uint32_t>(static_cast<const uint32_t*>(mask_c.data_ptr()), buf.data(), n0, n1, n2, pad_zero_border);
        break;
      case 8:
        pass1_z_typed<uint64_t>(static_cast<const uint64_t*>(mask_c.data_ptr()), buf.data(), n0, n1, n2, pad_zero_border);
        break;
      default:
        TORCH_CHECK(false, "edt_3d_cpu: unsupported mask element_size=", mask_c.element_size());
    }
  }

  // Pass 2: Felzenszwalb & Huttenlocher parabolic lower envelope along y (32-column z-tiled in L1)
  const double inv_2sy2 = 1.0 / (2.0 * sy * sy);
  const int32_t stride_z_pad = static_cast<int32_t>(n2 + 2);
  const int64_t num_z_tiles = (n2 + kTile - 1) / kTile;

  at::parallel_for(0, n0 * num_z_tiles, 1, [&](int64_t begin, int64_t end) {
    const size_t max_env = static_cast<size_t>(n1 + 3);
    std::vector<int> v_pos(max_env);
    std::vector<int32_t> v_zseed(max_env);
    std::vector<double> v_f(max_env);
    std::vector<double> z_int(max_env + 1);
    std::vector<int32_t> col_in(static_cast<size_t>(n1) * kTile);
    std::vector<int32_t> col_out(static_cast<size_t>(n1) * kTile);

    for (int64_t task = begin; task < end; ++task) {
      const int64_t x = task / num_z_tiles;
      const int64_t zt = task % num_z_tiles;
      const int64_t z_start = zt * kTile;
      const int64_t tw = std::min<int64_t>(kTile, n2 - z_start);
      int32_t* __restrict__ slice_ptr = buf.data() + x * n1 * n2;

      // Transpose (n1 x tw) strip into tw contiguous length-n1 lines
      for (int64_t y = 0; y < n1; ++y) {
        const int32_t* __restrict__ src = slice_ptr + y * n2 + z_start;
        for (int64_t tz = 0; tz < tw; ++tz) {
          col_in[tz * n1 + y] = src[tz];
        }
      }

      for (int64_t tz = 0; tz < tw; ++tz) {
        const int32_t z_coord = static_cast<int32_t>(z_start + tz);
        const int32_t* __restrict__ in_line = col_in.data() + tz * n1;
        int32_t* __restrict__ out_line = col_out.data() + tz * n1;

        int k = -1;
        auto push_parabola = [&](int q, double fq, int32_t z_seed) {
          if (k < 0) {
            k = 0;
            v_pos[0] = q;
            v_f[0] = fq;
            v_zseed[0] = z_seed;
            z_int[0] = -std::numeric_limits<double>::infinity();
            z_int[1] = std::numeric_limits<double>::infinity();
            return;
          }
          double s = parabola_intersect(v_pos[k], v_f[k], q, fq, inv_2sy2);
          while (k > 0 && s <= z_int[k]) {
            --k;
            s = parabola_intersect(v_pos[k], v_f[k], q, fq, inv_2sy2);
          }
          ++k;
          v_pos[k] = q;
          v_f[k] = fq;
          v_zseed[k] = z_seed;
          z_int[k] = s;
          z_int[k + 1] = std::numeric_limits<double>::infinity();
        };

        if (pad_zero_border) {
          push_parabola(-1, 0.0, z_coord);
        }
        for (int y = 0; y < static_cast<int>(n1); ++y) {
          const int32_t z0 = in_line[y];
          if (z0 != kNoSeed) {
            const double dz = static_cast<double>(z_coord - z0) * sz;
            push_parabola(y, dz * dz, z0);
          }
        }
        if (pad_zero_border) {
          push_parabola(static_cast<int>(n1), 0.0, z_coord);
        }

        if (k < 0) {
          std::fill(out_line, out_line + n1, -1);
        } else {
          int cur = 0;
          for (int y = 0; y < static_cast<int>(n1); ++y) {
            while (z_int[cur + 1] < static_cast<double>(y)) {
              ++cur;
            }
            const int32_t y0 = static_cast<int32_t>(v_pos[cur]);
            const int32_t z0 = v_zseed[cur];
            out_line[y] = (y0 + 1) * stride_z_pad + (z0 + 1);
          }
        }
      }

      // Scatter contiguous results back to slice_ptr
      for (int64_t y = 0; y < n1; ++y) {
        int32_t* __restrict__ dst = slice_ptr + y * n2 + z_start;
        for (int64_t tz = 0; tz < tw; ++tz) {
          dst[tz] = col_out[tz * n1 + y];
        }
      }
    }
  });

  // Pass 3: Felzenszwalb & Huttenlocher parabolic lower envelope along x (32x32 tiled transpose)
  const double inv_2sx2 = 1.0 / (2.0 * sx * sx);
  const int64_t stride_x = n1 * n2;
  float* __restrict__ dist_f32 = (return_distances && !out_float64) ? dist_out.data_ptr<float>() : nullptr;
  double* __restrict__ dist_f64 = (return_distances && out_float64) ? dist_out.data_ptr<double>() : nullptr;
  int32_t* __restrict__ idx_ptr = return_indices ? idx_out.data_ptr<int32_t>() : nullptr;

  at::parallel_for(0, n1 * num_z_tiles, 1, [&](int64_t begin, int64_t end) {
    const size_t max_env = static_cast<size_t>(n0 + 3);
    std::vector<int> v_pos(max_env);
    std::vector<int32_t> v_yseed(max_env);
    std::vector<int32_t> v_zseed(max_env);
    std::vector<double> v_f(max_env);
    std::vector<double> z_int(max_env + 1);

    std::vector<int32_t> tile_in(static_cast<size_t>(n0) * kTile);
    std::vector<double> tile_dist(return_distances ? static_cast<size_t>(n0) * kTile : 0);
    std::vector<int32_t> tile_idx(return_indices ? static_cast<size_t>(n0) * kTile : 0);

    for (int64_t task = begin; task < end; ++task) {
      const int64_t y = task / num_z_tiles;
      const int64_t zt = task % num_z_tiles;
      const int64_t z_start = zt * kTile;
      const int64_t tw = std::min<int64_t>(kTile, n2 - z_start);
      const int64_t yz_off = y * n2 + z_start;

      // 32x32 blocked transpose gather from buf[:, y, z_start:z_start+tw]
      for (int64_t xb = 0; xb < n0; xb += kTile) {
        const int64_t xw = std::min<int64_t>(kTile, n0 - xb);
        for (int64_t dx = 0; dx < xw; ++dx) {
          const int32_t* __restrict__ src = buf.data() + (xb + dx) * stride_x + yz_off;
          for (int64_t tz = 0; tz < tw; ++tz) {
            tile_in[tz * n0 + (xb + dx)] = src[tz];
          }
        }
      }

      for (int64_t tz = 0; tz < tw; ++tz) {
        const int32_t y_coord = static_cast<int32_t>(y);
        const int32_t z_coord = static_cast<int32_t>(z_start + tz);
        const int32_t* __restrict__ in_line = tile_in.data() + tz * n0;
        double* __restrict__ d_line = return_distances ? (tile_dist.data() + tz * n0) : nullptr;
        int32_t* __restrict__ i_line = return_indices ? (tile_idx.data() + tz * n0) : nullptr;

        int k = -1;
        auto push_parabola = [&](int q, double fq, int32_t y0, int32_t z0) {
          if (k < 0) {
            k = 0;
            v_pos[0] = q;
            v_f[0] = fq;
            v_yseed[0] = y0;
            v_zseed[0] = z0;
            z_int[0] = -std::numeric_limits<double>::infinity();
            z_int[1] = std::numeric_limits<double>::infinity();
            return;
          }
          double s = parabola_intersect(v_pos[k], v_f[k], q, fq, inv_2sx2);
          while (k > 0 && s <= z_int[k]) {
            --k;
            s = parabola_intersect(v_pos[k], v_f[k], q, fq, inv_2sx2);
          }
          ++k;
          v_pos[k] = q;
          v_f[k] = fq;
          v_yseed[k] = y0;
          v_zseed[k] = z0;
          z_int[k] = s;
          z_int[k + 1] = std::numeric_limits<double>::infinity();
        };

        if (pad_zero_border) {
          push_parabola(-1, 0.0, y_coord, z_coord);
        }
        for (int x = 0; x < static_cast<int>(n0); ++x) {
          const int32_t packed = in_line[x];
          if (packed >= 0) {
            const int32_t y0 = (packed / stride_z_pad) - 1;
            const int32_t z0 = (packed % stride_z_pad) - 1;
            const double dy = static_cast<double>(y_coord - y0) * sy;
            const double dz = static_cast<double>(z_coord - z0) * sz;
            push_parabola(x, dy * dy + dz * dz, y0, z0);
          }
        }
        if (pad_zero_border) {
          push_parabola(static_cast<int>(n0), 0.0, y_coord, z_coord);
        }

        if (k < 0) {
          if (d_line) {
            std::fill(d_line, d_line + n0, std::numeric_limits<double>::infinity());
          }
          if (i_line) {
            std::fill(i_line, i_line + n0, -1);
          }
        } else {
          int cur = 0;
          for (int x = 0; x < static_cast<int>(n0); ++x) {
            while (z_int[cur + 1] < static_cast<double>(x)) {
              ++cur;
            }
            const int32_t x0 = static_cast<int32_t>(v_pos[cur]);
            const int32_t y0 = v_yseed[cur];
            const int32_t z0 = v_zseed[cur];
            if (d_line) {
              const double dx = static_cast<double>(x - x0) * sx;
              d_line[x] = std::sqrt(dx * dx + v_f[cur]);
            }
            if (i_line) {
              if (x0 >= 0 && x0 < static_cast<int32_t>(n0) &&
                  y0 >= 0 && y0 < static_cast<int32_t>(n1) &&
                  z0 >= 0 && z0 < static_cast<int32_t>(n2)) {
                i_line[x] = static_cast<int32_t>((static_cast<int64_t>(x0) * n1 + y0) * n2 + z0);
              } else {
                i_line[x] = -1;
              }
            }
          }
        }
      }

      // 32x32 blocked transpose scatter back to contiguous output rows
      for (int64_t xb = 0; xb < n0; xb += kTile) {
        const int64_t xw = std::min<int64_t>(kTile, n0 - xb);
        for (int64_t dx = 0; dx < xw; ++dx) {
          const int64_t row_off = (xb + dx) * stride_x + yz_off;
          if (dist_f32) {
            float* __restrict__ dst = dist_f32 + row_off;
            for (int64_t tz = 0; tz < tw; ++tz) {
              dst[tz] = static_cast<float>(tile_dist[tz * n0 + (xb + dx)]);
            }
          } else if (dist_f64) {
            double* __restrict__ dst = dist_f64 + row_off;
            for (int64_t tz = 0; tz < tw; ++tz) {
              dst[tz] = tile_dist[tz * n0 + (xb + dx)];
            }
          }
          if (idx_ptr) {
            int32_t* __restrict__ dst_i = idx_ptr + row_off;
            for (int64_t tz = 0; tz < tw; ++tz) {
              dst_i[tz] = tile_idx[tz * n0 + (xb + dx)];
            }
          }
        }
      }
    }
  });

  return std::make_tuple(dist_out, idx_out);
}

torch::Tensor gather_by_linear_index_cpu(
    const torch::Tensor& values,
    const torch::Tensor& linear_idx) {
  auto val_c = values.contiguous();
  auto idx_c = linear_idx.to(torch::kInt32).contiguous();
  const int64_t n_val = val_c.numel();
  const int64_t n_out = idx_c.numel();
  auto out = torch::empty(idx_c.sizes(), val_c.options());
  if (n_out == 0) {
    return out;
  }

  const int32_t* __restrict__ idx_ptr = idx_c.data_ptr<int32_t>();
  auto dispatch_gather = [&](auto dummy) {
    using T = decltype(dummy);
    const T* __restrict__ src = static_cast<const T*>(val_c.data_ptr());
    T* __restrict__ dst = static_cast<T*>(out.data_ptr());
    at::parallel_for(0, n_out, 32768, [&](int64_t begin, int64_t end) {
      for (int64_t i = begin; i < end; ++i) {
        const int32_t k = idx_ptr[i];
        dst[i] = (k >= 0 && static_cast<int64_t>(k) < n_val) ? src[k] : T{};
      }
    });
  };

  switch (val_c.element_size()) {
    case 1:
      dispatch_gather(uint8_t{});
      break;
    case 2:
      dispatch_gather(uint16_t{});
      break;
    case 4:
      dispatch_gather(uint32_t{});
      break;
    case 8:
      dispatch_gather(uint64_t{});
      break;
    case 16:
      dispatch_gather(std::array<uint64_t, 2>{});
      break;
    default:
      TORCH_CHECK(false, "gather_by_linear_index_cpu: unsupported element_size=", val_c.element_size());
  }
  return out;
}

torch::Tensor propagate_labels_geodesic_3d_cpu(
    const torch::Tensor& domain_mask,
    const torch::Tensor& seed_labels,
    double sx,
    double sy,
    double sz,
    const torch::Tensor& direction_3x3,
    double max_dist_mm) {
  TORCH_CHECK(domain_mask.dim() == 3 && seed_labels.dim() == 3, "propagate_labels_geodesic_3d_cpu expects 3D tensors");
  TORCH_CHECK(domain_mask.sizes() == seed_labels.sizes(), "domain_mask and seed_labels shapes must match");

  const int64_t n0 = domain_mask.size(0);
  const int64_t n1 = domain_mask.size(1);
  const int64_t n2 = domain_mask.size(2);

  auto dom_u8 = (domain_mask > 0).to(torch::kUInt8).contiguous();
  auto seeds_i32 = seed_labels.to(torch::kInt32).contiguous();
  auto dir_c = direction_3x3.to(torch::kFloat64).cpu().contiguous();
  TORCH_CHECK(dir_c.numel() == 9, "direction_3x3 must have 9 elements");
  const double* D = dir_c.data_ptr<double>();

  auto out = torch::zeros({n0, n1, n2}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU));
  if (n0 * n1 * n2 == 0) {
    return out;
  }

  const int64_t p1 = n1 + 2;
  const int64_t p2 = n2 + 2;
  const int64_t p_total = (n0 + 2) * p1 * p2;
  TORCH_CHECK(p_total <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()), "padded grid exceeds int32");

  // 1-voxel 0-halo padded domain (0=outside, 1=unvisited domain, 2=settled) & label/distance buffers
  std::vector<uint8_t> state_pad(static_cast<size_t>(p_total), 0);
  std::vector<int32_t> label_pad(static_cast<size_t>(p_total), 0);
  std::vector<float> dist_pad(static_cast<size_t>(p_total), std::numeric_limits<float>::infinity());

  int32_t off26[26];
  float w26[26];
  int nb_cnt = 0;
  for (int dx = -1; dx <= 1; ++dx) {
    for (int dy = -1; dy <= 1; ++dy) {
      for (int dz = -1; dz <= 1; ++dz) {
        if (dx == 0 && dy == 0 && dz == 0) {
          continue;
        }
        off26[nb_cnt] = static_cast<int32_t>((dx * p1 + dy) * p2 + dz);
        const double vx = dx * sx;
        const double vy = dy * sy;
        const double vz = dz * sz;
        const double px = D[0] * vx + D[1] * vy + D[2] * vz;
        const double py = D[3] * vx + D[4] * vy + D[5] * vz;
        const double pz = D[6] * vx + D[7] * vy + D[8] * vz;
        w26[nb_cnt] = static_cast<float>(std::sqrt(px * px + py * py + pz * pz));
        ++nb_cnt;
      }
    }
  }

  const uint8_t* __restrict__ dom_ptr = dom_u8.data_ptr<uint8_t>();
  const int32_t* __restrict__ seed_ptr = seeds_i32.data_ptr<int32_t>();
  std::vector<int32_t> seed_positions;

  for (int64_t ix = 0; ix < n0; ++ix) {
    for (int64_t iy = 0; iy < n1; ++iy) {
      const int64_t raw_base = (ix * n1 + iy) * n2;
      const int32_t pad_base = static_cast<int32_t>(((ix + 1) * p1 + (iy + 1)) * p2 + 1);
      for (int64_t iz = 0; iz < n2; ++iz) {
        if (dom_ptr[raw_base + iz] != 0) {
          const int32_t pidx = pad_base + static_cast<int32_t>(iz);
          const int32_t lbl = seed_ptr[raw_base + iz];
          if (lbl > 0) {
            state_pad[pidx] = 2;
            label_pad[pidx] = lbl;
            dist_pad[pidx] = 0.0f;
            seed_positions.push_back(pidx);
          } else {
            state_pad[pidx] = 1;
          }
        }
      }
    }
  }

  const float max_d = (max_dist_mm > 0.0) ? static_cast<float>(max_dist_mm) : std::numeric_limits<float>::infinity();
  MinHeap4Geo heap;
  heap.reserve(seed_positions.size());

  // Push only narrow-band frontier neighbors adjacent to seeds (skips all interior seed voxels!)
  for (const int32_t sp : seed_positions) {
    const int32_t s_lbl = label_pad[sp];
    for (int k = 0; k < 26; ++k) {
      const int32_t nb = sp + off26[k];
      if (state_pad[nb] == 1) {
        const float nd = w26[k];
        if (nd <= max_d) {
          const float cur_d = dist_pad[nb];
          if (nd < cur_d - 1e-7f || (std::abs(nd - cur_d) <= 1e-7f && (label_pad[nb] == 0 || s_lbl < label_pad[nb]))) {
            dist_pad[nb] = nd;
            label_pad[nb] = s_lbl;
            heap.push(nd, nb);
          }
        }
      }
    }
  }

  while (!heap.empty()) {
    const GeoHeapNode top = heap.pop();
    const int32_t u = top.idx;
    if (state_pad[u] == 2) {
      continue;
    }
    if (top.dist > dist_pad[u] + 1e-7f) {
      continue;
    }
    state_pad[u] = 2;
    const float du = dist_pad[u];
    const int32_t lu = label_pad[u];

    for (int k = 0; k < 26; ++k) {
      const int32_t nb = u + off26[k];
      if (state_pad[nb] == 1) {
        const float nd = du + w26[k];
        if (nd <= max_d) {
          const float cur_d = dist_pad[nb];
          if (nd < cur_d - 1e-7f || (std::abs(nd - cur_d) <= 1e-7f && (label_pad[nb] == 0 || lu < label_pad[nb]))) {
            dist_pad[nb] = nd;
            label_pad[nb] = lu;
            heap.push(nd, nb);
          }
        }
      }
    }
  }

  int32_t* __restrict__ out_ptr = out.data_ptr<int32_t>();
  at::parallel_for(0, n0, 4, [&](int64_t begin, int64_t end) {
    for (int64_t ix = begin; ix < end; ++ix) {
      for (int64_t iy = 0; iy < n1; ++iy) {
        int32_t* __restrict__ dst = out_ptr + (ix * n1 + iy) * n2;
        const int32_t* __restrict__ src = label_pad.data() + ((ix + 1) * p1 + (iy + 1)) * p2 + 1;
        std::copy(src, src + n2, dst);
      }
    }
  });

  return out;
}

}  // namespace syntx_aot
