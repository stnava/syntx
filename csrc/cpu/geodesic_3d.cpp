#include "../syntx_ops.h"

#include <ATen/Parallel.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace syntx_aot {

namespace {

struct alignas(8) HeapNode8 {
  float dist;
  int32_t u;
};
static_assert(sizeof(HeapNode8) == 8, "HeapNode8 must be 8 bytes");

class MinHeap4 {
 public:
  void clear_and_reserve(size_t cap) {
    data_.clear();
    if (data_.capacity() < cap) {
      data_.reserve(cap);
    }
  }

  bool empty() const { return data_.empty(); }

  void push(float dist, int32_t u) {
    size_t i = data_.size();
    data_.push_back(HeapNode8{dist, u});
    while (i > 0) {
      const size_t parent = (i - 1) >> 2;
      if (data_[parent].dist <= dist) {
        break;
      }
      data_[i] = data_[parent];
      i = parent;
    }
    data_[i] = HeapNode8{dist, u};
  }

  HeapNode8 pop() {
    const HeapNode8 top = data_[0];
    const HeapNode8 last = data_.back();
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
  std::vector<HeapNode8> data_;
};

void run_grid_dijkstra(
    int32_t seed_u,
    int64_t n_fg,
    const int32_t* __restrict__ vid_pad,
    const int32_t* __restrict__ pad_pos,
    const int32_t off26[26],
    const float w26[26],
    MinHeap4& heap,
    std::vector<double>& dist_out) {
  constexpr double kInf = std::numeric_limits<double>::infinity();
  dist_out.assign(static_cast<size_t>(n_fg), kInf);
  std::vector<uint8_t> settled(static_cast<size_t>(n_fg), 0);
  heap.clear_and_reserve(static_cast<size_t>(n_fg / 4 + 64));

  dist_out[seed_u] = 0.0;
  heap.push(0.0f, seed_u);

  while (!heap.empty()) {
    const HeapNode8 top = heap.pop();
    const int32_t u = top.u;
    if (settled[u]) {
      continue;
    }
    const double du = dist_out[u];
    if (top.dist > static_cast<float>(du)) {
      continue;
    }
    settled[u] = 1;
    const int32_t p = pad_pos[u];
    for (int k = 0; k < 26; ++k) {
      const int32_t v = vid_pad[p + off26[k]];
      if (v >= 0) {
        const double nd = du + static_cast<double>(w26[k]);
        if (nd < dist_out[v]) {
          dist_out[v] = nd;
          heap.push(static_cast<float>(nd), v);
        }
      }
    }
  }
}

}  // namespace

torch::Tensor geodesic_bipolar_arclength_3d_cpu(
    const torch::Tensor& mask,
    double sx,
    double sy,
    double sz,
    const torch::Tensor& origin_3,
    const torch::Tensor& direction_3x3) {
  TORCH_CHECK(mask.dim() == 3, "geodesic_bipolar_arclength_3d_cpu expects a 3D mask tensor");
  const int64_t n0 = mask.size(0);
  const int64_t n1 = mask.size(1);
  const int64_t n2 = mask.size(2);

  auto mask_u8 = (mask > 0).to(torch::kUInt8).contiguous();
  auto orig_c = origin_3.to(torch::kFloat64).cpu().contiguous();
  auto dir_c = direction_3x3.to(torch::kFloat64).cpu().contiguous();
  TORCH_CHECK(orig_c.numel() == 3 && dir_c.numel() == 9, "Invalid origin or direction shape");
  const double* O = orig_c.data_ptr<double>();
  const double* D = dir_c.data_ptr<double>();

  const int64_t p1 = n1 + 2;
  const int64_t p2 = n2 + 2;
  const int64_t p_total = (n0 + 2) * p1 * p2;
  TORCH_CHECK(
      p_total <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
      "geodesic_bipolar_arclength_3d_cpu: padded grid exceeds int32 range");

  // 1-voxel -1 halo-padded vertex ID grid (zero bounds branches in 26-neighbor lookups)
  std::vector<int32_t> vid_pad(static_cast<size_t>(p_total), -1);
  const uint8_t* __restrict__ m_ptr = mask_u8.data_ptr<uint8_t>();

  int64_t n_fg = 0;
  const int64_t n_tot = n0 * n1 * n2;
  for (int64_t i = 0; i < n_tot; ++i) {
    n_fg += (m_ptr[i] != 0) ? 1 : 0;
  }
  TORCH_CHECK(n_fg > 0, "mask_image has no foreground voxels.");
  TORCH_CHECK(n_fg <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()), "Too many foreground voxels");

  // Precompute physical index-to-LPS columns M = D @ diag(sx, sy, sz)
  const double m00 = D[0] * sx, m01 = D[1] * sy, m02 = D[2] * sz;
  const double m10 = D[3] * sx, m11 = D[4] * sy, m12 = D[5] * sz;
  const double m20 = D[6] * sx, m21 = D[7] * sy, m22 = D[8] * sz;

  std::vector<int32_t> pad_pos(static_cast<size_t>(n_fg));
  std::vector<int64_t> raw_pos(static_cast<size_t>(n_fg));
  std::vector<double> pts_x(static_cast<size_t>(n_fg));
  std::vector<double> pts_y(static_cast<size_t>(n_fg));
  std::vector<double> pts_z(static_cast<size_t>(n_fg));

  int32_t u_cur = 0;
  for (int64_t ix = 0; ix < n0; ++ix) {
    const double dx0 = O[0] + m00 * static_cast<double>(ix);
    const double dy0 = O[1] + m10 * static_cast<double>(ix);
    const double dz0 = O[2] + m20 * static_cast<double>(ix);
    for (int64_t iy = 0; iy < n1; ++iy) {
      const double dx1 = dx0 + m01 * static_cast<double>(iy);
      const double dy1 = dy0 + m11 * static_cast<double>(iy);
      const double dz1 = dz0 + m21 * static_cast<double>(iy);
      const int64_t raw_base = (ix * n1 + iy) * n2;
      const int32_t pad_base = static_cast<int32_t>(((ix + 1) * p1 + (iy + 1)) * p2 + 1);
      for (int64_t iz = 0; iz < n2; ++iz) {
        if (m_ptr[raw_base + iz] != 0) {
          const int32_t pidx = pad_base + static_cast<int32_t>(iz);
          vid_pad[pidx] = u_cur;
          pad_pos[u_cur] = pidx;
          raw_pos[u_cur] = raw_base + iz;
          pts_x[u_cur] = dx1 + m02 * static_cast<double>(iz);
          pts_y[u_cur] = dy1 + m12 * static_cast<double>(iz);
          pts_z[u_cur] = dz1 + m22 * static_cast<double>(iz);
          ++u_cur;
        }
      }
    }
  }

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
        const double px = m00 * dx + m01 * dy + m02 * dz;
        const double py = m10 * dx + m11 * dy + m12 * dz;
        const double pz = m20 * dx + m21 * dy + m22 * dz;
        w26[nb_cnt] = static_cast<float>(std::sqrt(px * px + py * py + pz * pz));
        ++nb_cnt;
      }
    }
  }

  // 1 linear-queue grid BFS to find largest 26-connected component LCC & anterior pole seed0
  std::vector<int32_t> comp_id(static_cast<size_t>(n_fg), -1);
  std::vector<int32_t> queue(static_cast<size_t>(n_fg));
  int64_t best_size = 0;
  int32_t best_seed0 = 0;
  int32_t n_comps = 0;

  for (int32_t start_u = 0; start_u < static_cast<int32_t>(n_fg); ++start_u) {
    if (comp_id[start_u] >= 0) {
      continue;
    }
    const int32_t cid = n_comps++;
    comp_id[start_u] = cid;
    int64_t q_head = 0;
    int64_t q_tail = 0;
    queue[q_tail++] = start_u;

    int32_t min_y_u = start_u;
    double min_y_val = pts_y[start_u];

    while (q_head < q_tail) {
      const int32_t u = queue[q_head++];
      if (pts_y[u] < min_y_val || (pts_y[u] == min_y_val && u < min_y_u)) {
        min_y_val = pts_y[u];
        min_y_u = u;
      }
      const int32_t p = pad_pos[u];
      for (int k = 0; k < 26; ++k) {
        const int32_t v = vid_pad[p + off26[k]];
        if (v >= 0 && comp_id[v] < 0) {
          comp_id[v] = cid;
          queue[q_tail++] = v;
        }
      }
    }

    const int64_t comp_sz = q_tail;
    if (comp_sz > best_size) {
      best_size = comp_sz;
      best_seed0 = min_y_u;
    }
  }

  auto out = torch::zeros({n0, n1, n2}, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU));
  if (best_size <= 1) {
    return out;
  }

  // 3 grid-direct Dijkstra passes: seed0 -> pole_b -> pole_a -> all
  MinHeap4 heap;
  std::vector<double> d0, db0, d_other;
  run_grid_dijkstra(best_seed0, n_fg, vid_pad.data(), pad_pos.data(), off26, w26, heap, d0);

  auto argmax_finite = [&](const std::vector<double>& d) -> int32_t {
    int32_t best_u = best_seed0;
    double best_d = -1.0;
    for (int32_t u = 0; u < static_cast<int32_t>(n_fg); ++u) {
      if (std::isfinite(d[u]) && d[u] > best_d) {
        best_d = d[u];
        best_u = u;
      }
    }
    return best_u;
  };

  int32_t pole_b = argmax_finite(d0);
  run_grid_dijkstra(pole_b, n_fg, vid_pad.data(), pad_pos.data(), off26, w26, heap, db0);
  int32_t pole_a = argmax_finite(db0);

  const std::vector<double>* da_ptr = nullptr;
  const std::vector<double>* db_ptr = nullptr;
  if (pts_y[pole_a] > pts_y[pole_b]) {
    std::swap(pole_a, pole_b);
    run_grid_dijkstra(pole_b, n_fg, vid_pad.data(), pad_pos.data(), off26, w26, heap, d_other);
    da_ptr = &db0;
    db_ptr = &d_other;
  } else {
    run_grid_dijkstra(pole_a, n_fg, vid_pad.data(), pad_pos.data(), off26, w26, heap, d_other);
    da_ptr = &d_other;
    db_ptr = &db0;
  }

  std::vector<double> s_fg(static_cast<size_t>(n_fg), 0.0);
  std::vector<int32_t> fin_list;
  std::vector<int32_t> bad_list;
  fin_list.reserve(static_cast<size_t>(best_size));

  for (int32_t u = 0; u < static_cast<int32_t>(n_fg); ++u) {
    const double da = (*da_ptr)[u];
    const double db = (*db_ptr)[u];
    if (std::isfinite(da) && std::isfinite(db)) {
      const double denom = std::max(da + db, 1e-6);
      s_fg[u] = da / denom;
      fin_list.push_back(u);
    } else {
      bad_list.push_back(u);
    }
  }

  // Exact physical LPS nearest-neighbor assignment for disconnected-island voxels (zero cKDTree!)
  if (!bad_list.empty() && !fin_list.empty()) {
    const int64_t n_bad = static_cast<int64_t>(bad_list.size());
    const int64_t n_fin = static_cast<int64_t>(fin_list.size());
    std::vector<double> fin_x(static_cast<size_t>(n_fin));
    std::vector<double> fin_y(static_cast<size_t>(n_fin));
    std::vector<double> fin_z(static_cast<size_t>(n_fin));
    std::vector<double> fin_s(static_cast<size_t>(n_fin));
    for (int64_t j = 0; j < n_fin; ++j) {
      const int32_t v = fin_list[j];
      fin_x[j] = pts_x[v];
      fin_y[j] = pts_y[v];
      fin_z[j] = pts_z[v];
      fin_s[j] = s_fg[v];
    }

    at::parallel_for(0, n_bad, 16, [&](int64_t begin, int64_t end) {
      for (int64_t bi = begin; bi < end; ++bi) {
        const int32_t u = bad_list[bi];
        const double qx = pts_x[u];
        const double qy = pts_y[u];
        const double qz = pts_z[u];
        double best_d2 = std::numeric_limits<double>::infinity();
        int64_t best_j = 0;
        for (int64_t j = 0; j < n_fin; ++j) {
          const double dx = qx - fin_x[j];
          const double dy = qy - fin_y[j];
          const double dz = qz - fin_z[j];
          const double d2 = dx * dx + dy * dy + dz * dz;
          if (d2 < best_d2) {
            best_d2 = d2;
            best_j = j;
          }
        }
        s_fg[u] = fin_s[best_j];
      }
    });
  }

  float* __restrict__ out_ptr = out.data_ptr<float>();
  for (int32_t u = 0; u < static_cast<int32_t>(n_fg); ++u) {
    out_ptr[raw_pos[u]] = static_cast<float>(s_fg[u]);
  }
  return out;
}

std::tuple<torch::Tensor, int64_t> connected_components_3d_cpu(
    const torch::Tensor& mask,
    int64_t connectivity) {
  TORCH_CHECK(mask.dim() == 3, "connected_components_3d_cpu expects a 3D mask tensor");
  TORCH_CHECK(
      connectivity == 6 || connectivity == 18 || connectivity == 26,
      "connectivity must be 6, 18, or 26, got ",
      connectivity);

  const int64_t n0 = mask.size(0);
  const int64_t n1 = mask.size(1);
  const int64_t n2 = mask.size(2);
  auto out = torch::zeros({n0, n1, n2}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU));
  if (n0 * n1 * n2 == 0) {
    return std::make_tuple(out, 0);
  }

  auto mask_u8 = (mask > 0).to(torch::kUInt8).contiguous();
  const uint8_t* __restrict__ m_ptr = mask_u8.data_ptr<uint8_t>();

  const int64_t p1 = n1 + 2;
  const int64_t p2 = n2 + 2;
  const int64_t p_total = (n0 + 2) * p1 * p2;
  TORCH_CHECK(p_total <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()), "padded grid exceeds int32");

  // Causal half-neighborhood offsets in padded grid (strictly preceding in raster order)
  int32_t causal_off[13];
  int n_causal = 0;
  for (int dx = -1; dx <= 0; ++dx) {
    for (int dy = -1; dy <= 1; ++dy) {
      for (int dz = -1; dz <= 1; ++dz) {
        if (dx == 0 && (dy > 0 || (dy == 0 && dz >= 0))) {
          continue;
        }
        const int manhattan = std::abs(dx) + std::abs(dy) + std::abs(dz);
        if (connectivity == 6 && manhattan > 1) {
          continue;
        }
        if (connectivity == 18 && manhattan > 2) {
          continue;
        }
        causal_off[n_causal++] = static_cast<int32_t>((dx * p1 + dy) * p2 + dz);
      }
    }
  }

  std::vector<int32_t> lbl_pad(static_cast<size_t>(p_total), 0);
  std::vector<int32_t> parent(1, 0);
  parent.reserve(1024);

  auto uf_find = [&](int32_t x) -> int32_t {
    while (parent[x] != x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  };

  auto uf_union = [&](int32_t a, int32_t b) -> int32_t {
    int32_t ra = uf_find(a);
    int32_t rb = uf_find(b);
    if (ra != rb) {
      if (ra < rb) {
        parent[rb] = ra;
        return ra;
      } else {
        parent[ra] = rb;
        return rb;
      }
    }
    return ra;
  };

  for (int64_t ix = 0; ix < n0; ++ix) {
    for (int64_t iy = 0; iy < n1; ++iy) {
      const int64_t raw_base = (ix * n1 + iy) * n2;
      const int32_t pad_base = static_cast<int32_t>(((ix + 1) * p1 + (iy + 1)) * p2 + 1);
      for (int64_t iz = 0; iz < n2; ++iz) {
        if (m_ptr[raw_base + iz] != 0) {
          const int32_t p = pad_base + static_cast<int32_t>(iz);
          int32_t root = 0;
          for (int k = 0; k < n_causal; ++k) {
            const int32_t nb_lbl = lbl_pad[p + causal_off[k]];
            if (nb_lbl > 0) {
              root = (root == 0) ? uf_find(nb_lbl) : uf_union(root, nb_lbl);
            }
          }
          if (root == 0) {
            root = static_cast<int32_t>(parent.size());
            parent.push_back(root);
          }
          lbl_pad[p] = root;
        }
      }
    }
  }

  // Canonical sequential relabeling 1..num_components in raster discovery order
  const int32_t n_prov = static_cast<int32_t>(parent.size());
  std::vector<int32_t> remap(static_cast<size_t>(n_prov), 0);
  int32_t final_count = 0;
  for (int32_t i = 1; i < n_prov; ++i) {
    const int32_t r = uf_find(i);
    if (r == i) {
      remap[i] = ++final_count;
    } else {
      remap[i] = remap[r];
    }
  }

  int32_t* __restrict__ out_ptr = out.data_ptr<int32_t>();
  at::parallel_for(0, n0, 4, [&](int64_t begin, int64_t end) {
    for (int64_t ix = begin; ix < end; ++ix) {
      for (int64_t iy = 0; iy < n1; ++iy) {
        int32_t* __restrict__ dst = out_ptr + (ix * n1 + iy) * n2;
        const int32_t* __restrict__ src = lbl_pad.data() + ((ix + 1) * p1 + (iy + 1)) * p2 + 1;
        for (int64_t iz = 0; iz < n2; ++iz) {
          dst[iz] = remap[src[iz]];
        }
      }
    }
  });

  return std::make_tuple(out, static_cast<int64_t>(final_count));
}

}  // namespace syntx_aot
