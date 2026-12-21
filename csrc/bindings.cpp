#include "syntx_ops.h"

namespace syntx_aot {

std::tuple<torch::Tensor, torch::Tensor> edt_3d(
    const torch::Tensor& mask,
    double sx,
    double sy,
    double sz,
    bool return_distances,
    bool return_indices,
    bool pad_zero_border,
    bool out_float64) {
#ifdef SYNTX_WITH_MPS
  if (mask.is_mps()) {
    TORCH_CHECK(!out_float64, "edt_3d: float64 output is not supported on MPS");
    return edt_3d_mps(mask, sx, sy, sz, return_distances, return_indices, pad_zero_border);
  }
#endif
#ifdef SYNTX_WITH_CUDA
  if (mask.is_cuda()) {
    return edt_3d_cuda(mask, sx, sy, sz, return_distances, return_indices, pad_zero_border, out_float64);
  }
#endif
  TORCH_CHECK(mask.device().is_cpu(), "edt_3d: unsupported tensor device ", mask.device());
  return edt_3d_cpu(mask, sx, sy, sz, return_distances, return_indices, pad_zero_border, out_float64);
}

torch::Tensor gather_by_linear_index(
    const torch::Tensor& values,
    const torch::Tensor& linear_idx) {
#ifdef SYNTX_WITH_MPS
  if (values.is_mps()) {
    return gather_by_linear_index_mps(values, linear_idx);
  }
#endif
#ifdef SYNTX_WITH_CUDA
  if (values.is_cuda()) {
    return gather_by_linear_index_cuda(values, linear_idx);
  }
#endif
  return gather_by_linear_index_cpu(values, linear_idx);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> label_geometry_moments_3d(
    const torch::Tensor& labels_3d,
    const std::vector<torch::Tensor>& scalars_3d,
    const torch::Tensor& origin_3,
    const torch::Tensor& spacing_3,
    const torch::Tensor& direction_3x3) {
#ifdef SYNTX_WITH_MPS
  if (labels_3d.is_mps()) {
    return label_geometry_moments_3d_mps(labels_3d, scalars_3d, origin_3, spacing_3, direction_3x3);
  }
#endif
#ifdef SYNTX_WITH_CUDA
  if (labels_3d.is_cuda()) {
    return label_geometry_moments_3d_cuda(labels_3d, scalars_3d, origin_3, spacing_3, direction_3x3);
  }
#endif
  return label_geometry_moments_3d_cpu(labels_3d, scalars_3d, origin_3, spacing_3, direction_3x3);
}

torch::Tensor separable_gaussian_3d_fwd(
    const torch::Tensor& grid,
    const c10::optional<torch::Tensor>& kz,
    const c10::optional<torch::Tensor>& ky,
    const c10::optional<torch::Tensor>& kx,
    bool channels_last,
    int64_t mode_code) {
#ifdef SYNTX_WITH_MPS
  if (grid.is_mps()) {
    return separable_gaussian_3d_fwd_mps(grid, kz, ky, kx, channels_last, mode_code);
  }
#endif
#ifdef SYNTX_WITH_CUDA
  if (grid.is_cuda()) {
    return separable_gaussian_3d_fwd_cuda(grid, kz, ky, kx, channels_last, mode_code);
  }
#endif
  return separable_gaussian_3d_fwd_cpu(grid, kz, ky, kx, channels_last, mode_code);
}

torch::Tensor separable_gaussian_3d_bwd(
    const torch::Tensor& grad_out,
    const c10::optional<torch::Tensor>& kz,
    const c10::optional<torch::Tensor>& ky,
    const c10::optional<torch::Tensor>& kx,
    bool channels_last,
    int64_t mode_code) {
#ifdef SYNTX_WITH_MPS
  if (grad_out.is_mps()) {
    return separable_gaussian_3d_bwd_mps(grad_out, kz, ky, kx, channels_last, mode_code);
  }
#endif
#ifdef SYNTX_WITH_CUDA
  if (grad_out.is_cuda()) {
    return separable_gaussian_3d_bwd_cuda(grad_out, kz, ky, kx, channels_last, mode_code);
  }
#endif
  return separable_gaussian_3d_bwd_cpu(grad_out, kz, ky, kx, channels_last, mode_code);
}

std::tuple<torch::Tensor, torch::Tensor> deterministic_grid_sample_bwd(
    const torch::Tensor& grad_out,
    const torch::Tensor& input,
    const torch::Tensor& grid,
    int64_t padding_mode,
    bool need_input,
    bool need_grid) {
#ifdef SYNTX_WITH_MPS
  if (input.is_mps()) {
    return deterministic_grid_sample_bwd_mps(grad_out, input, grid, padding_mode, need_input, need_grid);
  }
#endif
#ifdef SYNTX_WITH_CUDA
  if (input.is_cuda()) {
    return deterministic_grid_sample_bwd_cuda(grad_out, input, grid, padding_mode, need_input, need_grid);
  }
#endif
  return deterministic_grid_sample_bwd_cpu(grad_out, input, grid, padding_mode, need_input, need_grid);
}

torch::Tensor box_mean_3d(
    const torch::Tensor& x,
    int64_t window_size,
    bool count_include_pad) {
  if (x.device().is_cpu()) {
    return box_mean_3d_cpu(x, window_size, count_include_pad);
  }
  const int64_t pad = window_size / 2;
  auto y = torch::avg_pool3d(x, {window_size, 1, 1}, {1, 1, 1}, {pad, 0, 0}, false, count_include_pad);
  y = torch::avg_pool3d(y, {1, window_size, 1}, {1, 1, 1}, {0, pad, 0}, false, count_include_pad);
  return torch::avg_pool3d(y, {1, 1, window_size}, {1, 1, 1}, {0, 0, pad}, false, count_include_pad);
}

torch::Tensor bspline_prefilter_3d_iir(
    const torch::Tensor& t_bcdhw,
    bool mirror_pad_2) {
#ifdef SYNTX_WITH_MPS
  if (t_bcdhw.is_mps()) {
    return bspline_prefilter_3d_iir_mps(t_bcdhw, mirror_pad_2);
  }
#endif
#ifdef SYNTX_WITH_CUDA
  if (t_bcdhw.is_cuda()) {
    return bspline_prefilter_3d_iir_cuda(t_bcdhw, mirror_pad_2);
  }
#endif
  return bspline_prefilter_3d_iir_cpu(t_bcdhw, mirror_pad_2);
}

torch::Tensor bspline_sample_cidx_3d(
    const torch::Tensor& c_pad,
    const torch::Tensor& cidx_b,
    int64_t nx,
    int64_t ny,
    int64_t nz,
    bool check_inside,
    double defaultvalue,
    const c10::optional<torch::Tensor>& scales) {
#ifdef SYNTX_WITH_MPS
  if (c_pad.is_mps()) {
    return bspline_sample_cidx_3d_mps(c_pad, cidx_b, nx, ny, nz, check_inside, defaultvalue, scales);
  }
#endif
#ifdef SYNTX_WITH_CUDA
  if (c_pad.is_cuda()) {
    return bspline_sample_cidx_3d_cuda(c_pad, cidx_b, nx, ny, nz, check_inside, defaultvalue, scales);
  }
#endif
  return bspline_sample_cidx_3d_cpu(c_pad, cidx_b, nx, ny, nz, check_inside, defaultvalue, scales);
}

torch::Tensor windowed_sinc_sample_3d(
    const torch::Tensor& vol_bcdhw,
    const torch::Tensor& cidx,
    int64_t window_kind,
    int64_t radius,
    bool check_inside,
    double defaultvalue) {
#ifdef SYNTX_WITH_MPS
  if (vol_bcdhw.is_mps()) {
    return windowed_sinc_sample_3d_mps(vol_bcdhw, cidx, window_kind, radius, check_inside, defaultvalue);
  }
#endif
#ifdef SYNTX_WITH_CUDA
  if (vol_bcdhw.is_cuda()) {
    return windowed_sinc_sample_3d_cuda(vol_bcdhw, cidx, window_kind, radius, check_inside, defaultvalue);
  }
#endif
  return windowed_sinc_sample_3d_cpu(vol_bcdhw, cidx, window_kind, radius, check_inside, defaultvalue);
}

torch::Tensor gaussian_sample_3d(
    const torch::Tensor& vol_bcdhw,
    const torch::Tensor& cidx,
    const torch::Tensor& sigma_vox_xyz,
    double alpha,
    bool check_inside,
    double defaultvalue) {
#ifdef SYNTX_WITH_MPS
  if (vol_bcdhw.is_mps()) {
    return gaussian_sample_3d_mps(vol_bcdhw, cidx, sigma_vox_xyz, alpha, check_inside, defaultvalue);
  }
#endif
#ifdef SYNTX_WITH_CUDA
  if (vol_bcdhw.is_cuda()) {
    return gaussian_sample_3d_cuda(vol_bcdhw, cidx, sigma_vox_xyz, alpha, check_inside, defaultvalue);
  }
#endif
  return gaussian_sample_3d_cpu(vol_bcdhw, cidx, sigma_vox_xyz, alpha, check_inside, defaultvalue);
}

torch::Tensor polar_decomp_3x3(const torch::Tensor& F) {
#ifdef SYNTX_WITH_MPS
  if (F.is_mps()) {
    return polar_decomp_3x3_mps(F);
  }
#endif
#ifdef SYNTX_WITH_CUDA
  if (F.is_cuda()) {
    return polar_decomp_3x3_cuda(F);
  }
#endif
  return polar_decomp_3x3_cpu(F);
}

torch::Tensor sym3x3_ppd_reorient(
    const torch::Tensor& sym6,
    const torch::Tensor& f_mat,
    bool from_log_domain) {
#ifdef SYNTX_WITH_MPS
  if (sym6.is_mps()) {
    return sym3x3_ppd_reorient_mps(sym6, f_mat, from_log_domain);
  }
#endif
#ifdef SYNTX_WITH_CUDA
  if (sym6.is_cuda()) {
    return sym3x3_ppd_reorient_cuda(sym6, f_mat, from_log_domain);
  }
#endif
  return sym3x3_ppd_reorient_cpu(sym6, f_mat, from_log_domain);
}

torch::Tensor sym3x3_log_encode(const torch::Tensor& sym6) {
  if (sym6.device().is_cpu()) {
    return sym3x3_log_encode_cpu(sym6);
  }
  return sym3x3_log_encode_cpu(sym6.cpu()).to(sym6.device());
}

std::tuple<torch::Tensor, torch::Tensor> jlf_local_patch_search_3d(
    const torch::Tensor& target_ext,
    const torch::Tensor& atlases_ext,
    const torch::Tensor& offsets_i32,
    const torch::Tensor& eval_idx,
    int64_t n0,
    int64_t n1,
    int64_t n2,
    int64_t margin,
    int64_t rad) {
#ifdef SYNTX_WITH_MPS
  if (target_ext.is_mps()) {
    return jlf_local_patch_search_3d_mps(
        target_ext, atlases_ext, offsets_i32, eval_idx, n0, n1, n2, margin, rad);
  }
#endif
#ifdef SYNTX_WITH_CUDA
  if (target_ext.is_cuda()) {
    return jlf_local_patch_search_3d_cuda(
        target_ext, atlases_ext, offsets_i32, eval_idx, n0, n1, n2, margin, rad);
  }
#endif
  return jlf_local_patch_search_3d_cpu(
      target_ext, atlases_ext, offsets_i32, eval_idx, n0, n1, n2, margin, rad);
}

std::tuple<torch::Tensor, torch::Tensor> jlf_sparse_cov_shrink_cholesky_3d(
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
#ifdef SYNTX_WITH_MPS
  if (target_vol.is_mps()) {
    return jlf_sparse_cov_shrink_cholesky_3d_mps(
        target_vol, atlases_vol, off_ids_i32, offsets_i32, xidx,
        n0, n1, n2, margin, rad, mode_code, beta, rho, nonnegative, patch_norm, shrink_c);
  }
#endif
#ifdef SYNTX_WITH_CUDA
  if (target_vol.is_cuda()) {
    return jlf_sparse_cov_shrink_cholesky_3d_cuda(
        target_vol, atlases_vol, off_ids_i32, offsets_i32, xidx,
        n0, n1, n2, margin, rad, mode_code, beta, rho, nonnegative, patch_norm, shrink_c);
  }
#endif
  return jlf_sparse_cov_shrink_cholesky_3d_cpu(
      target_vol, atlases_vol, off_ids_i32, offsets_i32, xidx,
      n0, n1, n2, margin, rad, mode_code, beta, rho, nonnegative, patch_norm, shrink_c);
}

torch::Tensor jlf_overlapping_patch_vote_3d(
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
#ifdef SYNTX_WITH_MPS
  if (labels_ext.is_mps()) {
    return jlf_overlapping_patch_vote_3d_mps(
        labels_ext, off_ids_i32, offsets_i32, w_full_kn, didx,
        num_classes, n0, n1, n2, margin, rad);
  }
#endif
#ifdef SYNTX_WITH_CUDA
  if (labels_ext.is_cuda()) {
    return jlf_overlapping_patch_vote_3d_cuda(
        labels_ext, off_ids_i32, offsets_i32, w_full_kn, didx,
        num_classes, n0, n1, n2, margin, rad);
  }
#endif
  return jlf_overlapping_patch_vote_3d_cpu(
      labels_ext, off_ids_i32, offsets_i32, w_full_kn, didx,
      num_classes, n0, n1, n2, margin, rad);
}

bool has_mps_aot() {
#ifdef SYNTX_WITH_MPS
  return true;
#else
  return false;
#endif
}

bool has_cuda_aot() {
#ifdef SYNTX_WITH_CUDA
  return true;
#else
  return false;
#endif
}

}  // namespace syntx_aot

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() = "Ahead-of-time pre-compiled triple-backend (CPU / Metal MPS / CUDA) spatial & registration kernels for syntx.";

  m.def("has_mps_aot", &syntx_aot::has_mps_aot);
  m.def("has_cuda_aot", &syntx_aot::has_cuda_aot);

  // 1. EDT & Geodesic Propagation
  m.def("edt_3d", &syntx_aot::edt_3d);
  m.def("gather_by_linear_index", &syntx_aot::gather_by_linear_index);
  m.def("propagate_labels_geodesic_3d_cpu", &syntx_aot::propagate_labels_geodesic_3d_cpu);

  // 2. Bipolar Geodesic & Connected Components
  m.def("geodesic_bipolar_arclength_3d_cpu", &syntx_aot::geodesic_bipolar_arclength_3d_cpu);
  m.def("connected_components_3d_cpu", &syntx_aot::connected_components_3d_cpu);

  // 3. Label Geometry Moments & ROI Timeseries
  m.def("label_geometry_moments_3d", &syntx_aot::label_geometry_moments_3d);
  m.def("segmented_label_means_2d_cpu", &syntx_aot::segmented_label_means_2d_cpu);
  m.def("roi_mean_timeseries_4d_cpu", &syntx_aot::roi_mean_timeseries_4d_cpu);

  // 4. Smoothing, Deterministic Grid Sample, LNCC, Mattes MI, Inversion
  m.def("separable_gaussian_3d_fwd", &syntx_aot::separable_gaussian_3d_fwd);
  m.def("separable_gaussian_3d_bwd", &syntx_aot::separable_gaussian_3d_bwd);
  m.def("deterministic_grid_sample_bwd", &syntx_aot::deterministic_grid_sample_bwd);
  m.def("box_mean_3d", &syntx_aot::box_mean_3d);
  m.def("lncc_3d_moments_cpu", &syntx_aot::lncc_3d_moments_cpu);
  m.def("mattes_mi_parzen_fwd_cpu", &syntx_aot::mattes_mi_parzen_fwd_cpu);
  m.def("mattes_mi_parzen_bwd_cpu", &syntx_aot::mattes_mi_parzen_bwd_cpu);
  m.def("batched_mattes_mi_parzen_fwd_cpu", &syntx_aot::batched_mattes_mi_parzen_fwd_cpu);
  m.def("batched_mattes_mi_parzen_bwd_cpu", &syntx_aot::batched_mattes_mi_parzen_bwd_cpu);
  m.def("fixed_point_invert_loop_3d_cpu", &syntx_aot::fixed_point_invert_loop_3d_cpu);
  m.def("hybrid_lm_inverse_3d_cpu", &syntx_aot::hybrid_lm_inverse_3d_cpu);
  m.def("anderson_invert_loop_3d_cpu", &syntx_aot::anderson_invert_loop_3d_cpu);
  m.def("dilate_mask_l1_3d_cpu", &syntx_aot::dilate_mask_l1_3d_cpu);

  // 5. Resampling & 3x3 Tensor Math
  m.def("bspline_prefilter_3d_iir", &syntx_aot::bspline_prefilter_3d_iir);
  m.def("bspline_sample_cidx_3d", &syntx_aot::bspline_sample_cidx_3d);
  m.def("windowed_sinc_sample_3d", &syntx_aot::windowed_sinc_sample_3d);
  m.def("gaussian_sample_3d", &syntx_aot::gaussian_sample_3d);
  m.def("polar_decomp_3x3", &syntx_aot::polar_decomp_3x3);
  m.def("sym3x3_ppd_reorient", &syntx_aot::sym3x3_ppd_reorient);
  m.def("sym3x3_log_encode", &syntx_aot::sym3x3_log_encode);

  // 6. Sparse-xidx JLF
  m.def("jlf_local_patch_search_3d", &syntx_aot::jlf_local_patch_search_3d);
  m.def("jlf_sparse_cov_shrink_cholesky_3d", &syntx_aot::jlf_sparse_cov_shrink_cholesky_3d);
  m.def("jlf_overlapping_patch_vote_3d", &syntx_aot::jlf_overlapping_patch_vote_3d);
}
