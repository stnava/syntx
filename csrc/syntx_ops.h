#pragma once

#include <torch/extension.h>
#include <cstdint>
#include <tuple>
#include <vector>

namespace syntx_aot {

// ============================================================================
// 1. Physical-Space 3D Parabolic EDT & Geodesic Wavefront Propagation
// ============================================================================
std::tuple<torch::Tensor, torch::Tensor> edt_3d_cpu(
    const torch::Tensor& mask,
    double sx,
    double sy,
    double sz,
    bool return_distances,
    bool return_indices,
    bool pad_zero_border,
    bool out_float64);

torch::Tensor gather_by_linear_index_cpu(
    const torch::Tensor& values,
    const torch::Tensor& linear_idx);

torch::Tensor propagate_labels_geodesic_3d_cpu(
    const torch::Tensor& domain_mask,
    const torch::Tensor& seed_labels,
    double sx,
    double sy,
    double sz,
    const torch::Tensor& direction_3x3,
    double max_dist_mm);

#ifdef SYNTX_WITH_MPS
std::tuple<torch::Tensor, torch::Tensor> edt_3d_mps(
    const torch::Tensor& mask,
    double sx,
    double sy,
    double sz,
    bool return_distances,
    bool return_indices,
    bool pad_zero_border);

torch::Tensor gather_by_linear_index_mps(
    const torch::Tensor& values,
    const torch::Tensor& linear_idx);
#endif

#ifdef SYNTX_WITH_CUDA
std::tuple<torch::Tensor, torch::Tensor> edt_3d_cuda(
    const torch::Tensor& mask,
    double sx,
    double sy,
    double sz,
    bool return_distances,
    bool return_indices,
    bool pad_zero_border,
    bool out_float64);

torch::Tensor gather_by_linear_index_cuda(
    const torch::Tensor& values,
    const torch::Tensor& linear_idx);
#endif

std::tuple<torch::Tensor, torch::Tensor> edt_3d(
    const torch::Tensor& mask,
    double sx,
    double sy,
    double sz,
    bool return_distances,
    bool return_indices,
    bool pad_zero_border,
    bool out_float64);

torch::Tensor gather_by_linear_index(
    const torch::Tensor& values,
    const torch::Tensor& linear_idx);

// ============================================================================
// 2. Grid-Direct Zero-CSR 26-Neighbor Physical Bipolar Geodesic & CC3D
// ============================================================================
torch::Tensor geodesic_bipolar_arclength_3d_cpu(
    const torch::Tensor& mask,
    double sx,
    double sy,
    double sz,
    const torch::Tensor& origin_3,
    const torch::Tensor& direction_3x3);

std::tuple<torch::Tensor, int64_t> connected_components_3d_cpu(
    const torch::Tensor& mask,
    int64_t connectivity);

// ============================================================================
// 3. Single-Pass 3D Label Geometry Moments & Segmented ROI Timeseries
// ============================================================================
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> label_geometry_moments_3d_cpu(
    const torch::Tensor& labels_3d,
    const std::vector<torch::Tensor>& scalars_3d,
    const torch::Tensor& origin_3,
    const torch::Tensor& spacing_3,
    const torch::Tensor& direction_3x3);

#ifdef SYNTX_WITH_MPS
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> label_geometry_moments_3d_mps(
    const torch::Tensor& labels_3d,
    const std::vector<torch::Tensor>& scalars_3d,
    const torch::Tensor& origin_3,
    const torch::Tensor& spacing_3,
    const torch::Tensor& direction_3x3);
#endif

#ifdef SYNTX_WITH_CUDA
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> label_geometry_moments_3d_cuda(
    const torch::Tensor& labels_3d,
    const std::vector<torch::Tensor>& scalars_3d,
    const torch::Tensor& origin_3,
    const torch::Tensor& spacing_3,
    const torch::Tensor& direction_3x3);
#endif

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> label_geometry_moments_3d(
    const torch::Tensor& labels_3d,
    const std::vector<torch::Tensor>& scalars_3d,
    const torch::Tensor& origin_3,
    const torch::Tensor& spacing_3,
    const torch::Tensor& direction_3x3);

std::tuple<torch::Tensor, torch::Tensor> segmented_label_means_2d_cpu(
    const torch::Tensor& values_2d,
    const torch::Tensor& labels_1d);

std::tuple<torch::Tensor, torch::Tensor> roi_mean_timeseries_4d_cpu(
    const torch::Tensor& ts_4d,
    const torch::Tensor& labels_3d);

// ============================================================================
// 4. Separable Gaussian, Deterministic Grid Sample, LNCC, Mattes MI, Inversion
// ============================================================================
torch::Tensor separable_gaussian_3d_fwd_cpu(
    const torch::Tensor& grid,
    const c10::optional<torch::Tensor>& kz,
    const c10::optional<torch::Tensor>& ky,
    const c10::optional<torch::Tensor>& kx,
    bool channels_last,
    int64_t mode_code);

torch::Tensor separable_gaussian_3d_bwd_cpu(
    const torch::Tensor& grad_out,
    const c10::optional<torch::Tensor>& kz,
    const c10::optional<torch::Tensor>& ky,
    const c10::optional<torch::Tensor>& kx,
    bool channels_last,
    int64_t mode_code);

std::tuple<torch::Tensor, torch::Tensor> deterministic_grid_sample_bwd_cpu(
    const torch::Tensor& grad_out,
    const torch::Tensor& input,
    const torch::Tensor& grid,
    int64_t padding_mode,
    bool need_input,
    bool need_grid);

torch::Tensor box_mean_3d_cpu(
    const torch::Tensor& x,
    int64_t window_size,
    bool count_include_pad);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
lncc_3d_moments_cpu(
    const torch::Tensor& I,
    const torch::Tensor& J,
    int64_t window_size);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> mattes_mi_parzen_fwd_cpu(
    const torch::Tensor& x,
    const torch::Tensor& y,
    const c10::optional<torch::Tensor>& fixed_weights,
    int64_t num_bins,
    double min_val,
    double max_val,
    double pad,
    int64_t chunk_size);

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
    bool need_y);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> batched_mattes_mi_parzen_fwd_cpu(
    const torch::Tensor& x_batch,
    const torch::Tensor& fixed_weights,
    int64_t num_bins,
    double min_val,
    double max_val,
    double pad,
    int64_t chunk_size);

torch::Tensor batched_mattes_mi_parzen_bwd_cpu(
    const torch::Tensor& grad_out,
    const torch::Tensor& x_batch,
    const torch::Tensor& fixed_weights,
    const torch::Tensor& ratio,
    const torch::Tensor& total_sum,
    int64_t num_bins,
    double min_val,
    double max_val,
    double pad);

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
    bool stationary_boundary);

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
    bool stationary_boundary);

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
    bool stationary_boundary);

torch::Tensor dilate_mask_l1_3d_cpu(
    const torch::Tensor& mask,
    int64_t radius);

// ============================================================================
// 5. Resampling (Unser IIR B-spline, Windowed-Sinc, Gaussian) & 3x3 Tensor Math
// ============================================================================
torch::Tensor bspline_prefilter_3d_iir_cpu(
    const torch::Tensor& t_bcdhw,
    bool mirror_pad_2);

torch::Tensor bspline_sample_cidx_3d_cpu(
    const torch::Tensor& c_pad,
    const torch::Tensor& cidx_b,
    int64_t nx,
    int64_t ny,
    int64_t nz,
    bool check_inside,
    double defaultvalue,
    const c10::optional<torch::Tensor>& scales);

torch::Tensor windowed_sinc_sample_3d_cpu(
    const torch::Tensor& vol_bcdhw,
    const torch::Tensor& cidx,
    int64_t window_kind,
    int64_t radius,
    bool check_inside,
    double defaultvalue);

torch::Tensor gaussian_sample_3d_cpu(
    const torch::Tensor& vol_bcdhw,
    const torch::Tensor& cidx,
    const torch::Tensor& sigma_vox_xyz,
    double alpha,
    bool check_inside,
    double defaultvalue);

torch::Tensor polar_decomp_3x3_cpu(const torch::Tensor& F);

torch::Tensor sym3x3_ppd_reorient_cpu(
    const torch::Tensor& sym6,
    const torch::Tensor& f_mat,
    bool from_log_domain);

torch::Tensor sym3x3_log_encode_cpu(const torch::Tensor& sym6);

// ============================================================================
// 6. Sparse-xidx Joint Label Fusion (Search, Cov+Shrink+Cholesky, Vote)
// ============================================================================
std::tuple<torch::Tensor, torch::Tensor> jlf_local_patch_search_3d_cpu(
    const torch::Tensor& target_ext,
    const torch::Tensor& atlases_ext,
    const torch::Tensor& offsets_i32,
    const torch::Tensor& eval_idx,
    int64_t n0,
    int64_t n1,
    int64_t n2,
    int64_t margin,
    int64_t rad);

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
    double shrink_c);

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
    int64_t rad);

// ============================================================================
// MPS & CUDA AOT Backends for 4, 5, 6 + Unified Dispatchers
// ============================================================================
#ifdef SYNTX_WITH_MPS
torch::Tensor separable_gaussian_3d_fwd_mps(
    const torch::Tensor& grid,
    const c10::optional<torch::Tensor>& kz,
    const c10::optional<torch::Tensor>& ky,
    const c10::optional<torch::Tensor>& kx,
    bool channels_last,
    int64_t mode_code);

torch::Tensor separable_gaussian_3d_bwd_mps(
    const torch::Tensor& grad_out,
    const c10::optional<torch::Tensor>& kz,
    const c10::optional<torch::Tensor>& ky,
    const c10::optional<torch::Tensor>& kx,
    bool channels_last,
    int64_t mode_code);

std::tuple<torch::Tensor, torch::Tensor> deterministic_grid_sample_bwd_mps(
    const torch::Tensor& grad_out,
    const torch::Tensor& input,
    const torch::Tensor& grid,
    int64_t padding_mode,
    bool need_input,
    bool need_grid);

torch::Tensor bspline_prefilter_3d_iir_mps(
    const torch::Tensor& t_bcdhw,
    bool mirror_pad_2);

torch::Tensor bspline_sample_cidx_3d_mps(
    const torch::Tensor& c_pad,
    const torch::Tensor& cidx_b,
    int64_t nx,
    int64_t ny,
    int64_t nz,
    bool check_inside,
    double defaultvalue,
    const c10::optional<torch::Tensor>& scales);

torch::Tensor windowed_sinc_sample_3d_mps(
    const torch::Tensor& vol_bcdhw,
    const torch::Tensor& cidx,
    int64_t window_kind,
    int64_t radius,
    bool check_inside,
    double defaultvalue);

torch::Tensor gaussian_sample_3d_mps(
    const torch::Tensor& vol_bcdhw,
    const torch::Tensor& cidx,
    const torch::Tensor& sigma_vox_xyz,
    double alpha,
    bool check_inside,
    double defaultvalue);

torch::Tensor polar_decomp_3x3_mps(const torch::Tensor& F);

torch::Tensor sym3x3_ppd_reorient_mps(
    const torch::Tensor& sym6,
    const torch::Tensor& f_mat,
    bool from_log_domain);

std::tuple<torch::Tensor, torch::Tensor> jlf_local_patch_search_3d_mps(
    const torch::Tensor& target_ext,
    const torch::Tensor& atlases_ext,
    const torch::Tensor& offsets_i32,
    const torch::Tensor& eval_idx,
    int64_t n0,
    int64_t n1,
    int64_t n2,
    int64_t margin,
    int64_t rad);

std::tuple<torch::Tensor, torch::Tensor> jlf_sparse_cov_shrink_cholesky_3d_mps(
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
    double shrink_c);

torch::Tensor jlf_overlapping_patch_vote_3d_mps(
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
    int64_t rad);
#endif

#ifdef SYNTX_WITH_CUDA
torch::Tensor separable_gaussian_3d_fwd_cuda(
    const torch::Tensor& grid,
    const c10::optional<torch::Tensor>& kz,
    const c10::optional<torch::Tensor>& ky,
    const c10::optional<torch::Tensor>& kx,
    bool channels_last,
    int64_t mode_code);

torch::Tensor separable_gaussian_3d_bwd_cuda(
    const torch::Tensor& grad_out,
    const c10::optional<torch::Tensor>& kz,
    const c10::optional<torch::Tensor>& ky,
    const c10::optional<torch::Tensor>& kx,
    bool channels_last,
    int64_t mode_code);

std::tuple<torch::Tensor, torch::Tensor> deterministic_grid_sample_bwd_cuda(
    const torch::Tensor& grad_out,
    const torch::Tensor& input,
    const torch::Tensor& grid,
    int64_t padding_mode,
    bool need_input,
    bool need_grid);

torch::Tensor bspline_prefilter_3d_iir_cuda(
    const torch::Tensor& t_bcdhw,
    bool mirror_pad_2);

torch::Tensor bspline_sample_cidx_3d_cuda(
    const torch::Tensor& c_pad,
    const torch::Tensor& cidx_b,
    int64_t nx,
    int64_t ny,
    int64_t nz,
    bool check_inside,
    double defaultvalue,
    const c10::optional<torch::Tensor>& scales);

torch::Tensor windowed_sinc_sample_3d_cuda(
    const torch::Tensor& vol_bcdhw,
    const torch::Tensor& cidx,
    int64_t window_kind,
    int64_t radius,
    bool check_inside,
    double defaultvalue);

torch::Tensor gaussian_sample_3d_cuda(
    const torch::Tensor& vol_bcdhw,
    const torch::Tensor& cidx,
    const torch::Tensor& sigma_vox_xyz,
    double alpha,
    bool check_inside,
    double defaultvalue);

torch::Tensor polar_decomp_3x3_cuda(const torch::Tensor& F);

torch::Tensor sym3x3_ppd_reorient_cuda(
    const torch::Tensor& sym6,
    const torch::Tensor& f_mat,
    bool from_log_domain);

std::tuple<torch::Tensor, torch::Tensor> jlf_local_patch_search_3d_cuda(
    const torch::Tensor& target_ext,
    const torch::Tensor& atlases_ext,
    const torch::Tensor& offsets_i32,
    const torch::Tensor& eval_idx,
    int64_t n0,
    int64_t n1,
    int64_t n2,
    int64_t margin,
    int64_t rad);

std::tuple<torch::Tensor, torch::Tensor> jlf_sparse_cov_shrink_cholesky_3d_cuda(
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
    double shrink_c);

torch::Tensor jlf_overlapping_patch_vote_3d_cuda(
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
    int64_t rad);
#endif

// Unified device-dispatching entry points
torch::Tensor separable_gaussian_3d_fwd(
    const torch::Tensor& grid,
    const c10::optional<torch::Tensor>& kz,
    const c10::optional<torch::Tensor>& ky,
    const c10::optional<torch::Tensor>& kx,
    bool channels_last,
    int64_t mode_code);

torch::Tensor separable_gaussian_3d_bwd(
    const torch::Tensor& grad_out,
    const c10::optional<torch::Tensor>& kz,
    const c10::optional<torch::Tensor>& ky,
    const c10::optional<torch::Tensor>& kx,
    bool channels_last,
    int64_t mode_code);

std::tuple<torch::Tensor, torch::Tensor> deterministic_grid_sample_bwd(
    const torch::Tensor& grad_out,
    const torch::Tensor& input,
    const torch::Tensor& grid,
    int64_t padding_mode,
    bool need_input,
    bool need_grid);

torch::Tensor box_mean_3d(
    const torch::Tensor& x,
    int64_t window_size,
    bool count_include_pad);

torch::Tensor bspline_prefilter_3d_iir(
    const torch::Tensor& t_bcdhw,
    bool mirror_pad_2);

torch::Tensor bspline_sample_cidx_3d(
    const torch::Tensor& c_pad,
    const torch::Tensor& cidx_b,
    int64_t nx,
    int64_t ny,
    int64_t nz,
    bool check_inside,
    double defaultvalue,
    const c10::optional<torch::Tensor>& scales);

torch::Tensor windowed_sinc_sample_3d(
    const torch::Tensor& vol_bcdhw,
    const torch::Tensor& cidx,
    int64_t window_kind,
    int64_t radius,
    bool check_inside,
    double defaultvalue);

torch::Tensor gaussian_sample_3d(
    const torch::Tensor& vol_bcdhw,
    const torch::Tensor& cidx,
    const torch::Tensor& sigma_vox_xyz,
    double alpha,
    bool check_inside,
    double defaultvalue);

torch::Tensor polar_decomp_3x3(const torch::Tensor& F);

torch::Tensor sym3x3_ppd_reorient(
    const torch::Tensor& sym6,
    const torch::Tensor& f_mat,
    bool from_log_domain);

torch::Tensor sym3x3_log_encode(const torch::Tensor& sym6);

std::tuple<torch::Tensor, torch::Tensor> jlf_local_patch_search_3d(
    const torch::Tensor& target_ext,
    const torch::Tensor& atlases_ext,
    const torch::Tensor& offsets_i32,
    const torch::Tensor& eval_idx,
    int64_t n0,
    int64_t n1,
    int64_t n2,
    int64_t margin,
    int64_t rad);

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
    double shrink_c);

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
    int64_t rad);

}  // namespace syntx_aot
