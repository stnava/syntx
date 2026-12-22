"""
syntx — diffeomorphic image registration in PyTorch (with JAX ports of some models)
====================================================================================

2-D / 3-D registration of ``ants.ANTsImage`` pairs. Results are returned in the ANTsPy
``ants.registration`` shape (``warpedmovout``, ``fwdtransforms``, ``invtransforms``, ...), so
transforms can be applied with ``ants.apply_transforms``.

Registration entry points
-------------------------
syntx.syn / syntx.registration
    Symmetric normalization (SyN, model ``SyNTo``): forward and inverse fields meeting at a
    midpoint, optional deep-feature loss.
syntx.tvf / syntx.tvf_registration
    Time-varying velocity field (``TVFModel``), integrated with Euler steps over t in [0, 1].
syntx.syngs / syntx.syngs_registration
    "Geodesic shooting" (``GeodesicShootingModel``): an initial velocity integrated with Euler
    steps; in the default mode this is the flow of a stationary velocity (EPDiff momentum
    transport is not implemented, see ``syntx.syngs``).
syntx.greedy / syntx.greedy_registration
    One-directional greedy SyN (no inverse unless requested).
syntx.auto_reg
    Diagnoses the pair (``diagnose_pair`` / ``synthesize_policy``), picks a method and runs it.
syntx.robust_affine
    Initial rigid / affine alignment used by the deformable methods.

Other public helpers include ``motion_correction``, ``build_template``, ``image_compare``,
``liouville_determinant``, the deformation metrics, landmark detection / matching
(``syntx.landmarks``), scattered-data registration (``syntx.scattered``), figures and reports
(``syntx.viz``) and the modality-plugin dataclasses (``syntx.contract``).

Side effect of import: sets the environment variable ``PYTORCH_MPS_HIGH_WATERMARK_RATIO`` to
"0.0" (no MPS allocator limit) unless it is already set.

Quick start
-----------
>>> import syntx
>>> reg = syntx.syn(fixed=fi, moving=mi)
>>> warped = reg['warpedmovout']
>>> transforms = reg['fwdtransforms']
"""

from .syn import (
    registration,
    SyNTo,
    calculate_inverse_identity_error,
    auto_reg,
    plot_deformation_grid,
    plot_edge_overlay,
)
from .core import (
    normalize_tensor,
    normalize_image,
    get_regularizer,
    list_regularizers,
    project_solenoidal,
    apply_solenoidal_sobolev_operator,
    apply_div_curl_green_operator,
    apply_navier_green_operator,
    apply_masked_incompressible_filter,
    apply_beltrami_regularizer,
    apply_poroelastic_filter,
    apply_hyperelastic_regularizer,
    compute_divergence_nd,
    compute_curl_nd,
    compute_log_jacobian_penalty,
    compute_hyperelastic_volumetric_penalty,
    compute_deviatoric_strain_penalty,
    digital_diffeomorphism_loss,
    digital_diffeomorphism_penalty,
    enforce_digital_diffeomorphism,
    enforce_digital_diffeomorphism_jax,
    enforce_digital_diffeomorphism_nd,
    pullback_digital_diffeomorphism_to_halves,
)
from .syn_jax import SyNTo as SyNToJax
from .transform import SyNToTransform
from .features import (
    FeatureSpaceLoss,
    VGG19Extractor,
    DINOv2Extractor,
    ResNet10Extractor,
    SwinUNETRExtractor,
)
from .image_compare import image_compare, correlation
from .generators import CrossProductGenerator, benchmark_data
from .tvf import TVFModel, tvf_registration
from .tvf_jax import TVFModelJAX
from .syngs import (
    GeodesicShootingModel,
    syngs_registration,
    integrate_momentum,
    shoot_geodesic,
    momentum_to_deformation,
)
from .syngs_jax import (
    GeodesicShootingModelJAX,
    integrate_momentum_jax,
    shoot_geodesic_jax,
    momentum_to_deformation_jax,
)
from . import spatial
from .spatial import (
    connected_components_3d,
    crop_background,
    deformation_gradient,
    edt_physical_3d,
    geodesic_bipolar_arclength_3d,
    plan_safe_registration_crop,
    polar_rotation_field,
    polar_rotation_field_torch,
    propagate_labels_geodesic_3d,
    uncrop_displacement_tensor_zyx,
)
from . import phase_encode
from .phase_encode import (
    PhaseEncode,
    PhaseEncodeError,
    PhaseEncodeUndecidable,
    PhaseEncodeConflict,
    PhaseEncodeVocabularyError,
    PhaseEncodeObliqueError,
    PhaseEncodeRelationError,
    PE_UNRESTRICTED,
    parse_pe_label,
    resolve_phase_encode,
    restrict_for_image,
    restrict_with_provenance,
    relate_phase_encodes,
    pe_to_dict,
    pe_from_dict,
)
from . import contract
from . import tabulate
from .tabulate import (
    label_geometry_moments_3d,
    segmented_label_means_2d,
)
from . import viz
from .viz import (
    render_input_pair_figure,
    render_registration_qc,
    plot_deformation_grid,
    plot_edge_overlay,
    create_registration_report,
    create_population_benchmark_report,
    extract_2d_slice,
    build_engine_provenance,
)
from .robust_affine import RobustAffineSolverError, robust_affine, robust_center_of_mass, compute_center_of_mass, robust_cross_modal_rigid
from . import benchmark
from .benchmark import (
    run_benchmark_suite,
    high_level_benchmark_run,
    evaluate_affine_benchmark,
)
from .pyramid import build_pyramid, plan_levels, plan_scale_space_levels, scale_space_iterations
from .deformation_metrics import (
    compute_harmonic_energy,
    compute_bending_energy,
    compute_jacobian_metrics,
    compute_bidirectional_dice,
)
from .registration_metrics import RegistrationQCReport, evaluate_registration_qc
from .benchmark.metrics import compute_pair_metrics
from . import scattered
from . import landmarks
from .landmarks import (
    detect_blobs_log,
    detect_blobs_dog,
    detect_sift2d,
    detect_sift3d,
    compute_mind,
    extract_mind_at_points,
    match_landmarks,
    ransac_filter,
    compute_tre,
    sinkhorn_matching,
    weighted_procrustes,
    sampled_optimal_transport_affine,
    score_rotation_candidates_sampled,
)
from .scattered import (
    project_scattered_to_grid,
    ScatteredProjector,
    ProjectionConfig,
    differentiable_grid_projection,
    evaluate_field_at_scattered,
    warp_scattered_coordinates,
    ScatteredWarper,
    pullback_grid_to_scattered,
    pushforward_scattered_to_grid,
    transport_scattered_to_scattered,
    ScatteredRegistrationConfig,
    ScatteredRegistrationResult,
    SyNScattered,
    syn_scattered,
)
from .greedy import (
    greedy,
    greedy_registration,
    GreedyRegistrationModel,
)
from .cohort import (
    FixedTarget,
    batch_cc,
    batch_cc2,
    batch_correlation,
    batch_greedy,
    batch_jacobian,
    batch_mattes_mi,
    batch_robust_affine,
    batch_syn,
    batch_tbm,
)
from .hybrid import (
    get_cached_voxelmorph_3d,
    hybrid_greedy,
    hybrid_syn,
)
from .joint_label_fusion import joint_label_fusion, joint_label_fusion_multi

from .surface import (
    compute_surface_classes,
    generate_surface_channels,
    extract_sulcal_probability_map,
)
from .diagnose import (
    ImageDiagnosis,
    PairDiagnosis,
    diagnose_image,
    diagnose_pair,
)
from .policy import (
    RegistrationPolicy,
    synthesize_policy,
    auto_policy_for_images,
)
from .classifier import (
    DiagnosticClassifier3D,
    predict_diagnosis_deep,
)
from . import data
from . import perf_tracking
from .perf_tracking import detect_regressions, load_history, record_run, record_run_and_check
from .template import build_template
from .imaging_utils import cap_resolution_for_registration, clip_cervical_spine_fov
from .image_utils import reflect_image
from .motion import (
    motion_correction,
    MotionParameters,
    TransformCollection,
    MotionCorrectionResult,
    calculate_framewise_displacement,
    band_limited_fd,
    calculate_dvars,
)
from .motion_slice_sets import slice_set_clock, slice_set_clock_from_poses
from .motion_batched import (
    batched_rigid_register_pass,
    batched_rigid_register_pass_temporal,
    batched_rigid_register_pass_adaptive,
    batched_group_bias_register_pass,
    build_encoding_covariates,
    estimate_coarse_fd,
)
from .motion_reference import (
    build_low_motion_reference,
    build_bilateral_window_references,
    encoding_reference_predictor,
    motion_correct_grouped,
    shell_groups,
)
from .motion_design import DESIGNS, Design, make_design, motion_correct_design
from .acquisition_axes import encoding_frame, infer_phase_encode_axis, infer_slice_axis
from .temporal_denoise import (
    gaussian_temporal_average,
    smooth_all_frames,
)
from . import dewarp
from .dewarp import (
    assert_comparable_foreground_extent,
    dewarp_to_anatomical,
    rigid_align_anatomy_to_reference,
    rigid_align_masked_anatomy_to_motion_reference,
    syn_only_reference_to_anatomy_rigid,
    syn_only_motion_reference_to_t1_rigid,
    compose_native_frame_to_anatomy_rigid_transform,
    compose_native_frame_to_t1_rigid_transform,
    compose_anatomy_to_t1_rigid_transform,
    compose_anatomy_to_native_frame_transform,
    compose_native_to_anatomy_transform,
    build_motion_reference,
    apply_transform_chain,
    invert_transformlist,
    compose_transformlists,
    normalize_transformlist,
    DewarpResult,
    AnatomyRigidResult,
    CanonicalSynResult,
    TransformApplication,
)


from . import pose
from .pose import (
    probe_points,
    probe_displacements,
    pose_error,
    pose_error_report,
    PoseErrorReport,
)


from . import curves
from .curves import (
    as_curve_array,
    count_curvature_extrema,
    curve_arc_fraction,
    curve_curvature,
    curve_length,
    curve_segment_lengths,
    curve_tangents,
    curvature_scale_space,
    resample_curve,
    select_matching_scale,
    smooth_curve,
    tangent_scale_space,
    CurveMatch,
    dp_match_grid,
    enforce_bounded_increments,
    enforce_monotone,
    kabsch_rigid,
    match_curves,
    can_batch_open_match,
    match_open_curves_batch,
    open_tangents_and_curvature,
    resample_open_curves_batch,
    smooth_open_curves_batch,
    path_to_map_subsample,
    project_monotone_l2,
    correspondence_error,
    compute_dec_colors,
    fig_to_base64,
    plot_curve_match,
    generate_curve_matching_html_report,
)


from . import transforms
from .transforms import (
    ContinuousField,
    physical_to_normalized,
    Kind,
    TransformElement,
    classify_transform,
    TransformChain,
    map_points_to_moving,
    apply_transforms,
    batch_apply_transforms,
    clear_transform_gpu_caches,
    apply_transforms_to_points,
    resample_image_to_target,
    compose_displacement_fields,
    create_jacobian_determinant_image,
    apply_ants_transform_to_point,
    apply_ants_transform_to_vector,
    transform_index_to_physical_point,
    transform_physical_point_to_index,
    transform_streamlines,
    reorient_vectors,
    reorient_tensors,
    JACOBIAN_CLIP,
    series_rebase,
    compose_displacement,
    signed_jacobian_determinant,
    jacobian_modulation,
    resample_series,
)


from . import frames
from .frames import (
    VECTOR_FRAME,
    bvecs_to_image_frame,
    dec_rgb,
    fsl_handedness,
    image_frame_to_bvecs,
    image_to_lps,
    lps_to_image,
    reference_directions,
    reorient_gradient_table,
)


# Expose syn, registration, auto_reg, and tvf
syn = registration
tvf = tvf_registration
from .liouville import liouville_determinant, determinant_summary
syngs = syngs_registration
affine_benchmark = evaluate_affine_benchmark

__version__ = "6.63.1"



__all__ = [
    "transforms",
    "ContinuousField",
    "physical_to_normalized",
    "Kind",
    "TransformElement",
    "classify_transform",
    "TransformChain",
    "map_points_to_moving",
    "apply_transforms",
    "batch_apply_transforms",
    "clear_transform_gpu_caches",
    "apply_transforms_to_points",
    "resample_image_to_target",
    "compose_displacement_fields",
    "create_jacobian_determinant_image",
    "apply_ants_transform_to_point",
    "apply_ants_transform_to_vector",
    "transform_index_to_physical_point",
    "transform_physical_point_to_index",
    "transform_streamlines",
    "reorient_vectors",
    "reorient_tensors",
    "JACOBIAN_CLIP",
    "series_rebase",
    "compose_displacement",
    "signed_jacobian_determinant",
    "jacobian_modulation",
    "resample_series",
    "curves",
    "as_curve_array",
    "count_curvature_extrema",
    "curve_arc_fraction",
    "curve_curvature",
    "curve_length",
    "curve_segment_lengths",
    "curve_tangents",
    "curvature_scale_space",
    "resample_curve",
    "select_matching_scale",
    "smooth_curve",
    "tangent_scale_space",
    "CurveMatch",
    "dp_match_grid",
    "enforce_bounded_increments",
    "enforce_monotone",
    "kabsch_rigid",
    "match_curves",
    "can_batch_open_match",
    "match_open_curves_batch",
    "open_tangents_and_curvature",
    "resample_open_curves_batch",
    "smooth_open_curves_batch",
    "path_to_map_subsample",
    "project_monotone_l2",
    "correspondence_error",
    "compute_dec_colors",
    "fig_to_base64",
    "plot_curve_match",
    "generate_curve_matching_html_report",
    "pose",
    "probe_points",
    "probe_displacements",
    "pose_error",
    "pose_error_report",
    "PoseErrorReport",
    "dewarp",
    "assert_comparable_foreground_extent",
    "dewarp_to_anatomical",
    "rigid_align_anatomy_to_reference",
    "rigid_align_masked_anatomy_to_motion_reference",
    "syn_only_reference_to_anatomy_rigid",
    "syn_only_motion_reference_to_t1_rigid",
    "compose_native_frame_to_anatomy_rigid_transform",
    "compose_native_frame_to_t1_rigid_transform",
    "compose_anatomy_to_t1_rigid_transform",
    "compose_anatomy_to_native_frame_transform",
    "compose_native_to_anatomy_transform",
    "build_motion_reference",
    "apply_transform_chain",
    "invert_transformlist",
    "compose_transformlists",
    "normalize_transformlist",
    "DewarpResult",
    "AnatomyRigidResult",
    "CanonicalSynResult",
    "TransformApplication",
    "spatial",
    "phase_encode",
    "PhaseEncode",
    "PhaseEncodeError",
    "PhaseEncodeUndecidable",
    "PhaseEncodeConflict",
    "PhaseEncodeVocabularyError",
    "PhaseEncodeObliqueError",
    "PhaseEncodeRelationError",
    "PE_UNRESTRICTED",
    "parse_pe_label",
    "resolve_phase_encode",
    "restrict_for_image",
    "restrict_with_provenance",
    "relate_phase_encodes",
    "pe_to_dict",
    "pe_from_dict",
    "contract",
    "tabulate",
    "viz",
    "syn",
    "registration",
    "auto_reg",
    "normalize_tensor",
    "normalize_image",
    "plot_deformation_grid",
    "plot_edge_overlay",
    "render_registration_qc",
    "render_input_pair_figure",
    "create_registration_report",
    "create_population_benchmark_report",
    "build_engine_provenance",
    "SyNTo",
    "SyNToJax",
    "SyNToTransform",
    "calculate_inverse_identity_error",
    "FeatureSpaceLoss",
    "VGG19Extractor",
    "DINOv2Extractor",
    "ResNet10Extractor",
    "SwinUNETRExtractor",
    "image_compare",
    "correlation",
    "cap_resolution_for_registration",
    "clip_cervical_spine_fov",
    "CrossProductGenerator",
    "benchmark_data",
    "TVFModel",
    "TVFModelJAX",
    "tvf_registration",
    "tvf",
    "GeodesicShootingModel",
    "GeodesicShootingModelJAX",
    "syngs_registration",
    "syngs",
    "integrate_momentum",
    "shoot_geodesic",
    "momentum_to_deformation",
    "integrate_momentum_jax",
    "shoot_geodesic_jax",
    "momentum_to_deformation_jax",
    "robust_affine",
    "RobustAffineSolverError",
    "robust_center_of_mass",
    "compute_center_of_mass",
    "extract_2d_slice",
    "run_benchmark_suite",
    "high_level_benchmark_run",
    "compute_pair_metrics",
    "scattered",
    "landmarks",
    "detect_blobs_log",
    "detect_blobs_dog",
    "detect_sift2d",
    "detect_sift3d",
    "compute_mind",
    "extract_mind_at_points",
    "match_landmarks",
    "ransac_filter",
    "compute_tre",
    "project_scattered_to_grid",
    "ScatteredProjector",
    "ProjectionConfig",
    "differentiable_grid_projection",
    "evaluate_field_at_scattered",
    "warp_scattered_coordinates",
    "ScatteredWarper",
    "pullback_grid_to_scattered",
    "pushforward_scattered_to_grid",
    "transport_scattered_to_scattered",
    "ScatteredRegistrationConfig",
    "ScatteredRegistrationResult",
    "SyNScattered",
    "syn_scattered",
    "greedy",
    "greedy_registration",
    "GreedyRegistrationModel",
    "FixedTarget",
    "batch_cc",
    "batch_cc2",
    "batch_correlation",
    "batch_greedy",
    "batch_jacobian",
    "batch_mattes_mi",
    "batch_robust_affine",
    "batch_syn",
    "batch_tbm",
    "get_cached_voxelmorph_3d",
    "hybrid_greedy",
    "hybrid_syn",
    "ImageDiagnosis",
    "PairDiagnosis",
    "diagnose_image",
    "diagnose_pair",
    "RegistrationPolicy",
    "synthesize_policy",
    "auto_policy_for_images",
    "data",
    "build_template",
    "reflect_image",
    "motion_correction",
    "MotionParameters",
    "TransformCollection",
    "MotionCorrectionResult",
    "calculate_framewise_displacement",
    "band_limited_fd",
    "slice_set_clock",
    "slice_set_clock_from_poses",
    "calculate_dvars",
    "batched_rigid_register_pass",
    "batched_rigid_register_pass_temporal",
    "batched_rigid_register_pass_adaptive",
    "batched_group_bias_register_pass",
    "build_encoding_covariates",
    "estimate_coarse_fd",
    "build_low_motion_reference",
    "build_bilateral_window_references",
    "encoding_reference_predictor",
    "motion_correct_grouped",
    "shell_groups",
    "DESIGNS",
    "Design",
    "make_design",
    "motion_correct_design",
    "encoding_frame",
    "infer_phase_encode_axis",
    "infer_slice_axis",
    "gaussian_temporal_average",
    "smooth_all_frames",
    "crop_background",
    "deformation_gradient",
    "edt_physical_3d",
    "propagate_labels_geodesic_3d",
    "geodesic_bipolar_arclength_3d",
    "connected_components_3d",
    "label_geometry_moments_3d",
    "segmented_label_means_2d",
    "plan_safe_registration_crop",
    "polar_rotation_field",
    "polar_rotation_field_torch",
    "uncrop_displacement_tensor_zyx",
    "RegistrationQCReport",
    "evaluate_registration_qc",
    "get_regularizer",
    "list_regularizers",
    "project_solenoidal",
    "apply_solenoidal_sobolev_operator",
    "apply_div_curl_green_operator",
    "apply_navier_green_operator",
    "apply_masked_incompressible_filter",
    "apply_beltrami_regularizer",
    "apply_poroelastic_filter",
    "apply_hyperelastic_regularizer",
    "compute_divergence_nd",
    "compute_curl_nd",
    "compute_log_jacobian_penalty",
    "compute_hyperelastic_volumetric_penalty",
    "compute_deviatoric_strain_penalty",
    "digital_diffeomorphism_loss",
    "digital_diffeomorphism_penalty",
    "enforce_digital_diffeomorphism",
    "enforce_digital_diffeomorphism_jax",
    "enforce_digital_diffeomorphism_nd",
    "pullback_digital_diffeomorphism_to_halves",
    "joint_label_fusion",
    "joint_label_fusion_multi",
    "frames",
    "VECTOR_FRAME",
    "bvecs_to_image_frame",
    "dec_rgb",
    "fsl_handedness",
    "image_frame_to_bvecs",
    "image_to_lps",
    "lps_to_image",
    "reference_directions",
    "reorient_gradient_table",
    "__version__",
]
