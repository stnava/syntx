#ifdef SYNTX_WITH_CUDA

#include "../syntx_ops.h"
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>

namespace syntx_aot {

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> label_geometry_moments_3d_cuda(
    const torch::Tensor& labels_3d,
    const std::vector<torch::Tensor>& scalars_3d,
    const torch::Tensor& origin_3,
    const torch::Tensor& spacing_3,
    const torch::Tensor& direction_3x3) {
  std::vector<torch::Tensor> sc_cpu;
  sc_cpu.reserve(scalars_3d.size());
  for (const auto& s : scalars_3d) {
    sc_cpu.push_back(s.cpu());
  }
  return label_geometry_moments_3d_cpu(labels_3d.cpu(), sc_cpu, origin_3.cpu(), spacing_3.cpu(), direction_3x3.cpu());
}

}  // namespace syntx_aot

#endif  // SYNTX_WITH_CUDA
