#include <stdexcept>

#include <torch/extension.h>

torch::Tensor fps_select_from_similarity_cuda(
    const torch::Tensor& sim_matrix,
    const torch::Tensor& rho_term,
    int64_t total_budget,
    int64_t first,
    double alpha,
    double eps);

torch::Tensor fps_select_from_similarity(
    const torch::Tensor& sim_matrix,
    const torch::Tensor& rho_term,
    int64_t total_budget,
    int64_t first,
    double alpha,
    double eps) {
  if (!sim_matrix.defined() || sim_matrix.dim() != 2 ||
      sim_matrix.size(0) != sim_matrix.size(1)) {
    throw std::runtime_error("sim_matrix must be a square 2D tensor");
  }
  if (!rho_term.defined() || rho_term.dim() != 1 ||
      rho_term.size(0) != sim_matrix.size(0)) {
    throw std::runtime_error("rho_term must match sim_matrix");
  }
  if (!sim_matrix.is_cuda() || !rho_term.is_cuda()) {
    throw std::runtime_error("GSTEP fused FPS requires CUDA tensors");
  }
  return fps_select_from_similarity_cuda(
      sim_matrix, rho_term, total_budget, first, alpha, eps);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def(
      "fps_select_from_similarity",
      &fps_select_from_similarity,
      "GSTEP persistent density-guided FPS (CUDA)");
}
