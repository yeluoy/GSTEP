#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>

namespace {

struct BestPair {
  float value;
  int index;
};

__device__ __forceinline__ BestPair choose_better(BestPair lhs, BestPair rhs) {
  if (rhs.value > lhs.value) {
    return rhs;
  }
  if (rhs.value < lhs.value) {
    return lhs;
  }
  return rhs.index < lhs.index ? rhs : lhs;
}

template <int Threads>
__global__ void density_guided_fps_kernel(
    const float* __restrict__ similarity,
    const float* __restrict__ rho_term,
    int64_t* __restrict__ selected,
    bool* __restrict__ selected_mask,
    float* __restrict__ min_distances,
    int num_tokens,
    int total_budget,
    int first,
    float alpha,
    float eps) {
  __shared__ int current_index;
  __shared__ BestPair reduction[Threads];

  for (int index = threadIdx.x; index < num_tokens; index += Threads) {
    selected_mask[index] = false;
    min_distances[index] = INFINITY;
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    current_index = first;
    selected[0] = static_cast<int64_t>(first);
    selected_mask[first] = true;
  }
  __syncthreads();

  for (int step = 1; step < total_budget; ++step) {
    const int current = current_index;
    BestPair local{-INFINITY, 0};

    for (int index = threadIdx.x; index < num_tokens; index += Threads) {
      float distance = 1.0f - similarity[current * num_tokens + index];
      distance = fmaxf(distance, 0.0f);
      const float min_distance = fminf(min_distances[index], distance);
      min_distances[index] = min_distance;

      const float score = selected_mask[index]
          ? -INFINITY
          : alpha * logf(min_distance + eps) + rho_term[index];
      local = choose_better(local, BestPair{score, index});
    }

    reduction[threadIdx.x] = local;
    __syncthreads();
    for (int stride = Threads / 2; stride > 0; stride >>= 1) {
      if (threadIdx.x < stride) {
        reduction[threadIdx.x] =
            choose_better(reduction[threadIdx.x], reduction[threadIdx.x + stride]);
      }
      __syncthreads();
    }

    if (threadIdx.x == 0) {
      const int next = reduction[0].index;
      current_index = next;
      selected[step] = static_cast<int64_t>(next);
      selected_mask[next] = true;
    }
    __syncthreads();
  }
}

}  // namespace

torch::Tensor fps_select_from_similarity_cuda(
    const torch::Tensor& sim_matrix,
    const torch::Tensor& rho_term,
    int64_t total_budget,
    int64_t first,
    double alpha,
    double eps) {
  const int64_t num_tokens_i64 = sim_matrix.size(0);
  total_budget = std::max<int64_t>(1, std::min(total_budget, num_tokens_i64));
  if (first < 0 || first >= num_tokens_i64) {
    throw std::runtime_error("first index is out of range");
  }

  auto similarity = sim_matrix.to(torch::kFloat32).contiguous();
  auto rho = rho_term.to(torch::kFloat32).contiguous();
  auto long_options = torch::TensorOptions().dtype(torch::kLong).device(similarity.device());
  auto bool_options = torch::TensorOptions().dtype(torch::kBool).device(similarity.device());
  auto float_options = torch::TensorOptions().dtype(torch::kFloat32).device(similarity.device());

  auto selected = torch::empty({total_budget}, long_options);
  auto selected_mask = torch::empty({num_tokens_i64}, bool_options);
  auto min_distances = torch::empty({num_tokens_i64}, float_options);

  constexpr int Threads = 256;
  const auto stream = at::cuda::getCurrentCUDAStream();
  density_guided_fps_kernel<Threads><<<1, Threads, 0, stream>>>(
      similarity.data_ptr<float>(),
      rho.data_ptr<float>(),
      selected.data_ptr<int64_t>(),
      selected_mask.data_ptr<bool>(),
      min_distances.data_ptr<float>(),
      static_cast<int>(num_tokens_i64),
      static_cast<int>(total_budget),
      static_cast<int>(first),
      static_cast<float>(alpha),
      static_cast<float>(eps));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return selected;
}
