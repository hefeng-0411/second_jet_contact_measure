#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>

#include "ray_lift_cuda.cuh"

namespace {

__global__ void ray_lift_kernel(
    const float* q,
    const float* metric,
    const int32_t* batch_indices,
    float* output,
    int64_t rows,
    int64_t batches,
    float epsilon) {
    const int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows) {
        return;
    }
    const int32_t batch = batch_indices[row];
    if (batch < 0 || batch >= batches) {
        const float invalid = __int_as_float(0x7fffffff);
        output[row * 3] = invalid;
        output[row * 3 + 1] = invalid;
        output[row * 3 + 2] = invalid;
        return;
    }
    const float q0 = q[row * 3];
    const float q1 = q[row * 3 + 1];
    const float q2 = q[row * 3 + 2];
    const float* matrix = metric + static_cast<int64_t>(batch) * 9;
    const float gq0 = matrix[0] * q0 + matrix[1] * q1 + matrix[2] * q2;
    const float gq1 = matrix[3] * q0 + matrix[4] * q1 + matrix[5] * q2;
    const float gq2 = matrix[6] * q0 + matrix[7] * q1 + matrix[8] * q2;
    const float inverse_norm = rsqrtf(q0 * gq0 + q1 * gq1 + q2 * gq2 + epsilon);
    output[row * 3] = q0 * inverse_norm;
    output[row * 3 + 1] = q1 * inverse_norm;
    output[row * 3 + 2] = q2 * inverse_norm;
}

}

torch::Tensor sjcm_ray_lift_cuda(
    torch::Tensor q,
    torch::Tensor metric,
    torch::Tensor batch_indices,
    double epsilon) {
    const c10::cuda::CUDAGuard guard(q.device());
    auto output = torch::empty_like(q);
    constexpr int threads = 256;
    const int64_t rows = q.size(0);
    const int blocks = static_cast<int>((rows + threads - 1) / threads);
    ray_lift_kernel<<<blocks, threads, 0, at::cuda::getDefaultCUDAStream()>>>(
        q.data_ptr<float>(),
        metric.data_ptr<float>(),
        batch_indices.data_ptr<int32_t>(),
        output.data_ptr<float>(),
        rows,
        metric.size(0),
        static_cast<float>(epsilon));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
