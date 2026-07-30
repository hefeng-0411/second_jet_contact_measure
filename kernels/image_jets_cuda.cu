#include <ATen/Dispatch.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>

#include "image_jets_cuda.cuh"

namespace {

template <typename scalar_t>
__device__ float read_pixel(
    const scalar_t* input,
    int64_t n,
    int64_t c,
    int64_t h,
    int64_t w,
    int64_t height,
    int64_t width,
    int64_t stride_n,
    int64_t stride_c,
    int64_t stride_h,
    int64_t stride_w) {
    h = max(static_cast<int64_t>(0), min(height - 1, h));
    w = max(static_cast<int64_t>(0), min(width - 1, w));
    return static_cast<float>(
        input[n * stride_n + c * stride_c + h * stride_h + w * stride_w]);
}

template <typename scalar_t>
__global__ void image_jets_kernel(
    const scalar_t* input,
    float* output,
    int64_t count,
    int64_t height,
    int64_t width,
    int64_t stride_n,
    int64_t stride_c,
    int64_t stride_h,
    int64_t stride_w) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) {
        return;
    }
    const int64_t c = index % 3;
    const int64_t pixel = index / 3;
    const int64_t w = pixel % width;
    const int64_t h = (pixel / width) % height;
    const int64_t n = pixel / (width * height);
    const float center = read_pixel(
        input, n, c, h, w, height, width, stride_n, stride_c, stride_h, stride_w);
    const float left = read_pixel(
        input, n, c, h, w - 1, height, width, stride_n, stride_c, stride_h, stride_w);
    const float right = read_pixel(
        input, n, c, h, w + 1, height, width, stride_n, stride_c, stride_h, stride_w);
    const float up = read_pixel(
        input, n, c, h - 1, w, height, width, stride_n, stride_c, stride_h, stride_w);
    const float down = read_pixel(
        input, n, c, h + 1, w, height, width, stride_n, stride_c, stride_h, stride_w);
    const float upper_left = read_pixel(
        input, n, c, h - 1, w - 1, height, width, stride_n, stride_c, stride_h, stride_w);
    const float upper_right = read_pixel(
        input, n, c, h - 1, w + 1, height, width, stride_n, stride_c, stride_h, stride_w);
    const float lower_left = read_pixel(
        input, n, c, h + 1, w - 1, height, width, stride_n, stride_c, stride_h, stride_w);
    const float lower_right = read_pixel(
        input, n, c, h + 1, w + 1, height, width, stride_n, stride_c, stride_h, stride_w);
    const float values[6] = {
        center,
        0.5f * (right - left),
        0.5f * (down - up),
        right - 2.0f * center + left,
        0.25f * (lower_right - lower_left - upper_right + upper_left),
        down - 2.0f * center + up};
    const int64_t output_base = pixel * 18;
    for (int component = 0; component < 6; ++component) {
        output[output_base + component * 3 + c] = values[component];
    }
}

}

torch::Tensor sjcm_image_jets_cuda(torch::Tensor images) {
    const c10::cuda::CUDAGuard guard(images.device());
    const int64_t batches = images.size(0);
    const int64_t height = images.size(2);
    const int64_t width = images.size(3);
    auto output = torch::empty(
        {batches, height, width, 18},
        images.options().dtype(torch::kFloat).memory_format(torch::MemoryFormat::Contiguous));
    const int64_t count = batches * height * width * 3;
    constexpr int threads = 256;
    const int blocks = static_cast<int>((count + threads - 1) / threads);
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half,
        at::ScalarType::BFloat16,
        images.scalar_type(),
        "sjcm_image_jets_cuda",
        [&] {
            image_jets_kernel<scalar_t><<<blocks, threads, 0, at::cuda::getDefaultCUDAStream()>>>(
                images.data_ptr<scalar_t>(),
                output.data_ptr<float>(),
                count,
                height,
                width,
                images.stride(0),
                images.stride(1),
                images.stride(2),
                images.stride(3));
        });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
