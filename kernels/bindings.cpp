#include <torch/extension.h>

#include "image_jets_cuda.cuh"
#include "ray_lift_cuda.cuh"

namespace {

void require_cuda(const torch::Tensor& tensor, const char* name) {
    TORCH_CHECK(tensor.is_cuda(), name, " must be CUDA");
}

void require_finite_shape(const torch::Tensor& tensor, int64_t dimensions, const char* name) {
    TORCH_CHECK(tensor.dim() == dimensions, name, " has invalid rank");
    TORCH_CHECK(tensor.numel() > 0, name, " must be nonempty");
}

torch::Tensor image_jets(torch::Tensor images) {
    require_cuda(images, "images");
    require_finite_shape(images, 4, "images");
    TORCH_CHECK(images.size(1) == 3, "images must have three RGB channels");
    TORCH_CHECK(
        images.scalar_type() == torch::kFloat ||
        images.scalar_type() == torch::kHalf ||
        images.scalar_type() == torch::kBFloat16,
        "images must be FP32, FP16, or BF16");
    TORCH_CHECK(
        images.is_contiguous() ||
        images.is_contiguous(torch::MemoryFormat::ChannelsLast),
        "images must be contiguous or channels-last contiguous");
    return sjcm_image_jets_cuda(images);
}

torch::Tensor ray_lift(
    torch::Tensor q,
    torch::Tensor metric,
    torch::Tensor batch_indices,
    double epsilon) {
    require_cuda(q, "q");
    require_cuda(metric, "metric");
    require_cuda(batch_indices, "batch_indices");
    require_finite_shape(q, 2, "q");
    require_finite_shape(metric, 3, "metric");
    require_finite_shape(batch_indices, 1, "batch_indices");
    TORCH_CHECK(q.size(1) == 3, "q must have shape [R,3]");
    TORCH_CHECK(metric.size(1) == 3 && metric.size(2) == 3, "metric must have shape [B,3,3]");
    TORCH_CHECK(batch_indices.size(0) == q.size(0), "batch_indices must have R rows");
    TORCH_CHECK(q.scalar_type() == torch::kFloat, "q must be FP32");
    TORCH_CHECK(metric.scalar_type() == torch::kFloat, "metric must be FP32");
    TORCH_CHECK(batch_indices.scalar_type() == torch::kInt, "batch_indices must be INT32");
    TORCH_CHECK(q.is_contiguous(), "q must be contiguous");
    TORCH_CHECK(metric.is_contiguous(), "metric must be contiguous");
    TORCH_CHECK(batch_indices.is_contiguous(), "batch_indices must be contiguous");
    TORCH_CHECK(epsilon > 0.0, "epsilon must be positive");
    TORCH_CHECK(q.get_device() == metric.get_device(), "q and metric must share a device");
    TORCH_CHECK(q.get_device() == batch_indices.get_device(), "q and batch_indices must share a device");
    TORCH_CHECK(batch_indices.min().item<int32_t>() >= 0, "batch_indices must be nonnegative");
    TORCH_CHECK(
        batch_indices.max().item<int32_t>() < metric.size(0),
        "batch_indices must be smaller than metric batch size");
    return sjcm_ray_lift_cuda(q, metric, batch_indices, epsilon);
}

}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("image_jets", &image_jets, "Second RGB image jets (CUDA)");
    module.def("ray_lift", &ray_lift, "Metric ray normalization (CUDA)");
}
