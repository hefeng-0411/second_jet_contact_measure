#pragma once

#include <torch/extension.h>

torch::Tensor sjcm_ray_lift_cuda(
    torch::Tensor q,
    torch::Tensor metric,
    torch::Tensor batch_indices,
    double epsilon);
