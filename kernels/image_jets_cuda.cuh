#pragma once

#include <torch/extension.h>

torch::Tensor sjcm_image_jets_cuda(torch::Tensor images);
