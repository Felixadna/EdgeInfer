// MIT License
// Copyright (c) 2022 - 傅莘莘
// Source URL: https://github.com/zjhellofss/KuiperInfer
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense,
// and/or sell copies of the Software, and to permit persons to whom the
// Software is furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

// Created by fss on 22-11-13.

#include "convolution.hpp"
#include <array>
#include <cstdlib>
#include <cstring>
#include <glog/logging.h>
#include <string_view>
#include "simd.hpp"
#include "layer/abstract/layer_factory.hpp"

namespace kuiper_infer {

StatusCode ConvolutionLayer::Forward(const std::vector<sftensor>& inputs,
                                     std::vector<sftensor>& outputs) {
  const auto status = BaseConvolutionLayer::Forward(inputs, outputs);
  if (status == StatusCode::kSuccess && relu_epilogue_) {
    const auto relu = activation::ApplySSEActivation(activation::ActivationType::kActivationRelu);
    for (const auto& output : outputs) {
      relu(output, output);
    }
  }
  return status;
}

bool ConvolutionLayer::Is1x1KernelNoPadding(uint32_t kernel_h, uint32_t kernel_w) const {
  if (stride_h_ == 1 && stride_w_ == 1 && dilation_h_ == 1 && dilation_w_ == 1 && kernel_w == 1 &&
      kernel_h == 1) {
    if (padding_w_ == 0 && padding_h_ == 0) {
      return true;
    }
  }
  return false;
}

static void CopyKernel(const ftensor& kernel, uint32_t plane, float* destination) {
  for (uint32_t channel = 0; channel < kernel.channels(); ++channel) {
    std::memcpy(destination + plane * channel, kernel.matrix_raw_ptr(channel),
                plane * sizeof(float));
  }
}

void ConvolutionLayer::InitIm2ColWeight() {
  const uint32_t kernel_count = this->weights_.size();
  CHECK(kernel_count > 0) << "kernel count must greater than zero";
  const uint32_t kernel_h = this->weights_.at(0)->rows();
  const uint32_t kernel_w = this->weights_.at(0)->cols();
  const uint32_t kernel_c = this->weights_.at(0)->channels();
  const uint32_t row_len = kernel_h * kernel_w;
  CHECK(kernel_h > 0 && kernel_w > 0 && kernel_c > 0)
      << "The size of kernel matrix should be greater than zero";

  for (uint32_t k = 0; k < kernel_count; ++k) {
    const std::shared_ptr<Tensor<float>>& kernel = this->weights_.at(k);
    CHECK(kernel->rows() == kernel_h);
    CHECK(kernel->cols() == kernel_w);
    CHECK(kernel->channels() == kernel_c);
  }

  const uint32_t depth = kernel_c * row_len;
  const char* backend = std::getenv("EDGEINFER_CONV_KERNEL");
  const std::string_view name = backend ? backend : "legacy";
  use_packed_backend_ = name != "legacy";
  custom_gemm_.reset();
  kernel_matrix_arr_.clear();
  packed_group_weights_.clear();
  if (!use_packed_backend_) {
    const bool one_by_one = Is1x1KernelNoPadding(kernel_h, kernel_w);
    kernel_matrix_arr_.reserve(kernel_count);
    for (const auto& kernel : weights_) {
      auto& matrix = kernel_matrix_arr_.emplace_back(one_by_one ? depth : 1,
                                                      one_by_one ? 1 : depth);
      CopyKernel(*kernel, row_len, matrix.memptr());
    }
    return;
  }
  if (name != "blas") {
    constexpr std::array<std::pair<std::string_view, utils::GemmKernel>, 5> kernels = {{
        {"reference", utils::GemmKernel::Reference}, {"contiguous", utils::GemmKernel::Contiguous},
        {"blocked", utils::GemmKernel::Blocked}, {"avx2", utils::GemmKernel::Avx2},
        {"neon", utils::GemmKernel::Neon},
    }};
    for (const auto& [key, kernel] : kernels) {
      if (name == key) {
        custom_gemm_ = kernel;
        break;
      }
    }
    CHECK(custom_gemm_.has_value()) << "Unknown EDGEINFER_CONV_KERNEL";
  }

  CHECK_EQ(kernel_count % groups_, 0U);
  const uint32_t per_group = kernel_count / groups_;
  packed_group_weights_.reserve(groups_);
  for (uint32_t group = 0; group < groups_; ++group) {
    auto& packed = packed_group_weights_.emplace_back(depth, per_group);
    for (uint32_t col = 0; col < per_group; ++col) {
      CopyKernel(*weights_.at(group * per_group + col), row_len, packed.colptr(col));
    }
  }
}

bool ConvolutionLayer::Im2ColWeightReady() const {
  return use_packed_backend_ ? packed_group_weights_.size() == groups_
                            : BaseConvolutionLayer::Im2ColWeightReady();
}

void ConvolutionLayer::ComputeOutput(sftensor input, sftensor output_tensor, uint32_t kernel_h,
                                     uint32_t kernel_w, uint32_t kernel_count_group,
                                     uint32_t input_h, uint32_t input_w,
                                     uint32_t channels_per_group, uint32_t output_h,
                                     uint32_t output_w, uint32_t group) const {
  bool is_1x1conv = Is1x1KernelNoPadding(kernel_h, kernel_w);
  const arma::fmat& input_matrix =
      ConvIm2Col(input, kernel_h, kernel_w, input_h, input_w, channels_per_group, output_h,
                 output_w, group, kernel_h * kernel_w, output_h * output_w);
  if (use_packed_backend_) {
    return ComputePackedOutput(input_matrix, output_tensor, group, kernel_count_group,
                               output_h * output_w, is_1x1conv);
  }
#pragma omp parallel for
  for (uint32_t k = 0; k < kernel_count_group; ++k) {
    ConvGEMMBias(input_matrix, output_tensor, group, k, kernel_count_group, output_h, output_w,
                 is_1x1conv);
  }
}

void ConvolutionLayer::ComputePackedOutput(const arma::fmat& input_matrix,
                                           const sftensor& output_tensor, uint32_t group,
                                           uint32_t kernels, uint32_t spatial,
                                           bool input_is_spatial_major) const {
  const auto& weights = packed_group_weights_.at(group);
  arma::fmat out(output_tensor->matrix_raw_ptr(group * kernels), spatial, kernels, false, true);
  if (custom_gemm_) {
    if (input_is_spatial_major) {
      utils::Gemm(input_matrix.memptr(), weights.memptr(), out.memptr(), spatial, kernels,
                  weights.n_rows, *custom_gemm_);
    } else {
      const arma::fmat columns = input_matrix.t();
      utils::Gemm(columns.memptr(), weights.memptr(), out.memptr(), spatial, kernels,
                  weights.n_rows, *custom_gemm_);
    }
  } else if (input_is_spatial_major) {
    out = input_matrix * weights;
  } else {
    out = input_matrix.t() * weights;
  }

  if (use_bias_) {
    for (uint32_t col = 0; col < kernels; ++col) {
      arma::fmat channel(out.colptr(col), spatial, 1, false, true);
      AddBias(channel, group * kernels + col);
    }
  }
}

arma::fmat ConvolutionLayer::ConvIm2Col(sftensor input, uint32_t kernel_h, uint32_t kernel_w,
                                        uint32_t input_h, uint32_t input_w,
                                        uint32_t channels_per_group, uint32_t output_h,
                                        uint32_t output_w, uint32_t group, uint32_t row_len,
                                        uint32_t col_len) const {
  CHECK(input && !input->empty()) << "The input tensor of the im2col function cannot be empty.";
  const float padding_value = 0.f;
  const uint32_t channels_offset = group * channels_per_group;
  if (Is1x1KernelNoPadding(kernel_h, kernel_w)) {
    arma::fmat input_matrix(input->matrix_raw_ptr(channels_offset), col_len,
                            channels_per_group * row_len, false, true);
    return input_matrix;
  }

  arma::fmat input_matrix(channels_per_group * row_len, col_len);
#pragma omp parallel for
  for (uint32_t ic = 0; ic < channels_per_group; ++ic) {
    float* input_channel_ptr = input->matrix_raw_ptr(ic + channels_offset);
    uint32_t current_col = 0;
    uint32_t channel_row = ic * row_len;
    for (uint32_t w = 0, iw = 0; w < output_w; ++w, iw += stride_w_) {
      for (uint32_t r = 0, ih = 0; r < output_h; ++r, ih += stride_h_) {
        float* input_matrix_ptr = input_matrix.colptr(current_col) + channel_row;
        for (uint32_t kw = 0; kw < kernel_w * dilation_w_; kw += dilation_w_) {
          const uint32_t region_w = input_h * (iw + kw - padding_w_);
          for (uint32_t kh = 0; kh < kernel_h * dilation_h_; kh += dilation_h_) {
            if ((kh + ih >= padding_h_ && kw + iw >= padding_w_) &&
                (kh + ih < input_h + padding_h_ && kw + iw < input_w + padding_w_)) {
              float* region_ptr = input_channel_ptr + region_w + (ih + kh - padding_h_);
              *input_matrix_ptr = *region_ptr;
            } else {
              *input_matrix_ptr = padding_value;  // only support zero mode
            }
            input_matrix_ptr++;
          }
        }
        current_col += 1;
      }
    }
  }
  return input_matrix;
}

void ConvolutionLayer::ConvGEMMBias(const arma::fmat& input_matrix, sftensor output_tensor,
                                    uint32_t group, uint32_t kernel_index,
                                    uint32_t kernel_count_group, uint32_t output_h,
                                    uint32_t output_w, bool is_1x1conv_nopadding) const {
  CHECK(!input_matrix.empty()) << "The input tensor of the gemm function cannot be empty.";
  CHECK(output_tensor && !output_tensor->empty())
      << "The output tensor of the gemm function cannot be empty.";

  kernel_index = kernel_index + group * kernel_count_group;
  const arma::fmat& kernel = this->kernel_matrix_arr_.at(kernel_index);

  arma::fmat output(output_tensor->matrix_raw_ptr(kernel_index), output_h, output_w, false, true);
  if (is_1x1conv_nopadding) {
    output = input_matrix * kernel;
  } else {
    output = kernel * input_matrix;
  }
  return AddBias(output, kernel_index);
}

std::pair<uint32_t, uint32_t> ConvolutionLayer::ComputeOutputSize(const uint32_t input_h,
                                                                  const uint32_t input_w,
                                                                  const uint32_t kernel_h,
                                                                  const uint32_t kernel_w) const {
  uint32_t output_h = 0;
  uint32_t output_w = 0;

  CHECK_GT(kernel_h, 0);
  CHECK_GT(kernel_w, 0);

  output_h = (input_h + 2 * padding_h_ - dilation_h_ * (kernel_h - 1) - 1) / stride_h_ + 1;
  output_w = (input_w + 2 * padding_w_ - dilation_w_ * (kernel_w - 1) - 1) / stride_w_ + 1;
  return {output_h, output_w};
}

LayerRegistererWrapper kConvCreateInstance(BaseConvolutionLayer::CreateInstance, "nn.Conv2d");

}  // namespace kuiper_infer
