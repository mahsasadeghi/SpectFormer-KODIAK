/*
 * spectral_gating_op.cpp
 * ExecuTorch custom kernel for specformer::spectral_gating.out
 * Signature: spectral_gating.out(Tensor input, Tensor weight, int h, int w, *, Tensor(a!) output)
 * Args: [0]=input [B,N,C], [1]=weight [h,w_freq,C,2], [2]=h, [3]=w, [4]=output [B,N,C]
 *
 * Uses dft14.c for exact match with PyTorch rfft2(..., norm='ortho') on 14x14 grid
 */

#include <cstring>
#include <cmath>
#include <cstdint>

#include <executorch/runtime/kernel/kernel_includes.h>
#include <executorch/runtime/kernel/operator_registry.h>

extern "C" {
#include "fft14.c"
}

using executorch::ET_RUNTIME_NAMESPACE::Error;
using executorch::ET_RUNTIME_NAMESPACE::KernelRuntimeContext;
using executorch::ET_RUNTIME_NAMESPACE::Kernel;
using executorch::ET_RUNTIME_NAMESPACE::Span;
using executorch::ET_RUNTIME_NAMESPACE::EValue;
using executorch::ET_RUNTIME_NAMESPACE::register_kernels;
using executorch::aten::Tensor;
using executorch::aten::ScalarType;

namespace {

static float Xr[14 * 8], Xi[14 * 8];

static void run_spectral_gating(
    const float* in, const float* weight, float* out,
    int64_t B, int64_t N, int64_t C,
    int64_t h, int64_t w_spatial)
{
    int64_t w_freq = w_spatial / 2 + 1;  // 8
    float slice[14 * 14];

    for (int64_t b = 0; b < B; b++) {
        for (int64_t c = 0; c < C; c++) {
            // Extract channel c into [14x14] slice
            for (int64_t row = 0; row < h; row++)
                for (int64_t col = 0; col < w_spatial; col++)
                    slice[row * w_spatial + col] = in[b*N*C + (row*w_spatial+col)*C + c];

            // rfft2 matching PyTorch rfft2(..., norm='ortho')
            rfft2d_14x14(slice, Xr, Xi);

            // Apply learned complex filter weights [h, w_freq, C, 2]
            for (int64_t row = 0; row < h; row++) {
                for (int64_t col = 0; col < w_freq; col++) {
                    int64_t xidx = row * w_freq + col;
                    float xr = Xr[xidx], xi = Xi[xidx];
                    int64_t widx = (row * w_freq + col) * C * 2 + c * 2;
                    float wr = weight[widx], wi = weight[widx + 1];
                    Xr[xidx] = xr * wr - xi * wi;
                    Xi[xidx] = xr * wi + xi * wr;
                }
            }

            // irfft2 matching PyTorch irfft2(..., s=(14,14), norm='ortho')
            irfft2d_14x14(Xr, Xi, slice);

            // Write back to output
            for (int64_t row = 0; row < h; row++)
                for (int64_t col = 0; col < w_spatial; col++)
                    out[b*N*C + (row*w_spatial+col)*C + c] = slice[row * w_spatial + col];
        }
    }
}

void spectral_gating_kernel(KernelRuntimeContext& ctx, Span<EValue*> args) {
    (void)ctx;
    const Tensor& input  = args[0]->toTensor();
    const Tensor& weight = args[1]->toTensor();
    int64_t h            = args[2]->toInt();
    int64_t w            = args[3]->toInt();
    Tensor& output       = args[4]->toTensor();

    const float* in_data  = input.const_data_ptr<float>();
    const float* wt_data  = weight.const_data_ptr<float>();
    float*       out_data = output.mutable_data_ptr<float>();

    int64_t B = input.size(0);
    int64_t N = input.size(1);
    int64_t C = input.size(2);

    run_spectral_gating(in_data, wt_data, out_data, B, N, C, h, w);
}

struct SpectralGatingRegistrar {
    SpectralGatingRegistrar() {
        static Kernel kernels[] = {
            Kernel("specformer::spectral_gating.out", spectral_gating_kernel),
        };
        Error err = register_kernels({kernels, 1});
        (void)err;
    }
} spectral_gating_registrar;

} // namespace
