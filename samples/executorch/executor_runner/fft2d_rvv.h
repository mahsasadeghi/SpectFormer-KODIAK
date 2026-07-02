// See LICENSE for license details.
//
// fft2d_rvv.h — 2D real FFT wrapper for SpecFormer on Saturn RVV
//
// Computes a 2D real-to-complex FFT (equivalent to torch.fft.rfft2)
// by applying the 1D RVV-vectorized fft2() row-wise then column-wise.
//
// Input:  real-valued 2D tensor of shape [H x W], stored row-major
// Output: complex result in split format (Xr, Xi), shape [H x (W/2+1)]
//         following the rfft2 convention (conjugate symmetry, only
//         unique coefficients stored)
//
// Constraints:
//   - H and W must be powers of 2
//   - Caller must allocate Xr and Xi of size H * (W/2+1)
//   - Twiddle factors Wr_row/Wi_row for W-point FFT (size W/2)
//   - Twiddle factors Wr_col/Wi_col for H-point FFT (size H/2)
//   - Use precompute_twiddles() to generate twiddle factors

#ifndef __FFT2D_RVV_H
#define __FFT2D_RVV_H

#include <stddef.h>
#include <stdint.h>

// Precompute twiddle factors for an N-point FFT
// Wr[k] = cos(-2*pi*k/N), Wi[k] = sin(-2*pi*k/N), k=0..N/2-1
// Caller allocates Wr and Wi of size N/2
void precompute_twiddles(float *Wr, float *Wi, size_t N);

// 2D real FFT: input is real [H x W], output is complex [H x (W/2+1)]
// - real_in:    input real tensor,  row-major, size H*W
// - Xr_out:     output real part,   row-major, size H*(W/2+1)
// - Xi_out:     output imag part,   row-major, size H*(W/2+1)
// - Wr_row/Wi_row: twiddle factors for W-point row FFT,  size W/2
// - Wr_col/Wi_col: twiddle factors for H-point col FFT,  size H/2
// - H, W:       spatial dimensions (must be powers of 2)
// - tmp_r/tmp_i: scratch buffers, size H*W each (caller allocates)
void rfft2d_rvv(
    const float *real_in,
    float *Xr_out, float *Xi_out,
    const float *Wr_row, const float *Wi_row,
    const float *Wr_col, const float *Wi_col,
    float *tmp_r, float *tmp_i,
    size_t H, size_t W);

// 2D inverse real FFT: input is complex [H x (W/2+1)], output is real [H x W]
// Inverse of rfft2d_rvv — applies IFFT column-wise then row-wise
// and takes only the real part of the result
void irfft2d_rvv(
    const float *Xr_in, const float *Xi_in,
    float *real_out,
    const float *Wr_row, const float *Wi_row,
    const float *Wr_col, const float *Wi_col,
    float *tmp_r, float *tmp_i,
    size_t H, size_t W);

// Pointwise complex multiply: out[i] = a[i] * b[i] for complex arrays
// Used for the learned frequency filter weights in SpectralGatingNetwork
// ar, ai: input  complex (real, imag)
// br, bi: filter complex (real, imag) — learned weights
// cr, ci: output complex (real, imag)
// len:    number of complex elements
void complex_multiply_rvv(
    const float *ar, const float *ai,
    const float *br, const float *bi,
    float *cr, float *ci,
    size_t len);

#endif /* __FFT2D_RVV_H */
