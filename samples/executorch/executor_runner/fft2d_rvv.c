// See LICENSE for license details.
//
// fft2d_rvv.c — 2D real FFT for SpecFormer SpectralGatingNetwork on Saturn RVV
//
// Strategy:
//   rfft2(X)[h,w] = FFT_cols( FFT_rows( X ) )
//
//   1. Zero-extend real input into split complex format (Xi = 0)
//   2. Apply 1D RVV FFT row by row (W-point FFT on each of H rows)
//   3. Transpose so columns become rows in memory
//   4. Apply 1D RVV FFT column by column (H-point FFT on each of W cols)
//   5. Transpose back
//   6. Discard conjugate-symmetric half (keep only W/2+1 columns)
//
//   irfft2 reverses this process.

#include "fft2d_rvv.h"
#include "fft2.h"
#include <math.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846f
#endif

// log2 of N (N must be power of 2)
static inline size_t ilog2(size_t N) {
    size_t m = 0;
    while ((1u << m) < N) m++;
    return m;
}

// ─── Twiddle factor precomputation ───────────────────────────────────────────
// Wr[k] = cos(-2*pi*k/N)
// Wi[k] = sin(-2*pi*k/N)
// fft2() consumes twiddle factors stage by stage from a flat array.
// Layout matches what fft2.c expects: all stages concatenated.
// Stage s has N/(2^(s+1)) twiddle factors.
// Total: N/2 + N/4 + ... + 1 = N-1 factors, but fft2 uses N/2 per call
// (it advances Wr/Wi pointer internally). We precompute N/2 entries
// which is what a single N-point FFT stage needs.
void precompute_twiddles(float *Wr, float *Wi, size_t N) {
    size_t k;
    for (k = 0; k < N / 2; k++) {
        double angle = -2.0 * M_PI * (double)k / (double)N;
        Wr[k] = (float)cos(angle);
        Wi[k] = (float)sin(angle);
    }
}

// ─── In-place square matrix transpose ────────────────────────────────────────
// Transposes a [N x N] matrix in-place (no scratch buffer needed).
// SpecFormer always uses square patch grids (14x14 → padded 16x16).
static void transpose_square(float *r, float *im, size_t N) {
    size_t i, j;
    for (i = 0; i < N; i++) {
        for (j = i + 1; j < N; j++) {
            float tr = r[i * N + j]; r[i * N + j] = r[j * N + i]; r[j * N + i] = tr;
            float ti = im[i * N + j]; im[i * N + j] = im[j * N + i]; im[j * N + i] = ti;
        }
    }
}

// ─── rfft2d_rvv ──────────────────────────────────────────────────────────────
void rfft2d_rvv(
    const float *real_in,
    float *Xr_out, float *Xi_out,
    const float *Wr_row, const float *Wi_row,
    const float *Wr_col, const float *Wi_col,
    float *tmp_r, float *tmp_i,
    size_t H, size_t W)
{
    size_t h, w;
    size_t log2W = ilog2(W);
    size_t log2H = ilog2(H);

    // Step 1: copy real input into tmp_r, zero-fill tmp_i (imaginary = 0)
    memcpy(tmp_r, real_in, H * W * sizeof(float));
    memset(tmp_i, 0,       H * W * sizeof(float));

    // Step 2: row-wise 1D FFT — apply W-point FFT to each of the H rows
    for (h = 0; h < H; h++) {
        fft2(tmp_r + h * W,       // Xr for this row
             tmp_i + h * W,       // Xi for this row
             Wr_row, Wi_row,      // twiddle factors for W-point FFT
             W, log2W);
    }

    // Step 3: transpose [H x W] → [W x H] so columns become rows
    transpose_square(tmp_r, tmp_i, H);
    // tmp_r/tmp_i now hold [W x H] layout

    // Step 4: column-wise 1D FFT — apply H-point FFT to each of the W rows
    // (which were columns before transpose)
    for (w = 0; w < W; w++) {
        fft2(tmp_r + w * H,       // Xr for this column
             tmp_i + w * H,       // Xi for this column
             Wr_col, Wi_col,      // twiddle factors for H-point FFT
             H, log2H);
    }

    // Step 5: transpose back [W x H] → [H x W]
    transpose_square(tmp_r, tmp_i, H);
    // tmp_r/tmp_i now hold full [H x W] complex 2D DFT

    // Step 6: copy only the unique (non-redundant) W/2+1 columns to output
    // rfft2 output shape is [H x (W/2+1)] — right half is conjugate symmetric
    size_t W2 = W / 2 + 1;
    for (h = 0; h < H; h++) {
        memcpy(Xr_out + h * W2, tmp_r + h * W, W2 * sizeof(float));
        memcpy(Xi_out + h * W2, tmp_i + h * W, W2 * sizeof(float));
    }
}

// ─── irfft2d_rvv ─────────────────────────────────────────────────────────────
// Inverse: complex [H x (W/2+1)] → real [H x W]
// Reconstructs the conjugate-symmetric half, then applies inverse FFT.
// Inverse FFT of forward FFT with twiddle W_k = e^{-2pi*i*k/N} is:
//   IFFT(X)[n] = (1/N) * FFT(X*)[n]*   (complex conjugate trick)
// We use the same fft2() but negate the imaginary part before and after,
// then divide by N.
void irfft2d_rvv(
    const float *Xr_in, const float *Xi_in,
    float *real_out,
    const float *Wr_row, const float *Wi_row,
    const float *Wr_col, const float *Wi_col,
    float *tmp_r, float *tmp_i,
    size_t H, size_t W)
{
    size_t h, w, k;
    size_t log2W = ilog2(W);
    size_t log2H = ilog2(H);
    size_t W2 = W / 2 + 1;
    float scaleW = 1.0f / (float)W;
    float scaleH = 1.0f / (float)H;

    // Mirror the forward pass in reverse:
    // Forward:  row FFT -> transpose -> col FFT -> trim W
    // Inverse:  reconstruct W -> transpose -> col IFFT -> transpose back -> row IFFT

    // Step 1: reconstruct full [H x W] Hermitian-symmetric spectrum.
    // For real input, full 2D DFT satisfies:
    //   X[h, w] = conj(X[(H-h)%H, (W-w)%W])
    // rfft2 stores X[h, w] for h=0..H-1, w=0..W/2.
    // To recover w=W-w' for w'=1..W/2-1:
    //   X[h, W-w'] = conj(X[(H-h)%H, w'])
    for (h = 0; h < H; h++) {
        for (w = 0; w < W2; w++) {
            tmp_r[h * W + w] =  Xr_in[h * W2 + w];
            tmp_i[h * W + w] =  Xi_in[h * W2 + w];
        }
        for (w = 1; w < W / 2; w++) {
            size_t hh = (H - h) % H;
            tmp_r[h * W + (W - w)] =  Xr_in[hh * W2 + w];
            tmp_i[h * W + (W - w)] = -Xi_in[hh * W2 + w]; // conjugate
        }
    }

    // Step 2: transpose [H x W] -> [W x H]
    transpose_square(tmp_r, tmp_i, H);

    // Step 3: column-wise IFFT (H-point) via conjugate trick:
    // IFFT(X) = conj(FFT(conj(X))) / H
    for (w = 0; w < W; w++) {
        for (k = 0; k < H; k++) tmp_i[w * H + k] = -tmp_i[w * H + k];
        fft2(tmp_r + w * H, tmp_i + w * H, Wr_col, Wi_col, H, log2H);
        for (k = 0; k < H; k++) {
            tmp_r[w * H + k] =  tmp_r[w * H + k] * scaleH;
            tmp_i[w * H + k] = -tmp_i[w * H + k] * scaleH;
        }
    }

    // Step 4: transpose back [W x H] -> [H x W]
    transpose_square(tmp_r, tmp_i, H);

    // Step 5: row-wise IFFT (W-point) via conjugate trick
    for (h = 0; h < H; h++) {
        for (k = 0; k < W; k++) tmp_i[h * W + k] = -tmp_i[h * W + k];
        fft2(tmp_r + h * W, tmp_i + h * W, Wr_row, Wi_row, W, log2W);
        for (k = 0; k < W; k++) {
            tmp_r[h * W + k] =  tmp_r[h * W + k] * scaleW;
            tmp_i[h * W + k] = -tmp_i[h * W + k] * scaleW;
        }
    }

    // Step 6: take real part (imag should be ~0 for real-valued input signal)
    memcpy(real_out, tmp_r, H * W * sizeof(float));
}

// ─── complex_multiply_rvv ────────────────────────────────────────────────────
// Pointwise complex multiply using RVV
// (ar + i*ai) * (br + i*bi) = (ar*br - ai*bi) + i*(ar*bi + ai*br)
void complex_multiply_rvv(
    const float *ar, const float *ai,
    const float *br, const float *bi,
    float *cr, float *ci,
    size_t len)
{
#ifdef __riscv
    while (len > 0) {
        size_t vl;
        __asm__ __volatile__ (
            "vsetvli %0, %1, e32, m4, ta, ma" "\n\t"
            : "=r" (vl)
            : "r" (len));

        __asm__ __volatile__ (
            "vle32.v v0,  %0" "\n\t"   // ar
            "vle32.v v4,  %1" "\n\t"   // ai
            "vle32.v v8,  %2" "\n\t"   // br
            "vle32.v v12, %3" "\n\t"   // bi

            // cr = ar*br - ai*bi
            "vfmul.vv  v16, v0, v8"  "\n\t"   // ar*br
            "vfnmsac.vv v16, v4, v12" "\n\t"  // ar*br - ai*bi

            // ci = ar*bi + ai*br
            "vfmul.vv  v20, v0, v12" "\n\t"   // ar*bi
            "vfmacc.vv v20, v4, v8"  "\n\t"   // ar*bi + ai*br

            "vse32.v v16, %4" "\n\t"
            "vse32.v v20, %5" "\n\t"
            :
            : "A" (*ar), "A" (*ai), "A" (*br), "A" (*bi),
              "A" (*cr), "A" (*ci));

        ar  += vl; ai  += vl;
        br  += vl; bi  += vl;
        cr  += vl; ci  += vl;
        len -= vl;
    }
#else
    // Scalar fallback for x86 testing
    for (size_t i = 0; i < len; i++) {
        cr[i] = ar[i] * br[i] - ai[i] * bi[i];
        ci[i] = ar[i] * bi[i] + ai[i] * br[i];
    }
#endif
}
