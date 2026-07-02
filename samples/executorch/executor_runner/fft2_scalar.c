// fft2_scalar.c — scalar reference implementation of fft2() for x86 testing
//
// Drop-in replacement for Saturn's RVV fft2.c, for verifying fft2d_rvv.c
// logic on x86 before running on Spike.
//
// fft2() performs an in-place, decimation-in-time, radix-2 Cooley-Tukey FFT.
// Interface matches Saturn's vec-fft/fft2.c exactly.

#include "fft2.h"
#include <math.h>
#include <stddef.h>

// Bit-reversal permutation
static void bit_reverse(float *Xr, float *Xi, size_t N) {
    size_t i, j = 0, k;
    for (i = 1; i < N; i++) {
        k = N >> 1;
        while (j & k) { j ^= k; k >>= 1; }
        j ^= k;
        if (i < j) {
            float tr = Xr[i]; Xr[i] = Xr[j]; Xr[j] = tr;
            float ti = Xi[i]; Xi[i] = Xi[j]; Xi[j] = ti;
        }
    }
}

// In-place N-point FFT.
// Xr, Xi: input/output split complex arrays of length N
// Wr, Wi: twiddle factors, Wr[k]=cos(-2pi*k/N), Wi[k]=sin(-2pi*k/N), k=0..N/2-1
// N:      FFT size (must be power of 2)
// log2N:  log2(N)
void fft2(float *Xr, float *Xi,
          const float *Wr, const float *Wi,
          size_t N, size_t log2N)
{
    size_t stage, half, i, j, k;

    bit_reverse(Xr, Xi, N);

    // Cooley-Tukey butterfly stages
    for (stage = 0; stage < log2N; stage++) {
        size_t len   = 1u << (stage + 1);  // butterfly span
        half         = len >> 1;
        size_t step  = N / len;             // twiddle stride

        for (k = 0; k < N; k += len) {
            for (j = 0; j < half; j++) {
                size_t u = k + j;
                size_t v = u + half;
                size_t tw = j * step;       // index into Wr/Wi

                float wr = Wr[tw], wi = Wi[tw];
                float tr = wr * Xr[v] - wi * Xi[v];
                float ti = wr * Xi[v] + wi * Xr[v];

                Xr[v] = Xr[u] - tr;
                Xi[v] = Xi[u] - ti;
                Xr[u] = Xr[u] + tr;
                Xi[u] = Xi[u] + ti;
            }
        }
    }
}
