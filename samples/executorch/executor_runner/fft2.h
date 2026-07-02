// fft2.h — interface for Saturn's 1D FFT (matches vec-fft/fft2.c)
#ifndef __FFT2_H
#define __FFT2_H

#include <stddef.h>

// In-place N-point complex FFT
// Xr, Xi: split complex input/output, length N
// Wr, Wi: twiddle factors cos/sin(-2pi*k/N), k=0..N/2-1
// N:      FFT length (power of 2)
// log2N:  log2(N)
void fft2(float *Xr, float *Xi,
          const float *Wr, const float *Wi,
          size_t N, size_t log2N);

#endif /* __FFT2_H */
