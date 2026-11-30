// features.h -- the board's feature pipeline, FAST version (Module 2, Mission 3)
// Same definition as the starter:
//   frame -> Hann (symmetric, numpy.hanning) -> zero-pad to nfft -> |FFT|^2 / nfft
//   -> HTK mel triangles, 20 Hz .. fs/2 -> 10*log10(max(m,1e-10)) -> optional DCT-II (ortho)
// What changed (and why it is faster):
//   1. dft(): 257 x 480 loop with cosf+sinf in the inner loop (246,720 trig calls per frame) is gone.
//      Replaced by an iterative radix-2 FFT with a twiddle table built ONCE in begin().
//   2. The real-input trick: the nfft real samples are packed as nfft/2 complex numbers
//      z[n] = x[2n] + j*x[2n+1], one nfft/2-point complex FFT, then split into the true spectrum.
//      That halves the FFT work again (nfft = 512 -> a 256-point complex FFT, 1,024 butterflies).
//   3. Mel weights are stored sparsely: only the bins inside each triangle (about 493 of 10,280).
//   4. compute() calls no cosf/sinf and allocates nothing; the only transcendental left is log10f (mels per frame).
// Output is the same maths in float32; tools/host test shows the difference vs NumPy is far below 0.05 dB.
// Pure C++, no Arduino calls, so it also compiles on a laptop for testing.
#pragma once
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

struct FeatCfg {
  int fs = 16000, win = 480, hop = 320, nfft = 512, mels = 40, mfcc = 0;
};

class FeaturePipeline {
 public:
  FeatCfg c;
  bool ok = false;

  bool begin(const FeatCfg &cfg) {
    end();
    c = cfg;
    if (c.nfft < 16 || c.nfft > 2048 || (c.nfft & (c.nfft - 1)) || c.win > c.nfft || c.win < 2 ||
        c.hop < 1 || c.mels < 1 || c.mels > 128 || c.mfcc < 0 || c.mfcc > c.mels) return false;
    nb = c.nfft / 2 + 1;
    M = c.nfft / 2;                                   // size of the complex FFT
    window = alloc(c.win); zr = alloc(M); zi = alloc(M); pw = alloc(nb);
    cosT = alloc(M + 1); sinT = alloc(M + 1);          // cos/sin(2*pi*k/nfft), k = 0..nfft/2
    melv = alloc(c.mels);
    rev = (uint16_t *)malloc(sizeof(uint16_t) * M);
    melStart = (int *)malloc(sizeof(int) * c.mels); melCount = (int *)malloc(sizeof(int) * c.mels);
    melOff = (int *)malloc(sizeof(int) * c.mels);
    if (c.mfcc) dct = alloc((size_t)c.mfcc * c.mels);
    if (!window || !zr || !zi || !pw || !cosT || !sinT || !melv || !rev || !melStart || !melCount || !melOff ||
        (c.mfcc && !dct)) { end(); return false; }

    for (int n = 0; n < c.win; n++) window[n] = 0.5f - 0.5f * cosf(2.0f * (float)M_PI * n / (c.win - 1));

    // twiddle table (computed in double, stored as float) and bit-reversal table for the M-point FFT
    for (int k = 0; k <= M; k++) {
      double a = 2.0 * M_PI * k / c.nfft;
      cosT[k] = (float)cos(a); sinT[k] = (float)sin(a);
    }
    int bits = 0; while ((1 << bits) < M) bits++;
    for (int i = 0; i < M; i++) {
      int r = 0; for (int b = 0; b < bits; b++) if (i & (1 << b)) r |= 1 << (bits - 1 - b);
      rev[i] = (uint16_t)r;
    }

    // HTK mel filterbank, stored sparsely: for each band the first bin, the number of bins, and the weights
    auto hz2mel = [](double f) { return 2595.0 * log10(1.0 + f / 700.0); };
    auto mel2hz = [](double m) { return 700.0 * (pow(10.0, m / 2595.0) - 1.0); };
    double m0 = hz2mel(20.0), m1 = hz2mel(c.fs / 2.0);
    double *edge = (double *)malloc(sizeof(double) * (c.mels + 2));
    if (!edge) { end(); return false; }
    for (int i = 0; i < c.mels + 2; i++) edge[i] = mel2hz(m0 + (m1 - m0) * i / (c.mels + 1));
    auto weight = [&](int m, int k) {
      double f = (double)k * c.fs / c.nfft, lo = edge[m], ce = edge[m + 1], hi = edge[m + 2], w = 0;
      if (f > lo && f <= ce) w = (f - lo) / (ce - lo);
      else if (f > ce && f < hi) w = (hi - f) / (hi - ce);
      return w;
    };
    size_t total = 0;
    for (int m = 0; m < c.mels; m++) {
      int first = -1, last = -1;
      for (int k = 0; k < nb; k++) if (weight(m, k) > 0) { if (first < 0) first = k; last = k; }
      melStart[m] = first < 0 ? 0 : first; melCount[m] = first < 0 ? 0 : last - first + 1;
      melOff[m] = (int)total; total += melCount[m];
    }
    melW = alloc(total ? total : 1);
    if (!melW) { free(edge); end(); return false; }
    for (int m = 0; m < c.mels; m++)
      for (int j = 0; j < melCount[m]; j++) melW[melOff[m] + j] = (float)weight(m, melStart[m] + j);
    free(edge);

    for (int q = 0; q < c.mfcc; q++)
      for (int m = 0; m < c.mels; m++)
        dct[(size_t)q * c.mels + m] = (float)((q == 0 ? sqrt(1.0 / c.mels) : sqrt(2.0 / c.mels)) *
                                              cos(M_PI * q * (2 * m + 1) / (2.0 * c.mels)));
    ok = true;
    return true;
  }

  int outSize() const { return c.mfcc ? c.mfcc : c.mels; }

  // frame: c.win float samples (already dequantised). out: outSize() floats.
  void compute(const float *frame, float *out) {
    // 1. window, zero-pad, and pack even/odd samples into complex numbers, written in bit-reversed order
    const int win = c.win;
    for (int n = 0; n < M; n++) {
      int i0 = 2 * n, i1 = 2 * n + 1;
      float a = i0 < win ? frame[i0] * window[i0] : 0.0f;
      float b = i1 < win ? frame[i1] * window[i1] : 0.0f;
      zr[rev[n]] = a; zi[rev[n]] = b;
    }
    // 2. iterative radix-2 FFT of M complex points (decimation in time); W_len^j = W_nfft^(j*nfft/len)
    for (int len = 2; len <= M; len <<= 1) {
      const int half = len >> 1, step = c.nfft / len;
      for (int i = 0; i < M; i += len) {
        for (int j = 0, t = 0; j < half; j++, t += step) {
          const float wr = cosT[t], wi = -sinT[t];
          float *ar = zr + i + j, *ai = zi + i + j, *br = ar + half, *bi = ai + half;
          const float tr = wr * *br - wi * *bi, ti = wr * *bi + wi * *br;
          *br = *ar - tr; *bi = *ai - ti;
          *ar += tr;      *ai += ti;
        }
      }
    }
    // 3. split the complex spectrum into the real signal's spectrum and take |X|^2 / nfft
    //    X[k] = E + W_nfft^k * O,  E = (Z[k] + conj Z[M-k]) / 2,  O = (Z[k] - conj Z[M-k]) / (2j)
    const float invN = 1.0f / (float)c.nfft;
    for (int k = 0; k <= M; k++) {
      const int a = k == M ? 0 : k, b = (M - k) == M ? 0 : M - k;
      const float er = 0.5f * (zr[a] + zr[b]), ei = 0.5f * (zi[a] - zi[b]);
      const float orr = 0.5f * (zi[a] + zi[b]), oi = -0.5f * (zr[a] - zr[b]);
      const float xr = er + cosT[k] * orr + sinT[k] * oi;
      const float xi = ei + cosT[k] * oi - sinT[k] * orr;
      pw[k] = (xr * xr + xi * xi) * invN;
    }
    // 4. sparse mel bands and log
    for (int m = 0; m < c.mels; m++) {
      const float *w = melW + melOff[m]; const float *p = pw + melStart[m]; float s = 0;
      for (int j = 0; j < melCount[m]; j++) s += w[j] * p[j];
      melv[m] = 10.0f * log10f(s > 1e-10f ? s : 1e-10f);
    }
    if (!c.mfcc) { memcpy(out, melv, sizeof(float) * c.mels); return; }
    for (int q = 0; q < c.mfcc; q++) {
      const float *d = dct + (size_t)q * c.mels; float s = 0;
      for (int m = 0; m < c.mels; m++) s += d[m] * melv[m];
      out[q] = s;
    }
  }

  void end() {
    float **ps[] = {&window, &zr, &zi, &pw, &cosT, &sinT, &melW, &melv, &dct};
    for (auto p : ps) { free(*p); *p = nullptr; }
    free(rev); rev = nullptr; free(melStart); melStart = nullptr;
    free(melCount); melCount = nullptr; free(melOff); melOff = nullptr;
    ok = false;
  }
  ~FeaturePipeline() { end(); }

 private:
  int nb = 0, M = 0;
  float *window = nullptr, *zr = nullptr, *zi = nullptr, *pw = nullptr, *cosT = nullptr, *sinT = nullptr,
        *melW = nullptr, *melv = nullptr, *dct = nullptr;
  uint16_t *rev = nullptr;
  int *melStart = nullptr, *melCount = nullptr, *melOff = nullptr;

  static float *alloc(size_t n) { return (float *)malloc(sizeof(float) * n); }
};
