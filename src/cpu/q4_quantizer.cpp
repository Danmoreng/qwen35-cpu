#include "qwen35x/cpu/q4_quantizer.h"
#include "q8_0_internal.h"
#include <algorithm>
#include <cmath>
#include <limits>

namespace qwen35x::cpu {
namespace {
int nibble(const Q4_0Block & block, int i) {
  return (block.qs[i % 16] >> (i < 16 ? 0 : 4)) & 15;
}
int code(const Q4_0Block & block, int i, Q4Quantizer recipe = Q4Quantizer::mse16) {
  const int n = nibble(block, i);
  return recipe == Q4Quantizer::iq4nl ? static_cast<int>(q4_nl_lut[n]) : (n - 8);
}
int nearest_nl_nibble(double target) {
  int best = 0;
  double best_dist = std::fabs(target - static_cast<double>(q4_nl_lut[0]));
  for (int idx = 1; idx < 16; ++idx) {
    const double dist = std::fabs(target - static_cast<double>(q4_nl_lut[idx]));
    if (dist < best_dist) {
      best_dist = dist;
      best = idx;
    }
  }
  return best;
}
double objective(const float * w, const float * h, const Q4_0Block & block,
                 Q4Quantizer recipe = Q4Quantizer::mse16) {
  const double d = detail::half_to_float(block.d);
  double error = 0;
  for (int i = 0; i < 32; ++i) {
    const double delta = w[i] - d * code(block, i, recipe);
    error += (h ? h[i] : 1.0) * delta * delta;
  }
  return error;
}
Q4_0Block assign(const float * w, float scale, Q4Quantizer recipe = Q4Quantizer::mse16) {
  Q4_0Block block{};
  block.d = detail::float_to_half(scale);
  const double d = detail::half_to_float(block.d);
  for (int i = 0; i < 32; ++i) {
    int n = 0;
    if (recipe == Q4Quantizer::iq4nl) {
      n = d == 0 ? 8 : nearest_nl_nibble(w[i] / d);
    } else {
      const int q = d == 0 ? 0 : static_cast<int>(std::clamp(std::round(w[i] / d), -8.0, 7.0));
      n = q + 8;
    }
    block.qs[i % 16] |= static_cast<unsigned char>(n << (i < 16 ? 0 : 4));
  }
  return block;
}
}

bool q4_quantize_offline(const float * input, Q4_0Block * output,
    std::size_t blocks, Q4Quantizer recipe, const float * importance) noexcept {
  if (!input || !output) return false;
  if (recipe != Q4Quantizer::legacy_absmax15 && recipe != Q4Quantizer::mse16 &&
      recipe != Q4Quantizer::iq4nl) return false;
  for (std::size_t b = 0; b < blocks; ++b) {
    const float * w = input + 32*b;
    const float * h = importance ? importance + 32*b : nullptr;
    float maximum = 0;
    for (int i = 0; i < 32; ++i) {
      if (!std::isfinite(w[i]) || (h && (!std::isfinite(h[i]) || h[i] < 0))) return false;
      maximum = std::max(maximum, std::fabs(w[i]));
    }
    if (!std::isfinite(detail::half_to_float(detail::float_to_half(maximum / 7)))) return false;
    if (recipe == Q4Quantizer::iq4nl) {
      output[b] = assign(w, maximum == 0 ? 0.0F : maximum / 64.0F, recipe);
      if (maximum == 0) continue;
    } else {
      q4_h128_quantize_transformed(w, output + b, 1);
      if (recipe == Q4Quantizer::legacy_absmax15 || maximum == 0) continue;
    }
    double best = objective(w, h, output[b], recipe);
    if (h) {
      Q4_0Block unweighted;
      if (!q4_quantize_offline(w, &unweighted, 1, recipe)) return false;
      const double error = objective(w, h, unweighted, recipe);
      if (error < best) { best = error; output[b] = unweighted; }
    }
    const float divisors_uniform[] = {7.0F, 7.5F, 8.0F, 8.5F, 9.0F};
    const float divisors_nl[] = {48.0F, 56.0F, 64.0F, 72.0F, 80.0F};
    const float * divisors = recipe == Q4Quantizer::iq4nl ? divisors_nl : divisors_uniform;
    const int iterations = recipe == Q4Quantizer::iq4nl ? 6 : 4;
    // Search both scale orientations across the codebook range.
    for (float sign : {1.0F, -1.0F}) {
      for (int d_idx = 0; d_idx < 5; ++d_idx) {
        float scale = sign * maximum / divisors[d_idx];
        for (int iteration = 0; iteration < iterations; ++iteration) {
          const auto candidate = assign(w, scale, recipe);
          const double error = objective(w, h, candidate, recipe);
          if (error < best) { best = error; output[b] = candidate; }
          double numerator = 0, denominator = 0;
          for (int i = 0; i < 32; ++i) {
            const int q = code(candidate, i, recipe);
            const double weight = h ? h[i] : 1.0;
            numerator += weight * w[i] * q;
            denominator += weight * q * q;
          }
          if (denominator == 0) break;
          scale = static_cast<float>(numerator / denominator);
          const auto half = detail::float_to_half(scale);
          if (!std::isfinite(detail::half_to_float(half)) || half == candidate.d) break;
        }
      }
    }
  }
  return true;
}

bool q4_quantize_covariance128(const float * input, Q4_0Block * output,
    std::size_t columns, const float * importance, const float * covariance,
    Q4Quantizer recipe) noexcept {
  if (!input || !output || !importance || !covariance || !columns || columns % 128) return false;
  if (recipe != Q4Quantizer::mse16 && recipe != Q4Quantizer::iq4nl) return false;
  for (std::size_t base=0; base<columns; base+=128) {
    const float * h=covariance+(base/128)*32768;
    const float * u=h+16384;
    Q4_0Block baseline[4], candidate[4]{};
    if(!q4_quantize_offline(input+base,baseline,4,recipe,importance+base)) return false;
    float work[128]; std::copy_n(input+base,128,work);
    for(int group=0; group<4; ++group) {
      // Choose the actual stored scale before compensating codes within G32.
      Q4_0Block fit;
      if(!q4_quantize_offline(work+32*group,&fit,1,recipe,importance+base+32*group)) return false;
      candidate[group].d=fit.d;
      const double d=detail::half_to_float(fit.d);
      for(int lane=0;lane<32;++lane) {
        const int i=32*group+lane;
        if(!std::isfinite(work[i]) || !std::isfinite(u[i*128+i]) || u[i*128+i]<=0) return false;
        int n = 0;
        int q = 0;
        if (recipe == Q4Quantizer::iq4nl) {
          n = d == 0 ? 8 : nearest_nl_nibble(work[i] / d);
          q = static_cast<int>(q4_nl_lut[n]);
        } else {
          q = d == 0 ? 0 : static_cast<int>(std::clamp(std::round(work[i] / d), -8.0, 7.0));
          n = q + 8;
        }
        candidate[group].qs[lane%16] |= static_cast<unsigned char>(n<<(lane<16?0:4));
        const double error=(work[i]-d*q)/u[i*128+i];
        for(int j=i+1;j<128;++j) work[j]-=static_cast<float>(error*u[i*128+j]);
      }
    }
    const auto loss=[&](const Q4_0Block * quantized) {
      double error[128];
      for(int i=0;i<128;++i) error[i]=input[base+i]-
          double(detail::half_to_float(quantized[i/32].d))*code(quantized[i/32],i%32,recipe);
      double sum=0;
      for(int i=0;i<128;++i) {
        double dot=0;
        for(int j=0;j<128;++j) dot+=h[i*128+j]*error[j];
        sum+=error[i]*dot;
      }
      return sum;
    };
    const double old_loss=loss(baseline), new_loss=loss(candidate);
    if(!std::isfinite(old_loss) || !std::isfinite(new_loss)) return false;
    std::copy_n(new_loss<old_loss?candidate:baseline,4,output+base/32);
  }
  return true;
}
}
