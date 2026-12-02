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

bool refit_covariance_scales(const float * weights, const float * h,
                            Q4_0Block (&blocks)[4], Q4Quantizer recipe) {
  double codes[128], residual[128];
  for (int i = 0; i < 128; ++i) {
    const auto & block = blocks[i / 32];
    codes[i] = code(block, i % 32, recipe);
    residual[i] = weights[i] - detail::half_to_float(block.d) * codes[i];
  }

  // Form the four-scale normal equations C^T H C and C^T H (w - C s).
  double gram[4][4]{}, rhs[4]{};
  for (int i = 0; i < 128; ++i) {
    const float * row = h + i * 128;
    for (int group = 0; group < 4; ++group) {
      double hc = 0;
      for (int j = 32 * group; j < 32 * (group + 1); ++j) hc += row[j] * codes[j];
      gram[group][i / 32] += hc * codes[i];
      rhs[group] += hc * residual[i];
    }
  }
  double largest_diagonal = 0;
  for (int i = 0; i < 4; ++i) largest_diagonal = std::max(largest_diagonal, gram[i][i]);
  // Cholesky solve in double precision. An inactive or nearly dependent
  // group leaves the original fit available to the caller.
  double lower[4][4]{}, delta[4]{};
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j <= i; ++j) {
      double value = 0.5 * (gram[i][j] + gram[j][i]);
      for (int k = 0; k < j; ++k) value -= lower[i][k] * lower[j][k];
      if (i == j) {
        if (!std::isfinite(value) || value <= largest_diagonal * 1e-10) return false;
        lower[i][j] = std::sqrt(value);
      } else {
        lower[i][j] = value / lower[j][j];
      }
    }
    for (int j = 0; j < i; ++j) rhs[i] -= lower[i][j] * rhs[j];
    rhs[i] /= lower[i][i];
  }
  for (int i = 3; i >= 0; --i) {
    for (int j = i + 1; j < 4; ++j) rhs[i] -= lower[j][i] * delta[j];
    delta[i] = rhs[i] / lower[i][i];
    const auto stored = detail::float_to_half(
        static_cast<float>(detail::half_to_float(blocks[i].d) + delta[i]));
    if (!std::isfinite(detail::half_to_float(stored))) return false;
    blocks[i].d = stored;
  }
  return true;
}

void sweep_covariance_codes(const float * weights, const float * h,
                            Q4_0Block (&blocks)[4], Q4Quantizer recipe) {
  double residual[128], gradient[128];
  for (int i = 0; i < 128; ++i) {
    const auto & block = blocks[i / 32];
    residual[i] = weights[i] - double(detail::half_to_float(block.d)) * code(block, i % 32, recipe);
  }
  for (int i = 0; i < 128; ++i) {
    double dot = 0;
    for (int j = 0; j < 128; ++j) dot += h[i * 128 + j] * residual[j];
    gradient[i] = dot;
  }
  for (int i = 0; i < 128; ++i) {
    auto & block = blocks[i / 32];
    const int lane = i % 32;
    const double scale = detail::half_to_float(block.d);
    const float * row = h + i * 128;
    const double diagonal = row[i];
    if (scale == 0 || diagonal <= 0) continue;

    const int current = code(block, lane, recipe);
    const double target = current + gradient[i] / (diagonal * scale);
    if (!std::isfinite(target)) continue;
    const int n = recipe == Q4Quantizer::iq4nl
        ? nearest_nl_nibble(target)
        : static_cast<int>(std::clamp(std::round(target), -8.0, 7.0)) + 8;
    const int next = recipe == Q4Quantizer::iq4nl ? q4_nl_lut[n] : n - 8;
    const double change = scale * (next - current);
    if (change * (2 * gradient[i] - diagonal * change) <= 0) continue;

    const int shift = lane < 16 ? 0 : 4;
    auto & packed = block.qs[lane % 16];
    packed = static_cast<unsigned char>((packed & ~(15 << shift)) | (n << shift));
    // H is symmetric. Its i-th row is the contiguous column update for H e.
    for (int j = i + 1; j < 128; ++j) gradient[j] -= row[j] * change;
  }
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
    Q4Quantizer recipe, Q4CovarianceRefinement refinement) noexcept {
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
    auto * chosen = output + base / 32;
    std::copy_n(new_loss < old_loss ? candidate : baseline, 4, chosen);
    if (refinement == Q4CovarianceRefinement::none) continue;

    double best_loss = std::min(old_loss, new_loss);
    Q4_0Block refined[4];
    std::copy_n(chosen, 4, refined);
    if (refit_covariance_scales(input + base, h, refined, recipe)) {
      const double scale_loss = loss(refined);
      if (std::isfinite(scale_loss) && scale_loss < best_loss) {
        std::copy_n(refined, 4, chosen);
        best_loss = scale_loss;
      }
    }
    if (refinement == Q4CovarianceRefinement::scales_and_codes) {
      std::copy_n(chosen, 4, refined);
      sweep_covariance_codes(input + base, h, refined, recipe);
      const double code_loss = loss(refined);
      if (std::isfinite(code_loss) && code_loss < best_loss) std::copy_n(refined, 4, chosen);
    }
  }
  return true;
}
}
