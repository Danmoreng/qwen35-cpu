#include "qwen35x/cpu/q4_quantizer.h"
#include "qwen35x/cpu/q4_dot4.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>

using namespace qwen35x::cpu;

bool test_covariance_refinement() {
  std::array<float, 32768> covariance{};
  std::array<float, 128> weights{}, importance{};
  importance.fill(1);
  constexpr float correlation = 0.85F;
  for (int i = 0; i < 128; ++i) {
    covariance[i * 128 + i] = 1;
    covariance[i * 128 + (i ^ 32)] = correlation;
    const bool first = (i & 32) == 0;
    const float inverse_scale = 1 / std::sqrt(1 - correlation * correlation);
    covariance[16384 + i * 128 + i] = first ? inverse_scale : 1;
    if (first) covariance[16384 + i * 128 + i + 32] = -correlation * inverse_scale;
  }

  for (auto recipe : {Q4Quantizer::mse16, Q4Quantizer::iq4nl}) {
    const auto loss = [&](const Q4_0Block (&blocks)[4]) {
      std::array<float, 128> decoded{};
      if (recipe == Q4Quantizer::iq4nl) {
        std::array<Q4_0Block, 32> rows{};
        std::copy_n(blocks, 4, rows.begin());
        std::array<Q4_0BlockX8, 4> packed{};
        q4_dot4_pack_rows_8(rows.data(), packed.data(), 8, 4);
        q4_nl_dot4_dequantize_row(packed.data(), 0, decoded.data(), 4);
      } else {
        q4_0_dequantize(blocks, decoded.data(), 4);
      }
      double sum = 0;
      for (int i = 0; i < 128; ++i) {
        const double residual = double(weights[i]) - decoded[i];
        sum += residual * (residual + correlation * (double(weights[i ^ 32]) - decoded[i ^ 32]));
      }
      return sum;
    };
    bool improved_scales = false, improved_codes = false;
    for (int trial = 0; trial < 12; ++trial) {
      for (int i = 0; i < 128; ++i)
        weights[i] = std::sin((i + 1) * (trial + 1) * 0.17F) + 0.07F * std::cos(i * 0.61F);
      Q4_0Block base[4], scales[4], codes[4], repeated[4];
      const auto fit = [&](Q4_0Block * output, Q4CovarianceRefinement mode) {
        return q4_quantize_covariance128(weights.data(), output, 128, importance.data(),
                                        covariance.data(), recipe, mode);
      };
      if (!fit(base, Q4CovarianceRefinement::none) || !fit(scales, Q4CovarianceRefinement::scales) ||
          !fit(codes, Q4CovarianceRefinement::scales_and_codes) ||
          !fit(repeated, Q4CovarianceRefinement::scales_and_codes) ||
          std::memcmp(codes, repeated, sizeof(codes)) != 0) return false;
      for (int i = 0; i < 4; ++i) {
        if (std::memcmp(base[i].qs, scales[i].qs, sizeof(base[i].qs)) != 0 ||
            scales[i].d != codes[i].d) return false;
      }
      const double original = loss(base), scaled = loss(scales), corrected = loss(codes);
      if (scaled > original + 1e-8 || corrected > scaled + 1e-8) return false;
      improved_scales |= scaled < original - 1e-8;
      improved_codes |= corrected < scaled - 1e-8;
    }
    if (!improved_scales || !improved_codes) return false;

    Q4_0Block base[4], refined[4];
    weights.fill(0);
    if (!q4_quantize_covariance128(weights.data(), base, 128, importance.data(), covariance.data(), recipe) ||
        !q4_quantize_covariance128(weights.data(), refined, 128, importance.data(), covariance.data(),
                                  recipe, Q4CovarianceRefinement::scales_and_codes) ||
        std::memcmp(base, refined, sizeof(base)) != 0) return false;
  }
  return true;
}

int main(int argc, char ** argv) {
  if (argc == 2 && std::string(argv[1]) == "--basis-fixture") {
    float x[128], y[128];
    for(int i=0;i<128;++i)x[i]=(i-64)*0.03125F;
    q4_h128_transform_block(x,y,0);
    std::cout.precision(9);
    for(float v:y)std::cout<<v<<' ';
    return 0;
  }
  std::mt19937 random(1234);
  std::normal_distribution<float> normal;
  for (int trial = 0; trial < 1000; ++trial) {
    std::array<float, 256> values{}, before{}, after{}, importance{}, weighted_values{};
    for (int i = 0; i < 256; ++i) {
      float v = normal(random);
      if (trial == 0) v = float(i % 16 - 8);
      if (trial == 1) v = -float(i % 16 - 8);
      if (trial == 2) v = 0;
      if (trial == 3) v = 1.25F;
      if (trial == 4) v = -1.25F;
      if (trial == 5) v *= 1.0e-7F;
      if (trial == 6) v = i % 2 ? 65504.0F : -65504.0F;
      if (trial > 6 && i % 13 == 0) v *= 30;
      values[i] = v;
      importance[i] = i%5 == 0 ? 0.0F : i%7 == 0 ? 20.0F : 1.0F;
    }
    std::array<Q4_0Block, 8> legacy{}, fit{}, again{}, unpacked{}, original{};
    Q4_0BlockX8 packed{};
    q4_h128_quantize_transformed(values.data(), original.data(), 8);
    if (!q4_quantize_offline(values.data(), legacy.data(), 8, Q4Quantizer::legacy_absmax15) ||
        std::memcmp(original.data(), legacy.data(), sizeof(legacy)) != 0 ||
        !q4_quantize_offline(values.data(), fit.data(), 8, Q4Quantizer::mse16) ||
        !q4_quantize_offline(values.data(), again.data(), 8, Q4Quantizer::mse16) ||
        std::memcmp(fit.data(), again.data(), sizeof(fit)) != 0) return 1;
    q4_dot4_pack_rows_8(fit.data(), &packed, 8, 1);
    q4_dot4_unpack_rows_8(&packed, unpacked.data(), 8, 1);
    if (std::memcmp(fit.data(), unpacked.data(), sizeof(fit)) != 0) return 2;
    q4_0_dequantize(legacy.data(), before.data(), 8);
    q4_0_dequantize(fit.data(), after.data(), 8);
    std::array<Q4_0Block,8> weighted{};
    if(!q4_quantize_offline(values.data(), weighted.data(), 8, Q4Quantizer::mse16, importance.data()))return 7;
    q4_0_dequantize(weighted.data(), weighted_values.data(), 8);
    for (int b = 0; b < 8; ++b) {
      double old_error = 0, new_error = 0;
      double weighted_error=0, retained_error=0;
      for (int i = b*32; i < (b+1)*32; ++i) {
        old_error += std::pow(double(values[i])-before[i], 2);
        new_error += std::pow(double(values[i])-after[i], 2);
        weighted_error += importance[i]*std::pow(double(values[i])-weighted_values[i],2);
        retained_error += importance[i]*std::pow(double(values[i])-after[i],2);
      }
      if (new_error > old_error + 1e-12 || (trial < 2 && new_error != 0)) return 3;
      if (trial == 0 && fit[b].d != 0x3c00) return 4;
      if (trial == 1 && fit[b].d != 0xbc00) return 5;
      if(weighted_error > retained_error+1e-12)return 8;
    }
  }
  float invalid[32]{};
  Q4_0Block block;
  float bad_importance[32]{};bad_importance[0]=-1;
  if(q4_quantize_offline(invalid,&block,1,Q4Quantizer::mse16,bad_importance))return 9;
  for (float value : {std::numeric_limits<float>::infinity(),
                     std::numeric_limits<float>::quiet_NaN(), 1e10F}) {
    invalid[0] = value;
    if (q4_quantize_offline(invalid, &block, 1, Q4Quantizer::mse16)) return 6;
    if (q4_quantize_offline(invalid, &block, 1, Q4Quantizer::iq4nl)) return 10;
  }
  // Verify IQ4_NL determinism, DOT4 dequantize roundtrip, weighted non-regression, and lower Gaussian MSE.
  double mse_uniform_total = 0.0, mse_nl_total = 0.0;
  for (int trial = 0; trial < 200; ++trial) {
    std::array<float, 256> values{}, importance{}, u_deq{}, nl_deq{}, nl_w_deq{};
    for (int i = 0; i < 256; ++i) {
      values[i] = normal(random) * 0.02F;
      importance[i] = i % 5 == 0 ? 0.0F : i % 7 == 0 ? 10.0F : 1.0F;
    }
    std::array<Q4_0Block, 8> u_fit{}, nl_fit{}, nl_again{}, nl_weighted{};
    Q4_0BlockX8 nl_packed{}, nl_w_packed{};
    if (!q4_quantize_offline(values.data(), u_fit.data(), 8, Q4Quantizer::mse16) ||
        !q4_quantize_offline(values.data(), nl_fit.data(), 8, Q4Quantizer::iq4nl) ||
        !q4_quantize_offline(values.data(), nl_again.data(), 8, Q4Quantizer::iq4nl) ||
        std::memcmp(nl_fit.data(), nl_again.data(), sizeof(nl_fit)) != 0 ||
        !q4_quantize_offline(values.data(), nl_weighted.data(), 8, Q4Quantizer::iq4nl, importance.data())) {
      return 11;
    }
    q4_0_dequantize(u_fit.data(), u_deq.data(), 8);
    q4_dot4_pack_rows_8(nl_fit.data(), &nl_packed, 8, 1);
    q4_dot4_pack_rows_8(nl_weighted.data(), &nl_w_packed, 8, 1);
    for (std::size_t r = 0; r < 8; ++r) {
      q4_nl_dot4_dequantize_row(&nl_packed, r, nl_deq.data() + r * 32, 1);
      q4_nl_dot4_dequantize_row(&nl_w_packed, r, nl_w_deq.data() + r * 32, 1);
    }
    for (int b = 0; b < 8; ++b) {
      double w_err = 0.0, u_w_err = 0.0;
      for (int i = b * 32; i < (b + 1) * 32; ++i) {
        mse_uniform_total += std::pow(double(values[i]) - u_deq[i], 2);
        mse_nl_total += std::pow(double(values[i]) - nl_deq[i], 2);
        w_err += importance[i] * std::pow(double(values[i]) - nl_w_deq[i], 2);
        u_w_err += importance[i] * std::pow(double(values[i]) - nl_deq[i], 2);
      }
      if (w_err > u_w_err + 1e-12) return 12;
    }
  }
  if (!(mse_nl_total < mse_uniform_total * 0.88)) return 13;
  if (!test_covariance_refinement()) {
    std::cerr << "Covariance refinement regression\n";
    return 14;
  }
  std::cout << "Offline Q4 quantizer tests passed\n";
}
