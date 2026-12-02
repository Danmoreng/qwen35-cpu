#include "qwen35x/cpu/q4_g16.h"
#include "qwen35x/cpu/q4_dot4.h"
#include "qwen35x/cpu/q8_0.h"
#include "qwen35x/cpu/q4_quantizer.h"
#include <fstream>
#include <cmath>
#include <cstring>
#include <atomic>
#include <thread>
#include "qwen35x/common/model_profile.h"
#include "qwen35x/compiler/compiler.h"
#include "qwen35x/cpu/q4_0.h"
#include "qwen35x/cpu/q4_h128.h"
#include "qwen35x/weights/q4_h128_artifact.h"
#include "qwen35x/weights/qwen35_mtp.h"
#include "qwen35x/weights/safetensors.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace {

using qwen35x::Q4H128TensorEncoding;
using qwen35x::Q4H128TensorInfo;

Q4H128TensorInfo make_tensor(
  std::string name,
  std::vector<std::uint64_t> shape,
  const Q4H128TensorEncoding encoding,
  const std::uint64_t sign_seed) {
  Q4H128TensorInfo tensor;
  tensor.name = std::move(name);
  tensor.shape = std::move(shape);
  tensor.encoding = encoding;
  if (encoding == Q4H128TensorEncoding::q4_h128) {
    tensor.transform_size = qwen35x::cpu::q4_h128_transform_size;
    tensor.scale_group = qwen35x::cpu::q4_0_values_per_block;
    tensor.sign_seed = sign_seed;
  } else if (encoding == Q4H128TensorEncoding::q4_0 || encoding == Q4H128TensorEncoding::q8_0) {
    tensor.scale_group = qwen35x::cpu::q4_0_values_per_block;
  }
  return tensor;
}

bool append_required_tensors(
  const qwen35x::ModelProfile & profile,
  const std::uint64_t sign_seed,
  std::vector<Q4H128TensorInfo> & tensors,
  std::string & error) {
  const auto & config = profile.text;
  if (config.num_hidden_layers <= 0 || config.hidden_size <= 0 ||
      config.intermediate_size <= 0 || config.vocab_size <= 0 ||
      config.num_attention_heads <= 0 || config.num_key_value_heads <= 0 ||
      config.head_dim <= 0 || config.linear_conv_kernel_dim <= 0 ||
      config.linear_num_key_heads <= 0 || config.linear_num_value_heads <= 0 ||
      config.linear_key_head_dim <= 0 || config.linear_value_head_dim <= 0 ||
      profile.fingerprint.attention_schedule.size() !=
        static_cast<std::size_t>(config.num_hidden_layers)) {
    error = "Model profile lacks the dimensions required by Q4_H128 conversion.";
    return false;
  }

  const std::uint64_t hidden = static_cast<std::uint64_t>(config.hidden_size);
  const std::uint64_t intermediate = static_cast<std::uint64_t>(config.intermediate_size);
  const std::uint64_t vocab = static_cast<std::uint64_t>(config.vocab_size);
  const std::uint64_t head_dim = static_cast<std::uint64_t>(config.head_dim);
  const std::uint64_t full_q_out =
    static_cast<std::uint64_t>(config.num_attention_heads) * head_dim * 2;
  const std::uint64_t full_kv_out =
    static_cast<std::uint64_t>(config.num_key_value_heads) * head_dim;
  const std::uint64_t full_o_in =
    static_cast<std::uint64_t>(config.num_attention_heads) * head_dim;
  const std::uint64_t linear_q_dim =
    static_cast<std::uint64_t>(config.linear_num_key_heads) *
    static_cast<std::uint64_t>(config.linear_key_head_dim);
  const std::uint64_t linear_v_dim =
    static_cast<std::uint64_t>(config.linear_num_value_heads) *
    static_cast<std::uint64_t>(config.linear_value_head_dim);
  const std::uint64_t linear_conv_channels = linear_q_dim * 2 + linear_v_dim;

  tensors.push_back(make_tensor(
    "model.language_model.embed_tokens.weight", {vocab, hidden},
    Q4H128TensorEncoding::q4_0, sign_seed));
  tensors.push_back(make_tensor(
    "model.language_model.norm.weight", {hidden},
    Q4H128TensorEncoding::f32, sign_seed));

  for (int layer = 0; layer < config.num_hidden_layers; ++layer) {
    const std::string base =
      "model.language_model.layers." + std::to_string(layer) + ".";
    tensors.push_back(make_tensor(
      base + "input_layernorm.weight", {hidden}, Q4H128TensorEncoding::f32, sign_seed));
    tensors.push_back(make_tensor(
      base + "post_attention_layernorm.weight", {hidden},
      Q4H128TensorEncoding::f32, sign_seed));
    tensors.push_back(make_tensor(
      base + "mlp.gate_proj.weight", {intermediate, hidden},
      Q4H128TensorEncoding::q4_h128, sign_seed));
    tensors.push_back(make_tensor(
      base + "mlp.up_proj.weight", {intermediate, hidden},
      Q4H128TensorEncoding::q4_h128, sign_seed));
    tensors.push_back(make_tensor(
      base + "mlp.down_proj.weight", {hidden, intermediate},
      Q4H128TensorEncoding::q4_h128, sign_seed));

    if (profile.fingerprint.attention_schedule[static_cast<std::size_t>(layer)] ==
        qwen35x::AttentionBlock::linear) {
      tensors.push_back(make_tensor(
        base + "linear_attn.in_proj_qkv.weight", {linear_conv_channels, hidden},
        Q4H128TensorEncoding::q4_h128, sign_seed));
      tensors.push_back(make_tensor(
        base + "linear_attn.in_proj_z.weight", {linear_v_dim, hidden},
        Q4H128TensorEncoding::q4_h128, sign_seed));
      tensors.push_back(make_tensor(
        base + "linear_attn.in_proj_b.weight",
        {static_cast<std::uint64_t>(config.linear_num_value_heads), hidden},
        Q4H128TensorEncoding::q4_h128, sign_seed));
      tensors.push_back(make_tensor(
        base + "linear_attn.in_proj_a.weight",
        {static_cast<std::uint64_t>(config.linear_num_value_heads), hidden},
        Q4H128TensorEncoding::q4_h128, sign_seed));
      tensors.push_back(make_tensor(
        base + "linear_attn.conv1d.weight",
        {linear_conv_channels, 1,
         static_cast<std::uint64_t>(config.linear_conv_kernel_dim)},
        Q4H128TensorEncoding::f32, sign_seed));
      tensors.push_back(make_tensor(
        base + "linear_attn.out_proj.weight", {hidden, linear_v_dim},
        Q4H128TensorEncoding::q4_h128, sign_seed));
      tensors.push_back(make_tensor(
        base + "linear_attn.norm.weight",
        {static_cast<std::uint64_t>(config.linear_value_head_dim)},
        Q4H128TensorEncoding::f32, sign_seed));
      tensors.push_back(make_tensor(
        base + "linear_attn.A_log",
        {static_cast<std::uint64_t>(config.linear_num_value_heads)},
        Q4H128TensorEncoding::f32, sign_seed));
      tensors.push_back(make_tensor(
        base + "linear_attn.dt_bias",
        {static_cast<std::uint64_t>(config.linear_num_value_heads)},
        Q4H128TensorEncoding::f32, sign_seed));
    } else {
      tensors.push_back(make_tensor(
        base + "self_attn.q_proj.weight", {full_q_out, hidden},
        Q4H128TensorEncoding::q4_h128, sign_seed));
      tensors.push_back(make_tensor(
        base + "self_attn.k_proj.weight", {full_kv_out, hidden},
        Q4H128TensorEncoding::q4_h128, sign_seed));
      tensors.push_back(make_tensor(
        base + "self_attn.v_proj.weight", {full_kv_out, hidden},
        Q4H128TensorEncoding::q4_h128, sign_seed));
      tensors.push_back(make_tensor(
        base + "self_attn.o_proj.weight", {hidden, full_o_in},
        Q4H128TensorEncoding::q4_h128, sign_seed));
      tensors.push_back(make_tensor(
        base + "self_attn.q_norm.weight", {head_dim},
        Q4H128TensorEncoding::f32, sign_seed));
      tensors.push_back(make_tensor(
        base + "self_attn.k_norm.weight", {head_dim},
        Q4H128TensorEncoding::f32, sign_seed));
    }
  }
  return true;
}

bool shape_matches(
  const std::vector<std::int64_t> & actual,
  const std::vector<std::uint64_t> & expected) {
  if (actual.size() != expected.size()) {
    return false;
  }
  for (std::size_t index = 0; index < actual.size(); ++index) {
    if (actual[index] <= 0 || static_cast<std::uint64_t>(actual[index]) != expected[index]) {
      return false;
    }
  }
  return true;
}

struct ConversionTensor {
  Q4H128TensorInfo output;
  std::vector<Q4H128TensorInfo> sources;
};

std::vector<ConversionTensor> plan_conversion(
  const std::vector<Q4H128TensorInfo> & sources, const bool cpu_packed,
  const bool dot4, const bool non_linear) {
  std::vector<ConversionTensor> plan;
  for (const auto & source : sources) {
    auto output = source;
    if (source.encoding == Q4H128TensorEncoding::q8_0) {
      for (const std::string suffix : {"linear_attn.in_proj_b.weight", "linear_attn.in_proj_a.weight"}) {
        if (output.name.ends_with(suffix)) {
          output.name.replace(output.name.size()-suffix.size(), suffix.size(), "linear_attn.in_proj_ba.weight");
          break;
        }
      }
    } else if (cpu_packed && (source.encoding == Q4H128TensorEncoding::q4_h128 ||
                            source.encoding == Q4H128TensorEncoding::q4_0)) {
      const bool transformed = source.encoding == Q4H128TensorEncoding::q4_h128;
      if (dot4 && non_linear) {
        output.encoding = transformed
          ? Q4H128TensorEncoding::q4_nl_h128_cpu_dot4 : Q4H128TensorEncoding::q4_nl_0_cpu_dot4;
      } else if (dot4) {
        output.encoding = transformed
          ? Q4H128TensorEncoding::q4_h128_cpu_dot4 : Q4H128TensorEncoding::q4_0_cpu_dot4;
      } else {
        output.encoding = transformed
          ? Q4H128TensorEncoding::q4_h128_cpu_x8 : Q4H128TensorEncoding::q4_0_cpu_x8;
      }
      const std::pair<const char *, const char *> merges[] = {
        {"mlp.gate_proj.weight", "mlp.gate_up_proj.weight"},
        {"mlp.up_proj.weight", "mlp.gate_up_proj.weight"},
        {"linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_all.weight"},
        {"linear_attn.in_proj_z.weight", "linear_attn.in_proj_all.weight"},
        {"linear_attn.in_proj_b.weight", "linear_attn.in_proj_all.weight"},
        {"linear_attn.in_proj_a.weight", "linear_attn.in_proj_all.weight"},
        {"self_attn.q_proj.weight", "self_attn.qkv_proj.weight"},
        {"self_attn.k_proj.weight", "self_attn.qkv_proj.weight"},
        {"self_attn.v_proj.weight", "self_attn.qkv_proj.weight"},
      };
      for (const auto & merge : merges) {
        if (output.name.starts_with("mtp.")) break;
        const std::string suffix = merge.first;
        if (output.name.size() >= suffix.size() &&
            output.name.compare(output.name.size() - suffix.size(), suffix.size(), suffix) == 0) {
          output.name.replace(output.name.size() - suffix.size(), suffix.size(), merge.second);
          break;
        }
      }
    }
    const auto existing = std::find_if(plan.begin(), plan.end(), [&](const auto & item) {
      return item.output.name == output.name;
    });
    if (existing == plan.end()) {
      plan.push_back({output, {source}});
    } else {
      existing->output.shape[0] += source.shape[0];
      existing->sources.push_back(source);
    }
  }
  return plan;
}

bool convert_tensor(
  const std::string & model_dir,
  const ConversionTensor & conversion,
  bool text_only_names,
  const qwen35x::cpu::Q4Quantizer recipe,
  const std::string & importance_dir,
  const std::string & covariance_dir,
  qwen35x::cpu::Q4CovarianceRefinement covariance_refinement,
  qwen35x::Q4H128ArtifactWriter & writer,
  std::string & error) {
  const auto & info = conversion.output;
  const bool packed = qwen35x::q4_h128_encoding_cpu_packed(info.encoding);
  std::vector<qwen35x::cpu::Q4_0BlockX8> packed_blocks;
  if (packed) {
    const auto size = qwen35x::q4_h128_payload_size(info.encoding, info.shape, error);
    if (size == 0 || size > std::numeric_limits<std::size_t>::max()) {
      return false;
    }
    packed_blocks.resize(static_cast<std::size_t>(size) / sizeof(packed_blocks[0]));
  }
  std::size_t packed_offset = 0;
  std::vector<qwen35x::cpu::Q8_0Block> q8_blocks;
  for (const auto & source : conversion.sources) {
    qwen35x::SafetensorTensorF32 tensor;
    // HF exports of Qwen3_5ForCausalLM can omit the language_model prefix.
    // Keep artifact and calibration names canonical across both source layouts.
    std::string name = source.name;
    if (text_only_names && name.starts_with("model.language_model."))
      name.replace(0, sizeof("model.language_model.") - 1, "model.");
    if (source.encoding == Q4H128TensorEncoding::bf16) {
      std::string shard;
      qwen35x::SafetensorTensorInfo raw;
      std::vector<std::uint16_t> data;
      if (!qwen35x::SafetensorLoader::resolve_tensor_file(model_dir, name, shard, error) ||
          !qwen35x::SafetensorLoader::load_tensor_info(shard, name, raw, error) ||
          !qwen35x::SafetensorLoader::read_bf16_tensor(shard, raw, data, error))
        return false;
      if (!shape_matches(raw.shape, source.shape) ||
          std::any_of(data.begin(), data.end(), [](auto bits) { return (bits & 0x7f80U) == 0x7f80U; })) {
        error = "Invalid BF16 shape or values in " + name;
        return false;
      }
      return writer.write_tensor(info.name, data.data(), data.size() * sizeof(data[0]), error);
    }
    if (!qwen35x::SafetensorLoader::read_tensor_f32(
          model_dir, name, tensor, error)) {
      return false;
    }
    if (!shape_matches(tensor.shape, source.shape)) {
      error = "Safetensors shape mismatch for '" + source.name + "'.";
      return false;
    }
    if (source.encoding == Q4H128TensorEncoding::f32) {
      return writer.write_tensor(
        info.name, tensor.data.data(), tensor.data.size() * sizeof(float), error);
    }
    const std::size_t block_count = tensor.data.size() / qwen35x::cpu::q4_0_values_per_block;
    if (source.encoding == Q4H128TensorEncoding::q8_0) {
      for (float value : tensor.data) {
        if (!std::isfinite(value) || std::abs(value) > 65504.0F) {
          error = "Invalid Q8 source value: " + source.name; return false;
        }
      }
      const auto offset = q8_blocks.size();
      q8_blocks.resize(offset + block_count);
      qwen35x::cpu::q8_0_quantize(tensor.data.data(), q8_blocks.data()+offset,
                                block_count, qwen35x::cpu::Q8_0Backend::scalar);
      continue;
    }
    std::vector<qwen35x::cpu::Q4_0Block> blocks(block_count);
    if (source.encoding == Q4H128TensorEncoding::q4_h128) {
      if (!qwen35x::cpu::q4_h128_transform_rows(tensor.data.data(), tensor.data.data(),
            static_cast<std::size_t>(source.shape[0]),
            static_cast<std::size_t>(source.shape[1]), source.sign_seed)) {
        error = "H128 transform failed for " + source.name;
        return false;
      }
    }
    std::vector<float> importance;
    if (!importance_dir.empty()) {
      std::ifstream calibration(std::filesystem::path(importance_dir)/(source.name+".cal"), std::ios::binary);
      char magic[8]{}; std::uint64_t columns=0, seed=0, samples=0; std::uint32_t basis=0;
      calibration.read(magic,8);calibration.read(reinterpret_cast<char*>(&columns),8);
      calibration.read(reinterpret_cast<char*>(&seed),8);calibration.read(reinterpret_cast<char*>(&basis),4);
      calibration.read(reinterpret_cast<char*>(&samples),8);
      const bool transformed=source.encoding==Q4H128TensorEncoding::q4_h128;
      if (!calibration || std::memcmp(magic,"Q35CAL1\0",8) || columns!=source.shape[1] || !samples ||
          basis!=(transformed?1U:0U) || seed!=(transformed?source.sign_seed:0)) {
        error="Missing/incompatible calibration basis, seed or shape: "+source.name;return false;
      }
      importance.resize(static_cast<std::size_t>(columns));
      calibration.read(reinterpret_cast<char*>(importance.data()),importance.size()*sizeof(float));
      if (!calibration || calibration.peek()!=std::char_traits<char>::eof()) {
        error="Truncated or oversized calibration input: "+source.name;return false;
      }
      for(float h:importance)if(!std::isfinite(h) || h<0) {
        error="Invalid calibration importance: "+source.name;return false;
      }
    }
    if (qwen35x::q4_g16_encoding(info.encoding)) {
      std::vector<qwen35x::cpu::Q4G16Tile> tiles(tensor.data.size()/256);
      if(!qwen35x::cpu::q4_g16_pack(tensor.data.data(),tiles.data(),source.shape[0],source.shape[1],
            importance.empty()?nullptr:importance.data())) {
        error="G16 quantization failed";return false;
      }
      return writer.write_tensor(info.name,tiles.data(),tiles.size()*sizeof(tiles[0]),error);
    }
    const std::size_t columns=static_cast<std::size_t>(source.shape[1]);
    const std::size_t rows=static_cast<std::size_t>(source.shape[0]);
    std::vector<float> covariance;
    if(!covariance_dir.empty()) {
      std::ifstream file(std::filesystem::path(covariance_dir)/(source.name+".cov"),std::ios::binary);
      char magic[8]{}; std::uint64_t width=0,seed=0,samples=0;std::uint32_t basis=0;
      file.read(magic,8);file.read(reinterpret_cast<char*>(&width),8);file.read(reinterpret_cast<char*>(&seed),8);
      file.read(reinterpret_cast<char*>(&basis),4);file.read(reinterpret_cast<char*>(&samples),8);
      const bool transformed=source.encoding==Q4H128TensorEncoding::q4_h128;
      if(!file || std::memcmp(magic,"Q35COV1\0",8) || width!=columns || columns%128 || !samples ||
          basis!=(transformed?1U:0U) || seed!=(transformed?source.sign_seed:0)) {
        error="Invalid covariance metadata: "+source.name;return false;
      }
      covariance.resize((columns/128)*32768);
      file.read(reinterpret_cast<char*>(covariance.data()),covariance.size()*sizeof(float));
      if(!file || file.peek()!=std::char_traits<char>::eof()) {error="Invalid covariance size";return false;}
      for(float v:covariance)if(!std::isfinite(v)){error="Nonfinite covariance";return false;}
      for(std::size_t b=0;b<columns/128;++b)for(int i=0;i<128;++i) {
        if(covariance[b*32768+16384+i*128+i]<=0){error="Invalid covariance factor diagonal";return false;}
      }
    }
    std::atomic<bool> fit_ok{true};
    const std::size_t workers=std::min<std::size_t>(8,rows);
    std::vector<std::thread> fitting;
    for(std::size_t worker=0;worker<workers;++worker)fitting.emplace_back([&,worker] {
      for(std::size_t row=worker;row<rows && fit_ok.load(std::memory_order_relaxed);row+=workers) {
        const bool valid=covariance.empty()
            ? qwen35x::cpu::q4_quantize_offline(tensor.data.data()+row*columns,
                blocks.data()+row*(columns/32),columns/32,recipe,importance.empty()?nullptr:importance.data())
            : qwen35x::cpu::q4_quantize_covariance128(tensor.data.data()+row*columns,
                blocks.data()+row*(columns/32),columns,importance.data(),covariance.data(),
                recipe,covariance_refinement);
        if(!valid)fit_ok.store(false,std::memory_order_relaxed);
      }
    });
    for(auto & worker:fitting)worker.join();
    if(!fit_ok){error="Offline quantization failed: "+source.name;return false;}
    if (!packed) {
      return writer.write_tensor(info.name, blocks.data(), blocks.size() * sizeof(blocks[0]), error);
    }
    if (source.shape[0] % qwen35x::cpu::q4_0_packed_rows != 0 ||
        block_count / 8 > packed_blocks.size() - packed_offset) {
      error = "CPU packing requires aligned source rows: " + source.name;
      return false;
    }
    (qwen35x::q4_h128_encoding_dot4(info.encoding)
      ? qwen35x::cpu::q4_dot4_pack_rows_8 : qwen35x::cpu::q4_0_pack_rows_8)(
      blocks.data(), packed_blocks.data() + packed_offset,
      static_cast<std::size_t>(source.shape[0]),
      static_cast<std::size_t>(source.shape[1]) / qwen35x::cpu::q4_0_values_per_block);
    packed_offset += block_count / 8;
  }
  if (info.encoding == Q4H128TensorEncoding::q8_0) {
    return writer.write_tensor(info.name, q8_blocks.data(), q8_blocks.size()*sizeof(q8_blocks[0]), error);
  }
  if (packed_offset != packed_blocks.size()) {
    error = "CPU packing did not fill the output tensor: " + info.name;
    return false;
  }
  return writer.write_tensor(
    info.name, packed_blocks.data(), packed_blocks.size() * sizeof(packed_blocks[0]), error);
}

} // namespace

int main(int argc, char ** argv) {
  std::string model_dir;
  std::string output_path;
  std::string layout = "cpu-dot4";
  std::string quantizer = "mse16";
  bool q8_gates = false, q8_head = false;
  std::vector<std::string> q8_match;
  std::string head_basis = "identity";
  bool head_g16 = false;
  std::string importance_dir;
  std::string covariance_dir;
  std::string covariance_refinement_name = "none";
  std::string mtp_only;
  for (int index = 1; index < argc; ++index) {
    const std::string argument = argv[index];
    if (argument == "--head-g16") { head_g16 = true;
    } else if (argument == "--q8-gates") { q8_gates = true;
    } else if (argument == "--q8-head") { q8_head = true;
    } else if (argument == "--q8-match" && index + 1 < argc) {
      std::string list = argv[++index];
      std::size_t pos = 0;
      while (pos < list.size()) {
        const auto comma = list.find(',', pos);
        const auto token = list.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        if (!token.empty()) q8_match.push_back(token);
        if (comma == std::string::npos) break;
        pos = comma + 1;
      }
    } else if (argument == "--head-basis" && index + 1 < argc) {
      head_basis = argv[++index];
    } else if (argument == "--hf-model-dir" && index + 1 < argc) {
      model_dir = argv[++index];
    } else if (argument == "--output" && index + 1 < argc) {
      output_path = argv[++index];
    } else if (argument == "--mtp-only" && index + 1 < argc) {
      mtp_only = argv[++index];
      if (mtp_only.empty()) {
        std::cerr << "--mtp-only requires bf16, q8 or h128.\n";
        return 2;
      }
    } else if (argument == "--layout" && index + 1 < argc) {
      layout = argv[++index];
    } else if (argument == "--quantizer" && index + 1 < argc) {
      quantizer = argv[++index];
    } else if (argument == "--covariance-dir" && index + 1 < argc) {
      covariance_dir = argv[++index];
    } else if (argument == "--covariance-refinement" && index + 1 < argc) {
      covariance_refinement_name = argv[++index];
    } else if (argument == "--importance-dir" && index + 1 < argc) {
      importance_dir = argv[++index];
    } else if (argument == "--help") {
      std::cout << "Usage: qwen35_cpu_pack --hf-model-dir <dir> --output <file> [--layout cpu-dot4] [--quantizer mse16|iq4nl|legacy-absmax15] [--importance-dir <Q35CAL1 directory>] [--covariance-dir <Q35COV1 directory>] [--covariance-refinement none|scales|scales-and-codes] [--q8-gates] [--q8-head] [--q8-match <comma-separated substrings>] [--head-basis identity|h128] [--head-g16]\n"
                   "Qwen3.5-4B MTP sidecar: --mtp-only bf16|q8|h128\n"
                   "Default quantizer: mse16; calibration is enabled only with --importance-dir.\n";
      return 0;
    } else {
      std::cerr << "Unknown or incomplete argument: " << argument << '\n';
      return 2;
    }
  }
  if (model_dir.empty() || output_path.empty()) {
    std::cerr << "Both --hf-model-dir and --output are required.\n";
    return 2;
  }
  if (!mtp_only.empty() && ((mtp_only != "bf16" && mtp_only != "q8" && mtp_only != "h128") ||
      q8_gates || q8_head || head_g16 || head_basis != "identity" || !importance_dir.empty() ||
      !covariance_dir.empty() || quantizer != "mse16")) {
    std::cerr << "--mtp-only requires bf16, q8 or h128 and its own uncalibrated recipe.\n";
    return 2;
  }
  if ((head_basis != "identity" && head_basis != "h128") ||
      (head_basis == "h128" && (q8_head || !importance_dir.empty()))) {
    std::cerr << "Head basis must be identity|h128; H128 head requires uncalibrated Q4.\n";
    return 2;
  }
  if (head_g16 && (q8_head || quantizer != "mse16")) {
    std::cerr << "G16 head requires MSE16 Q4.\n";return 2;
  }
  if (layout != "cpu-dot4") {
    std::cerr << "Unknown layout: " << layout << '\n';
    return 2;
  }
  if (quantizer != "legacy-absmax15" && quantizer != "mse16" && quantizer != "iq4nl") {
    std::cerr << "Unknown quantizer: " << quantizer << '\n';
    return 2;
  }
  const bool calibratable = quantizer == "mse16" || quantizer == "iq4nl";
  if (!importance_dir.empty() && (!calibratable ||
      !std::filesystem::exists(std::filesystem::path(importance_dir)/"manifest.json"))) {
    std::cerr << "Importance requires mse16 or iq4nl and a calibration manifest\n";return 2;
  }
  if (!covariance_dir.empty() && (importance_dir.empty() || !calibratable || head_g16 || head_basis!="identity" ||
      !std::filesystem::exists(std::filesystem::path(covariance_dir)/"manifest.json"))) {
    std::cerr<<"Covariance fitting requires calibrated MSE16/IQ4_NL G32 with identity head; Q8 tensors bypass the Q4 fit.\n";return 2;
  }
  using qwen35x::cpu::Q4CovarianceRefinement;
  auto covariance_refinement = Q4CovarianceRefinement::none;
  if (covariance_refinement_name == "scales") {
    covariance_refinement = Q4CovarianceRefinement::scales;
  } else if (covariance_refinement_name == "scales-and-codes") {
    covariance_refinement = Q4CovarianceRefinement::scales_and_codes;
  } else if (covariance_refinement_name != "none") {
    std::cerr << "Unknown covariance refinement: " << covariance_refinement_name << '\n';
    return 2;
  }
  if (covariance_refinement != Q4CovarianceRefinement::none && covariance_dir.empty()) {
    std::cerr << "Covariance refinement requires --covariance-dir.\n";
    return 2;
  }
  const auto recipe = quantizer == "iq4nl" ? qwen35x::cpu::Q4Quantizer::iq4nl
                    : (quantizer == "mse16" ? qwen35x::cpu::Q4Quantizer::mse16
                                            : qwen35x::cpu::Q4Quantizer::legacy_absmax15);
  namespace fs = std::filesystem;
  if (fs::exists(output_path)) {
    std::cerr << "Refusing to overwrite existing output: " << output_path << '\n';
    return 2;
  }

  std::string error;
  const auto profile = qwen35x::ProfileLoader::load_from_hf_directory(model_dir, error);
  if (!profile) {
    std::cerr << "Profile load failed: " << error << '\n';
    return 3;
  }
  const auto architecture = qwen35x::text_architecture(*profile);
  if (architecture == qwen35x::TextArchitecture::unsupported) {
    std::cerr << "Expected the Qwen3.5-0.8B, Qwen3.5-2B or Qwen3.5-4B text architecture.\n";
    return 1;
  }
  qwen35x::Q4H128ArtifactMetadata metadata;
  metadata.num_hidden_layers = static_cast<std::uint32_t>(profile->text.num_hidden_layers);
  metadata.hidden_size = static_cast<std::uint32_t>(profile->text.hidden_size);
  metadata.intermediate_size = static_cast<std::uint32_t>(profile->text.intermediate_size);
  metadata.vocabulary_size = static_cast<std::uint32_t>(profile->text.vocab_size);
  metadata.sign_seed = qwen35x::cpu::q4_h128_default_sign_seed;

  std::vector<Q4H128TensorInfo> tensors;
  if (!mtp_only.empty()) {
    if (architecture != qwen35x::TextArchitecture::qwen35_4b) {
      std::cerr << "--mtp-only requires the Qwen3.5-4B text profile.\n";
      return 2;
    }
    const auto encoding = mtp_only == "bf16" ? Q4H128TensorEncoding::bf16
        : mtp_only == "q8" ? Q4H128TensorEncoding::q8_0 : Q4H128TensorEncoding::q4_h128;
    for (const auto & tensor : qwen35x::qwen35_4b_mtp_tensors) {
      auto shape = std::vector<std::uint64_t>{tensor.rows};
      if (tensor.columns) shape.push_back(tensor.columns);
      tensors.push_back(make_tensor(std::string(tensor.name), std::move(shape),
          tensor.columns ? encoding : Q4H128TensorEncoding::f32, metadata.sign_seed));
    }
  } else if (!append_required_tensors(*profile, metadata.sign_seed, tensors, error)) {
    std::cerr << "Tensor plan failed: " << error << '\n';
    return 3;
  }

  for (auto & tensor : tensors) {
    if (head_basis == "h128" && tensor.name == "model.language_model.embed_tokens.weight")
      tensor = make_tensor(tensor.name, tensor.shape, Q4H128TensorEncoding::q4_h128, metadata.sign_seed);
    const bool gate = tensor.name.ends_with("linear_attn.in_proj_a.weight") ||
                      tensor.name.ends_with("linear_attn.in_proj_b.weight");
    if ((q8_gates && gate) || (q8_head && tensor.name == "model.language_model.embed_tokens.weight")) {
      tensor.encoding = Q4H128TensorEncoding::q8_0;
      tensor.transform_size = 0; tensor.sign_seed = 0; tensor.scale_group = 32;
    }
  }
  auto conversion = plan_conversion(tensors, layout != "canonical", layout == "cpu-dot4",
                                    recipe == qwen35x::cpu::Q4Quantizer::iq4nl);
  if (!q8_match.empty()) {
    for (auto & item : conversion) {
      if (item.output.encoding == Q4H128TensorEncoding::f32 ||
          item.output.encoding == Q4H128TensorEncoding::bf16 ||
          item.output.encoding == Q4H128TensorEncoding::q8_0) {
        continue;
      }
      const bool matched = std::any_of(q8_match.begin(), q8_match.end(), [&](const std::string & pat) {
        return item.output.name.find(pat) != std::string::npos;
      });
      if (matched) {
        item.output.encoding = Q4H128TensorEncoding::q8_0;
        item.output.transform_size = 0;
        item.output.sign_seed = 0;
        item.output.scale_group = 32;
        for (auto & src : item.sources) {
          src.encoding = Q4H128TensorEncoding::q8_0;
          src.transform_size = 0;
          src.sign_seed = 0;
          src.scale_group = 32;
        }
      }
    }
  }
  if (head_g16) {
    auto& head=conversion.front().output;
    head.encoding=head_basis=="h128"?Q4H128TensorEncoding::q4_h128_g16_cpu_dot4:Q4H128TensorEncoding::q4_g16_cpu_dot4;
    head.scale_group=16;
  }
  tensors.clear();
  for (const auto & item : conversion) {
    tensors.push_back(item.output);
  }

  auto has_tensor = [&](const std::string &name) {
    std::string shard, ignored;
    qwen35x::SafetensorTensorInfo info;
    return qwen35x::SafetensorLoader::resolve_tensor_file(model_dir, name, shard, ignored) &&
           qwen35x::SafetensorLoader::load_tensor_info(shard, name, info, ignored);
  };
  const bool text_only_names = !has_tensor("model.language_model.embed_tokens.weight") &&
                                has_tensor("model.embed_tokens.weight");

  const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
  const fs::path partial = output_path + ".partial." + std::to_string(nonce);
  qwen35x::Q4H128ArtifactWriter writer;
  if (!writer.open(partial.string(), metadata, tensors, error)) {
    std::cerr << "Artifact creation failed: " << error << '\n';
    return 4;
  }
  for (std::size_t index = 0; index < tensors.size(); ++index) {
    const auto started = std::chrono::steady_clock::now();
    if (!convert_tensor(model_dir, conversion[index], text_only_names, recipe, importance_dir,
                        covariance_dir, covariance_refinement, writer, error)) {
      writer.close();
      std::error_code ignored;
      fs::remove(partial, ignored);
      std::cerr << "Conversion failed: " << error << '\n';
      return 5;
    }
    const double seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - started).count();
    std::cout << '[' << (index + 1) << '/' << tensors.size() << "] "
              << tensors[index].name << " (" << seconds << " s)\n";
  }
  if (!writer.finalize(error)) {
    writer.close();
    std::error_code ignored;
    fs::remove(partial, ignored);
    std::cerr << "Artifact finalization failed: " << error << '\n';
    return 6;
  }
  std::error_code rename_error;
  fs::rename(partial, output_path, rename_error);
  if (rename_error) {
    std::error_code ignored;
    fs::remove(partial, ignored);
    std::cerr << "Could not publish completed artifact: " << rename_error.message() << '\n';
    return 6;
  }

  qwen35x::Q4H128ArtifactReader verifier;
  if (!verifier.open(output_path, error)) {
    std::cerr << "Completed artifact verification failed: " << error << '\n';
    return 7;
  }
  std::vector<std::uint8_t> verification_buffer;
  for (const Q4H128TensorInfo & tensor : verifier.tensors()) {
    if (!verifier.read_tensor_bytes(tensor.name, verification_buffer, error)) {
      std::cerr << "Completed artifact payload verification failed: " << error << '\n';
      return 7;
    }
  }
  if (!mtp_only.empty()) {
    std::cout << "Wrote and checksum-verified " << verifier.tensors().size()
              << " MTP tensors (" << mtp_only << ") in " << output_path
              << " (" << fs::file_size(output_path) << " bytes).\n";
    return 0;
  }
  std::ofstream sidecar(output_path + ".quantization.json");
  sidecar << "{\n  \"version\": 1,\n  \"quantizer\": \"" << quantizer
          << "\",\n  \"layout\": \"cpu-dot4\",\n  \"sign_seed\": " << metadata.sign_seed
          << ",\n  \"importance\": " << (importance_dir.empty()?"null":"\"Q35CAL1\"")
          << ",\n  \"error_compensation\": " << (covariance_dir.empty()?"null":"\"block128\"")
          << ",\n  \"covariance_refinement\": \"" << covariance_refinement_name
          << "\",\n  \"rounding\": \"stored FP16 scale\"\n}\n";
  sidecar.close();
  std::ofstream mixed_sidecar(output_path + ".precision.json");
  mixed_sidecar << "{\n  \"q8_gates\": " << (q8_gates ? "true" : "false")
                << ",\n  \"q8_head\": " << (q8_head ? "true" : "false")
                << ",\n  \"head_basis\": \"" << head_basis << "\""
                << ",\n  \"head_scale_group\": " << (head_g16 ? 16 : 32)
                << ",\n  \"q8_basis\": \"identity\",\n  \"q8_quantizer\": \"scalar-absmax127-fp16\"\n}\n";
  if (!mixed_sidecar) { std::cerr << "Could not write precision provenance\n"; return 8; }
  if (!importance_dir.empty()) {
    std::error_code copy_error;
    fs::copy_file(fs::path(importance_dir)/"manifest.json", output_path+".calibration.json", copy_error);
    if (copy_error) { std::cerr << "Could not copy calibration provenance\n";return 8; }
  }
  if(!covariance_dir.empty()) {
    std::error_code ec;
    fs::copy_file(fs::path(covariance_dir)/"manifest.json",output_path+".covariance.json",ec);
    if(ec){std::cerr<<"Could not write covariance provenance\n";return 8;}
  }
  if (!sidecar) { std::cerr << "Could not write quantizer sidecar\n"; return 8; }
  std::cout << "Wrote and checksum-verified " << verifier.tensors().size()
            << " tensors in " << output_path << " (" << fs::file_size(output_path)
            << " bytes).\n";
  return 0;
}
