#include "qwen35x/cpu/q4_g16.h"
#include "attention_partition.h"
#include "prefill_chunk.h"
#include "sampling_candidates.h"
#include "token_draft.h"
#include "vision_image.h"
#include "../cpu/bf16_avx2.h"
#include "qwen35x/runtime/cpu_engine.h"

#include "qwen35x/cpu/activation.h"

#include "qwen35x/cpu/k_quant.h"
#include "qwen35x/weights/gguf.h"
#include "qwen35x/cpu/q4_0.h"
#include "qwen35x/cpu/q4_dot4.h"
#include "qwen35x/cpu/q4_h128.h"
#include "qwen35x/cpu/q8_0.h"
#include "qwen35x/cpu/executor.h"
#include "qwen35x/cpu/delta_net.h"
#include "qwen35x/cpu/full_attention.h"
#include "qwen35x/cpu/kv_pages.h"
#include "qwen35x/cpu/full_attention_tiled.h"
#include "qwen35x/weights/q4_h128_artifact.h"
#include "qwen35x/weights/qwen35_mtp.h"
#include "qwen35x/weights/safetensors.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <span>
#include <utility>
#include <unordered_set>
#include <unordered_map>

namespace qwen35x {
#include "weights.inl"
#include "layers.inl"
#include "forward.inl"
#include "prefill.inl"
#include "mtp.inl"
#include "cpu_engine.inl"
}
