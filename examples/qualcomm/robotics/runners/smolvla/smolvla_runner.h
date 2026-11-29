#pragma once

#include <pytorch/tokenizers/tokenizer.h>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <executorch/extension/module/module.h>
#include <executorch/runtime/core/error.h>
#include <executorch/runtime/core/result.h>

namespace example::smolvla {

constexpr size_t kNumCameras = 2;
constexpr size_t kImageElements = 3 * 512 * 512;
constexpr size_t kImageTokensPerCamera = 64;
constexpr size_t kLanguageTokens = 48;
constexpr size_t kPrefixLength = 177;
constexpr float kPrefixPaddingMaskValue = -255.0f;
constexpr size_t kActionHorizon = 50;
constexpr size_t kActionElements = 50 * 32;
constexpr size_t kPrefixLayers = 16;
constexpr size_t kPrefixKeyElements = 5 * 64 * 177;
constexpr size_t kPrefixValueElements = 5 * 177 * 64;
constexpr size_t kDenoiseSteps = 10;

struct PreparedInputs {
  std::vector<float> pixel_values;
  std::vector<uint8_t> image_masks;
  std::vector<int32_t> language_token_ids;
  std::vector<uint8_t> language_mask;
  std::vector<float> state;
  std::vector<float> noise;
  std::vector<uint8_t> self_attention_mask;
  std::vector<uint8_t> cross_attention_mask;
  std::vector<int64_t> self_position_ids;
  std::vector<float> prefix_attention_mask;
  std::vector<int32_t> prefix_position_ids;
};

// Device compute time of one action-chunk request, in microseconds.
struct ExecutionTiming {
  uint32_t embedding_us = 0;
  uint32_t prefix_us = 0;
  uint32_t expert_us = 0; // All denoise steps.
  uint32_t total_us = 0;
};

class SmolVLARunner final {
 public:
  SmolVLARunner(std::string model_path, std::string tokenizer_path);

  executorch::runtime::Error load();
  executorch::runtime::Error prepare_language(
      const std::string& instruction,
      PreparedInputs& inputs);
  void prepare_noise(
      uint64_t seed,
      uint64_t replan_index,
      PreparedInputs& inputs) const;
  void configure_device_noise(uint64_t seed, bool fixed_noise);
  // Starts the next episode's noise chain; seeded from the base seed and an
  // episode index the runner increments itself.
  void start_device_noise_episode();
  void prepare_device_noise(PreparedInputs& inputs);
  executorch::runtime::Error execute(
      const PreparedInputs& inputs,
      std::array<float, kActionElements>& actions,
      ExecutionTiming& timing);

 private:
  executorch::runtime::Result<executorch::aten::Tensor> execute_embedding(
      const PreparedInputs& inputs);
  executorch::runtime::Error execute_prefix(
      const executorch::aten::Tensor& prefix_embeddings,
      const PreparedInputs& inputs);
  executorch::runtime::Error execute_expert(
      const PreparedInputs& inputs,
      int64_t step_index);

  std::string model_path_;
  std::string tokenizer_path_;
  std::unique_ptr<executorch::extension::Module> module_;
  std::unique_ptr<tokenizers::Tokenizer> tokenizer_;
  std::array<float, kActionElements> actions_{};
  std::array<float, kActionElements> velocity_{};
  std::array<std::vector<float>, kPrefixLayers> prefix_keys_;
  std::array<std::vector<float>, kPrefixLayers> prefix_values_;
  std::string cached_instruction_;
  std::vector<int32_t> cached_language_token_ids_;
  std::vector<uint8_t> cached_language_mask_;
  std::mt19937_64 noise_generator_;
  std::normal_distribution<float> noise_distribution_{0.0f, 1.0f};
  std::array<float, kActionElements> fixed_noise_{};
  uint64_t noise_base_seed_ = 0;
  uint64_t noise_episode_index_ = 0;
  bool noise_episode_started_ = false;
  bool device_noise_fixed_ = false;
  bool has_fixed_noise_ = false;
};

} // namespace example::smolvla
