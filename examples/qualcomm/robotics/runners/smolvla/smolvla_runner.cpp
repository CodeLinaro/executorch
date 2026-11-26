#include "smolvla_runner.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <unordered_set>

#include <executorch/extension/llm/runner/llm_runner_helper.h>
#include <executorch/extension/tensor/tensor.h>
#include <executorch/runtime/platform/log.h>

namespace example::smolvla {
namespace {

using executorch::aten::ScalarType;
using executorch::extension::from_blob;
using executorch::runtime::Error;
using executorch::runtime::EValue;

constexpr char kEmbeddingMethod[] = "embedding_model";
constexpr char kPrefixMethod[] = "prefix_model";
constexpr char kExpertMethod[] = "action_expert";

bool is_float_tensor(
    const EValue& value,
    std::initializer_list<executorch::aten::SizesType> shape) {
  if (!value.isTensor()) {
    return false;
  }
  const auto tensor = value.toTensor();
  if (tensor.scalar_type() != ScalarType::Float ||
      tensor.dim() != shape.size()) {
    return false;
  }
  size_t index = 0;
  for (const auto size : shape) {
    if (tensor.size(index++) != size) {
      return false;
    }
  }
  return true;
}

uint64_t splitmix64(uint64_t value) {
  value += 0x9E3779B97F4A7C15ULL;
  value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ULL;
  value = (value ^ (value >> 27)) * 0x94D049BB133111EBULL;
  return value ^ (value >> 31);
}

using Clock = std::chrono::steady_clock;

uint32_t elapsed_us(Clock::time_point start, Clock::time_point end) {
  return static_cast<uint32_t>(
      std::chrono::duration_cast<std::chrono::microseconds>(end - start)
          .count());
}

} // namespace

SmolVLARunner::SmolVLARunner(std::string model_path, std::string tokenizer_path)
    : model_path_(std::move(model_path)),
      tokenizer_path_(std::move(tokenizer_path)) {
  for (auto& cache : prefix_keys_) {
    cache.resize(kPrefixKeyElements);
  }
  for (auto& cache : prefix_values_) {
    cache.resize(kPrefixValueElements);
  }
}

Error SmolVLARunner::load() {
  if (module_ && tokenizer_) {
    return Error::Ok;
  }

  std::unique_ptr<executorch::extension::Module> module;
  if (!module_) {
    module = std::make_unique<executorch::extension::Module>(
        model_path_,
        executorch::extension::Module::LoadMode::MmapUseMlockIgnoreErrors);
    ET_CHECK_OK_OR_RETURN_ERROR(module->load());

    auto names_result = module->method_names();
    if (!names_result.ok()) {
      return names_result.error();
    }
    const auto& names = names_result.get();
    for (const char* name : {kEmbeddingMethod, kPrefixMethod, kExpertMethod}) {
      if (names.count(name) == 0) {
        ET_LOG(Error, "Required SmolVLA method %s is missing", name);
        return Error::NotFound;
      }
      ET_CHECK_OK_OR_RETURN_ERROR(module->load_method(name));
    }
  }

  auto tokenizer = executorch::extension::llm::load_tokenizer(tokenizer_path_);
  if (!tokenizer) {
    ET_LOG(Error, "Failed to load tokenizer %s", tokenizer_path_.c_str());
    return Error::Internal;
  }

  if (module) {
    module_ = std::move(module);
  }
  tokenizer_ = std::move(tokenizer);
  return Error::Ok;
}

Error SmolVLARunner::prepare_language(
    const std::string& instruction,
    PreparedInputs& inputs) {
  ET_CHECK_OK_OR_RETURN_ERROR(load());
  if (instruction.empty()) {
    ET_LOG(Error, "SmolVLA instruction must not be empty");
    return Error::InvalidArgument;
  }
  if (inputs.image_masks.size() != kNumCameras) {
    ET_LOG(Error, "SmolVLA image mask must contain %zu values", kNumCameras);
    return Error::InvalidArgument;
  }

  if (instruction != cached_instruction_) {
    std::string prompt = instruction;
    if (prompt.back() != '\n') {
      prompt.push_back('\n');
    }
    auto encode_result = tokenizer_->encode(prompt, 0, 0);
    if (!encode_result.ok()) {
      ET_LOG(Error, "Failed to tokenize SmolVLA instruction");
      return Error::InvalidArgument;
    }
    const auto& tokens = encode_result.get();
    if (tokens.empty()) {
      ET_LOG(Error, "SmolVLA tokenizer returned no tokens");
      return Error::InvalidArgument;
    }

    const size_t token_count = std::min(tokens.size(), kLanguageTokens);
    const size_t source_offset = tokens.size() - token_count;
    cached_language_token_ids_.assign(kLanguageTokens, 2);
    cached_language_mask_.assign(kLanguageTokens, 0);
    for (size_t index = 0; index < token_count; ++index) {
      const uint64_t token = tokens[source_offset + index];
      if (token > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        ET_LOG(Error, "SmolVLA token ID exceeds int32 range");
        return Error::InvalidArgument;
      }
      cached_language_token_ids_[index] = static_cast<int32_t>(token);
      cached_language_mask_[index] = 1;
    }
    cached_instruction_ = instruction;
  }
  inputs.language_token_ids = cached_language_token_ids_;
  inputs.language_mask = cached_language_mask_;

  std::array<uint8_t, kPrefixLength> prefix_mask{};
  for (size_t camera = 0; camera < kNumCameras; ++camera) {
    const uint8_t enabled = inputs.image_masks[camera] != 0;
    std::fill_n(
        prefix_mask.begin() + camera * kImageTokensPerCamera,
        kImageTokensPerCamera,
        enabled);
  }
  std::copy(
      inputs.language_mask.begin(),
      inputs.language_mask.end(),
      prefix_mask.begin() + kNumCameras * kImageTokensPerCamera);
  prefix_mask.back() = 1;

  // Mirrors SmolVLAPrefixModel.attention_inputs: the state token sees every
  // valid prefix token, while image and language tokens cannot see the state.
  constexpr size_t kStateToken = kPrefixLength - 1;
  inputs.prefix_attention_mask.resize(kPrefixLength * kPrefixLength);
  inputs.prefix_position_ids.resize(kPrefixLength);
  int32_t position = -1;
  for (size_t query = 0; query < kPrefixLength; ++query) {
    position += prefix_mask[query];
    inputs.prefix_position_ids[query] = position;
    for (size_t key = 0; key < kPrefixLength; ++key) {
      const bool visible = prefix_mask[query] && prefix_mask[key] &&
          (key != kStateToken || query == kStateToken);
      inputs.prefix_attention_mask[query * kPrefixLength + key] =
          visible ? 0.0f : kPrefixPaddingMaskValue;
    }
  }

  inputs.self_attention_mask.resize(
      kActionHorizon * (kPrefixLength + kActionHorizon));
  inputs.cross_attention_mask.resize(kActionHorizon * kPrefixLength);
  inputs.self_position_ids.resize(kActionHorizon);
  const int64_t prefix_tokens =
      std::count(prefix_mask.begin(), prefix_mask.end(), uint8_t{1});
  for (size_t action = 0; action < kActionHorizon; ++action) {
    std::copy(
        prefix_mask.begin(),
        prefix_mask.end(),
        inputs.cross_attention_mask.begin() + action * kPrefixLength);
    auto self_row = inputs.self_attention_mask.begin() +
        action * (kPrefixLength + kActionHorizon);
    std::copy(prefix_mask.begin(), prefix_mask.end(), self_row);
    std::fill_n(self_row + kPrefixLength, kActionHorizon, 0);
    std::fill_n(self_row + kPrefixLength, action + 1, 1);
    inputs.self_position_ids[action] = prefix_tokens + action;
  }
  return Error::Ok;
}
void SmolVLARunner::prepare_noise(
    uint64_t seed,
    uint64_t replan_index,
    PreparedInputs& inputs) const {
  if (replan_index > std::numeric_limits<uint64_t>::max() / kActionElements) {
    ET_CHECK_MSG(false, "SmolVLA replan index overflows noise stream");
  }
  ET_LOG(
      Info,
      "SmolVLA noise seed=%llu replan_index=%llu skip_samples=%llu",
      static_cast<unsigned long long>(seed),
      static_cast<unsigned long long>(replan_index),
      static_cast<unsigned long long>(replan_index * kActionElements));
  std::mt19937_64 generator(seed);
  std::normal_distribution<float> distribution(0.0f, 1.0f);
  for (uint64_t index = 0; index < replan_index * kActionElements; ++index) {
    distribution(generator);
  }
  inputs.noise.resize(kActionElements);
  for (float& value : inputs.noise) {
    value = distribution(generator);
  }
}
void SmolVLARunner::configure_device_noise(uint64_t seed, bool fixed_noise) {
  noise_base_seed_ = seed;
  noise_episode_index_ = 0;
  noise_episode_started_ = false;
  device_noise_fixed_ = fixed_noise;
  has_fixed_noise_ = false;
}

void SmolVLARunner::start_device_noise_episode() {
  const uint64_t episode_seed =
      splitmix64(noise_base_seed_ ^ splitmix64(noise_episode_index_));
  ET_LOG(
      Info,
      "SmolVLA noise episode=%llu seed=%llu",
      static_cast<unsigned long long>(noise_episode_index_),
      static_cast<unsigned long long>(episode_seed));
  noise_generator_.seed(episode_seed);
  noise_distribution_.reset();
  has_fixed_noise_ = false;
  noise_episode_started_ = true;
  ++noise_episode_index_;
}

void SmolVLARunner::prepare_device_noise(PreparedInputs& inputs) {
  if (!noise_episode_started_) {
    start_device_noise_episode();
  }
  inputs.noise.resize(kActionElements);
  if (device_noise_fixed_ && has_fixed_noise_) {
    std::copy(fixed_noise_.begin(), fixed_noise_.end(), inputs.noise.begin());
    return;
  }
  for (float& value : inputs.noise) {
    value = noise_distribution_(noise_generator_);
  }
  if (device_noise_fixed_) {
    std::copy(inputs.noise.begin(), inputs.noise.end(), fixed_noise_.begin());
    has_fixed_noise_ = true;
  }
}

executorch::runtime::Result<executorch::aten::Tensor>
SmolVLARunner::execute_embedding(const PreparedInputs& inputs) {
  auto pixels = from_blob(
      const_cast<float*>(inputs.pixel_values.data()),
      {1, 2, 3, 512, 512},
      ScalarType::Float);
  auto token_ids = from_blob(
      const_cast<int32_t*>(inputs.language_token_ids.data()),
      {1, 48},
      ScalarType::Int);
  auto state = from_blob(
      const_cast<float*>(inputs.state.data()), {1, 32}, ScalarType::Float);

  std::vector<EValue> method_inputs{*pixels, *token_ids, *state};
  auto result = module_->execute(kEmbeddingMethod, method_inputs);
  if (!result.ok()) {
    return result.error();
  }
  if (result->size() != 1 || !is_float_tensor((*result)[0], {1, 177, 960})) {
    ET_LOG(Error, "embedding_model returned an invalid output contract");
    return Error::InvalidProgram;
  }
  return (*result)[0].toTensor();
}

Error SmolVLARunner::execute_prefix(
    const executorch::aten::Tensor& prefix_embeddings,
    const PreparedInputs& inputs) {
  auto attention_mask = from_blob(
      const_cast<float*>(inputs.prefix_attention_mask.data()),
      {1, 177, 177},
      ScalarType::Float);
  auto position_ids = from_blob(
      const_cast<int32_t*>(inputs.prefix_position_ids.data()),
      {1, 177},
      ScalarType::Int);

  std::vector<EValue> method_inputs{
      prefix_embeddings, *attention_mask, *position_ids};
  auto result = module_->execute(kPrefixMethod, method_inputs);
  if (!result.ok()) {
    return result.error();
  }
  if (result->size() != 2 * kPrefixLayers) {
    ET_LOG(
        Error,
        "prefix_model returned %zu outputs, expected %zu",
        result->size(),
        2 * kPrefixLayers);
    return Error::InvalidProgram;
  }

  for (size_t layer = 0; layer < kPrefixLayers; ++layer) {
    if (!is_float_tensor((*result)[layer], {1, 5, 64, 177}) ||
        !is_float_tensor((*result)[kPrefixLayers + layer], {1, 5, 177, 64})) {
      ET_LOG(Error, "prefix_model output contract failed at layer %zu", layer);
      return Error::InvalidProgram;
    }
    const auto key = (*result)[layer].toTensor();
    const auto value = (*result)[kPrefixLayers + layer].toTensor();
    std::memcpy(
        prefix_keys_[layer].data(),
        key.const_data_ptr<float>(),
        kPrefixKeyElements * sizeof(float));
    std::memcpy(
        prefix_values_[layer].data(),
        value.const_data_ptr<float>(),
        kPrefixValueElements * sizeof(float));
  }
  return Error::Ok;
}

Error SmolVLARunner::execute_expert(
    const PreparedInputs& inputs,
    float timestep_value) {
  auto actions = from_blob(actions_.data(), {1, 50, 32}, ScalarType::Float);
  auto timestep = from_blob(&timestep_value, {1}, ScalarType::Float);
  auto self_mask = from_blob(
      const_cast<uint8_t*>(inputs.self_attention_mask.data()),
      {1, 50, 227},
      ScalarType::Bool);
  auto cross_mask = from_blob(
      const_cast<uint8_t*>(inputs.cross_attention_mask.data()),
      {1, 50, 177},
      ScalarType::Bool);
  auto position_ids = from_blob(
      const_cast<int64_t*>(inputs.self_position_ids.data()),
      {1, 50},
      ScalarType::Long);

  std::vector<EValue> method_inputs;
  method_inputs.reserve(5 + 2 * kPrefixLayers);
  method_inputs.emplace_back(*actions);
  method_inputs.emplace_back(*timestep);
  method_inputs.emplace_back(*self_mask);
  method_inputs.emplace_back(*cross_mask);
  method_inputs.emplace_back(*position_ids);

  std::vector<executorch::extension::TensorPtr> cache_tensors;
  cache_tensors.reserve(2 * kPrefixLayers);
  for (size_t layer = 0; layer < kPrefixLayers; ++layer) {
    cache_tensors.emplace_back(from_blob(
        prefix_keys_[layer].data(), {1, 5, 64, 177}, ScalarType::Float));
    method_inputs.emplace_back(*cache_tensors.back());
  }
  for (size_t layer = 0; layer < kPrefixLayers; ++layer) {
    cache_tensors.emplace_back(from_blob(
        prefix_values_[layer].data(), {1, 5, 177, 64}, ScalarType::Float));
    method_inputs.emplace_back(*cache_tensors.back());
  }

  auto result = module_->execute(kExpertMethod, method_inputs);
  if (!result.ok()) {
    return result.error();
  }
  if (result->size() != 1 || !is_float_tensor((*result)[0], {1, 50, 32})) {
    ET_LOG(Error, "action_expert returned an invalid output contract");
    return Error::InvalidProgram;
  }
  const auto output = (*result)[0].toTensor();
  std::memcpy(
      velocity_.data(),
      output.const_data_ptr<float>(),
      kActionElements * sizeof(float));
  return Error::Ok;
}

Error SmolVLARunner::execute(
    const PreparedInputs& inputs,
    std::array<float, kActionElements>& actions,
    ExecutionTiming& timing) {
  ET_CHECK_OK_OR_RETURN_ERROR(load());

  const auto started = Clock::now();
  auto prefix_embeddings = execute_embedding(inputs);
  if (!prefix_embeddings.ok()) {
    return prefix_embeddings.error();
  }
  const auto embedded = Clock::now();
  ET_CHECK_OK_OR_RETURN_ERROR(execute_prefix(*prefix_embeddings, inputs));
  const auto prefixed = Clock::now();

  std::copy(inputs.noise.begin(), inputs.noise.end(), actions_.begin());
  for (size_t step = 0; step < kDenoiseSteps; ++step) {
    const float timestep =
        1.0f - static_cast<float>(step) / static_cast<float>(kDenoiseSteps);
    ET_CHECK_OK_OR_RETURN_ERROR(execute_expert(inputs, timestep));
    for (size_t i = 0; i < kActionElements; ++i) {
      actions_[i] =
          actions_[i] - velocity_[i] / static_cast<float>(kDenoiseSteps);
      if (!std::isfinite(actions_[i])) {
        ET_LOG(
            Error, "Non-finite action at denoise step %zu, index %zu", step, i);
        return Error::Internal;
      }
    }
  }
  const auto finished = Clock::now();
  actions = actions_;
  timing.embedding_us = elapsed_us(started, embedded);
  timing.prefix_us = elapsed_us(embedded, prefixed);
  timing.expert_us = elapsed_us(prefixed, finished);
  timing.total_us = elapsed_us(started, finished);
  return Error::Ok;
}

} // namespace example::smolvla
