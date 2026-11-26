#include "smolvla_runner.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <type_traits>

#include <executorch/runtime/platform/log.h>
#include <gflags/gflags.h>

DEFINE_string(model_path, "", "Path to the SmolVLA multi-method PTE.");
DEFINE_string(
    input_dir,
    "",
    "Directory containing prepared raw input tensors.");
DEFINE_string(
    tokenizer_path,
    "",
    "Path to the SmolVLA Hugging Face tokenizer.json.");
DEFINE_string(instruction_path, "", "Path to a UTF-8 task instruction.");
DEFINE_string(output_path, "", "Path for float32 [1, 50, 32] actions.");
DEFINE_bool(device_noise, false, "Generate initial noise on the device CPU.");
DEFINE_uint64(noise_seed, 1234, "Seed for device CPU noise generation.");
DEFINE_uint64(replan_index, 0, "Index into the one-shot device noise stream.");
DEFINE_bool(fixed_noise, false, "Reuse one device-generated noise tensor.");
DEFINE_int32(listen_port, 0, "Serve persistent requests on this TCP port.");
DEFINE_int32(
    idle_timeout_seconds,
    60,
    "Exit a persistent runner after this many idle seconds.");

namespace example::smolvla {
namespace {

constexpr uint32_t kProtocolMagic = 0x534D564C;
constexpr uint32_t kProtocolVersion = 3;
constexpr uint32_t kRequestType = 1;
constexpr uint32_t kResponseType = 2;
// Request flag: first request of a new episode; starts a fresh noise chain.
constexpr uint32_t kNewEpisodeFlag = 1u << 0;
constexpr size_t kMaxInstructionBytes = 4096;

template <typename T>
bool read_exact(
    const std::string& path,
    size_t expected_elements,
    std::vector<T>& values) {
  static_assert(std::is_trivially_copyable_v<T>);
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file) {
    ET_LOG(Error, "Failed to open input %s", path.c_str());
    return false;
  }
  const auto size = file.tellg();
  const auto expected_bytes = expected_elements * sizeof(T);
  if (size < 0 || static_cast<size_t>(size) != expected_bytes) {
    ET_LOG(
        Error,
        "Input %s has %lld bytes, expected %zu",
        path.c_str(),
        static_cast<long long>(size),
        expected_bytes);
    return false;
  }
  values.resize(expected_elements);
  file.seekg(0);
  file.read(reinterpret_cast<char*>(values.data()), expected_bytes);
  return file.good();
}

bool load_inputs(
    const std::string& directory,
    PreparedInputs& inputs,
    bool load_noise) {
  const auto path = [&directory](const char* filename) {
    return directory + "/" + filename;
  };
  if (!read_exact(
          path("pixel_values.raw"),
          kNumCameras * kImageElements,
          inputs.pixel_values) ||
      !read_exact(path("image_masks.raw"), 2, inputs.image_masks) ||
      !read_exact(path("state.raw"), 32, inputs.state)) {
    return false;
  }
  return !load_noise ||
      read_exact(path("noise.raw"), kActionElements, inputs.noise);
}

bool read_instruction(const std::string& path, std::string& instruction) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    ET_LOG(Error, "Failed to open instruction %s", path.c_str());
    return false;
  }
  instruction.assign(
      std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
  return file.good() || file.eof();
}

bool write_actions(
    const std::string& path,
    const std::array<float, kActionElements>& actions) {
  std::ofstream file(path, std::ios::binary | std::ios::trunc);
  if (!file) {
    ET_LOG(Error, "Failed to open output %s", path.c_str());
    return false;
  }
  file.write(
      reinterpret_cast<const char*>(actions.data()),
      actions.size() * sizeof(float));
  return file.good();
}

bool recv_all(int socket, void* data, size_t size) {
  auto* bytes = static_cast<uint8_t*>(data);
  while (size != 0) {
    const ssize_t received = recv(socket, bytes, size, 0);
    if (received <= 0) {
      return false;
    }
    bytes += received;
    size -= static_cast<size_t>(received);
  }
  return true;
}

bool send_all(int socket, const void* data, size_t size) {
  const auto* bytes = static_cast<const uint8_t*>(data);
  while (size != 0) {
    const ssize_t sent = send(socket, bytes, size, MSG_NOSIGNAL);
    if (sent <= 0) {
      return false;
    }
    bytes += sent;
    size -= static_cast<size_t>(sent);
  }
  return true;
}

bool recv_u32(int socket, uint32_t& value) {
  if (!recv_all(socket, &value, sizeof(value))) {
    return false;
  }
  value = ntohl(value);
  return true;
}

bool send_u32(int socket, uint32_t value) {
  value = htonl(value);
  return send_all(socket, &value, sizeof(value));
}

bool recv_request(
    int socket,
    SmolVLARunner& runner,
    bool device_noise,
    PreparedInputs& inputs,
    std::string& instruction,
    uint32_t& request_id) {
  uint32_t magic;
  uint32_t version;
  uint32_t type;
  uint32_t flags;
  if (!recv_u32(socket, magic) || !recv_u32(socket, version) ||
      !recv_u32(socket, type) || !recv_u32(socket, request_id) ||
      !recv_u32(socket, flags)) {
    return false;
  }
  if (magic != kProtocolMagic || version != kProtocolVersion ||
      type != kRequestType || (flags & ~kNewEpisodeFlag) != 0) {
    ET_LOG(Error, "Invalid persistent SmolVLA request header");
    return false;
  }
  uint32_t instruction_size;
  if (!recv_u32(socket, instruction_size) || instruction_size == 0 ||
      instruction_size > kMaxInstructionBytes) {
    ET_LOG(Error, "Invalid persistent SmolVLA request metadata");
    return false;
  }

  instruction.resize(instruction_size);
  inputs.pixel_values.resize(kNumCameras * kImageElements);
  inputs.image_masks.resize(kNumCameras);
  inputs.state.resize(32);
  if (!recv_all(socket, instruction.data(), instruction.size()) ||
      !recv_all(
          socket,
          inputs.pixel_values.data(),
          inputs.pixel_values.size() * sizeof(float)) ||
      !recv_all(socket, inputs.image_masks.data(), inputs.image_masks.size()) ||
      !recv_all(
          socket, inputs.state.data(), inputs.state.size() * sizeof(float))) {
    return false;
  }
  if (device_noise) {
    if (flags & kNewEpisodeFlag) {
      runner.start_device_noise_episode();
    }
    runner.prepare_device_noise(inputs);
  } else {
    inputs.noise.resize(kActionElements);
    if (!recv_all(
            socket, inputs.noise.data(), inputs.noise.size() * sizeof(float))) {
      return false;
    }
  }
  return true;
}

bool send_response(
    int socket,
    uint32_t request_id,
    executorch::runtime::Error error,
    const ExecutionTiming& timing,
    const std::array<float, kActionElements>& actions) {
  return send_u32(socket, kProtocolMagic) &&
      send_u32(socket, kProtocolVersion) && send_u32(socket, kResponseType) &&
      send_u32(socket, request_id) &&
      send_u32(socket, static_cast<uint32_t>(error)) &&
      send_u32(socket, timing.embedding_us) &&
      send_u32(socket, timing.prefix_us) &&
      send_u32(socket, timing.expert_us) &&
      send_u32(socket, timing.total_us) &&
      (error != executorch::runtime::Error::Ok ||
       send_all(socket, actions.data(), actions.size() * sizeof(float)));
}

int serve_persistent(
    SmolVLARunner& runner,
    int port,
    bool device_noise,
    int idle_timeout_seconds) {
  const int listener = socket(AF_INET, SOCK_STREAM, 0);
  if (listener < 0) {
    ET_LOG(Error, "Failed to create persistent runner socket: %d", errno);
    return 8;
  }
  int reuse_address = 1;
  setsockopt(
      listener,
      SOL_SOCKET,
      SO_REUSEADDR,
      &reuse_address,
      sizeof(reuse_address));
  sockaddr_in address{};
  address.sin_family = AF_INET;
  address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  address.sin_port = htons(static_cast<uint16_t>(port));
  if (bind(listener, reinterpret_cast<sockaddr*>(&address), sizeof(address)) !=
          0 ||
      listen(listener, 1) != 0) {
    ET_LOG(Error, "Failed to listen on persistent runner port %d", port);
    close(listener);
    return 8;
  }
  ET_LOG(Info, "SmolVLA persistent runner listening on 127.0.0.1:%d", port);
  PreparedInputs inputs;
  std::string instruction;
  std::array<float, kActionElements> actions;
  ExecutionTiming timing;
  uint32_t request_id;
  pollfd poll_fd{listener, POLLIN, 0};
  while (true) {
    const int ready = poll(&poll_fd, 1, idle_timeout_seconds * 1000);
    if (ready == 0) {
      ET_LOG(
          Info,
          "SmolVLA persistent runner timed out after %d idle seconds",
          idle_timeout_seconds);
      close(listener);
      return 0;
    }
    if (ready < 0) {
      ET_LOG(Error, "Failed while waiting for persistent runner connection");
      close(listener);
      return 8;
    }
    const int connection = accept(listener, nullptr, nullptr);
    if (connection < 0) {
      ET_LOG(Error, "Failed to accept persistent runner connection");
      close(listener);
      return 8;
    }
    while (recv_request(
        connection, runner, device_noise, inputs, instruction, request_id)) {
      executorch::runtime::Error error =
          runner.prepare_language(instruction, inputs);
      timing = ExecutionTiming{};
      if (error == executorch::runtime::Error::Ok) {
        error = runner.execute(inputs, actions, timing);
      }
      if (!send_response(connection, request_id, error, timing, actions)) {
        break;
      }
    }
    close(connection);
  }
}

} // namespace
} // namespace example::smolvla

int main(int argc, char** argv) {
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  if (FLAGS_model_path.empty() || FLAGS_tokenizer_path.empty()) {
    ET_LOG(Error, "--model_path and --tokenizer_path are required");
    return 2;
  }
  if (FLAGS_listen_port < 0 || FLAGS_listen_port > 65535 ||
      FLAGS_idle_timeout_seconds <= 0) {
    ET_LOG(
        Error,
        "--listen_port must be in [0, 65535] and --idle_timeout_seconds must be positive");
    return 2;
  }
  const bool persistent = FLAGS_listen_port != 0;
  if (!persistent &&
      (FLAGS_instruction_path.empty() || FLAGS_input_dir.empty() ||
       FLAGS_output_path.empty())) {
    ET_LOG(
        Error,
        "--instruction_path, --input_dir, and --output_path are required outside persistent mode");
    return 2;
  }

  example::smolvla::SmolVLARunner runner(
      FLAGS_model_path, FLAGS_tokenizer_path);
  if (persistent) {
    if (FLAGS_device_noise) {
      runner.configure_device_noise(FLAGS_noise_seed, FLAGS_fixed_noise);
    }
    const auto status = runner.load();
    if (status != executorch::runtime::Error::Ok) {
      ET_LOG(Error, "SmolVLA load failed: 0x%x", static_cast<unsigned>(status));
      return 5;
    }
    return example::smolvla::serve_persistent(
        runner,
        FLAGS_listen_port,
        FLAGS_device_noise,
        FLAGS_idle_timeout_seconds);
  }

  example::smolvla::PreparedInputs inputs;
  if (!example::smolvla::load_inputs(
          FLAGS_input_dir, inputs, !FLAGS_device_noise)) {
    return 3;
  }
  std::string instruction;
  if (!example::smolvla::read_instruction(
          FLAGS_instruction_path, instruction)) {
    return 4;
  }
  auto status = runner.prepare_language(instruction, inputs);
  if (FLAGS_device_noise) {
    runner.prepare_noise(FLAGS_noise_seed, FLAGS_replan_index, inputs);
  }
  if (status != executorch::runtime::Error::Ok) {
    ET_LOG(
        Error,
        "SmolVLA input preparation failed: 0x%x",
        static_cast<unsigned>(status));
    return 5;
  }
  std::array<float, example::smolvla::kActionElements> actions;
  example::smolvla::ExecutionTiming timing;
  status = runner.execute(inputs, actions, timing);
  if (status != executorch::runtime::Error::Ok) {
    ET_LOG(
        Error, "SmolVLA execution failed: 0x%x", static_cast<unsigned>(status));
    return 6;
  }
  ET_LOG(
      Info,
      "SmolVLA timing us: embedding=%u prefix=%u expert=%u total=%u",
      timing.embedding_us,
      timing.prefix_us,
      timing.expert_us,
      timing.total_us);
  if (!example::smolvla::write_actions(FLAGS_output_path, actions)) {
    return 7;
  }
  ET_LOG(Info, "Wrote actions to %s", FLAGS_output_path.c_str());
  return 0;
}
