// Capture one real Gemma transformer block output from a GGUF model using llama.cpp.
#include "arg.h"
#include "common.h"
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

struct CaptureState {
    int layer = 12;
    std::string prefix = "sae_runs/gguf_layer12/activations";
    std::vector<llama_token> token_ids;
    bool captured = false;
    std::string error;
};

static bool capture_callback(ggml_tensor * tensor, bool ask, void * user_data) {
    auto & state = *static_cast<CaptureState *>(user_data);
    const std::string wanted = "l_out-" + std::to_string(state.layer);
    if (ask) return tensor->name == wanted;
    if (tensor->name != wanted) return true;

    try {
        const int64_t hidden = tensor->ne[0];
        const int64_t tokens = tensor->ne[1];
        if (hidden != 1152) throw std::runtime_error("Expected hidden dimension 1152, received " + std::to_string(hidden));
        if (tokens <= 0) throw std::runtime_error("Target layer tensor contains no token rows.");

        const size_t bytes_count = ggml_nbytes(tensor);
        std::vector<uint8_t> device_copy;
        const uint8_t * data = nullptr;
        if (tensor->buffer && !ggml_backend_buffer_is_host(tensor->buffer)) {
            device_copy.resize(bytes_count);
            ggml_backend_tensor_get(tensor, device_copy.data(), 0, bytes_count);
            data = device_copy.data();
        } else {
            data = static_cast<const uint8_t *>(tensor->data);
        }
        if (!data) throw std::runtime_error("Tensor data pointer is null.");

        std::filesystem::path prefix(state.prefix);
        if (!prefix.parent_path().empty()) std::filesystem::create_directories(prefix.parent_path());
        const std::string raw_path = state.prefix + ".f32";
        const std::string json_path = state.prefix + ".json";
        std::ofstream raw(raw_path, std::ios::binary);
        if (!raw) throw std::runtime_error("Cannot open output file: " + raw_path);

        // GGML stores dimension 0 contiguously: hidden features, then token positions.
        for (int64_t token = 0; token < tokens; ++token) {
            for (int64_t feature = 0; feature < hidden; ++feature) {
                const size_t offset = static_cast<size_t>(token) * tensor->nb[1]
                                    + static_cast<size_t>(feature) * tensor->nb[0];
                float value = 0.0f;
                switch (tensor->type) {
                    case GGML_TYPE_F32:
                        std::memcpy(&value, data + offset, sizeof(float));
                        break;
                    case GGML_TYPE_F16: {
                        ggml_fp16_t half;
                        std::memcpy(&half, data + offset, sizeof(half));
                        value = ggml_fp16_to_fp32(half);
                        break;
                    }
                    case GGML_TYPE_BF16: {
                        ggml_bf16_t half;
                        std::memcpy(&half, data + offset, sizeof(half));
                        value = ggml_bf16_to_fp32(half);
                        break;
                    }
                    default:
                        throw std::runtime_error("Unsupported activation tensor type: " + std::string(ggml_type_name(tensor->type)));
                }
                raw.write(reinterpret_cast<const char *>(&value), sizeof(value));
            }
        }
        raw.close();
        if (!raw) throw std::runtime_error("Failed while writing activation data.");

        std::ofstream meta(json_path);
        if (!meta) throw std::runtime_error("Cannot open metadata file: " + json_path);
        meta << "{\n  \"format\": \"float32-token-major-raw\",\n"
             << "  \"source_runtime\": \"llama.cpp eval callback\",\n"
             << "  \"tensor_name\": \"" << tensor->name << "\",\n"
             << "  \"layer_index_zero_based\": " << state.layer << ",\n"
             << "  \"hidden_size\": " << hidden << ",\n"
             << "  \"token_count\": " << tokens << ",\n"
             << "  \"ggml_tensor_type\": \"" << ggml_type_name(tensor->type) << "\",\n"
             << "  \"quantization_note\": \"Activations are from the supplied GGUF checkpoint; weights may be quantized.\",\n"
             << "  \"token_ids\": [";
        for (size_t i = 0; i < state.token_ids.size(); ++i) {
            if (i) meta << ", ";
            meta << state.token_ids[i];
        }
        meta << "]\n}\n";
        state.captured = true;
        std::cout << "Captured " << tensor->name << ": " << tokens << " tokens x " << hidden << " features -> " << raw_path << "\n";
    } catch (const std::exception & error) {
        state.error = error.what();
        std::cerr << "Activation capture failed: " << state.error << "\n";
        return false;
    }
    return true;
}

int main(int argc, char ** argv) {
    CaptureState capture;
    if (const char * layer = std::getenv("GEMMA_SAE_LAYER")) capture.layer = std::stoi(layer);
    if (const char * prefix = std::getenv("GEMMA_SAE_OUTPUT_PREFIX")) capture.prefix = prefix;

    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) return 1;
    llama_backend_init();
    llama_numa_init(params.numa);
    params.cb_eval = capture_callback;
    params.cb_eval_user_data = &capture;
    params.warmup = false;

    auto initialized = common_init_from_params(params);
    auto * ctx = initialized->context();
    if (!initialized->model() || !ctx) {
        std::cerr << "Failed to initialise llama.cpp model/context.\n";
        llama_backend_free();
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(initialized->model());
    capture.token_ids = common_tokenize(ctx, params.prompt, llama_vocab_get_add_bos(vocab), true);
    if (capture.token_ids.empty()) {
        std::cerr << "Prompt produced no tokens.\n";
        llama_backend_free();
        return 1;
    }
    const int status = llama_decode(ctx, llama_batch_get_one(capture.token_ids.data(), capture.token_ids.size()));
    if (status != 0) {
        std::cerr << "llama_decode failed with status " << status << ".\n";
        llama_backend_free();
        return 1;
    }
    llama_backend_free();
    if (!capture.error.empty()) return 2;
    if (!capture.captured) {
        std::cerr << "Target tensor l_out-" << capture.layer << " was not observed. Check llama.cpp tensor names.\n";
        return 3;
    }
    return 0;
}