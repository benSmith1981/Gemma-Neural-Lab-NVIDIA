// Causal residual-stream intervention for Gemma GGUF using llama.cpp eval callbacks.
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
#include <stdexcept>
#include <string>
#include <vector>

struct Intervention {
    int layer = 12;
    int dimension = 1038;
    float scale = 0.0f;
    std::string logits_path;
    int token_position = -1; // -1 means every token position; otherwise a zero-based position.\n    int hits = 0;
    std::string error;
};

static bool intervene_callback(ggml_tensor * t, bool ask, void * user_data) {
    auto & s = *static_cast<Intervention *>(user_data);
    const std::string wanted = "l_out-" + std::to_string(s.layer);
    if (ask) return t->name == wanted;
    if (t->name != wanted) return true;
    try {
        if (t->ne[0] != 1152) throw std::runtime_error("Expected hidden size 1152; got " + std::to_string(t->ne[0]));
        if (s.dimension < 0 || s.dimension >= t->ne[0]) throw std::runtime_error("Intervention dimension is out of range.");
        if (t->ne[1] <= 0) throw std::runtime_error("Target tensor has no token positions.");
        const size_t type_size = ggml_type_size(t->type);
        if (t->nb[0] != type_size || t->nb[1] != t->nb[0] * (size_t)t->ne[0] || ggml_nbytes(t) != t->nb[1] * (size_t)t->ne[1])
            throw std::runtime_error("Unexpected tensor strides; refusing unsafe in-place edit.");
        if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_BF16)
            throw std::runtime_error("Unsupported activation type: " + std::string(ggml_type_name(t->type)));
        std::vector<uint8_t> bytes(ggml_nbytes(t));
        ggml_backend_tensor_get(t, bytes.data(), 0, bytes.size());
        if (s.token_position >= t->ne[1]) throw std::runtime_error("Selected token position is outside the captured sequence.");\n        const int64_t begin = s.token_position == -1 ? 0 : (s.token_position == -2 ? t->ne[1] - 1 : s.token_position);\n        const int64_t end = s.token_position == -1 ? t->ne[1] : begin + 1;\n        for (int64_t token = begin; token < end; ++token) {
            const size_t off = (size_t)token * t->nb[1] + (size_t)s.dimension * t->nb[0];
            if (t->type == GGML_TYPE_F32) {
                float v; std::memcpy(&v, bytes.data() + off, sizeof(v)); v *= s.scale;
                std::memcpy(bytes.data() + off, &v, sizeof(v));
            } else if (t->type == GGML_TYPE_F16) {
                ggml_fp16_t v; std::memcpy(&v, bytes.data() + off, sizeof(v));
                v = ggml_fp32_to_fp16(ggml_fp16_to_fp32(v) * s.scale);
                std::memcpy(bytes.data() + off, &v, sizeof(v));
            } else {
                ggml_bf16_t v; std::memcpy(&v, bytes.data() + off, sizeof(v));
                v = ggml_fp32_to_bf16(ggml_bf16_to_fp32(v) * s.scale);
                std::memcpy(bytes.data() + off, &v, sizeof(v));
            }
        }
        ggml_backend_tensor_set(t, bytes.data(), 0, bytes.size());
        ++s.hits;
        std::cout << "Intervened on " << t->name << ", dimension " << s.dimension
                  << ", scale " << s.scale << ", token positions " << t->ne[1] << "\n";
    } catch (const std::exception & e) { s.error = e.what(); std::cerr << "Intervention failed: " << s.error << "\n"; return false; }
    return true;
}

int main(int argc, char ** argv) {
    Intervention s;
    if (const char * v = std::getenv("GEMMA_INT_LAYER")) s.layer = std::stoi(v);
    if (const char * v = std::getenv("GEMMA_INT_DIM")) s.dimension = std::stoi(v);
    if (const char * v = std::getenv("GEMMA_INT_SCALE")) s.scale = std::stof(v);\n    if (const char * v = std::getenv("GEMMA_INT_TOKEN")) s.token_position = std::stoi(v);
    if (const char * v = std::getenv("GEMMA_INT_LOGITS")) s.logits_path = v;
    if (s.logits_path.empty()) { std::cerr << "Set GEMMA_INT_LOGITS to an output CSV path.\n"; return 2; }
    common_params params; common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) return 1;
    llama_backend_init(); llama_numa_init(params.numa);
    params.cb_eval = intervene_callback; params.cb_eval_user_data = &s; params.warmup = false;
    auto initialized = common_init_from_params(params);
    auto * ctx = initialized->context();
    if (!initialized->model() || !ctx) { std::cerr << "Model/context initialisation failed.\n"; llama_backend_free(); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(initialized->model());
    auto tokens = common_tokenize(ctx, params.prompt, llama_vocab_get_add_bos(vocab), true);
    if (tokens.empty()) { std::cerr << "Prompt produced no tokens.\n"; llama_backend_free(); return 1; }
    if (s.token_position >= 0 && s.token_position >= (int)tokens.size()) { std::cerr << "Selected token position exceeds prompt token count " << tokens.size() << ".\\n"; llama_backend_free(); return 6; }\n    const int status = llama_decode(ctx, llama_batch_get_one(tokens.data(), tokens.size()));
    if (status != 0) { std::cerr << "llama_decode failed: " << status << "\n"; llama_backend_free(); return 1; }
    if (!s.error.empty() || s.hits != 1) { std::cerr << "Expected exactly one intervention; observed " << s.hits << ". " << s.error << "\n"; llama_backend_free(); return 3; }
    const float * logits = llama_get_logits(ctx);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    if (!logits || n_vocab <= 0) { std::cerr << "Could not read output logits.\n"; llama_backend_free(); return 4; }
    std::filesystem::path out(s.logits_path); if (!out.parent_path().empty()) std::filesystem::create_directories(out.parent_path());
    std::ofstream csv(s.logits_path); if (!csv) { std::cerr << "Cannot write " << s.logits_path << "\n"; llama_backend_free(); return 5; }
    csv << "token_id,logit\n";
    for (int i = 0; i < n_vocab; ++i) csv << i << "," << logits[i] << "\n";
    csv.close();
    std::cout << "Wrote " << n_vocab << " logits to " << s.logits_path << "\n";
    llama_backend_free(); return 0;
}