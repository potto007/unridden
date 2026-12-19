#include "gguf.h"
#include "llama.h"
#include "worker-tokenizer.h"

#include <cstdio>
#include <memory>
#include <stdexcept>

namespace {

using model_ptr = std::unique_ptr<llama_model, decltype(&llama_model_free)>;

model_ptr fixture(const char * extra, const char * marker = "<|message|>") {
    std::unique_ptr<gguf_context, decltype(&gguf_free)> metadata(gguf_init_empty(), gguf_free);
    gguf_set_val_str(metadata.get(), "general.architecture", "muse-glimmer");
    gguf_set_val_str(metadata.get(), "tokenizer.ggml.model", "gpt2");
    gguf_set_val_str(metadata.get(), "tokenizer.ggml.pre", "inkling2");
    const char * tokens[] = {
        "<unk>", "<s>", "</s>", "A", "B", "AB", marker, "\xC4\x8A", extra,
    };
    const int32_t types[] = {
        LLAMA_TOKEN_TYPE_UNKNOWN, LLAMA_TOKEN_TYPE_CONTROL, LLAMA_TOKEN_TYPE_CONTROL,
        LLAMA_TOKEN_TYPE_NORMAL, LLAMA_TOKEN_TYPE_NORMAL, LLAMA_TOKEN_TYPE_NORMAL,
        LLAMA_TOKEN_TYPE_USER_DEFINED, LLAMA_TOKEN_TYPE_NORMAL, LLAMA_TOKEN_TYPE_CONTROL,
    };
    gguf_set_arr_str(metadata.get(), "tokenizer.ggml.tokens", tokens, 9);
    gguf_set_arr_data(metadata.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types, 9);
    const char * merges[] = {"B A"};
    gguf_set_arr_str(metadata.get(), "tokenizer.ggml.merges", merges, 1);

    auto params = llama_model_default_params();
    params.vocab_only = true;
    params.n_gpu_layers = 0;
    model_ptr model(llama_model_init_from_user(metadata.get(), nullptr, nullptr, params), llama_model_free);
    if (!model) throw std::runtime_error("Failed to load the Muse Glimmer inkling2 vocabulary");
    return model;
}

void require(bool pass, const char * detail) {
    if (!pass) throw std::runtime_error(detail);
}

void check() {
    using namespace unridden;
    const auto model = fixture("<|end|>");
    const auto * vocab = llama_model_get_vocab(model.get());
    require(tokenize(vocab, "AB", false) == std::vector<llama_token>{5}, "Whole-token lookup");
    require(tokenize(vocab, std::string(17000, '\n'), false).size() == 17000, "Retry after overflow");
    const std::string prefix = "AB\n";
    const std::vector<std::string> labels{"A", "B"};
    const std::vector<int> ids{3, 4};
    const auto suffix = verified_answer_suffix(vocab, prefix, labels, ids);
    require(suffix == std::vector<llama_token>{6, 5, 7}, "Fixed answer suffix");
    const std::string text = "BA<|message|>" + prefix;
    const auto prompt = tokenize(vocab, text);
    require(matches_answer_suffix(prompt, suffix), "Prepared answer mismatch");
    for (size_t i = 0; i < labels.size(); ++i) {
        require(single_suffix_token(prompt, tokenize(vocab, text + labels[i])) == ids[i],
                "Label ID differs from full extension");
    }
    require(!matches_answer_suffix({6, 5}, suffix), "Short prompt");
    require(!matches_answer_suffix({3, 5, 7}, suffix), "Missing marker");
    require(!matches_answer_suffix(prompt, {}), "Unverified suffix");
    require(verified_answer_suffix(vocab, prefix, labels, {4, 3}).empty(), "Different label IDs");
    require(verified_answer_suffix(vocab, "A", labels, ids).empty(), "Label merges with answer");
    const auto overlap = fixture("AB\nA");
    require(verified_answer_suffix(llama_model_get_vocab(overlap.get()), prefix, labels, ids).empty(),
            "A label can complete a special token");
    const auto other = fixture("<|end|>", "<|other|>");
    require(verified_answer_suffix(llama_model_get_vocab(other.get()), prefix, labels, ids).empty(),
            "A different marker is not a boundary");
}

}

int main() {
    try {
        check();
    } catch (const std::exception & error) {
        std::fprintf(stderr, "Glimmer vocabulary check failed: %s\n", error.what());
        return 1;
    }
    return 0;
}
