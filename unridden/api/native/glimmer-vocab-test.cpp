#include "gguf.h"
#include "llama.h"

#include <cstdio>
#include <memory>

int main() {
    std::unique_ptr<gguf_context, decltype(&gguf_free)> metadata(gguf_init_empty(), gguf_free);
    gguf_set_val_str(metadata.get(), "general.architecture", "muse-glimmer");
    gguf_set_val_str(metadata.get(), "tokenizer.ggml.model", "gpt2");
    gguf_set_val_str(metadata.get(), "tokenizer.ggml.pre", "inkling2");
    const char * tokens[] = {"<unk>", "<s>", "</s>", "A", "B", "AB"};
    gguf_set_arr_str(metadata.get(), "tokenizer.ggml.tokens", tokens, 6);
    const char * merges[] = {"B A"};
    gguf_set_arr_str(metadata.get(), "tokenizer.ggml.merges", merges, 1);

    auto params = llama_model_default_params();
    params.vocab_only = true;
    params.n_gpu_layers = 0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_init_from_user(metadata.get(), nullptr, nullptr, params), llama_model_free);
    if (!model) {
        std::fputs("Failed to load the Muse Glimmer inkling2 vocabulary\n", stderr);
        return 1;
    }
    const auto * vocab = llama_model_get_vocab(model.get());
    llama_token ids[2];
    if (llama_tokenize(vocab, "AB", 2, ids, 2, false, false) != 1 || ids[0] != 5) {
        std::fputs("Unexpected Muse Glimmer tokenizer result\n", stderr);
        return 1;
    }
    return 0;
}
