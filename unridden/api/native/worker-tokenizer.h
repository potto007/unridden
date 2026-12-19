#pragma once

#include "llama.h"
#include "worker-utils.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace unridden {

inline std::vector<llama_token> tokenize(
        const llama_vocab * vocab, const std::string & text, bool add_special = true) {
    std::vector<llama_token> tokens(std::min<size_t>(text.size() + 2, 16384));
    const auto encode = [&] {
        return llama_tokenize(
            vocab, text.data(), text.size(), tokens.data(), tokens.size(), add_special, true);
    };
    const int written = encode();
    if (written > 0) {
        tokens.resize(static_cast<size_t>(written));
    } else {
        if (written == 0 || written == std::numeric_limits<int32_t>::min()) {
            throw std::runtime_error("Empty or invalid tokenization");
        }
        tokens.resize(static_cast<size_t>(-written));
        if (encode() != -written) throw std::runtime_error("Tokenization size changed");
    }
    return tokens;
}

inline std::vector<llama_token> verified_answer_suffix(
        const llama_vocab * vocab, const std::string & answer_prefix,
        const std::vector<std::string> & labels, const std::vector<int> & ids) {
    if (labels.empty() || labels.size() != ids.size() ||
            llama_vocab_type(vocab) != LLAMA_VOCAB_TYPE_BPE) return {};

    // Appending one uppercase label must never complete a special-token spelling.
    constexpr int markers = LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED;
    for (llama_token i = 0; i < llama_vocab_n_tokens(vocab); ++i) {
        if (!(llama_vocab_get_attr(vocab, i) & (markers | LLAMA_TOKEN_ATTR_UNKNOWN))) continue;
        char piece[256];
        const int n = llama_token_to_piece(vocab, i, piece, sizeof(piece), 0, true);
        if (n <= 0 || (piece[n - 1] >= 'A' && piece[n - 1] <= 'Z')) return {};
    }

    try {
        // Glimmer's BPE tokenizer partitions at this marker before encoding the last fragment.
        const std::string marker = "<|message|>";
        const auto boundary = tokenize(vocab, marker, false);
        if (boundary.size() != 1 || !(llama_vocab_get_attr(vocab, boundary.front()) & markers) ||
                marker != llama_vocab_get_text(vocab, boundary.front())) return {};
        const auto text = marker + answer_prefix;
        const auto suffix = tokenize(vocab, text, false);
        if (suffix.front() != boundary.front()) return {};
        for (size_t i = 0; i < labels.size(); ++i) {
            if (labels[i].size() != 1 || labels[i][0] < 'A' || labels[i][0] > 'Z') return {};
            const auto extended = tokenize(vocab, text + labels[i], false);
            if (single_suffix_token(suffix, extended) != ids[i]) return {};
        }
        return suffix;
    } catch (const std::runtime_error &) {
        return {};
    }
}

inline bool matches_answer_suffix(
        const std::vector<llama_token> & tokens, const std::vector<llama_token> & suffix) {
    return !suffix.empty() && tokens.size() >= suffix.size() &&
        std::equal(suffix.rbegin(), suffix.rend(), tokens.rbegin());
}

}
