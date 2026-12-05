/*
Written by Dhruv Kulkarni, 6122APT, last modified on Nov 10
*/
#pragma once

#include "inference_engine.hpp"

#include "llama.h"

#include <cstdint>
#include <mutex>
#include <string>

namespace sutra {

class LlamaEngine final : public InferenceEngine {
public:
    // context_size is the token budget of EACH sequence (prompt + output).
    // max_parallel > 1 enables multi-sequence batching: up to that many
    // requests share every decode call, each with its own KV-cache sequence,
    // sampler and output. The KV cache is sized context_size * max_parallel.
    explicit LlamaEngine(
        int gpu_layers = 99,
        std::uint32_t context_size = 4096,
        std::uint32_t max_parallel = 1
    );

    ~LlamaEngine() override;

    LlamaEngine(const LlamaEngine&) = delete;
    LlamaEngine& operator=(const LlamaEngine&) = delete;

    bool loadModel(const std::string& model_path) override;

    InferenceResponse generatesingle(
        const InferenceRequest& request
    ) override;

    // max_parallel == 1: the sequential baseline (one request at a time).
    // max_parallel  > 1: requests decode together; results keep input order.
    ResponseBatch generatefullBatch(
        const RequestBatch& requests
    ) override;

    std::size_t maxParallelSequences() const override {
        return max_parallel_;
    }

    void generateContinuous(
        const RequestSource& next,
        const ResponseCallback& done
    ) override;

private:
    static void setBatchTokens(
        llama_batch_ext* batch,
        const llama_token* tokens,
        std::int32_t token_count,
        llama_pos starting_position
    );
    std::string formatPrompt(
    const std::string& prompt
) const;

    std::string tokenToText(llama_token token) const;

    void releaseResources();

    struct Slot;
    void runBatched(
        const RequestSource& next,
        const ResponseCallback& done
    );

    int gpu_layers_;
    std::uint32_t context_size_;
    std::uint32_t max_parallel_;

    llama_model* model_{nullptr};
    llama_context* context_{nullptr};
    const llama_vocab* vocabulary_{nullptr};

    bool backend_initialized_{false};
    std::mutex inference_mutex_;
};

}  // namespace sutra