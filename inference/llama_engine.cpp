/*
Written by Dhruv Kulkarni, 6122APT, last modified on Nov 10
*/
#include "llama_engine.hpp"

#include <algorithm>
#include <chrono>
#include <exception>
#include <map>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace sutra {

LlamaEngine::LlamaEngine(
    int gpu_layers,
    std::uint32_t context_size,
    std::uint32_t max_parallel
)
    : gpu_layers_(gpu_layers),
      context_size_(context_size),
      max_parallel_(max_parallel) {
    if (max_parallel_ == 0 || max_parallel_ > 256) {
        throw std::invalid_argument(
            "max_parallel must be between 1 and 256."
        );
    }
}

LlamaEngine::~LlamaEngine() {
    releaseResources();
}

void LlamaEngine::releaseResources() {
    if (context_ != nullptr) {
        llama_free(context_);
        context_ = nullptr;
    }

    if (model_ != nullptr) {
        llama_model_free(model_);
        model_ = nullptr;
    }

    vocabulary_ = nullptr;

    if (backend_initialized_) {
        llama_backend_free();
        backend_initialized_ = false;
    }
}

bool LlamaEngine::loadModel(
    const std::string& model_path
) {
    std::lock_guard<std::mutex> lock(inference_mutex_);

    releaseResources();

    llama_backend_init();
    backend_initialized_ = true;

    llama_model_params model_parameters =
        llama_model_default_params();

    model_parameters.n_gpu_layers = gpu_layers_;

    model_ = llama_model_load_from_file(
        model_path.c_str(),
        model_parameters
    );

    if (model_ == nullptr) {
        releaseResources();
        return false;
    }

    vocabulary_ = llama_model_get_vocab(model_);

    llama_context_params context_parameters =
        llama_context_default_params();

    /*
     * Each sequence gets its own context_size_ cells (kv_unified = false),
     * so one long request can never evict another sequence's KV state.
     * n_batch bounds the tokens of ONE llama_process call: one full prompt
     * always fits, and prompts longer than the remaining budget are chunked.
     */
    context_parameters.n_ctx = context_size_ * max_parallel_;
    context_parameters.n_batch = context_size_;
    context_parameters.n_seq_max = max_parallel_;
    context_parameters.kv_unified = false;
    context_parameters.no_perf = false;

    context_ = llama_init_from_model(
        model_,
        context_parameters
    );

    if (context_ == nullptr) {
        releaseResources();
        return false;
    }

    return true;
}

void LlamaEngine::setBatchTokens(
    llama_batch_ext* batch,
    const llama_token* tokens,
    std::int32_t token_count,
    llama_pos starting_position
) {
    llama_batch_ext_clear(batch);

    for (std::int32_t index = 0;
         index < token_count;
         ++index) {
        const std::int32_t batch_index =
            llama_batch_ext_add_token(
                batch,
                0,
                tokens[index]
            );

        const llama_pos position =
            starting_position + index;

        llama_batch_ext_set_pos(
            batch,
            batch_index,
            &position
        );
    }

    llama_batch_ext_set_output_logits(
        batch,
        token_count - 1,
        true
    );
}

std::string LlamaEngine::tokenToText(
    llama_token token
) const {
    std::vector<char> buffer(128);

    int length = llama_token_to_piece(
        vocabulary_,
        token,
        buffer.data(),
        static_cast<int>(buffer.size()),
        0,
        true
    );

    if (length < 0) {
        buffer.resize(static_cast<std::size_t>(-length));

        length = llama_token_to_piece(
            vocabulary_,
            token,
            buffer.data(),
            static_cast<int>(buffer.size()),
            0,
            true
        );
    }

    if (length < 0) {
        throw std::runtime_error(
            "Failed to convert token to text."
        );
    }

    return std::string(
        buffer.data(),
        static_cast<std::size_t>(length)
    );
}

std::string LlamaEngine::formatPrompt(
    const std::string& prompt
) const {
    if (model_ == nullptr) {
        throw std::runtime_error(
            "Cannot format prompt without a loaded model."
        );
    }

    const char* chat_template =
        llama_model_chat_template(
            model_,
            nullptr
        );

    if (chat_template == nullptr) {
        throw std::runtime_error(
            "The model does not contain a chat template."
        );
    }

    const llama_chat_message message = {
        "user",
        prompt.c_str()
    };

    int formatted_length =
        llama_chat_apply_template(
            chat_template,
            &message,
            1,
            true,
            nullptr,
            0
        );

    if (formatted_length < 0) {
        throw std::runtime_error(
            "Failed to determine formatted prompt size."
        );
    }

    std::vector<char> formatted_buffer(
        static_cast<std::size_t>(
            formatted_length
        )
    );

    formatted_length =
        llama_chat_apply_template(
            chat_template,
            &message,
            1,
            true,
            formatted_buffer.data(),
            static_cast<std::int32_t>(
                formatted_buffer.size()
            )
        );

    if (formatted_length < 0) {
        throw std::runtime_error(
            "Failed to apply the model chat template."
        );
    }

    if (
        formatted_length >
        static_cast<int>(formatted_buffer.size())
    ) {
        formatted_buffer.resize(
            static_cast<std::size_t>(
                formatted_length
            )
        );

        formatted_length =
            llama_chat_apply_template(
                chat_template,
                &message,
                1,
                true,
                formatted_buffer.data(),
                static_cast<std::int32_t>(
                    formatted_buffer.size()
                )
            );

        if (formatted_length < 0) {
            throw std::runtime_error(
                "Failed to resize formatted prompt."
            );
        }
    }

    return std::string(
        formatted_buffer.data(),
        static_cast<std::size_t>(
            formatted_length
        )
    );
}

//how to handle one single request 

InferenceResponse LlamaEngine::generatesingle(
    const InferenceRequest& request
) {
    /*
     * Start before acquiring the mutex. This allows total latency
     * and TTFT to include time spent waiting behind another request.
     */
    const auto request_start =
        std::chrono::steady_clock::now();

    std::lock_guard<std::mutex> lock(
        inference_mutex_
    );

    const auto inference_start =
        std::chrono::steady_clock::now();

    InferenceResponse response;
    response.request_id = request.request_id;

    response.queue_time_ms =
        std::chrono::duration<
            double,
            std::milli
        >(
            inference_start -
            request_start
        ).count();

    llama_sampler* sampler = nullptr;
    llama_batch_ext* batch = nullptr;

    try {
        if (
            model_ == nullptr ||
            context_ == nullptr ||
            vocabulary_ == nullptr
        ) {
            throw std::runtime_error(
                "The model has not been loaded."
            );
        }

        if (request.prompt.empty()) {
            throw std::invalid_argument(
                "The prompt cannot be empty."
            );
        }

        if (request.max_new_tokens <= 0) {
            throw std::invalid_argument(
                "max_new_tokens must be positive."
            );
        }

        /*
         * Convert the ordinary user prompt into the chat format
         * expected by the loaded model.
         */
        const std::string formatted_prompt =
            formatPrompt(request.prompt);

        /*
         * Clear tokens and attention state left by the previous
         * request. The model weights remain loaded.
         */
        llama_memory_clear(
            llama_get_memory(context_),
            true
        );

        /*
         * First call determines the required number of prompt tokens.
         */
        const int prompt_token_count =
            -llama_tokenize(
                vocabulary_,
                formatted_prompt.c_str(),
                formatted_prompt.size(),
                nullptr,
                0,
                true,
                true
            );

        if (prompt_token_count <= 0) {
            throw std::runtime_error(
                "Failed to determine prompt token count."
            );
        }

        if (
            prompt_token_count +
                request.max_new_tokens >
            static_cast<int>(context_size_)
        ) {
            throw std::runtime_error(
                "Prompt and generated output exceed "
                "the configured context size."
            );
        }

        std::vector<llama_token> prompt_tokens(
            static_cast<std::size_t>(
                prompt_token_count
            )
        );

        /*
         * Second call performs the actual tokenization.
         */
        const int tokenization_result =
            llama_tokenize(
                vocabulary_,
                formatted_prompt.c_str(),
                formatted_prompt.size(),
                prompt_tokens.data(),
                static_cast<int>(
                    prompt_tokens.size()
                ),
                true,
                true
            );

        if (tokenization_result < 0) {
            throw std::runtime_error(
                "Prompt tokenization failed."
            );
        }

        response.input_tokens =
            tokenization_result;

        /*
         * Use deterministic greedy decoding for reproducible
         * benchmark results.
         */
        llama_sampler_chain_params sampler_parameters =
            llama_sampler_chain_default_params();

        sampler_parameters.no_perf = false;

        sampler = llama_sampler_chain_init(
            sampler_parameters
        );

        if (sampler == nullptr) {
            throw std::runtime_error(
                "Failed to create token sampler."
            );
        }

        llama_sampler_chain_add(
            sampler,
            llama_sampler_init_greedy()
        );

        batch = llama_batch_ext_init(context_);

        if (batch == nullptr) {
            throw std::runtime_error(
                "Failed to create llama.cpp batch."
            );
        }

        /*
         * Submit all prompt tokens together.
         */
        setBatchTokens(
            batch,
            prompt_tokens.data(),
            response.input_tokens,
            0
        );

        if (
            llama_process(
                context_,
                LLAMA_PROCESS_TYPE_DECODE,
                batch
            ) != 0
        ) {
            throw std::runtime_error(
                "Prompt evaluation failed."
            );
        }

        llama_pos next_position =
            response.input_tokens;

        bool first_token_recorded = false;

        while (
            response.generated_tokens <
            request.max_new_tokens
        ) {
            const llama_token next_token =
                llama_sampler_sample(
                    sampler,
                    context_,
                    -1
                );

            /*
             * Stop when the model produces its end-of-generation
             * token.
             */
            if (
                llama_vocab_is_eog(
                    vocabulary_,
                    next_token
                )
            ) {
                break;
            }

            response.generated_text +=
                tokenToText(next_token);

            ++response.generated_tokens;

            /*
             * TTFT includes both mutex waiting time and prompt
             * processing time.
             */
            if (!first_token_recorded) {
                const auto first_token_time =
                    std::chrono::steady_clock::now();

                response.time_to_first_token_ms =
                    std::chrono::duration<
                        double,
                        std::milli
                    >(
                        first_token_time -
                        request_start
                    ).count();

                first_token_recorded = true;
            }

            /*
             * There is no reason to evaluate the last generated
             * token when no additional token will be requested.
             */
            if (
                response.generated_tokens >=
                request.max_new_tokens
            ) {
                break;
            }

            setBatchTokens(
                batch,
                &next_token,
                1,
                next_position
            );

            if (
                llama_process(
                    context_,
                    LLAMA_PROCESS_TYPE_DECODE,
                    batch
                ) != 0
            ) {
                throw std::runtime_error(
                    "Generated-token evaluation failed."
                );
            }

            ++next_position;
        }

        const auto inference_finish =
            std::chrono::steady_clock::now();

        response.inference_time_ms =
            std::chrono::duration<
                double,
                std::milli
            >(
                inference_finish -
                inference_start
            ).count();

        response.latency_ms =
            std::chrono::duration<
                double,
                std::milli
            >(
                inference_finish -
                request_start
            ).count();

        if (response.inference_time_ms > 0.0) {
            response.tokens_per_second =
                response.generated_tokens /
                (
                    response.inference_time_ms /
                    1000.0
                );
        }

        response.success = true;
    } catch (const std::exception& exception) {
        const auto failure_time =
            std::chrono::steady_clock::now();

        response.inference_time_ms =
            std::chrono::duration<
                double,
                std::milli
            >(
                failure_time -
                inference_start
            ).count();

        response.latency_ms =
            std::chrono::duration<
                double,
                std::milli
            >(
                failure_time -
                request_start
            ).count();

        response.success = false;
        response.error_message =
            exception.what();
    }

    if (batch != nullptr) {
        llama_batch_ext_free(batch);
    }

    if (sampler != nullptr) {
        llama_sampler_free(sampler);
    }

    return response;
}

/*
 * Multi-sequence batching.
 *
 * Every active request owns one slot = one llama.cpp sequence ID. Each loop
 * iteration builds ONE llama_process call that contains either
 *   - prompt tokens of newly admitted sequences (chunked to the n_batch
 *     budget), when any sequence still needs its prompt evaluated, or
 *   - the pending token of every generating sequence (1 token each).
 * After the call, every sequence whose output was requested samples its next
 * token from its own logits row. A finished sequence removes its KV cells and
 * frees its slot, so a waiting request can join at the next step.
 */

namespace {
using Clock = std::chrono::steady_clock;

double millisecondsBetween(Clock::time_point from, Clock::time_point to) {
    return std::chrono::duration<double, std::milli>(to - from).count();
}
}  // namespace

struct LlamaEngine::Slot {
    bool active{false};
    InferenceRequest request;
    InferenceResponse response;
    llama_sampler* sampler{nullptr};
    std::vector<llama_token> prompt;
    std::size_t prompt_done{0};   // prompt tokens already in the KV cache
    llama_pos n_past{0};          // next position of this sequence
    bool has_pending{false};      // sampled token not yet evaluated
    llama_token pending{0};
    Clock::time_point started;
    bool first_token_recorded{false};
};

ResponseBatch LlamaEngine::generatefullBatch(
    const RequestBatch& requests
) {
    if (max_parallel_ == 1) {
        return InferenceEngine::generatefullBatch(requests);
    }

    std::map<std::uint64_t, InferenceResponse> finished;
    generateStreaming(requests, [&](InferenceResponse response) {
        finished[response.request_id] = std::move(response);
    });

    ResponseBatch responses;
    responses.reserve(requests.size());
    for (const auto& request : requests) {
        auto found = finished.find(request.request_id);
        if (found != finished.end()) {
            responses.push_back(std::move(found->second));
        } else {
            InferenceResponse missing;
            missing.request_id = request.request_id;
            missing.error_message = "Batched engine produced no response.";
            responses.push_back(std::move(missing));
        }
    }
    return responses;
}

void LlamaEngine::generateContinuous(
    const RequestSource& next,
    const ResponseCallback& done
) {
    if (max_parallel_ == 1) {
        // The unmodified sequential path remains the baseline.
        InferenceEngine::generateContinuous(next, done);
        return;
    }

    std::lock_guard<std::mutex> lock(inference_mutex_);
    runBatched(next, done);
}

void LlamaEngine::runBatched(
    const RequestSource& next,
    const ResponseCallback& done
) {
    if (model_ == nullptr || context_ == nullptr || vocabulary_ == nullptr) {
        InferenceRequest request;
        while (next(request, true)) {
            InferenceResponse failed;
            failed.request_id = request.request_id;
            failed.error_message = "The model has not been loaded.";
            done(std::move(failed));
        }
        return;
    }

    llama_memory_t memory = llama_get_memory(context_);
    llama_memory_clear(memory, true);

    std::vector<Slot> slots(max_parallel_);
    llama_batch_ext* batch = llama_batch_ext_init(context_);
    if (batch == nullptr) {
        throw std::runtime_error("Failed to create llama.cpp batch.");
    }
    const std::int32_t batch_budget =
        static_cast<std::int32_t>(llama_n_batch(context_));

    auto releaseSlot = [&](std::size_t id) {
        Slot& slot = slots[id];
        llama_memory_seq_rm(memory, static_cast<llama_seq_id>(id), -1, -1);
        if (slot.sampler != nullptr) {
            llama_sampler_free(slot.sampler);
        }
        slot = Slot{};
    };

    auto finish = [&](std::size_t id, bool success, const std::string& error) {
        Slot& slot = slots[id];
        const auto now = Clock::now();
        InferenceResponse response = std::move(slot.response);
        response.success = success;
        response.error_message = error;
        response.inference_time_ms = millisecondsBetween(slot.started, now);
        response.latency_ms = response.inference_time_ms;
        if (success && response.inference_time_ms > 0.0) {
            response.tokens_per_second =
                response.generated_tokens / (response.inference_time_ms / 1000.0);
        }
        releaseSlot(id);
        done(std::move(response));
    };

    // Validate, tokenize and place one request into a free slot.
    auto admit = [&](std::size_t id, InferenceRequest request) {
        Slot& slot = slots[id];
        slot.request = std::move(request);
        slot.response = InferenceResponse{};
        slot.response.request_id = slot.request.request_id;
        slot.started = Clock::now();
        slot.active = true;
        try {
            if (slot.request.prompt.empty()) {
                throw std::invalid_argument("The prompt cannot be empty.");
            }
            if (slot.request.max_new_tokens <= 0) {
                throw std::invalid_argument("max_new_tokens must be positive.");
            }
            const std::string formatted = formatPrompt(slot.request.prompt);
            const int count = -llama_tokenize(
                vocabulary_, formatted.c_str(),
                static_cast<std::int32_t>(formatted.size()),
                nullptr, 0, true, true);
            if (count <= 0) {
                throw std::runtime_error("Failed to determine prompt token count.");
            }
            if (count + slot.request.max_new_tokens > static_cast<int>(context_size_)) {
                throw std::runtime_error(
                    "Prompt and generated output exceed the configured context size.");
            }
            slot.prompt.resize(static_cast<std::size_t>(count));
            if (llama_tokenize(vocabulary_, formatted.c_str(),
                               static_cast<std::int32_t>(formatted.size()),
                               slot.prompt.data(), count, true, true) < 0) {
                throw std::runtime_error("Prompt tokenization failed.");
            }
            slot.response.input_tokens = count;

            llama_sampler_chain_params parameters = llama_sampler_chain_default_params();
            parameters.no_perf = true;
            slot.sampler = llama_sampler_chain_init(parameters);
            if (slot.sampler == nullptr) {
                throw std::runtime_error("Failed to create token sampler.");
            }
            // Greedy decoding, identical to the sequential path.
            llama_sampler_chain_add(slot.sampler, llama_sampler_init_greedy());
        } catch (const std::exception& exception) {
            finish(id, false, exception.what());
        }
    };

    // Apply one sampled token; returns true when the sequence keeps going.
    auto accept = [&](std::size_t id, llama_token token) {
        Slot& slot = slots[id];
        if (llama_vocab_is_eog(vocabulary_, token)) {
            finish(id, true, "");
            return;
        }
        slot.response.generated_text += tokenToText(token);
        ++slot.response.generated_tokens;
        if (!slot.first_token_recorded) {
            slot.response.time_to_first_token_ms =
                millisecondsBetween(slot.started, Clock::now());
            slot.first_token_recorded = true;
        }
        if (slot.response.generated_tokens >= slot.request.max_new_tokens) {
            finish(id, true, "");
            return;
        }
        slot.pending = token;
        slot.has_pending = true;
    };

    auto anyActive = [&] {
        return std::any_of(slots.begin(), slots.end(),
                           [](const Slot& slot) { return slot.active; });
    };

    bool source_open = true;
    try {
        for (;;) {
            // 1. Fill free slots. Block only when nothing is running.
            for (std::size_t id = 0; id < slots.size() && source_open; ++id) {
                if (slots[id].active) continue;
                InferenceRequest request;
                const bool idle = !anyActive();
                if (!next(request, idle)) {
                    if (idle) source_open = false;
                    break;
                }
                admit(id, std::move(request));
            }
            if (!anyActive()) {
                if (!source_open) break;
                continue;
            }

            // 2. Build one step. Prompt prefill and token decode run in
            // SEPARATE calls (prefill first). Mixing a long prompt chunk with
            // single decode tokens pushes those tokens through a different
            // matmul kernel, adding rounding variation that can flip greedy
            // near-ties. Prefill-first also gives new requests the lowest
            // time to first token. Decoding pauses for one call per admission.
            // (Outputs can still differ from the sequential baseline at a
            // near-tie because kernels vary with batch size; see the tests.)
            const bool prefill = std::any_of(slots.begin(), slots.end(),
                [](const Slot& slot) {
                    return slot.active && slot.prompt_done < slot.prompt.size();
                });
            llama_batch_ext_clear(batch);
            std::vector<std::pair<std::size_t, std::int32_t>> outputs;
            std::int32_t budget = batch_budget;

            auto addToken = [&](std::size_t id, llama_token token, bool output) {
                Slot& slot = slots[id];
                const std::int32_t index = llama_batch_ext_add_token(
                    batch, static_cast<llama_seq_id>(id), token);
                if (index < 0) {
                    throw std::runtime_error("llama.cpp batch is full.");
                }
                const llama_pos position = slot.n_past++;
                llama_batch_ext_set_pos(batch, index, &position);
                if (output) {
                    llama_batch_ext_set_output_logits(batch, index, true);
                    outputs.emplace_back(id, index);
                }
                --budget;
            };

            for (std::size_t id = 0; id < slots.size() && !prefill; ++id) {
                if (slots[id].active && slots[id].has_pending) {
                    slots[id].has_pending = false;
                    addToken(id, slots[id].pending, true);
                }
            }
            for (std::size_t id = 0; id < slots.size() && budget > 0; ++id) {
                Slot& slot = slots[id];
                if (!slot.active || slot.prompt_done >= slot.prompt.size()) continue;
                const std::size_t left = slot.prompt.size() - slot.prompt_done;
                const std::size_t take =
                    std::min(left, static_cast<std::size_t>(budget));
                for (std::size_t k = 0; k < take; ++k) {
                    const bool last = slot.prompt_done + 1 == slot.prompt.size();
                    addToken(id, slot.prompt[slot.prompt_done], last);
                    ++slot.prompt_done;
                }
            }

            // 3. Evaluate every sequence together.
            const std::int32_t status =
                llama_process(context_, LLAMA_PROCESS_TYPE_DECODE, batch);
            if (status != 0) {
                const std::string error =
                    "Batched evaluation failed (llama_process returned " +
                    std::to_string(status) + ").";
                for (std::size_t id = 0; id < slots.size(); ++id) {
                    if (slots[id].active) finish(id, false, error);
                }
                continue;
            }

            // 4. Each sequence samples from its own logits row.
            for (const auto& [id, index] : outputs) {
                if (!slots[id].active) continue;
                accept(id, llama_sampler_sample(slots[id].sampler, context_, index));
            }
        }
    } catch (...) {
        for (std::size_t id = 0; id < slots.size(); ++id) {
            if (slots[id].active) finish(id, false, "Batched inference aborted.");
        }
        llama_batch_ext_free(batch);
        throw;
    }

    llama_batch_ext_free(batch);
}

}  // namespace sutra
