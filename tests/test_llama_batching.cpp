// Real-model tests for multi-sequence batching in LlamaEngine.
//
// Usage: sutra_llama_batching_tests <model.gguf> [gpu_layers]
//
// llama.cpp does not promise bit-identical logits across different batch
// shapes (CPU and CUDA pick different matmul kernels by batch size), so a
// greedy near-tie can flip one word between "alone" and "batched". The test
// therefore asserts properties that cross-sequence contamination WOULD break:
//   - identical prompts in different slots produce identical output,
//   - each batched answer keeps its own facts,
//   - most batched outputs (at least half) match the sequential ones exactly,
//   - prompt token counts match exactly, runs are deterministic,
// and it reports how many outputs match the sequential baseline exactly.

#include "inference/llama_engine.hpp"
#include "worker/worker.hpp"

#include <chrono>
#include <cstdlib>
#include <deque>
#include <set>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#define CHECK(expression) do { if (!(expression)) throw std::runtime_error( \
    std::string(__FILE__) + ":" + std::to_string(__LINE__) + ": " #expression); } while (false)

using namespace sutra;
using Clock = std::chrono::steady_clock;

namespace {

std::string model_path;
int gpu_layers = 0;

InferenceRequest make(std::uint64_t id, const std::string& prompt, int tokens) {
    InferenceRequest request;
    request.request_id = id;
    request.prompt = prompt;
    request.max_new_tokens = tokens;
    return request;
}

const std::vector<std::string> prompts = {
    "Name three primary colors.",
    "What is 12 multiplied by 7? Answer briefly.",
    "Write one sentence about the ocean.",
    "List two programming languages.",
    "What is the capital of France?",
    "Give a synonym for happy.",
};

std::string longPrompt() {
    std::string text = "Summarize:";
    for (int i = 0; i < 1500; ++i) text += " item" + std::to_string(i);
    return text;
}

RequestBatch workload(int tokens) {
    RequestBatch batch;
    for (std::size_t i = 0; i < prompts.size(); ++i)
        batch.push_back(make(i + 1, prompts[i], tokens));
    return batch;
}

std::unique_ptr<LlamaEngine> load(std::uint32_t parallel) {
    auto engine = std::make_unique<LlamaEngine>(gpu_layers, 1024, parallel);
    CHECK(engine->loadModel(model_path));
    return engine;
}

std::map<std::uint64_t, InferenceResponse> reference;
double sequential_seconds = 0;

void sequential_reference() {
    auto engine = load(1);
    const auto requests = workload(24);
    const auto start = Clock::now();
    const auto responses = engine->generatefullBatch(requests);
    sequential_seconds = std::chrono::duration<double>(Clock::now() - start).count();
    for (const auto& response : responses) {
        CHECK(response.success);
        CHECK(response.generated_tokens > 0);
        reference[response.request_id] = response;
    }
    std::cout << "  sequential: " << requests.size() << " requests in "
              << sequential_seconds << " s\n";
}

std::size_t compared = 0;
std::size_t exact = 0;

// Facts the 0.5B model states when the prompt is decoded alone.
const std::map<std::uint64_t, std::string> facts{{2, "84"}, {5, "Paris"}};

void compare(const InferenceResponse& response, bool require_exact = false) {
    CHECK(response.success);
    const auto& expected = reference.at(response.request_id);
    CHECK(response.input_tokens == expected.input_tokens);
    CHECK(response.generated_tokens > 0);
    ++compared;
    if (response.generated_text == expected.generated_text) {
        ++exact;
        return;
    }
    std::cout << "  request " << response.request_id << " differs after a near-tie\n"
              << "    alone:   " << expected.generated_text << "\n"
              << "    batched: " << response.generated_text << "\n";
    CHECK(!require_exact);
    // A near-tie can flip a word anywhere, even the second token of a short
    // answer (seen on an H200: "Contentious" alone vs "Content." batched), so
    // a single difference is not evidence of a bug. Contamination is caught by
    // the dedicated isolation cases and by the overall match rate (see
    // most_batched_outputs_match_sequential); here the answer must still keep
    // its facts.
    auto fact = facts.find(response.request_id);
    if (fact != facts.end() && expected.generated_text.find(fact->second) != std::string::npos)
        CHECK(response.generated_text.find(fact->second) != std::string::npos);
}

void static_batch_matches_sequential() {
    auto engine = load(static_cast<std::uint32_t>(prompts.size()));
    const auto requests = workload(24);
    const auto start = Clock::now();
    const auto responses = engine->generatefullBatch(requests);
    const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
    CHECK(responses.size() == requests.size());
    for (std::size_t i = 0; i < responses.size(); ++i) {
        CHECK(responses[i].request_id == requests[i].request_id);  // input order kept
        compare(responses[i]);
    }
    std::cout << "  batched x" << prompts.size() << ": " << requests.size()
              << " requests in " << seconds << " s (speedup "
              << sequential_seconds / seconds << "x)\n";
}

void fewer_slots_than_requests_refills() {
    // 6 requests through 2 slots: finished sequences free slots for the rest.
    auto engine = load(2);
    std::vector<InferenceResponse> streamed;
    engine->generateStreaming(workload(24), [&](InferenceResponse response) {
        streamed.push_back(std::move(response));
    });
    CHECK(streamed.size() == prompts.size());
    for (const auto& response : streamed) compare(response);
}

std::vector<InferenceResponse> runContinuous() {
    InferenceWorker worker(7, load(3));
    std::deque<InferenceRequest> waiting;
    for (const auto& request : workload(24)) waiting.push_back(request);
    std::size_t pulls = 0;
    std::vector<InferenceResponse> finished;
    worker.processContinuous(
        [&](InferenceRequest& next, bool) {
            // Release one new request per pull: arrivals trickle in.
            if (waiting.empty()) return false;
            next = waiting.front();
            waiting.pop_front();
            ++pulls;
            return true;
        },
        [&](InferenceResponse response) { finished.push_back(std::move(response)); });
    CHECK(pulls == prompts.size());
    CHECK(finished.size() == prompts.size());
    return finished;
}

void continuous_admission_while_decoding() {
    // Requests join free slots while others are mid-generation, through the
    // worker wrapper exactly as the remote worker uses it.
    const auto first = runContinuous();
    for (const auto& response : first) {
        CHECK(response.worker_id == 7);
        compare(response);
    }
    // Same arrivals, same schedule: identical output (no timing-dependent state).
    const auto second = runContinuous();
    CHECK(second.size() == first.size());
    for (std::size_t i = 0; i < first.size(); ++i) {
        CHECK(second[i].request_id == first[i].request_id);
        CHECK(second[i].generated_text == first[i].generated_text);
    }
}

void identical_prompts_in_different_slots_agree() {
    // The same prompt in 4 slots, interleaved with 4 different prompts.
    // A leak of KV state, positions or sampling between sequences would
    // derail these copies from their first tokens. Batch-shape rounding can
    // at most flip a near-tie later on, so allow two variants that share the
    // opening (seen on CPU: a 5th row takes the single-row kernel path).
    auto engine = load(8);
    RequestBatch requests;
    for (std::uint64_t i = 0; i < 8; ++i)
        requests.push_back(make(20 + i, i % 2 == 0 ? prompts[2] : prompts[(i / 2) % 2 == 0 ? 0 : 4], 24));
    const auto responses = engine->generatefullBatch(requests);
    CHECK(responses.size() == 8);
    std::set<std::string> variants;
    for (std::size_t i = 0; i < responses.size(); ++i) {
        CHECK(responses[i].success);
        if (i % 2 == 0) variants.insert(responses[i].generated_text);
    }
    std::cout << "  identical prompt in 4 slots: " << variants.size() << " distinct output(s)\n";
    CHECK(variants.size() <= 2);
    const std::string opening = variants.begin()->substr(0, 12);
    for (const auto& text : variants) CHECK(text.compare(0, 12, opening) == 0);
    CHECK(*variants.begin() != responses[1].generated_text);
}

void no_cross_talk_between_answers() {
    // Every answer keeps its own fact and never states another prompt's fact.
    auto engine = load(4);
    const RequestBatch requests{make(31, prompts[1], 24), make(32, prompts[4], 24),
                                make(33, prompts[0], 24), make(34, prompts[3], 24)};
    const auto responses = engine->generatefullBatch(requests);
    CHECK(responses.size() == 4);
    for (const auto& response : responses) CHECK(response.success);
    CHECK(responses[0].generated_text.find("84") != std::string::npos);
    CHECK(responses[1].generated_text.find("Paris") != std::string::npos);
    for (std::size_t i = 0; i < responses.size(); ++i) {
        if (i != 0) CHECK(responses[i].generated_text.find("84") == std::string::npos);
        if (i != 1) CHECK(responses[i].generated_text.find("Paris") == std::string::npos);
    }
}

void mixed_lengths_and_per_request_failure() {
    auto engine = load(3);
    RequestBatch requests{
        make(1, prompts[0], 24),
        make(2, prompts[1], 3),  // stops early; must not disturb the others
        make(3, longPrompt(), 16),  // exceeds the 1024-token context
    };
    const auto responses = engine->generatefullBatch(requests);
    CHECK(responses.size() == 3);
    compare(responses[0]);
    CHECK(responses[1].success);
    CHECK(responses[1].generated_tokens <= 3);
    CHECK(reference.at(2).generated_text.rfind(responses[1].generated_text, 0) == 0);
    CHECK(!responses[2].success);
    CHECK(responses[2].error_message.find("context size") != std::string::npos);
}

void most_batched_outputs_match_sequential() {
    // Near-ties flip a few outputs (CPU: 19/20 identical, H200: 13/18).
    // Leaking KV state, positions or sampling between sequences would change
    // most of them, so require a majority of exact matches overall.
    std::cout << "  exact matches so far: " << exact << "/" << compared << "\n";
    CHECK(compared >= 10);
    CHECK(exact * 2 >= compared);
}

void sequential_mode_unchanged() {
    // max_parallel = 1 must still take the original generatesingle path.
    auto engine = load(1);
    CHECK(engine->maxParallelSequences() == 1);
    compare(engine->generatesingle(make(5, prompts[4], 24)), true);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: sutra_llama_batching_tests <model.gguf> [gpu_layers]\n";
        return 2;
    }
    model_path = argv[1];
    if (argc > 2) gpu_layers = std::atoi(argv[2]);

    const std::vector<std::pair<const char*, void (*)()>> cases{
        {"sequential reference", sequential_reference},
        {"static batch matches sequential output", static_batch_matches_sequential},
        {"fewer slots than requests refills slots", fewer_slots_than_requests_refills},
        {"continuous admission while decoding", continuous_admission_while_decoding},
        {"identical prompts in different slots agree", identical_prompts_in_different_slots_agree},
        {"no cross-talk between answers", no_cross_talk_between_answers},
        {"mixed lengths and per-request failure", mixed_lengths_and_per_request_failure},
        {"most batched outputs match sequential", most_batched_outputs_match_sequential},
        {"sequential mode unchanged", sequential_mode_unchanged},
    };
    std::size_t failed = 0;
    for (const auto& [name, test] : cases) {
        try {
            test();
            std::cout << "PASS " << name << "\n";
        } catch (const std::exception& error) {
            ++failed;
            std::cout << "FAIL " << name << ": " << error.what() << "\n";
            if (reference.empty()) break;  // nothing else can be compared
        }
    }
    std::cout << "Batched outputs identical to the sequential baseline: " << exact << "/"
              << compared << "\n";
    std::cout << (cases.size() - failed) << "/" << cases.size() << " llama batching cases passed\n";
    return failed == 0 ? 0 : 1;
}
