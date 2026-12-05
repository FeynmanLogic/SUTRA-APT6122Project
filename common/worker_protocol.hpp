#pragma once

#include "common/inference_types.hpp"
#include <nlohmann/json.hpp>
#include <string>
#include <cstdint>

namespace sutra::protocol {

using json = nlohmann::json;

inline json encodeRequest(const InferenceRequest& r) {
    return {
        {"request_id", std::to_string(r.request_id)},
        {"prompt", r.prompt},
        {"max_new_tokens", r.max_new_tokens},
        {"priority", r.priority},
        {"arrival_time_ms", r.arrival_time_ms}
    };
}

inline InferenceRequest decodeRequest(const json& j) {
    InferenceRequest r;

    r.request_id = std::stoull(
        j.at("request_id").get<std::string>()
    );

    r.prompt = j.at("prompt").get<std::string>();
    r.max_new_tokens = j.at("max_new_tokens").get<int>();
    r.priority = j.at("priority").get<int>();
    r.arrival_time_ms =
        j.at("arrival_time_ms").get<std::int64_t>();

    return r;
}

inline json encodeResponse(const InferenceResponse& r) {
    return {
        {"request_id", std::to_string(r.request_id)},
        {"worker_id", r.worker_id},
        {"generated_text", r.generated_text},
        {"input_tokens", r.input_tokens},
        {"generated_tokens", r.generated_tokens},
        {"queue_time_ms", r.queue_time_ms},
        {"inference_time_ms", r.inference_time_ms},
        {"time_to_first_token_ms", r.time_to_first_token_ms},
        {"latency_ms", r.latency_ms},
        {"tokens_per_second", r.tokens_per_second},
        {"success", r.success},
        {"error_message", r.error_message}
    };
}

inline InferenceResponse decodeResponse(const json& j) {
    InferenceResponse r;

    r.request_id = std::stoull(
        j.at("request_id").get<std::string>()
    );

    r.worker_id = j.at("worker_id").get<int>();
    r.generated_text =
        j.at("generated_text").get<std::string>();

    r.input_tokens = j.at("input_tokens").get<int>();
    r.generated_tokens = j.at("generated_tokens").get<int>();
    r.queue_time_ms = j.at("queue_time_ms").get<double>();
    r.inference_time_ms =
        j.at("inference_time_ms").get<double>();

    r.time_to_first_token_ms =
        j.at("time_to_first_token_ms").get<double>();

    r.latency_ms = j.at("latency_ms").get<double>();
    r.tokens_per_second =
        j.at("tokens_per_second").get<double>();

    r.success = j.at("success").get<bool>();
    r.error_message =
        j.at("error_message").get<std::string>();

    return r;
}

// batch_capacity: dispatched batches the worker accepts at once. Sequential
// and static workers take one; a continuous-batching worker takes up to
// 'capacity' so new requests can join while others are still decoding.
inline json makeReady(int worker_id,
                      int capacity = 1,
                      int batch_capacity = 1,
                      const std::string& batch_mode = "sequential") {
    return {
        {"version", 1},
        {"type", "ready"},
        {"worker_id", worker_id},
        {"request_capacity", capacity},
        {"max_batch_size", capacity},
        {"batch_capacity", batch_capacity},
        {"batch_mode", batch_mode}
    };
}

inline json makeHeartbeat(int worker_id) {
    return {
        {"version", 1},
        {"type", "heartbeat"},
        {"worker_id", worker_id}
    };
}

inline json makeDispatch(std::uint64_t batch_id,
                         int worker_id,
                         const RequestBatch& requests) {
    json items = json::array();

    for (const auto& request : requests)
        items.push_back(encodeRequest(request));

    return {
        {"version", 1},
        {"type", "dispatch"},
        {"batch_id", std::to_string(batch_id)},
        {"worker_id", worker_id},
        {"requests", items}
    };
}

inline json makeResult(std::uint64_t batch_id,
                       const InferenceResponse& response) {
    return {
        {"version", 1},
        {"type", "result"},
        {"batch_id", std::to_string(batch_id)},
        {"worker_id", response.worker_id},
        {"response", encodeResponse(response)}
    };
}

} // namespace sutra::protocol