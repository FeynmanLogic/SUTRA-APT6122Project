/*
Written by Dhruv Kulkarni, 6122APT, last modified on Oct 17
Streaming/continuous batching interface added Dec 5.
*/

#pragma once

#include "../common/inference_types.hpp"

#include <cstddef>
#include <functional>
#include <string>

namespace sutra {

// Called once per request, as soon as that request finishes.
using ResponseCallback = std::function<void(InferenceResponse)>;

// Supplies the next request to an engine that has a free sequence slot.
// block == false: return immediately; false means "nothing available now".
// block == true:  the engine is idle; wait for a request; false means "stop".
using RequestSource = std::function<bool(InferenceRequest& next, bool block)>;

class InferenceEngine {
public:
    virtual ~InferenceEngine() = default;
    //this following function will load the model
    virtual bool loadModel(const std::string& model_path) = 0;
//this will generate one request
    virtual InferenceResponse generatesingle(
        const InferenceRequest& request
    ) = 0;
//this will generate a batch of requests. The default loops through the
//requests one at a time (the sequential baseline). LlamaEngine overrides it
//to decode several sequences together when created with max_parallel > 1.
    virtual ResponseBatch generatefullBatch(
        const RequestBatch& requests
    ) {
        ResponseBatch responses;
        responses.reserve(requests.size());

        for (const auto& request : requests) {
            responses.push_back(generatesingle(request));
        }

        return responses;
    }

    // Number of sequences this engine can decode together.
    virtual std::size_t maxParallelSequences() const { return 1; }

    // Serve requests from 'next' until it returns false while the engine is
    // idle, reporting each response through 'done' as soon as it finishes.
    // Batched engines admit a new request whenever a sequence slot frees,
    // between decode steps (continuous batching). The default is sequential.
    virtual void generateContinuous(
        const RequestSource& next,
        const ResponseCallback& done
    ) {
        InferenceRequest request;
        while (next(request, true)) {
            done(generatesingle(request));
        }
    }

    // Run one fixed set of requests, streaming each response as it finishes.
    void generateStreaming(
        const RequestBatch& requests,
        const ResponseCallback& done
    ) {
        std::size_t index = 0;
        generateContinuous(
            [&](InferenceRequest& next, bool) {
                if (index >= requests.size()) return false;
                next = requests[index++];
                return true;
            },
            done
        );
    }

};

}  // namespace sutra has been defined for readability.
