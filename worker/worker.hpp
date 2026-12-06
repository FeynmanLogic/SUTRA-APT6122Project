/*
Written by Dhruv Kulkarni, 6122APT, last modified on Nov 10
*/


#pragma once

#include "../common/inference_types.hpp"
#include "../inference/inference_engine.hpp"

#include <memory>

namespace sutra {

class InferenceWorker {
public:
    InferenceWorker(
        int worker_id,
        std::unique_ptr<InferenceEngine> engine
    );

    ResponseBatch processBatch(
        const RequestBatch& requests
    );

    // Run a dispatched batch, reporting each response as soon as it finishes
    // (batched engines decode the requests together). Every request receives
    // exactly one response, including when the engine throws.
    void processBatchStreaming(
        const RequestBatch& requests,
        const ResponseCallback& done
    );

    // Continuous batching: serve requests from 'next' until it reports stop,
    // admitting new requests whenever a sequence slot frees.
    void processContinuous(
        const RequestSource& next,
        const ResponseCallback& done
    );

    std::size_t maxParallelSequences() const;

    int getWorkerId() const;

private:
    int worker_id_;
    std::unique_ptr<InferenceEngine> engine_;
};

}  // namespace sutra