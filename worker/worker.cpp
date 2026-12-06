/*
Written by Dhruv Kulkarni, 6122APT, last modified on Nov 10
*/

#include "worker.hpp"

#include <cstdint>
#include <exception>
#include <mutex>
#include <set>
#include <stdexcept>
#include <utility>

namespace sutra {

InferenceWorker::InferenceWorker(
    int worker_id,
    std::unique_ptr<InferenceEngine> engine
)
    : worker_id_(worker_id),
      engine_(std::move(engine)) {
    if (worker_id_ < 0) {
        throw std::invalid_argument(
            "Worker ID cannot be negative."
        );
    }

    if (engine_ == nullptr) {
        throw std::invalid_argument(
            "InferenceWorker requires a valid engine."
        );
    }
}

ResponseBatch InferenceWorker::processBatch(
    const RequestBatch& requests
) {
    if (requests.empty()) {
        return {};
    }

    try {
        ResponseBatch responses =
            engine_->generatefullBatch(requests);

        if (responses.size() != requests.size()) {
            throw std::runtime_error(
                "The number of responses does not match "
                "the number of requests."
            );
        }

        for (std::size_t index = 0;
             index < responses.size();
             ++index) {
            responses[index].worker_id = worker_id_;

            if (
                responses[index].request_id !=
                requests[index].request_id
            ) {
                // Preserve the input ID so the scheduler can terminate this
                // request rather than rejecting it and waiting for a timeout.
                // Discard another request's text and metrics as well.
                responses[index] = InferenceResponse{};
                responses[index].request_id = requests[index].request_id;
                responses[index].worker_id = worker_id_;
                responses[index].success = false;
                responses[index].error_message =
                    "Request and response IDs do not match.";
            }
        }

        return responses;
    } catch (const std::exception& exception) {
        ResponseBatch failed_responses;
        failed_responses.reserve(requests.size());

        for (const auto& request : requests) {
            InferenceResponse response;
            response.request_id = request.request_id;
            response.worker_id = worker_id_;
            response.success = false;
            response.error_message = exception.what();

            failed_responses.push_back(
                std::move(response)
            );
        }

        return failed_responses;
    }
}

void InferenceWorker::processBatchStreaming(
    const RequestBatch& requests,
    const ResponseCallback& done
) {
    std::set<std::uint64_t> outstanding;
    for (const auto& request : requests) {
        outstanding.insert(request.request_id);
    }

    try {
        engine_->generateStreaming(requests, [&](InferenceResponse response) {
            // Drop anything that does not answer an outstanding request:
            // a stray ID must not complete a different request.
            if (outstanding.erase(response.request_id) == 0) {
                return;
            }
            response.worker_id = worker_id_;
            done(std::move(response));
        });
    } catch (const std::exception& exception) {
        for (const auto id : outstanding) {
            InferenceResponse failed;
            failed.request_id = id;
            failed.worker_id = worker_id_;
            failed.error_message = exception.what();
            done(std::move(failed));
        }
        return;
    }

    for (const auto id : outstanding) {
        InferenceResponse missing;
        missing.request_id = id;
        missing.worker_id = worker_id_;
        missing.error_message = "The engine returned no response.";
        done(std::move(missing));
    }
}

void InferenceWorker::processContinuous(
    const RequestSource& next,
    const ResponseCallback& done
) {
    std::mutex outstanding_mutex;
    std::set<std::uint64_t> outstanding;

    const RequestSource tracked = [&](InferenceRequest& request, bool block) {
        if (!next(request, block)) {
            return false;
        }
        std::lock_guard<std::mutex> lock(outstanding_mutex);
        outstanding.insert(request.request_id);
        return true;
    };

    const ResponseCallback stamped = [&](InferenceResponse response) {
        {
            std::lock_guard<std::mutex> lock(outstanding_mutex);
            if (outstanding.erase(response.request_id) == 0) {
                return;
            }
        }
        response.worker_id = worker_id_;
        done(std::move(response));
    };

    for (;;) {
        try {
            engine_->generateContinuous(tracked, stamped);
            return;
        } catch (const std::exception& exception) {
            // Fail what the engine was holding, then keep serving.
            std::set<std::uint64_t> failed_ids;
            {
                std::lock_guard<std::mutex> lock(outstanding_mutex);
                failed_ids.swap(outstanding);
            }
            for (const auto id : failed_ids) {
                InferenceResponse failed;
                failed.request_id = id;
                failed.worker_id = worker_id_;
                failed.error_message = exception.what();
                done(std::move(failed));
            }
        }
    }
}

std::size_t InferenceWorker::maxParallelSequences() const {
    return engine_->maxParallelSequences();
}

int InferenceWorker::getWorkerId() const {
    return worker_id_;
}

}  // namespace sutra
