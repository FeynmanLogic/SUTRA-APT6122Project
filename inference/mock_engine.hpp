#pragma once

#include "inference_engine.hpp"

#include <algorithm>
#include <chrono>
#include <thread>
#include <vector>

namespace sutra {

// Deterministic integration fixture; its timings are not inference measurements.
// With delay_ms > 0 each request takes that long. With parallel > 1 the
// continuous path emulates that many sequence slots: requests overlap, a slot
// frees when its request finishes, and a waiting request joins immediately.
class MockInferenceEngine final : public InferenceEngine {
public:
    explicit MockInferenceEngine(int delay_ms = 0, std::size_t parallel = 1)
        : delay_(delay_ms), parallel_(std::max<std::size_t>(1, parallel)) {}

    bool loadModel(const std::string&) override { return true; }

    InferenceResponse generatesingle(const InferenceRequest& request) override {
        if (delay_.count() > 0) std::this_thread::sleep_for(delay_);
        return respond(request);
    }

    std::size_t maxParallelSequences() const override { return parallel_; }

    void generateContinuous(const RequestSource& next, const ResponseCallback& done) override {
        if (parallel_ == 1) {
            InferenceEngine::generateContinuous(next, done);
            return;
        }
        using Clock = std::chrono::steady_clock;
        struct Active { InferenceRequest request; Clock::time_point finish; };
        std::vector<Active> active;
        bool open = true;
        for (;;) {
            while (open && active.size() < parallel_) {
                InferenceRequest request;
                const bool idle = active.empty();
                if (!next(request, idle)) {
                    if (idle) open = false;
                    break;
                }
                active.push_back({std::move(request), Clock::now() + delay_});
            }
            if (active.empty()) {
                if (!open) return;
                continue;
            }
            // Wake for the earliest finish, or briefly to admit new arrivals.
            auto wake = Clock::now() + std::chrono::milliseconds(5);
            for (const auto& item : active) wake = std::min(wake, item.finish);
            std::this_thread::sleep_until(wake);
            const auto now = Clock::now();
            for (auto it = active.begin(); it != active.end();) {
                if (it->finish <= now) {
                    done(respond(it->request));
                    it = active.erase(it);
                } else {
                    ++it;
                }
            }
        }
    }

private:
    static InferenceResponse respond(const InferenceRequest& request) {
        InferenceResponse response;
        response.request_id = request.request_id;
        response.success = true;
        response.generated_text = "Synthetic response to: " + request.prompt;
        return response;
    }

    std::chrono::milliseconds delay_;
    std::size_t parallel_;
};

}  // namespace sutra
