/* Written by Dhruv Kulkarni, 6122APT, on December 4, 2026 */
#include "worker/worker.hpp"
#include "common/worker_protocol.hpp"
#include "common/worker_transport.hpp"
#include "inference/mock_engine.hpp"

#ifdef SUTRA_ENABLE_LLAMA
#include "inference/llama_engine.hpp"
#endif

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <map>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace std::chrono_literals;
using namespace sutra;

namespace {

std::vector<std::string> splitVisibleDevices(
    const std::string& value
) {
    std::vector<std::string> devices;
    std::stringstream stream(value);
    std::string device;

    while (std::getline(stream, device, ',')) {
        const auto first = device.find_first_not_of(" \t");
        const auto last = device.find_last_not_of(" \t");

        if (first == std::string::npos)
            continue;

        devices.push_back(
            device.substr(first, last - first + 1)
        );
    }

    return devices;
}

std::string selectGpuDevice(int gpu_device) {
    if (gpu_device < 0)
        return "automatic";

    const char* current =
        std::getenv("CUDA_VISIBLE_DEVICES");

    std::string selected = std::to_string(gpu_device);

    if (current != nullptr && current[0] != '\0') {
        const auto assigned = splitVisibleDevices(current);

        if (gpu_device >= static_cast<int>(assigned.size())) {
            throw std::runtime_error(
                "--gpu-device is outside the GPUs assigned "
                "through CUDA_VISIBLE_DEVICES"
            );
        }

        selected = assigned[static_cast<std::size_t>(gpu_device)];
    }

#ifdef _WIN32
    if (_putenv_s("CUDA_VISIBLE_DEVICES", selected.c_str()) != 0)
        throw std::runtime_error("Failed to select CUDA device");
#else
    if (setenv("CUDA_VISIBLE_DEVICES", selected.c_str(), 1) != 0)
        throw std::runtime_error("Failed to select CUDA device");
#endif

    return selected;
}

// Requests received from the coordinator, waiting for a free sequence slot.
// Used only in continuous mode: the network thread pushes, the engine pulls.
class RequestQueue {
public:
    void push(InferenceRequest request) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            items_.push_back(std::move(request));
        }
        changed_.notify_one();
    }

    void close() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            closed_ = true;
        }
        changed_.notify_all();
    }

    bool pop(InferenceRequest& out, bool block) {
        std::unique_lock<std::mutex> lock(mutex_);
        if (block) {
            changed_.wait(lock, [this] { return closed_ || !items_.empty(); });
        }
        if (items_.empty()) return false;
        out = std::move(items_.front());
        items_.pop_front();
        return true;
    }

private:
    std::mutex mutex_;
    std::condition_variable changed_;
    std::deque<InferenceRequest> items_;
    bool closed_{false};
};

} // namespace

int main(int argc, char* argv[]) {
    try {
        std::string host = "127.0.0.1";
        std::string backend = "mock";
        std::string model;

        int port = 9090;
        int worker_id = 1;
        int capacity = 1;
        int gpu_layers = 0;
        int gpu_device = -1;
        int mock_delay_ms = 0;
        int context_size = 4096;
        std::string batch_mode = "sequential";

        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];

            if (arg == "--help") {
                std::cout
                    << "Usage: sutra_remote_worker\n"
                    << "  --host 127.0.0.1\n"
                    << "  --port 9090\n"
                    << "  --worker-id 1\n"
                    << "  --capacity 1\n"
                    << "  --backend mock|llama\n"
                    << "  --model model.gguf\n"
                    << "  --gpu-layers 99\n"
                    << "  --gpu-device 0\n"
                    << "  --batch-mode sequential|static|continuous\n"
                    << "      sequential: run a batch's requests one at a time (baseline)\n"
                    << "      static:     decode a dispatched batch's requests together\n"
                    << "      continuous: requests join free slots between decode steps\n"
                    << "  --context-size 4096  (tokens per sequence)\n"
                    << "  --mock-delay-ms 0\n"
                    << "--capacity is the number of requests the worker holds at once;\n"
                    << "in static/continuous mode it is also the number of sequences\n"
                    << "decoded together.\n";

                return 0;
            }

            if (i + 1 >= argc)
                throw std::runtime_error(
                    "Missing value for " + arg
                );

            std::string value = argv[++i];

            auto number = [&] {
                std::size_t consumed = 0;
                int n = std::stoi(value, &consumed);

                if (consumed != value.size())
                    throw std::runtime_error(
                        "Invalid number"
                    );

                return n;
            };

            if (arg == "--host")
                host = value;
            else if (arg == "--port")
                port = number();
            else if (arg == "--worker-id")
                worker_id = number();
            else if (arg == "--capacity")
                capacity = number();
            else if (arg == "--backend")
                backend = value;
            else if (arg == "--model")
                model = value;
            else if (arg == "--gpu-layers")
                gpu_layers = number();
            else if (arg == "--gpu-device")
                gpu_device = number();
            else if (arg == "--mock-delay-ms")
                mock_delay_ms = number();
            else if (arg == "--batch-mode")
                batch_mode = value;
            else if (arg == "--context-size")
                context_size = number();
            else
                throw std::runtime_error(
                    "Unknown argument: " + arg
                );
        }

        if (port < 1 || port > 65535 ||
            worker_id < 0 ||
            capacity < 1 || capacity > 1024 ||
            gpu_layers < 0 ||
            gpu_device < -1 ||
            mock_delay_ms < 0 ||
            context_size < 64 || context_size > 131072) {
            throw std::runtime_error(
                "Invalid worker configuration"
            );
        }

        if (batch_mode != "sequential" &&
            batch_mode != "static" &&
            batch_mode != "continuous") {
            throw std::runtime_error(
                "--batch-mode must be sequential, static or continuous"
            );
        }

        const bool batched = batch_mode != "sequential";
        // Sequences decoded together. Sequential mode keeps the original
        // one-request-at-a-time engine path as the measured baseline.
        const std::uint32_t parallel =
            batched ? static_cast<std::uint32_t>(capacity) : 1u;
        const int batch_capacity =
            batch_mode == "continuous" ? capacity : 1;

        std::unique_ptr<InferenceEngine> engine;

        if (backend == "mock") {
            // Sequential mode keeps the per-batch delay below; batched
            // modes emulate 'capacity' overlapping sequence slots.
            engine = std::make_unique<MockInferenceEngine>(
                batched ? mock_delay_ms : 0, parallel);

        } else if (backend == "llama") {

#ifdef SUTRA_ENABLE_LLAMA
            if (model.empty())
                throw std::runtime_error(
                    "Model path is required"
                );

            const std::string selected_gpu =
                selectGpuDevice(gpu_device);

            std::cout
                << "Worker " << worker_id
                << " CUDA device=" << selected_gpu
                << std::endl;

            engine = std::make_unique<LlamaEngine>(
                gpu_layers,
                static_cast<std::uint32_t>(context_size),
                parallel
            );

            if (!engine->loadModel(model))
                throw std::runtime_error(
                    "Failed to load model"
                );
#else
            throw std::runtime_error(
                "Rebuild with SUTRA_ENABLE_LLAMA=ON"
            );
#endif

        } else {
            throw std::runtime_error(
                "Unknown inference backend"
            );
        }

        if (backend != "llama" && gpu_device != -1) {
            throw std::runtime_error(
                "--gpu-device requires --backend llama"
            );
        }

        InferenceWorker worker(
            worker_id, std::move(engine)
        );

        SocketRuntime sockets;

        if (!sockets.ready)
            throw std::runtime_error(
                "Socket initialization failed"
            );

        Socket fd = socket(AF_INET, SOCK_STREAM, 0);

        if (fd == invalid_socket)
            throw std::runtime_error(
                "Worker socket creation failed"
            );

        struct SocketGuard {
            Socket fd;

            ~SocketGuard() {
                closeSocket(fd);
            }
        } guard{fd};

        sockaddr_in address{};

        address.sin_family = AF_INET;
        address.sin_port =
            htons(static_cast<std::uint16_t>(port));

        if (inet_pton(
                AF_INET,
                host.c_str(),
                &address.sin_addr
            ) != 1) {
            throw std::runtime_error(
                "Host must be an IPv4 address"
            );
        }

        if (connect(
                fd,
                reinterpret_cast<sockaddr*>(&address),
                sizeof(address)
            ) != 0) {

            throw std::runtime_error(
                "Failed to connect to coordinator"
            );
        }

        setSocketTimeout(fd, SO_SNDTIMEO, 2);
        setNoDelay(fd);

        std::atomic<bool> running{true};

        std::mutex send_mutex;

        auto stop = [&] {
            running.store(false);
            transport::shutdownSocket(fd);
        };

        auto sendMessage =
            [&](const protocol::json& message) {

                std::lock_guard<std::mutex>
                    lock(send_mutex);

                if (!running.load())
                    return false;

                return transport::sendFrame(fd, message);
            };

        // Register only after the engine is initialized.
        if (!sendMessage(
                protocol::makeReady(
                    worker_id, capacity, batch_capacity, batch_mode)
            )) {
            throw std::runtime_error(
                "Worker registration send failed"
            );
        }

        std::cout
            << "Worker " << worker_id
            << " connected to coordinator "
            << host << ":" << port
            << " backend=" << backend
            << " batch_mode=" << batch_mode
            << " parallel=" << parallel
            << std::endl;

        // This thread is independent of inference execution.
        std::thread heartbeat([&] {
            try {
                while (running.load()) {

                    std::this_thread::sleep_for(500ms);

                    if (!running.load())
                        break;

                    if (!sendMessage(
                            protocol::makeHeartbeat(
                                worker_id
                            )
                        )) {

                        stop();
                        break;
                    }
                }

            } catch (...) {
                stop();
            }
        });

        int exit_code = 0;

        auto sendResult =
            [&](std::uint64_t batch_id, const InferenceResponse& response) {
                if (!sendMessage(protocol::makeResult(batch_id, response))) {
                    throw std::runtime_error("Result send failed");
                }
            };

        // Continuous mode: one engine thread decodes everything; this thread
        // only receives dispatches and queues their requests.
        RequestQueue queue;
        std::mutex batch_of_mutex;
        std::map<std::uint64_t, std::uint64_t> batch_of;  // request -> batch
        std::thread engine_thread;

        if (batch_mode == "continuous") {
            engine_thread = std::thread([&] {
                try {
                    worker.processContinuous(
                        [&](InferenceRequest& next, bool block) {
                            return queue.pop(next, block);
                        },
                        [&](InferenceResponse response) {
                            std::uint64_t batch_id = 0;
                            {
                                std::lock_guard<std::mutex> lock(batch_of_mutex);
                                auto found = batch_of.find(response.request_id);
                                if (found == batch_of.end()) return;
                                batch_id = found->second;
                                batch_of.erase(found);
                            }
                            // A failed send means the coordinator is gone;
                            // stop instead of throwing through the engine.
                            if (!sendMessage(protocol::makeResult(batch_id, response)))
                                stop();
                        });
                } catch (const std::exception& ex) {
                    std::cerr << "Worker engine error: " << ex.what() << std::endl;
                    stop();
                }
            });
        }

        try {
            protocol::json message;

            while (running.load()) {

                if (!transport::readFrame(fd, message))
                    break;

                if (message.at("type") != "dispatch")
                    throw std::runtime_error(
                        "Expected dispatch message"
                    );

                if (message.at("worker_id") != worker_id)
                    throw std::runtime_error(
                        "Dispatch worker ID mismatch"
                    );

                auto batch_id = transport::parseId(
                    message.at("batch_id")
                );

                const auto& items =
                    message.at("requests");

                if (!items.is_array() ||
                    items.empty() ||
                    items.size() >
                        static_cast<std::size_t>(capacity)) {
                    throw std::runtime_error(
                        "Invalid dispatch batch size"
                    );
                }

                RequestBatch requests;

                for (const auto& item : items) {

                    transport::parseId(
                        item.at("request_id")
                    );

                    requests.push_back(
                        protocol::decodeRequest(item)
                    );
                }

                std::cout
                    << "Worker " << worker_id
                    << " processing batch " << batch_id
                    << " size=" << requests.size()
                    << std::endl;

                if (batch_mode == "continuous") {
                    {
                        std::lock_guard<std::mutex> lock(batch_of_mutex);
                        for (const auto& request : requests)
                            batch_of[request.request_id] = batch_id;
                    }
                    for (auto& request : requests)
                        queue.push(std::move(request));
                    continue;
                }

                if (batch_mode == "static") {
                    // All requests decode together; each result is sent the
                    // moment its sequence finishes.
                    worker.processBatchStreaming(
                        requests,
                        [&](InferenceResponse response) {
                            sendResult(batch_id, response);
                        });
                } else {
                    // Artificial delay for concurrency testing.
                    // Never use this for actual benchmarking.
                    if (backend == "mock" &&
                        mock_delay_ms > 0) {

                        std::this_thread::sleep_for(
                            std::chrono::milliseconds(
                                mock_delay_ms
                            )
                        );
                    }

                    auto responses =
                        worker.processBatch(requests);

                    for (const auto& response : responses)
                        sendResult(batch_id, response);
                }

                std::cout
                    << "Worker " << worker_id
                    << " completed batch " << batch_id
                    << std::endl;
            }

        } catch (const std::exception& ex) {
            std::cerr
                << "Worker error: "
                << ex.what() << std::endl;

            exit_code = 1;
        }

        queue.close();
        if (engine_thread.joinable())
            engine_thread.join();

        stop();

        if (heartbeat.joinable())
            heartbeat.join();

        return exit_code;

    } catch (const std::exception& ex) {
        std::cerr << ex.what() << std::endl;
        return 1;
    }
}
