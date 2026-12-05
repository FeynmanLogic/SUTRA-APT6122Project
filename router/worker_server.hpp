#pragma once

#include "scheduler/scheduler.hpp"
#include "router/socket_compat.hpp"

#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <set>

namespace sutra {

class WorkerServer {
public:
    WorkerServer(Scheduler& scheduler, int port,
                 std::string bind_address = "127.0.0.1");

    ~WorkerServer();

    WorkerServer(const WorkerServer&) = delete;
    WorkerServer& operator=(const WorkerServer&) = delete;

    void start();
    void stop();

private:
    struct Session {
        explicit Session(Socket socket) : fd(socket) {}

        ~Session() {
            closeSocket(fd);
        }

        Socket fd;
        int worker_id{-1};
        std::atomic<bool> closed{false};

        void disconnect();
    };

    struct Reader {
        std::shared_ptr<Session> session;
        std::thread thread;
        std::shared_ptr<std::atomic<bool>> finished;
    };

    Scheduler& scheduler_;
    int port_;
    std::string bind_address_;

    Socket listener_{invalid_socket};
    std::atomic<bool> running_{false};

    std::mutex sessions_mutex_;
    std::map<int, std::shared_ptr<Session>> sessions_;
    std::set<int> used_worker_ids_;

    std::vector<Reader> readers_;

    std::thread accept_thread_;
    std::thread dispatch_thread_;

    void acceptLoop();
    void dispatchLoop();

    void handleWorker(std::shared_ptr<Session> session);

    void removeSession(
        const std::shared_ptr<Session>& session,
        const std::string& reason
    );
};

} // namespace sutra