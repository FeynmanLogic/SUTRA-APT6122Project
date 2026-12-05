#include "router/worker_server.hpp"
#include "common/worker_protocol.hpp"
#include "common/worker_transport.hpp"

#include <iostream>
#include <stdexcept>
#include <utility>

namespace sutra {

using protocol::json;

void WorkerServer::Session::disconnect() {
    if (!closed.exchange(true)) {
        transport::shutdownSocket(fd);
    }
}

WorkerServer::WorkerServer(
    Scheduler& scheduler,
    int port,
    std::string bind_address
)
    : scheduler_(scheduler),
      port_(port),
      bind_address_(std::move(bind_address)) {}

WorkerServer::~WorkerServer() {
    stop();
}

void WorkerServer::start() {
    if (running_.load())
        return;

    listener_ = socket(AF_INET, SOCK_STREAM, 0);

    if (listener_ == invalid_socket)
        throw std::runtime_error(
            "Worker listener socket failed"
        );

    try {
        int opt = 1;

        setsockopt(
            listener_,
            SOL_SOCKET,
            SO_REUSEADDR,
            reinterpret_cast<const char*>(&opt),
            sizeof(opt)
        );

        sockaddr_in address{};

        address.sin_family = AF_INET;
        address.sin_port =
            htons(static_cast<std::uint16_t>(port_));

        if (inet_pton(
                AF_INET,
                bind_address_.c_str(),
                &address.sin_addr
            ) != 1) {
            throw std::runtime_error(
                "Invalid worker bind address"
            );
        }

        if (bind(
                listener_,
                reinterpret_cast<sockaddr*>(&address),
                sizeof(address)
            ) != 0) {
            throw std::runtime_error(
                "Worker listener bind failed"
            );
        }

        if (listen(listener_, 32) != 0)
            throw std::runtime_error(
                "Worker listener listen failed"
            );

        running_.store(true);

        accept_thread_ = std::thread(
            &WorkerServer::acceptLoop, this
        );

        dispatch_thread_ = std::thread(
            &WorkerServer::dispatchLoop, this
        );

        std::cout
            << "Worker server listening on "
            << bind_address_ << ":" << port_
            << std::endl;

    } catch (...) {
        stop();
        throw;
    }
}

void WorkerServer::stop() {
    running_.store(false);

    scheduler_.shutdown();

    if (accept_thread_.joinable())
        accept_thread_.join();

    // Also disconnect sessions that have not registered.
    for (auto& reader : readers_) {
        reader.session->disconnect();
    }

    {
        std::lock_guard<std::mutex> lock(sessions_mutex_);

        for (auto& entry : sessions_)
            entry.second->disconnect();
    }

    if (dispatch_thread_.joinable())
        dispatch_thread_.join();

    for (auto& reader : readers_) {
        if (reader.thread.joinable())
            reader.thread.join();
    }

    readers_.clear();

    {
        std::lock_guard<std::mutex> lock(sessions_mutex_);
        sessions_.clear();
    }

    if (listener_ != invalid_socket) {
        closeSocket(listener_);
        listener_ = invalid_socket;
    }
}

void WorkerServer::acceptLoop() {
    while (running_.load()) {

        // Reclaim completed connection threads.
        for (auto it = readers_.begin();
             it != readers_.end();) {

            if (it->finished->load()) {
                if (it->thread.joinable())
                    it->thread.join();

                it = readers_.erase(it);
            } else {
                ++it;
            }
        }

        fd_set readable;

        FD_ZERO(&readable);
        FD_SET(listener_, &readable);

        timeval timeout{};
        timeout.tv_usec = 200000;

        int ready = select(
            static_cast<int>(listener_ + 1),
            &readable,
            nullptr,
            nullptr,
            &timeout
        );

        if (ready < 0) {
            if (socketInterrupted())
                continue;

            break;
        }

        if (ready == 0)
            continue;

        Socket fd = accept(
            listener_, nullptr, nullptr
        );

        if (fd == invalid_socket)
            continue;

        if (readers_.size() >= 32) {
            closeSocket(fd);
            continue;
        }

        setSocketTimeout(fd, SO_RCVTIMEO, 5);
        setSocketTimeout(fd, SO_SNDTIMEO, 2);
        setNoDelay(fd);

        std::shared_ptr<Session> session;

        try {
            session = std::make_shared<Session>(fd);

            auto finished =
                std::make_shared<std::atomic<bool>>(false);

            readers_.push_back(
                {session, std::thread{}, finished}
            );

            try {
                readers_.back().thread = std::thread(
                    [this, session, finished] {
                        handleWorker(session);
                        finished->store(true);
                    }
                );
            } catch (...) {
                readers_.pop_back();
                throw;
            }

        } catch (const std::exception& ex) {
            if (session)
                session->disconnect();
            else
                closeSocket(fd);

            std::cerr
                << "Worker connection error: "
                << ex.what() << std::endl;
        }
    }
}

void WorkerServer::removeSession(
    const std::shared_ptr<Session>& session,
    const std::string& reason
) {
    {
        std::lock_guard<std::mutex> lock(sessions_mutex_);

        auto it = sessions_.find(session->worker_id);

        // Compare the actual session object, not just its ID.
        // Old connections cannot remove replacement workers.
        if (it != sessions_.end() &&
            it->second == session) {

            scheduler_.removeWorker(
                session->worker_id, reason
            );

            sessions_.erase(it);

            std::cout
                << "Worker disconnected: "
                << session->worker_id
                << " (" << reason << ")"
                << std::endl;
        }
    }

    session->disconnect();
}

void WorkerServer::handleWorker(
    std::shared_ptr<Session> session
) {
    std::string reason = "Connection closed";

    try {
        json message;

        if (!transport::readFrame(session->fd, message))
            throw std::runtime_error(
                "Missing worker registration"
            );

        if (message.at("type") != "ready")
            throw std::runtime_error(
                "Expected ready message"
            );

        if (!message.at("worker_id").is_number_integer() ||
            message.at("worker_id") < 0 ||
            message.at("worker_id") > 2147483647) {
            throw std::runtime_error("Invalid worker ID");
        }

        int id = message.at("worker_id").get<int>();

        auto capacity = [&](const char* name) {
            const auto& value = message.at(name);

            if (!value.is_number_integer() ||
                value < 1 || value > 1024) {
                throw std::runtime_error(
                    "Invalid worker capacity"
                );
            }

            return value.get<std::size_t>();
        };

        WorkerRegistration registration{
            id,
            capacity("request_capacity"),
            capacity("max_batch_size"),
            capacity("batch_capacity")
        };

        // A continuous-batching worker may hold several batches at once,
        // but never more batches than request slots.
        if (registration.batch_capacity >
                registration.request_capacity ||
            registration.max_batch_size >
                registration.request_capacity) {
            throw std::runtime_error(
                "Unsupported worker capacity"
            );
        }

        {
            std::lock_guard<std::mutex> lock(sessions_mutex_);

            if (!running_.load())
                throw std::runtime_error(
                    "Coordinator stopping"
                );

            if (used_worker_ids_.count(id))
                throw std::runtime_error(
                    "Worker ID already used; choose a new ID"
                );

            used_worker_ids_.insert(id);
            session->worker_id = id;
            sessions_.emplace(id, session);

            if (!scheduler_.registerWorker(registration)) {
                sessions_.erase(id);

                throw std::runtime_error(
                    "Scheduler registration failed"
                );
            }
        }

        const std::string batch_mode =
            message.contains("batch_mode") &&
                    message.at("batch_mode").is_string()
                ? message.at("batch_mode").get<std::string>()
                : std::string("sequential");

        std::cout
            << "Worker registered: " << id
            << " capacity="
            << registration.request_capacity
            << " batch_capacity="
            << registration.batch_capacity
            << " batch_mode=" << batch_mode
            << std::endl;

        while (running_.load() &&
               !session->closed.load()) {

            if (!transport::readFrame(
                    session->fd, message
                )) {
                break;
            }

            const auto type =
                message.at("type").get<std::string>();

            if (message.at("worker_id") != id)
                throw std::runtime_error(
                    "Worker ID mismatch"
                );

            std::lock_guard<std::mutex>
                lock(sessions_mutex_);

            auto current = sessions_.find(id);

            if (current == sessions_.end() ||
                current->second != session) {
                reason = "Stale worker session";
                break;
            }

            if (type == "heartbeat") {
                if (!scheduler_.heartbeat(id)) {
                    reason = "Scheduler retired worker";
                    break;
                }

            } else if (type == "result") {

                auto batch_id = transport::parseId(
                    message.at("batch_id")
                );

                const auto& body =
                    message.at("response");

                transport::parseId(body.at("request_id"));

                auto response =
                    protocol::decodeResponse(body);

                if (response.worker_id != id)
                    throw std::runtime_error(
                        "Response worker ID mismatch"
                    );

                if (!scheduler_.complete(
                        batch_id,
                        id,
                        std::move(response)
                    )) {

                    std::cerr
                        << "Rejected result from worker "
                        << id
                        << " batch " << batch_id
                        << std::endl;
                }

            } else {
                throw std::runtime_error(
                    "Unknown worker message"
                );
            }
        }

    } catch (const std::exception& ex) {
        reason = ex.what();
    }

    removeSession(session, reason);
}

void WorkerServer::dispatchLoop() {
    while (running_.load()) {

        auto batch = scheduler_.waitForDispatch();

        if (!batch)
            break;

        std::shared_ptr<Session> session;

        {
            std::lock_guard<std::mutex>
                lock(sessions_mutex_);

            auto it = sessions_.find(batch->worker_id);

            if (it != sessions_.end())
                session = it->second;
        }

        if (!session)
            continue;

        try {
            auto message = protocol::makeDispatch(
                batch->batch_id,
                batch->worker_id,
                batch->requests
            );

            if (session->closed.load() ||
                !transport::sendFrame(
                    session->fd, message
                )) {

                removeSession(
                    session,
                    "Dispatch send failed"
                );

                continue;
            }

            std::cout
                << "Dispatched batch "
                << batch->batch_id
                << " to worker "
                << batch->worker_id
                << " requests="
                << batch->requests.size()
                << std::endl;

        } catch (const std::exception& ex) {
            removeSession(session, ex.what());
        }
    }
}

} // namespace sutra