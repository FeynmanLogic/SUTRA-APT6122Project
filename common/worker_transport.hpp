#pragma once

#include "router/socket_compat.hpp"

#include <nlohmann/json.hpp>
#include <cstdint>
#include <cstring>
#include <string>
#include <stdexcept>

namespace sutra::transport {

using json = nlohmann::json;

constexpr std::uint32_t MAX_FRAME = 1024 * 1024;

inline void shutdownSocket(Socket fd) {
#ifdef _WIN32
    shutdown(fd, SD_BOTH);
#else
    shutdown(fd, SHUT_RDWR);
#endif
}

inline bool readExact(
    Socket fd,
    void* data,
    std::size_t size
) {
    auto* ptr = static_cast<char*>(data);

    while (size > 0) {
        int n = receiveBytes(fd, ptr, size);

        if (n < 0 && socketInterrupted())
            continue;

        if (n <= 0)
            return false;

        ptr += n;
        size -= static_cast<std::size_t>(n);
    }

    return true;
}

inline bool writeExact(
    Socket fd,
    const void* data,
    std::size_t size
) {
    const auto* ptr = static_cast<const char*>(data);

    while (size > 0) {
        int n = sendBytes(fd, ptr, size);

        if (n < 0 && socketInterrupted())
            continue;

        if (n <= 0)
            return false;

        ptr += n;
        size -= static_cast<std::size_t>(n);
    }

    return true;
}

inline bool sendFrame(Socket fd, const json& message) {
    std::string payload = message.dump();

    if (payload.empty() || payload.size() > MAX_FRAME)
        return false;

    std::uint32_t length = htonl(
        static_cast<std::uint32_t>(payload.size())
    );

    // One write per frame: header and body in the same TCP segment(s).
    std::string frame(sizeof(length) + payload.size(), '\0');
    std::memcpy(frame.data(), &length, sizeof(length));
    std::memcpy(frame.data() + sizeof(length), payload.data(), payload.size());
    return writeExact(fd, frame.data(), frame.size());
}

inline bool readFrame(Socket fd, json& message) {
    std::uint32_t network_length = 0;

    if (!readExact(fd, &network_length,
                   sizeof(network_length)))
        return false;

    std::uint32_t length = ntohl(network_length);

    if (length == 0 || length > MAX_FRAME)
        return false;

    std::string payload(length, '\0');

    if (!readExact(fd, payload.data(), length))
        return false;

    message = json::parse(payload);

    if (!message.is_object() ||
        !message.contains("version") ||
        message.at("version") != 1 ||
        !message.contains("type") ||
        !message.at("type").is_string()) {
        throw std::runtime_error("Invalid worker envelope");
    }

    return true;
}

inline std::uint64_t parseId(const json& value) {
    const auto text = value.get<std::string>();

    if (text.empty() ||
        text.find_first_not_of("0123456789")
            != std::string::npos) {
        throw std::runtime_error("Invalid decimal ID");
    }

    std::size_t consumed = 0;
    auto id = std::stoull(text, &consumed);

    if (consumed != text.size() || id == 0)
        throw std::runtime_error("Invalid ID");

    return id;
}

} // namespace sutra::transport