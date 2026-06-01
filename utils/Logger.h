/**
 * @file Logger.h
 * @brief Simple logging utility with stream-style operator<< support
 */
#pragma once

#include <iostream>
#include <sstream>
#include <string>
#include <chrono>
#include <ctime>

enum class LogLevel {
    DEBUG, INFO, WARNING, ERROR
};

class Logger {
public:
    inline static LogLevel min_level = LogLevel::INFO;

    template<typename... Args>
    static void log(LogLevel level, Args&&... args) {
        if (level < min_level) return;

        const char* prefix = "UNKNOWN";
        switch (level) {
            case LogLevel::DEBUG:   prefix = "\033[36m[DEBUG]\033[0m"; break;
            case LogLevel::INFO:    prefix = "\033[32m[INFO]\033[0m";  break;
            case LogLevel::WARNING: prefix = "\033[33m[WARN]\033[0m";  break;
            case LogLevel::ERROR:   prefix = "\033[31m[ERROR]\033[0m"; break;
        }

        std::cout << prefix << " ";
        ((std::cout << args), ...);
        std::cout << std::endl;
    }
};

/**
 * @brief Log stream proxy — captures arguments via operator<< and logs on destruction.
 *
 * Supports two idioms:
 *   LOG(INFO);                    // Just the level: logs prefix + timestamp on ;
 *   LOG(INFO) << "hello" << x;    // Stream style: chains via operator<<
 */
class LogStream {
public:
    explicit LogStream(LogLevel level, const char* location)
        : level_(level), location_(location) {}

    // Non-copyable, non-movable
    LogStream(const LogStream&) = delete;
    LogStream& operator=(const LogStream&) = delete;

    // Stream operator — enables: LOG(INFO) << "hello" << x
    template<typename T>
    LogStream& operator<<(const T& value) {
        buffer_ << value;
        return *this;
    }

    // Pointer-to-member support (e.g., std::endl)
    LogStream& operator<<(std::ostream& (*manip)(std::ostream&)) {
        manip(buffer_);
        return *this;
    }

    // Destructor — performs the actual log
    ~LogStream() {
        Logger::log(level_, "[", location_, "] ", buffer_.str());
    }

private:
    LogLevel level_;
    const char* location_;
    std::ostringstream buffer_;
};

// Unqualified log level shorthand — use LOG(INFO) / LOG(WARNING) / LOG(ERROR) / LOG(DEBUG)
// Returns a LogStream that supports operator<< chaining.
// Usage: LOG(INFO) << "value=" << x;
//        LOG(INFO);  // Just logs the location tag
#define LOG(level) LogStream(LogLevel::level, __FILE__ ":" STRINGIZE(__LINE__))

// Helper: convert __LINE__ to string literal
#define STRINGIZE_IMPL(x) #x
#define STRINGIZE(x) STRINGIZE_IMPL(x)
