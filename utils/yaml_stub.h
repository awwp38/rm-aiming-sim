/**
 * @file yaml_stub.h
 * @brief Minimal YAML parser stub - reads simple YAML files without yaml-cpp dependency.
 *        Implements only the subset used by the armor aiming pipeline config files.
 */
#pragma once

#include <string>
#include <fstream>
#include <sstream>
#include <map>
#include <vector>
#include <stdexcept>
#include <type_traits>

namespace YAML {

// Forward declarations
class Node;
class Emitter;

// Minimal string-to-type conversion helper
inline std::string trim(const std::string& s) {
    size_t start = s.find_first_not_of(" \t\r\n");
    if (start == std::string::npos) return "";
    size_t end = s.find_last_not_of(" \t\r\n");
    return s.substr(start, end - start + 1);
}

inline bool starts_with(const std::string& s, const std::string& prefix) {
    return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

// Minimal Node implementation for reading simple YAML config files.
// Key design: NO template specialization inside class scope (illegal in C++17).
// Type dispatch is handled by as<T>() via static_cast inside each supported branch.
class Node {
public:
    Node() : type_(NodeType::Null) {}

    explicit Node(const std::string& content) {
        parse_string(content);
    }

    bool IsMap() const { return type_ == NodeType::Map; }
    bool IsSequence() const { return type_ == NodeType::Sequence; }
    bool IsScalar() const { return type_ == NodeType::Scalar; }
    bool IsNull() const { return type_ == NodeType::Null; }

    Node& operator[](const std::string& key) {
        if (type_ == NodeType::Null) type_ = NodeType::Map;
        return map_[key];
    }

    const Node& operator[](const std::string& key) const {
        static Node null_node;
        auto it = map_.find(key);
        return (it != map_.end()) ? it->second : null_node;
    }

    Node& operator[](size_t i) {
        if (type_ == NodeType::Null) type_ = NodeType::Sequence;
        return sequence_[i];
    }

    const Node& operator[](size_t i) const {
        static Node null_node;
        return (i < sequence_.size()) ? sequence_[i] : null_node;
    }

    // Boolean check — node is truthy if it exists and is non-null.
    // Required for: if (node["key"]) { ... }
    explicit operator bool() const {
        return type_ != NodeType::Null;
    }

    // as<T>() — converts the scalar value to type T.
    // Only std::string, float, int, bool are supported.
    // Uses static_cast inside a shared code path — C++17 compatible.
    template<typename T>
    T as() const {
        return as_impl(static_cast<T*>(nullptr));
    }

    // as<T>(default_val) — returns default_val if conversion fails.
    template<typename T>
    T as(const T& default_val) const {
        try {
            return as_impl(static_cast<T*>(nullptr));
        } catch (...) {
            return default_val;
        }
    }

    size_t size() const {
        if (type_ == NodeType::Sequence) return sequence_.size();
        if (type_ == NodeType::Map) return map_.size();
        return 0;
    }

    std::string scalar() const { return scalar_value_; }

private:
    enum class NodeType { Null, Map, Sequence, Scalar };

    NodeType type_;
    std::map<std::string, Node> map_;
    std::vector<Node> sequence_;
    std::string scalar_value_;

    // Helper: convert scalar_value_ to the requested type.
    // All branches handle the conversion explicitly — no template specialization.
    template<typename T>
    T as_impl(T*) const {
        // Default: unsupported type. Users should use the explicit overloads below.
        static_assert(sizeof(T) == 0, "as<T>: unsupported type. Use as<std::string>(), as<float>(), as<int>(), or as<bool>()");
        return T{};
    }

    // Explicit overloads for each supported type — C++17 safe (no class-scope specialization).
    std::string as_impl(std::string*) const { return scalar_value_; }
    float as_impl(float*) const { return std::stof(scalar_value_); }
    int as_impl(int*) const { return std::stoi(scalar_value_); }
    bool as_impl(bool*) const {
        std::string v = scalar_value_;
        for (auto& c : v) c = static_cast<char>(std::tolower(c));
        return v == "true" || v == "yes" || v == "1" || v == "on";
    }

    void parse_string(const std::string& content) {
        std::istringstream iss(content);
        std::string line;
        Node* root = this;
        root->type_ = NodeType::Map;

        std::map<int, Node*> indent_map;
        indent_map[0] = root;

        while (std::getline(iss, line)) {
            std::string trimmed = trim(line);
            if (trimmed.empty() || starts_with(trimmed, "#")) continue;

            int indent = 0;
            for (char c : line) {
                if (c == ' ') indent++;
                else if (c == '\t') indent += 4;
                else break;
            }

            Node* parent = root;
            if (indent > 0) {
                int prev_indent = indent - 1;
                while (prev_indent >= 0 && indent_map.find(prev_indent) == indent_map.end())
                    prev_indent--;
                if (prev_indent >= 0 && indent_map.find(prev_indent) != indent_map.end())
                    parent = indent_map[prev_indent];
            }

            if (starts_with(trimmed, "- ")) {
                std::string value = trim(trimmed.substr(2));
                if (!value.empty() && value.find(':') == std::string::npos &&
                    value.find('#') == std::string::npos) {
                    parent->type_ = NodeType::Sequence;
                    Node item;
                    item.type_ = NodeType::Scalar;
                    item.scalar_value_ = value;
                    parent->sequence_.push_back(item);
                } else if (parent->type_ != NodeType::Sequence) {
                    parent->type_ = NodeType::Sequence;
                }
                indent_map[indent] = parent;
            } else {
                size_t colon_pos = trimmed.find(':');
                if (colon_pos != std::string::npos) {
                    std::string key = trim(trimmed.substr(0, colon_pos));
                    std::string value = trim(trimmed.substr(colon_pos + 1));

                    Node& child = (*parent)[key];

                    if (!value.empty() && value.find('#') == std::string::npos) {
                        child.type_ = NodeType::Scalar;
                        child.scalar_value_ = value;
                    } else {
                        child.type_ = NodeType::Map;
                    }
                    indent_map[indent] = &child;
                }
            }
        }
    }
};

inline Node LoadFile(const std::string& filepath) {
    std::ifstream file(filepath);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open file: " + filepath);
    }
    std::stringstream buffer;
    buffer << file.rdbuf();
    return Node(buffer.str());
}

inline Node Load(const std::string& content) {
    return Node(content);
}

} // namespace YAML
