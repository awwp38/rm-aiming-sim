/**
 * @file test_utils.cpp
 * @brief Common test utilities
 */
#include "utils/Logger.h"
#include <iostream>

namespace rm_aiming {
namespace test {

void print_separator(const std::string& title) {
    std::cout << "\n";
    std::cout << "========================================\n";
    std::cout << " " << title << "\n";
    std::cout << "========================================\n";
}

void assert_near(float actual, float expected, float tolerance, 
                 const std::string& message) {
    if (std::abs(actual - expected) > tolerance) {
        throw std::runtime_error(message + 
            ": expected " + std::to_string(expected) + 
            ", got " + std::to_string(actual));
    }
}

void assert_true(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message + ": expected true, got false");
    }
}

}  // namespace test
}  // namespace rm_aiming
