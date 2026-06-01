#include "utils/types.h"
#include <iostream>

int main() {
    std::chrono::steady_clock::time_point t = std::chrono::steady_clock::now();
    std::cout << "chrono works!" << std::endl;
    return 0;
}
