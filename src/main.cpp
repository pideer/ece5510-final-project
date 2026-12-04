#include "config.hpp"
#include "deviceInfo.hpp"
#include "runner.hpp"
#include <iostream>

int main(int argc, char **argv) {
    // parse info request
    if (argc >= 2) {
        if (!std::strcmp(argv[1], "--header")) {
            std::cout << csv_header() << "\n";
            return 0;
        }
        if (!std::strcmp(argv[1], "--info")) {
            int deviceId = (2 <= argc) ? std::stoi(argv[2]) : 0;
            showSystemStats(deviceId);
            return 0;
        }
    }

    // prepare run
    Config cfg;
    try {
        cfg = parse_args(argc, argv);
    } catch (const std::exception &e) {
        std::cerr << "[arg error] " << e.what() << "\n";
        return 1;
    }
    // run test
    return run(cfg);
}
