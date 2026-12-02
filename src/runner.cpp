#include "runner.hpp"
#include "common/deviceInfo.hpp"
#include <iostream>

using namespace std;

enum LockType { hashCpu, spinGpu, chained, cuckoo, empty, info };

LockType convertType(string input) {
    static const std::unordered_map<string, LockType> table = {
        {"info", LockType::info},
        {"hashCpu", LockType::hashCpu},
        {"spinGpu", LockType::spinGpu},
        {"chained", LockType::chained},
        {"cuckoo", LockType::cuckoo}};
    auto it = table.find(input);
    return (it != table.end()) ? it->second : LockType::empty;
}

int run(const vector<string> &args, const string type) {
    auto ctype = convertType(type);

    switch (ctype) {
    case info: {
        int deviceId = (2 <= args.size()) ? std::stoi(args[2]) : 0;
        showSystemStats(deviceId);
        break;
    }
    case hashCpu:
        /* code */
        break;
    case spinGpu:
        /* code */
        break;
    case chained:
        /* code */
        break;
    case cuckoo:
        /* code */
        break;

    default:
        cout << "early exit\n";
        return 1;
    }
    return 0;
}