#pragma once
#include <cstddef>
#include <cstdint>

enum OpsType { INSERT, LOOKUP, Delete };

struct BatchOp {
    OpsType type;
    uint32_t key;
    uint32_t value = 1;
};

constexpr uint32_t EMPTY_KEY = 0xFFFFFFFFu;
constexpr uint32_t TOMBSTONE_KEY = 0xFFFFFFFEu;
constexpr uint32_t NOT_FOUND_VAL = 0xFFFFFFFFu;