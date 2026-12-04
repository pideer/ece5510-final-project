#pragma once
#include <cstddef>
#include <cstdint>

enum OpType { INSERT, LOOKUP, DELETE };

struct BatchOp {
    OpType type;
    uint32_t key;
    uint32_t value = 1;
};

constexpr uint32_t EMPTY_KEY = 0xFFFFFFFFu;
constexpr uint32_t TOMBSTONE_KEY = 0xFFFFFFFEu;
constexpr uint32_t NOT_FOUND_VAL = 0xFFFFFFFFu;