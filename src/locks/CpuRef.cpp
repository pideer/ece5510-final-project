#include "locks/CpuRef.hpp"

void CpuRef::execute(const BatchOp *ops, uint32_t *results, size_t count,
                     Metrics &metrics) {
    for (size_t i = 0; i < count; ++i) {
        const auto &op = ops[i];
        switch (op.type) {
        case INSERT: {
            auto [it, inserted] = map_.emplace(op.key, op.value);
            if (!inserted) it->second = op.value;
            results[i] = 1;
            break;
        }
        case LOOKUP: {
            auto it = map_.find(op.key);
            results[i] = (it != map_.end()) ? it->second : NOT_FOUND_VAL;
            break;
        }
        case DELETE: {
            results[i] = static_cast<uint32_t>(map_.erase(op.key));
            break;
        }
        }
    }
}