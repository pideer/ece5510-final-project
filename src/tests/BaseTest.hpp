#pragma once

#include "Metrics.hpp"
#include "config.hpp"
#include <HashTable.hpp>

class BaseTest {
  public:
    virtual ~BaseTest() = default;

    virtual void setup(const Config &cfg) = 0;

    virtual Metrics run(HashTable &table, const Config &cfg) = 0;

    virtual bool verify(HashTable &table) = 0;

    virtual void end() = 0;
};