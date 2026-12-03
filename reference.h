#pragma once

#include "layout.h"

#include <array>

namespace demo {
inline int InputValue(int rank, int round, uint32_t col)
{
    return 1 + static_cast<int>(col) + 20 * rank + 40 * (round - 1);
}

inline int WeightValue(int expertRank, uint32_t row, uint32_t col)
{
    if (row == col) {
        return 2 + expertRank;
    }
    return row == (col + 1) % kWidth ? -(1 + expertRank) : 0;
}

inline std::array<float, kWidth> Reference(int sourceRank, int round)
{
    const int expertRank = 1 - sourceRank;
    std::array<float, kWidth> output{};
    for (uint32_t col = 0; col < kWidth; ++col) {
        int sum = 0;
        for (uint32_t k = 0; k < kWidth; ++k) {
            sum += InputValue(sourceRank, round, k) * WeightValue(expertRank, k, col);
        }
        output[col] = static_cast<float>(sum);
    }
    return output;
}
}  // namespace demo
