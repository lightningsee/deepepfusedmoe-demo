#pragma once

#include <cstdint>

namespace demo {
constexpr uint32_t kWidth = 16;
constexpr uint32_t kRows = 16;
constexpr uint32_t kHalfMatrixElements = kRows * kWidth;
constexpr uint32_t kResultElements = kRows * kWidth;
constexpr uint32_t kFlagWords = 8;  // One 32-byte DataCopy block.
constexpr int32_t kRounds = 2;

// 以下是相对于本 rank 收件窗口起点的字节偏移，每个区域间隔 128 字节。
// 单向 Dispatch 用前两个区域，完整往返样例还用后两个区域。
constexpr uint32_t kDispatchData = 0;
constexpr uint32_t kDispatchReady = 128;
constexpr uint32_t kCombineData = 256;
constexpr uint32_t kCombineReady = 384;
constexpr uint32_t kWindowBytes = 512;
static_assert(kDispatchData + kWidth * sizeof(uint16_t) <= kDispatchReady);
static_assert(kDispatchReady + kFlagWords * sizeof(int32_t) <= kCombineData);
static_assert(kCombineData + kWidth * sizeof(float) <= kCombineReady);
static_assert(kCombineReady + kFlagWords * sizeof(int32_t) <= kWindowBytes);
}  // namespace demo
