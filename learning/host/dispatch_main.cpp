#include "check_acl.h"
#include "../../layout.h"
#include <cstdio>
#include <exception>
#include <string>
#include <string_view>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <chrono>
#include <thread>

constexpr std::size_t kIpcKeyBytes = 65;

void LaunchDispatchSend(void* token, void* peerWindow, aclrtStream stream);
void LaunchDispatchRecv(void* localwindow, void* output, aclrtStream stream);

static void PublishRecord(const std::filesystem::path& path, std::string_view value)
{
    const auto tempPath = path.string() + ".tmp";
    std::ofstream file(tempPath, std::ios::binary);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file.write(value.data(), static_cast<std::streamsize>(value.size()));
    file.close();
    std::filesystem::rename(tempPath, path);
}

static std::ifstream WaitForFile(const std::filesystem::path& path)
{
    using namespace std::chrono_literals;
    const auto deadline = std::chrono::steady_clock::now() + 30s;

    while (std::chrono::steady_clock::now() < deadline) {
        std::ifstream file(path, std::ios::binary);
        if (file.is_open()) {
            return file;
        }

        std::this_thread::sleep_for(10ms);
    }

    throw std::runtime_error("Timed out waiting for " + path.string());
}

static std::string WaitForRecord(const std::filesystem::path& path)
{
    auto file = WaitForFile(path);
    std::string value;
    if (!(file >> value)) {
        throw std::runtime_error("Empty exchange file: " + path.string());
    }
    return value;
}

static std::array<char, kIpcKeyBytes> ReadWindowKey(const std::filesystem::path& path)
{
    std::array<char, kIpcKeyBytes> key{};
    auto file = WaitForFile(path);
    if (!file.read(key.data(), static_cast<std::streamsize>(key.size())) ||
        file.peek() != std::char_traits<char>::eof()) {
        throw std::runtime_error("IPC window key file must contain exactly 65 bytes");
    }
    return key;
}

int main(int argc, char** argv)
{
    if (argc != 4) {
        std::fprintf(stderr, "Usage: %s <rank> <device> <exchange_dir>\n", argv[0]);
        return 1;
    }

    int status = 0;
    int device = 0;
    int peerDevice = 0;
    bool aclInitialized = false;
    bool deviceSelected = false;
    bool peerAccessEnabled = false;
    bool creatStream = false;
    void* localWindow = nullptr;
    void* tokenGM = nullptr;
    void* outputGM =nullptr;
    std::array<char, kIpcKeyBytes> windowKey{};
    bool windowExported = false;
    aclrtStream stream = nullptr;

    try {
        const int rank = std::stoi(argv[1]);
        if (rank != 0 && rank != 1) {
            throw std::runtime_error("Dispatch rank must be 0 or 1");
        }
        device = std::stoi(argv[2]);
        CheckAcl(aclInit(nullptr), "aclInit");
        aclInitialized = true;
        CheckAcl(aclrtSetDevice(device), "aclrtSetDevice");
        deviceSelected = true;

        std::printf("rank %d selected device %d\n", rank, device);
        CheckAcl(aclrtCreateStream(&stream),"aclrtCreateStream");
        creatStream = true;
        const std::filesystem::path exchangeDir = argv[3];
        PublishRecord(exchangeDir / ("device." + std::to_string(rank)), std::to_string(device));
        peerDevice = std::stoi(WaitForRecord(exchangeDir / ("device." + std::to_string(1 - rank))));
        int32_t canAccessPeer = 0;
        CheckAcl(aclrtDeviceCanAccessPeer(&canAccessPeer, device, peerDevice), "check peer access");
        if (canAccessPeer != 1) {
            throw std::runtime_error("Peer access unavailable from device " + std::to_string(device) +
                                     " to device " + std::to_string(peerDevice));
        }
        CheckAcl(aclrtDeviceEnablePeerAccess(peerDevice, 0), "enable peer access");
        peerAccessEnabled = true;

         const auto tokenBytes = demo::kWidth * sizeof(aclFloat16);
        if (rank == 0) {
            int32_t senderPid = 0;
            std::array<aclFloat16, 16 * 1> hosttoken{};
            for (int k = 0; k < 16; ++k) {
            hosttoken[k] = aclFloatToFloat16(static_cast<float>(k + 1));
            }


            CheckAcl(aclrtMalloc(&tokenGM, tokenBytes, ACL_MEM_MALLOC_HUGE_FIRST), "allocate token");
            CheckAcl(aclrtMemcpy(tokenGM, tokenBytes, hosttoken.data(), tokenBytes, ACL_MEMCPY_HOST_TO_DEVICE),
                    "upload token");

            CheckAcl(aclrtDeviceGetBareTgid(&senderPid), "get sender PID"); // 取得pid
            PublishRecord(exchangeDir / "sender.pid", std::to_string(senderPid));
            const auto peerKey = ReadWindowKey(exchangeDir / "window.key");
            std::printf("rank 0 read %zu bytes of IPC window key\n", peerKey.size());

            void* peerWindow = nullptr;
            CheckAcl(aclrtIpcMemImportByKey(&peerWindow, peerKey.data(),
                                         ACL_RT_IPC_MEM_IMPORT_FLAG_DEFAULT),
                     "import rank 1 receive window");
            std::puts("rank 0 imported rank 1 receive window");

            LaunchDispatchSend(tokenGM,peerWindow,stream);

            CheckAcl(aclrtSynchronizeStream(stream), "wait for dispatch send");
            CheckAcl(aclrtIpcMemClose(peerKey.data()), "close imported receive window");
            PublishRecord(exchangeDir / "sender.done", "done");


        } else {
            std::array<aclFloat16, 16 * 1> hostoutput{};
            CheckAcl(aclrtMallocWithCfg(&localWindow, demo::kWindowBytes,
                                    ACL_MEM_MALLOC_HUGE_FIRST_P2P, nullptr),
                    "allocate receive window");
            CheckAcl(aclrtMemset(localWindow, demo::kWindowBytes, 0, demo::kWindowBytes),
                    "clear receive window");
            CheckAcl(aclrtIpcMemGetExportKey(localWindow, demo::kWindowBytes,
                                windowKey.data(), windowKey.size(),
                                ACL_RT_IPC_MEM_EXPORT_FLAG_DEFAULT),
                                "export receive window");
            windowExported = true;
            int32_t senderPid = std::stoi(WaitForRecord(exchangeDir / "sender.pid"));
            CheckAcl(aclrtIpcMemSetImportPid(windowKey.data(), &senderPid, 1),
            "allow rank 0 to import receive window");
            PublishRecord(exchangeDir / "window.key",
                          std::string_view(windowKey.data(), windowKey.size()));
            std::printf("rank 1 published %zu bytes of IPC window key\n", windowKey.size());

            CheckAcl(aclrtMalloc(&outputGM, tokenBytes, ACL_MEM_MALLOC_HUGE_FIRST), "allocate output");

            LaunchDispatchRecv(localWindow,outputGM,stream);
            CheckAcl(aclrtSynchronizeStream(stream), "wait for dispatch receive");
            CheckAcl(aclrtMemcpy(hostoutput.data(), tokenBytes, outputGM, tokenBytes, ACL_MEMCPY_DEVICE_TO_HOST),
                    "download  token to host");

            WaitForRecord(exchangeDir / "sender.done");
            bool flag = true;
            for(int k = 0;k < 16;k++){
                if(hostoutput[k] != aclFloatToFloat16(static_cast<float>(k + 1))){
                    flag = false;
                    break;
                }
            }
            if (!flag) {
                std::fprintf(stderr, "Dispatch token does not match expected values\n");
                status = 1;
            } else {
                std::puts("Dispatch: all token values match");
            }
        }

    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        status = 1;
    }

    if(creatStream){
        aclrtDestroyStream(stream);
    }// 先销毁stream 再取tokengm：发送 kernel 可能还在通过 stream 读取 tokenGM 启动发送 kernel→ 等 stream 同步成功→ 销毁 stream→ 释放 tokenGM
    if (tokenGM != nullptr){
    aclrtFree(tokenGM);
    }
    if(outputGM != nullptr){
        aclrtFree(outputGM);
    }
    const aclError closeRet = windowExported
        ? aclrtIpcMemClose(windowKey.data())
        : ACL_SUCCESS;

    if (closeRet != ACL_SUCCESS) {
        std::fprintf(stderr, "close receive window failed: %d\n", closeRet);
        status = 1;
    } else if (localWindow != nullptr) {
        aclrtFree(localWindow);
    }
    if (peerAccessEnabled) {
        aclrtDeviceDisablePeerAccess(peerDevice);
    }
    if (deviceSelected) {
        aclrtResetDevice(device);
    }
    if (aclInitialized) {
        aclFinalize();
    }

    return status;
}
