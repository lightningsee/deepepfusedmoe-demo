#pragma once

#include "acl/acl.h"

#include <stdexcept>
#include <string>

// ACL 调用失败时，将操作名、返回码和运行时详情一起抛给上层。
inline void CheckAcl(aclError result, const char* operation)
{
    if (result != ACL_SUCCESS) {
        const char* detail = aclGetRecentErrMsg();
        std::string message = std::string(operation) + " failed: " + std::to_string(result);
        if (detail != nullptr && detail[0] != '\0') {
            message += "\n";
            message += detail;
        }
        throw std::runtime_error(message);
    }
}
