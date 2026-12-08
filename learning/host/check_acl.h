#pragma once

#include "acl/acl.h"

#include <stdexcept>
#include <string>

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
