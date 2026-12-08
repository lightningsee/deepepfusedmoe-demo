#pragma once

#include "acl/acl.h"

#include <stdexcept>
#include <string>

inline void CheckAcl(aclError result, const char* operation)
{
    if (result != ACL_SUCCESS) {
        throw std::runtime_error(std::string(operation) + " failed: " + std::to_string(result));
    }
}
