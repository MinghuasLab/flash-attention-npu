#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace fa950_host {

// The camodel simulator loads libruntime_camodel.so / libnpu_drv_camodel.so,
// which do not implement ASYNCDMA SQEs, so non_blocking H2D copies hang there.
inline bool CamodelLoaded()
{
    const char* preload = std::getenv("LD_PRELOAD");
    if (preload != nullptr && std::strstr(preload, "camodel") != nullptr) {
        return true;
    }
    std::FILE* maps = std::fopen("/proc/self/maps", "r");
    if (maps == nullptr) {
        return false;
    }
    char line[512];
    bool found = false;
    while (std::fgets(line, sizeof(line), maps) != nullptr) {
        if (std::strstr(line, "camodel") != nullptr) {
            found = true;
            break;
        }
    }
    std::fclose(maps);
    return found;
}

// Keep pinned + non_blocking H2D on real hardware; fall back to the original
// pageable synchronous copy on camodel or when FA_DISABLE_ASYNC_H2D is set.
inline bool AsyncH2DEnabled()
{
    static const bool enabled = [] {
        const char* disable = std::getenv("FA_DISABLE_ASYNC_H2D");
        if (disable != nullptr && disable[0] != '\0' && std::strcmp(disable, "0") != 0) {
            return false;
        }
        return !CamodelLoaded();
    }();
    return enabled;
}

} // namespace fa950_host
