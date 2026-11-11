#include "physics/constant_upload_cache.h"

#include <array>
#include <stdexcept>

using cressim::neo::physics::ConstantUploadCache;
int main()
{
    auto check = [](bool value) {
        if (!value)
            throw std::runtime_error("Stale GPU constants reused");
    };
    ConstantUploadCache cache;
    int contextA, contextB, bufferA, bufferB;
    const std::array<unsigned, 4> ordinary{0, 6, 100, 0}, barrier{1, 6, 100, 0};
    check(!cache.contains(&contextA, 0, &bufferA, ordinary.data(), sizeof(ordinary)));
    cache.record(&contextA, 0, &bufferA, ordinary.data(), sizeof(ordinary));
    check(cache.contains(&contextA, 0, &bufferA, ordinary.data(), sizeof(ordinary)));
    check(!cache.contains(&contextA, 1, &bufferA, ordinary.data(), sizeof(ordinary)));
    check(!cache.contains(&contextB, 0, &bufferA, ordinary.data(), sizeof(ordinary)));
    check(!cache.contains(&contextA, 0, &bufferB, ordinary.data(), sizeof(ordinary)));
    check(!cache.contains(&contextA, 0, &bufferA, barrier.data(), sizeof(barrier)));
    cache.record(&contextA, 0, &bufferA, barrier.data(), sizeof(barrier));
    check(!cache.contains(&contextA, 0, &bufferA, ordinary.data(), sizeof(ordinary)));
    check(cache.contains(&contextA, 0, &bufferA, barrier.data(), sizeof(barrier)));
    // Restoring ordinary solving after a barrier needs a new allocation, even
    // though those ordinary bytes were uploaded earlier in the same frame.
    cache.record(&contextA, 0, &bufferA, ordinary.data(), sizeof(ordinary));
    check(cache.contains(&contextA, 0, &bufferA, ordinary.data(), sizeof(ordinary)));
    check(!cache.contains(&contextA, 0, &bufferA, ordinary.data(), sizeof(unsigned)));
    cache.clear();
    check(!cache.contains(&contextA, 0, &bufferA, ordinary.data(), sizeof(ordinary)));
}
