add_library(vge_physics STATIC
    src/physics.cpp
)
add_library(vge::physics ALIAS vge_physics)
target_include_directories(vge_physics PUBLIC include)
# Jolt is PRIVATE: its INTERFACE_COMPILE_OPTIONS (-mavx2/-mfma/...) must not
# leak into other TUs — mixing ISA levels across TUs breaks the alignment
# contract of over-aligned math types (alignas(64) Matrix4x4) passed by
# value across TUs (the linker picks one inline copy of operator*; an
# AVX2-compiled copy faults on a 16-aligned sret slot from a non-AVX2
# caller). The pimpl header keeps Jolt types out of the public API.
target_link_libraries(vge_physics PUBLIC vge::async vge::math PRIVATE Jolt vge_warnings)
target_compile_features(vge_physics PUBLIC cxx_std_23)
