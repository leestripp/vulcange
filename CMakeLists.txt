cmake_minimum_required(VERSION 3.28)
project(vulcanGE VERSION 0.1.0 LANGUAGES CXX)

# ---- Global settings (Plan §2 / §18.1) ----
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(VGE_BUILD_TESTS "Build vulcanGE test suite" ON)
option(VGE_BUILD_APP   "Build vulcanGE sandbox application" ON)
set(VGE_SANITIZER "" CACHE STRING "Sanitizer preset: address | undefined | thread")
option(VGE_ENABLE_CPPCHECK "Enable the correctness-only cppcheck target" ON)

# ---- Static analysis: first-party correctness checks (not style checks) ----
if(VGE_ENABLE_CPPCHECK)
    find_program(VGE_CPPCHECK_EXECUTABLE NAMES cppcheck REQUIRED)
    # compile_commands.json supplies the real GCC C++23 flags. Do not override
    # --std: cppcheck 2.19 does not advertise a c++23 --std value itself.
    set(_vge_cppcheck_args
        --project=${CMAKE_BINARY_DIR}/compile_commands.json
        --cppcheck-build-dir=${CMAKE_BINARY_DIR}/cppcheck
        --enable=warning,performance,portability
        --suppress=*:*_deps/*
        --inline-suppr
        --error-exitcode=1
        --template=gcc
        --quiet)
    add_custom_target(vge_cppcheck
        COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/cppcheck
        COMMAND ${VGE_CPPCHECK_EXECUTABLE} ${_vge_cppcheck_args}
                --file-filter=${CMAKE_SOURCE_DIR}/engine/*
        COMMAND ${VGE_CPPCHECK_EXECUTABLE} ${_vge_cppcheck_args}
                --file-filter=${CMAKE_SOURCE_DIR}/app/*
        COMMAND ${VGE_CPPCHECK_EXECUTABLE} ${_vge_cppcheck_args}
                --file-filter=${CMAKE_SOURCE_DIR}/tests/*
        COMMENT "Running correctness-only cppcheck on first-party C++ sources"
        USES_TERMINAL
        VERBATIM)
endif()

# ---- Warning policy: zero warnings tolerated (Plan §19) ----
add_library(vge_warnings INTERFACE)
target_compile_options(vge_warnings INTERFACE
    $<$<CXX_COMPILER_ID:GNU,Clang>:
        -Wall -Wextra -Wpedantic -Werror
        -Wconversion -Wsign-conversion -Wold-style-cast
        -Wno-missing-field-initializers> # Vulkan designated-init idiom
)

# ---- Sanitizer presets (Plan §16.4) ----
if(VGE_SANITIZER)
    message(STATUS "vulcanGE: sanitizer enabled -> ${VGE_SANITIZER}")
    add_compile_options(-fsanitize=${VGE_SANITIZER} -fno-omit-frame-pointer)
    add_link_options(-fsanitize=${VGE_SANITIZER})
endif()

# ---- Third-party: VulkanMemoryAllocator (Plan §16 VMA budgets/tracking) ----
include(FetchContent)
FetchContent_Declare(vma
    GIT_REPOSITORY https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator.git
    GIT_TAG        v3.3.0
    GIT_SHALLOW    TRUE)
set(VMA_STATIC_VULKAN_FUNCTIONS OFF CACHE BOOL "" FORCE)
set(VMA_DYNAMIC_VULKAN_FUNCTIONS ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(vma)

# ---- Third-party: meshoptimizer (Plan §7.2 meshlet cluster LOD) ----
FetchContent_Declare(meshoptimizer
    GIT_REPOSITORY https://github.com/zeux/meshoptimizer.git
    GIT_TAG        v1.2
    GIT_SHALLOW    TRUE)
FetchContent_MakeAvailable(meshoptimizer)

# ---- Third-party: Jolt Physics (Plan §11.2, MIT) ----
FetchContent_Declare(jolt
    GIT_REPOSITORY https://github.com/jrouwe/JoltPhysics.git
    GIT_TAG        v5.3.0
    GIT_SHALLOW    TRUE
    SOURCE_SUBDIR  Build)
set(DOUBLE_PRECISION OFF CACHE BOOL "" FORCE)
set(GENERATE_DEBUG_SYMBOLS OFF CACHE BOOL "" FORCE)
set(ENABLE_ALL_WARNINGS OFF CACHE BOOL "" FORCE) # vge_warnings governs our code
set(CPP_RTTI_ENABLED ON CACHE BOOL "" FORCE) # we derive from JPH::JobSystemWithBarrier
FetchContent_MakeAvailable(jolt)
# Jolt headers must not trip the -Werror policy when consumed.
get_target_property(JOLT_INCLUDE_DIRS Jolt INTERFACE_INCLUDE_DIRECTORIES)
set_target_properties(Jolt PROPERTIES
    INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "${JOLT_INCLUDE_DIRS}")

# ---- Third-party: fastgltf (Plan §12/§13 glTF 2.0 scene import) ----
FetchContent_Declare(fastgltf
    GIT_REPOSITORY https://github.com/spnda/fastgltf.git
    GIT_TAG        v0.9.0
    GIT_SHALLOW    TRUE)
set(FASTGLTF_COMPILE_AS_CPP20 ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(fastgltf)
get_target_property(FASTGLTF_INCLUDE_DIRS fastgltf INTERFACE_INCLUDE_DIRECTORIES)
set_target_properties(fastgltf PROPERTIES
    INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "${FASTGLTF_INCLUDE_DIRS}")

# ---- Third-party: msdfgen (Plan §15.2 MSDF text) ----
FetchContent_Declare(msdfgen
    GIT_REPOSITORY https://github.com/Chlumsky/msdfgen.git
    GIT_TAG        v1.12
    GIT_SHALLOW    TRUE)
set(MSDFGEN_USE_VCPKG OFF CACHE BOOL "" FORCE)
set(MSDFGEN_USE_SKIA OFF CACHE BOOL "" FORCE)
set(MSDFGEN_STANDALONE OFF CACHE BOOL "" FORCE)
set(MSDFGEN_DISABLE_SVG ON CACHE BOOL "" FORCE)
set(MSDFGEN_DISABLE_PNG ON CACHE BOOL "" FORCE)
set(MSDFGEN_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(msdfgen)
foreach(tgt msdfgen msdfgen-ext)
    if(TARGET ${tgt})
        get_target_property(_inc ${tgt} INTERFACE_INCLUDE_DIRECTORIES)
        if(_inc)
            set_target_properties(${tgt} PROPERTIES
                INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "${_inc}")
        endif()
    endif()
endforeach()

# ---- Third-party: miniaudio (Plan §14.1 spatial audio) ----
FetchContent_Declare(miniaudio
    GIT_REPOSITORY https://github.com/mackron/miniaudio.git
    GIT_TAG        0.11.22
    GIT_SHALLOW    TRUE)
FetchContent_MakeAvailable(miniaudio)

add_subdirectory(engine/math)
add_subdirectory(engine/core)
add_subdirectory(engine/async)
add_subdirectory(engine/platform)
add_subdirectory(engine/gpu)
add_subdirectory(engine/render)
add_subdirectory(engine/physics)
add_subdirectory(engine/anim)
add_subdirectory(engine/asset)
add_subdirectory(engine/ui)
add_subdirectory(engine/audio)
add_subdirectory(engine/plugin)
add_subdirectory(engine/config)

if(VGE_BUILD_APP)
    add_subdirectory(app)
endif()

if(VGE_BUILD_TESTS)
    include(FetchContent)
    FetchContent_Declare(doctest
        GIT_REPOSITORY https://github.com/doctest/doctest.git
        GIT_TAG        v2.4.12
        GIT_SHALLOW    TRUE)
    FetchContent_MakeAvailable(doctest)

    enable_testing()
    add_subdirectory(tests)
endif()
