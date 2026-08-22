# Core architecture (Plan §4): game clock, camera, scene graph. No GPU/GLFW
# math-level systems other modules (and tests) can use headless.
add_library(vge_core STATIC
    src/clock.cpp
    src/camera.cpp
    src/scene.cpp
    src/profiler.cpp
    src/scheduler.cpp
)
add_library(vge::core ALIAS vge_core)
target_include_directories(vge_core PUBLIC include)
target_link_libraries(vge_core PUBLIC vge::math vge::async PRIVATE vge_warnings)
target_compile_features(vge_core PUBLIC cxx_std_23)
