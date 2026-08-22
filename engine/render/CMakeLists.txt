add_library(vge_render STATIC
    src/frame_graph.cpp
    src/pass_timestamps.cpp
    src/bindless_table.cpp
    src/meshlet.cpp
    src/hiz.cpp
    src/csm.cpp
    src/vsm.cpp
    src/terrain.cpp
    src/meshlet_lod.cpp
)
add_library(vge::render ALIAS vge_render)
target_include_directories(vge_render PUBLIC include)
target_link_libraries(vge_render PUBLIC vge::gpu vge::math PRIVATE meshoptimizer vge_warnings)
target_compile_features(vge_render PUBLIC cxx_std_23)
