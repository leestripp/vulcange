add_library(vge_anim STATIC
    src/animation.cpp
)
add_library(vge::anim ALIAS vge_anim)
target_include_directories(vge_anim PUBLIC include)
target_link_libraries(vge_anim PUBLIC vge::math PRIVATE vge_warnings)
target_compile_features(vge_anim PUBLIC cxx_std_23)
