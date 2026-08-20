add_library(vge_plugin STATIC
    src/host.cpp
)
add_library(vge::plugin ALIAS vge_plugin)
target_include_directories(vge_plugin PUBLIC include)
target_link_libraries(vge_plugin PRIVATE vge_warnings ${CMAKE_DL_LIBS})
target_compile_features(vge_plugin PUBLIC cxx_std_23)
