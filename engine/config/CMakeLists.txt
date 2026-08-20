add_library(vge_config STATIC
    src/config.cpp
)
add_library(vge::config ALIAS vge_config)
target_include_directories(vge_config PUBLIC include)
target_link_libraries(vge_config PRIVATE vge_warnings)
target_compile_features(vge_config PUBLIC cxx_std_23)
