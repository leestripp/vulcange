add_library(vge_asset STATIC
    src/gltf.cpp
)
add_library(vge::asset ALIAS vge_asset)
target_include_directories(vge_asset PUBLIC include)
# fastgltf PRIVATE: its headers stay in the implementation; public API uses
# only std + vge::anim types.
target_link_libraries(vge_asset PUBLIC vge::anim PRIVATE fastgltf vge_warnings)
target_compile_features(vge_asset PUBLIC cxx_std_23)
