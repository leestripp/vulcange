add_library(vge_ui STATIC
    src/ui.cpp
)
add_library(vge::ui ALIAS vge_ui)
target_include_directories(vge_ui PUBLIC include)
target_link_libraries(vge_ui PUBLIC vge::math PRIVATE msdfgen-core msdfgen-ext vge_warnings)
target_compile_features(vge_ui PUBLIC cxx_std_23)
