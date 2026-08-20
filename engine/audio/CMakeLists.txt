add_library(vge_audio STATIC
    src/audio.cpp
    src/miniaudio_impl.cpp
)
add_library(vge::audio ALIAS vge_audio)
target_include_directories(vge_audio PUBLIC include)
target_include_directories(vge_audio SYSTEM PUBLIC ${miniaudio_SOURCE_DIR})
target_link_libraries(vge_audio PRIVATE vge_warnings)
target_compile_features(vge_audio PUBLIC cxx_std_23)
# miniaudio's impl TU is C-friendly; don't let engine warnings/standards leak.
set_source_files_properties(src/miniaudio_impl.cpp PROPERTIES
    COMPILE_OPTIONS "-w"
    SKIP_PRECOMPILE_HEADERS ON)
target_link_libraries(vge_audio PRIVATE ${CMAKE_DL_LIBS} pthread m)
