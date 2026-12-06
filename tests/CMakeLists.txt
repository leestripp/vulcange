include(${CMAKE_SOURCE_DIR}/cmake/VgeShaders.cmake)
vge_compile_shaders(VGE_TEST_SHADERS
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/triangle.vert
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/triangle.frag
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/mesh.vert
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/gbuffer.frag
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/fullscreen.vert
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/lighting.frag
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/present.frag
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/meshlet.task
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/meshlet.mesh
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/hiz_downsample.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/shadow.task
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/shadow.mesh
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/cluster_lights.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/gtao.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/gtao_blur.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/bright_pass.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/bloom_blur.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/composite.frag
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/decal.frag
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/particle_sim.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/particle.vert
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/particle.frag
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/easu_upsample.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/sky_transmittance.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/sky_view.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/sky.frag
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/fog_volume.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/fog_apply.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/vsm_mark.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/vsm_alloc.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/vsm_lighting.frag
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/clouds.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/terrain_height.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/terrain.task
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/terrain.mesh
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/terrain_gbuffer.frag
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/veg_cull.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/veg.vert
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/veg.frag
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/weather_sim.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/weather_stats.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/ui.vert
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/ui_msdf.frag
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/weather.vert
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/weather.frag
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/skinning.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/skinned.vert
)

add_executable(vge_tests
    test_main.cpp
    math_tests.cpp
    async_tests.cpp
    gpu_tests.cpp
    render_tests.cpp
    deferred_tests.cpp
    meshlet_tests.cpp
    shadow_tests.cpp
    clustered_tests.cpp
    gtao_tests.cpp
    post_tests.cpp
    meshlet_lod_tests.cpp
    decal_tests.cpp
    particle_tests.cpp
    upsample_tests.cpp
    sky_tests.cpp
    fog_tests.cpp
    vsm_tests.cpp
    cloud_tests.cpp
    terrain_tests.cpp
    veg_tests.cpp
    weather_tests.cpp
    physics_tests.cpp
    anim_tests.cpp
    gltf_tests.cpp
    demo_asset_tests.cpp
    ui_tests.cpp
    audio_tests.cpp
    plugin_tests.cpp
    config_tests.cpp
    core_tests.cpp
    scene_tests.cpp
    profiler_tests.cpp
    event_tests.cpp
    ecs_tests.cpp
    scheduler_tests.cpp
    input_tests.cpp
    anim_tests.cpp
    ${VGE_TEST_SHADERS}
)
# Test plugins for the hot-reload suite (§17): real .so modules loaded via
# dlopen by plugin_tests.
foreach(p echo_v1 echo_v2 bad_version)
    add_library(test_plugin_${p} MODULE plugins/${p}.cpp)
    target_include_directories(test_plugin_${p} PRIVATE ${CMAKE_SOURCE_DIR}/engine/plugin/include)
    target_compile_features(test_plugin_${p} PRIVATE cxx_std_23)
    set_target_properties(test_plugin_${p} PROPERTIES
        PREFIX ""
        OUTPUT_NAME "${p}"
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/plugins")
endforeach()
add_dependencies(vge_tests test_plugin_echo_v1 test_plugin_echo_v2 test_plugin_bad_version)

target_link_libraries(vge_tests PRIVATE vge::math vge::async vge::platform vge::gpu vge::render vge::physics vge::anim vge::asset vge::ui vge::audio vge::plugin vge::config vge::core doctest::doctest vge_warnings)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(VGE_ASSET_DIR "${CMAKE_BINARY_DIR}/assets")
target_compile_definitions(vge_tests PRIVATE VGE_TEST_PLUGIN_DIR="${CMAKE_CURRENT_BINARY_DIR}/plugins")
add_custom_command(
    OUTPUT "${VGE_ASSET_DIR}/arm.glb"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${VGE_ASSET_DIR}"
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/assets/make_arm_glb.py "${VGE_ASSET_DIR}/arm.glb"
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/assets/make_arm_glb.py
    VERBATIM)
add_custom_target(vge_test_assets DEPENDS "${VGE_ASSET_DIR}/arm.glb")
add_dependencies(vge_tests vge_test_assets)
target_compile_definitions(vge_tests PRIVATE VGE_SHADER_DIR="${CMAKE_BINARY_DIR}/shaders" VGE_ASSET_DIR="${VGE_ASSET_DIR}" VGE_DEMO_ASSET_DIR="${CMAKE_SOURCE_DIR}/app/assets")

include(${doctest_SOURCE_DIR}/scripts/cmake/doctest.cmake)

# Sanitizer suppression files for third-party DSO noise (GLFW's Wayland backend
# loads libdecor-gtk -> gtk/glib/pango/glycin; Mesa driver thread init). Only the
# active sanitizer's env var is set: doctest_discover_tests flattens PROPERTIES
# lists, so a multi-entry ENVIRONMENT gets misparsed as extra key/value pairs.
set(_vge_san_env "")
if(VGE_SANITIZER STREQUAL "address")
    set(_vge_san_env "LSAN_OPTIONS=suppressions=${CMAKE_CURRENT_SOURCE_DIR}/lsan.supp")
elseif(VGE_SANITIZER STREQUAL "thread")
    set(_vge_san_env "TSAN_OPTIONS=suppressions=${CMAKE_CURRENT_SOURCE_DIR}/tsan.supp")
endif()

doctest_discover_tests(vge_tests
    PROPERTIES ENVIRONMENT "${_vge_san_env}"
)
