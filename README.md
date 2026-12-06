# vulcanGE

**vulcanGE** is an early-stage, Linux-native game engine prototype written in
C++23 and built around Vulkan 1.3. The repository combines reusable engine
modules, a real-time sandbox, and a large doctest/CTest suite with GPU pixel
readback tests.

The project is data-oriented and test-driven: custom math and concurrency,
explicit Vulkan resource ownership, Jolt physics, glTF skeletal animation,
MSDF UI, spatial audio, native C++ plugins, and deterministic core systems.
It is not yet a complete game engine or editor.

> **Design vs. implementation:** [`Plan.md`](Plan.md) is the long-term
> architecture and roadmap, not a list of finished features. This README
> describes what is in the tree today. Contributor and agent-specific rules are
> in [`AGENTS.md`](AGENTS.md).

## Current implementation

| Area | What is present |
| --- | --- |
| Math | Header-only vectors, 64-byte-aligned matrices, quaternions, SIMD paths, and Vulkan infinite reverse-Z projections. |
| Core | Fixed-timestep `GameClock`, camera, flat scene hierarchy, archetype ECS, dependency-aware scheduler, typed/coroutine event bus, and CPU profiler. |
| Async | Work-stealing task pool, external submission, coroutine tasks, and parallel-for helpers. |
| Platform | GLFW 3.4 window/input integration, action contexts and rebinding, and deterministic input recording/replay. |
| Vulkan | Instance/device/swapchain wrappers, VMA allocation, buffers/images, commands, synchronization, pipelines, frame graph, bindless tables, and pass timestamps. |
| Rendering | Meshlet/LOD, Hi-Z, CSM, VSM, and terrain infrastructure. Executable integration tests cover deferred lighting, GTAO, decals, particles, EASU upsampling, sky, fog, clouds, vegetation, and weather. |
| Animation | Named multi-clip glTF import/selection, reusable local-pose sampling/blending, timed `PoseCrossfade` transitions, hierarchical composition, and GPU Linear Blend Skinning (LBS). |
| Physics | Jolt rigid bodies integrated with the task system, fixed stepping, interpolation, impulses, and engine-side handle validation. |
| UI & audio | MSDF font atlas/layout and 2D batches; miniaudio clips, buses, ducking, spatial voices, and occlusion filtering with a headless path. |
| Extensibility | Versioned C ABI for native C++23 plugins, hot reload with state preservation/rollback, typed cvars, config persistence, and a developer console. |
| Sandbox | Three animated glTF characters, meshlet/deferred rendering, CSM, physics balls, HUD/console, profiler counters, audio, and screenshot hooks. |

Many rendering pipelines currently live in `tests/` and their GLSL shaders;
the sandbox integrates a representative subset rather than every tested
feature. The Blender editor/cooker, VFS/streaming stack, reflection/save games,
DQS/IK, and other items in `Plan.md` remain roadmap work.

### Animation blending status

The runtime blends independent `LocalPose` objects with clamped weights and
shortest-path normalized rotations before hierarchy/inverse-bind composition.
`PoseCrossfade` provides fixed-dt linear/smooth-step transitions and interruption
from the displayed pose. `AnimationPlayer` adds named clip selection, looping
and one-shot playback, exact final-key clamping, and interruptible crossfades.

Each `SkinnedScene` retains every imported `AnimationClip`. Source names are
stable runtime IDs (unnamed clips become `animation_N`), duplicate names are
rejected, and `select_clip()` switches the active clip without discarding the
others. Independent translation/rotation source timelines are merged and
resampled safely, including KayKit's unequal key counts. Rigid mesh nodes
parented to joints are also imported: their bind-world transforms are baked,
normals use inverse-transpose transformation, and vertices receive one
full-weight parent joint. This keeps Robot body parts and Mage attachments
visible through every clip. Named rigid-node exclusions let applications choose
between alternate attachments without modifying the source GLB.

The sandbox now runs scripted and manual animation transitions for the Fox,
KayKit Mage (76 clips), and Quaternius Robot (14 clips). These scripts are not a
general deterministic state machine. Locomotion blend spaces, masked/additive
layers, retargeting, root-motion/events, and a blended-pose GPU golden test
remain roadmap work. Character materials are still solid demo colors rather
than imported glTF textures/material factors. The Mage keeps its hat, cape and
one-handed wand; alternate spellbooks and the two-handed staff are excluded by
node name. Translucent HUD panels keep clip/blend readouts legible.

The remaining multi-clip runtime—including idle/walk/run, sit/stand, hit/death
states, timed transitions, root-motion continuity, and tests—is specified in
[`Plan.md` §10.4](Plan.md#104-animation-blending-state-machines--action-layers).

## Requirements

- Linux (the current supported development target).
- CMake **3.28+** and Ninja.
- GCC with C++23 and `<print>` support (GCC 14+ for the default sandbox).
  GCC is the reference compiler; C++23 is the minimum language standard.
- Vulkan 1.3 loader and headers, plus a working Vulkan driver.
- GLFW **3.4+** development files.
- `glslangValidator` (normally from the Vulkan SDK or `glslang-tools`).
- Python 3 for generated test assets.
- cppcheck for the correctness-only static-analysis target.
- A Wayland or X11 session for the sandbox and windowed GPU integration tests.

The sandbox requires `VK_EXT_mesh_shader`. Tests skip applicable GPU cases when
Vulkan is unavailable, but a Vulkan-capable machine is needed for meaningful
renderer verification. Audio tests can use the engine's headless mode.

CMake fetches pinned third-party source dependencies with `FetchContent` on the
first configure, so that step needs network access. Current dependencies include
VulkanMemoryAllocator, meshoptimizer, Jolt, fastgltf, msdfgen, miniaudio, and
doctest. There is no vcpkg manifest in the tree at present.

## Build

From the repository root:

```bash
cmake --preset debug
cmake --build --preset debug
```

Build outputs are separated by preset under `build/<preset>/`. The main targets
are:

- `vge_sandbox` — `build/debug/app/vge_sandbox`
- `vge_tests` — `build/debug/tests/vge_tests`
- `vge::<module>` — static engine libraries (header-only `vge::math`)

For an optimized build with debug information:

```bash
cmake --preset release
cmake --build --preset release
```

Useful cache options are `VGE_BUILD_TESTS`, `VGE_BUILD_APP`,
`VGE_SANITIZER`, and `VGE_ENABLE_CPPCHECK`. The sandbox currently depends on test-owned shader targets, so
keep `VGE_BUILD_TESTS=ON` when `VGE_BUILD_APP=ON` unless that CMake coupling is
fixed first.

## Run the sandbox

```bash
./build/debug/app/vge_sandbox
```

The bundled glTF sample models are loaded from `app/assets/`; shaders are read
from the active build directory. New KayKit/Quaternius asset licenses and source
revisions are recorded beside the GLBs. Animation starts in automatic sequences;
a manual animation key switches that character to manual control. Close the
window or press **Esc** to quit.
Failure to create a window, Vulkan device, or mesh-shader pipeline is reported
on the terminal.

### Controls and console

| Input | Action |
| --- | --- |
| **Esc** | Quit; when the console is open, close it first. |
| `` ` `` (backquote/grave) | Toggle the developer console. |
| **B** | Drop eight additional physics balls. |
| **Space** | Apply a radial impulse to the physics balls and play a sound. |
| **Tab** | Cycle the selected animation character: Fox, Mage, Robot. |
| **A** | Toggle the selected character's automatic animation sequence. |
| **1 / 2 / 3** | Idle or look around / walk / run with a crossfade. |
| **4** | Mage or Robot sit/stand; Fox uses `Survey` (no Fox sit clip is bundled). |
| **5** | Mage cheer, Robot dance, or Fox survey. |
| **6** | Mage hit reaction, Robot wave, or Fox survey. |

Inside the console, **Enter** executes, **Tab** completes, and **Backspace**
edits. Useful commands include:

```text
drop [n]                         Drop physics balls (512 total maximum)
pause                            Pause/resume simulation
kick                             Apply the radial impulse
screenshot [path]                Save a presented frame as PPM
test_benchmark [balls] [frames]  Run the physics load benchmark
cam_radius [value]               Read/set the orbit camera radius
anim_speed [value]               Read/set global animation time scale
cvarlist                         List registered cvars
quit                             Close the sandbox
```

Automated screenshot hooks are also available:

```bash
VGE_SHOT_FRAME=30 VGE_SHOT_PATH=/tmp/vge-frame.ppm \
  ./build/debug/app/vge_sandbox
```

`VGE_CONSOLE_DEMO=1` opens the console demonstration. Combining it with
`VGE_BENCH_DEMO=1` also starts the benchmark path, and `VGE_KICK_FRAME=N`
triggers a kick at a chosen frame. These hooks do not by themselves close the
application.

## Static analysis and tests

Run cppcheck through the build system:

```bash
cmake --build --preset debug --target vge_cppcheck
```

The target uses GCC's actual C++23 compile commands and checks first-party
`engine/`, `app/`, and `tests/` translation units. It enables correctness,
warning, performance, and portability findings, excludes fetched third-party
code and style-only checks, and returns a failure code for findings. Set
`VGE_ENABLE_CPPCHECK=OFF` only on environments where the tool is intentionally
unavailable; it is enabled by default for development builds.

Run the full discovered CTest/doctest suite with failure output:

```bash
ctest --preset debug
```

Or invoke doctest directly, for example:

```bash
./build/debug/tests/vge_tests
./build/debug/tests/vge_tests -tc='Anim:*'
./build/debug/tests/vge_tests -tc='ECS:*'
```

GPU tests create real Vulkan resources and, for end-to-end rendering, a GLFW
window and swapchain. Run them in a working graphics session and inspect Vulkan
validation output as well as the doctest result. Pixel-readback tests should not
be replaced with “no crash” assertions.

Sanitizer configurations are provided for AddressSanitizer,
UndefinedBehaviorSanitizer, and ThreadSanitizer:

```bash
for preset in asan ubsan tsan; do
  cmake --preset "$preset"
  cmake --build --preset "$preset"
  ctest --preset "$preset"
done
```

CTest applies the repository's LSan/TSan suppression files for known
third-party DSO noise. Treat new engine warnings, sanitizer reports, validation
errors, and image-regression failures as defects to fix.

## Repository map

```text
app/
  main.cpp                 Real-time Phase 4 sandbox
  assets/                  Bundled glTF showcase models
cmake/
  VgeShaders.cmake         GLSL -> Vulkan 1.3 SPIR-V rules
engine/
  math/                    Header-only math
  async/                   Work stealing and coroutines
  core/                    Clock, camera, scene, ECS, scheduler, events, profiler
  platform/                GLFW windows and action input
  gpu/                     Vulkan ownership and submission primitives
  render/                  Frame graph and rendering infrastructure
  physics/                 Jolt bridge
  anim/                    Skeletons, clips, and pose evaluation
  asset/                   fastgltf import boundary
  ui/                      MSDF text and 2D UI
  audio/                   miniaudio engine and mixing
  plugin/                  Native plugin ABI, SDK, and host
  config/                  Cvars, persistence, and console
tests/
  *_tests.cpp              Unit and Vulkan integration/readback tests
  shaders/                 Test and sandbox GLSL sources
  plugins/                 Hot-reload test modules
  assets/                  Generated glTF fixture source
CMakePresets.json          Debug/release/sanitizer workflows
Plan.md                    Target architecture and implementation roadmap
AGENTS.md                  Engineering guide for coding agents
LICENSE                    Engine source license (MIT)
```

Engine public headers use `<vge/<module>/...>` and live under each module's
`include/` directory. CMake targets and dependency visibility are part of the
module boundary; check the relevant `CMakeLists.txt` before changing includes or
linkage.

## License

Engine source is available under the [MIT License](LICENSE). Third-party
libraries and bundled sample models retain their own licenses; review those
terms separately when redistributing dependencies or demo assets.
