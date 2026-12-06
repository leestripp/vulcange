# AGENTS.md — vulcanGE engineering guide

This file is the working contract for coding agents in this repository. Read it
before editing. The goal is working, tested C++23—not merely code that matches
the aspirational architecture document.

## 1. Establish ground truth

1. Read the root `CMakeLists.txt`, `CMakePresets.json`, and the relevant module's
   `CMakeLists.txt` before assuming a target, option, or dependency.
2. Use [`Plan.md`](Plan.md) for intent and invariants. Use the implementation and
   tests for current behavior. The plan contains future systems; do not describe
   them as implemented.
3. Read [`README.md`](README.md) for the supported workflows and current feature
   boundary.
4. Inspect existing files and match their naming, formatting, include order,
   header/source split, and error-handling style. There is no `.clang-format`
   file at present.
5. Check `git status` before editing and again before finishing. Preserve
   unrelated user changes. Never delete, rename, or edit `.daedalus*` runtime
   directories.

### Important plan/code differences

- The current build uses pinned CMake `FetchContent` dependencies, not the vcpkg
  manifest workflow described in Plan §18.1. Do not add vcpkg, a dependency, or
  another `FetchContent` entry without explicit approval.
- Current code uses conventional headers and translation units. C++23 modules
  are a future/toolchain-gated option, not the existing build structure.
- There is no CI. Local builds, CTest, sanitizers, Vulkan validation, and image
  readbacks are the verification system.
- Rendering research pipelines live largely in `tests/`; there is not yet one
  production `Renderer` class integrating every tested feature.
- Animation imports all named glTF clips and provides `LocalPose` blending,
  timed `PoseCrossfade`, and clip-aware `AnimationPlayer`. The sandbox uses
  scripted transitions, not a finished animation graph; deterministic action
  states, blend spaces, layers, and root-motion/events remain Plan §10.4 work.

## 2. Required toolchain and verification

| Concern | Required project workflow |
| --- | --- |
| Build system | **CMake 3.28+**, driven by the root `CMakeLists.txt` and `CMakePresets.json`. |
| Generator | **Ninja**, selected by the shared CMake preset. |
| Compiler | **GCC** is the reference compiler; verify changes with it. |
| Language | **C++23 or newer**. The current build explicitly sets C++23 with extensions off; never downgrade it. |
| Tests | **CTest** as the runner and **doctest** for test definitions/assertions. |
| Static analysis | **cppcheck**, using real compile commands and correctness-focused checks only. |

The build treats compiler warnings as errors. Static analysis is also a
correctness gate: use `--enable=warning,performance,portability`, not `all` or
style-only checks. Analyze first-party `engine/`, `app/`, and `tests/` sources,
not fetched third-party code. The `vge_cppcheck` target encodes this policy.

## 3. Standard workflows

Run commands from the repository root.

```bash
# Configure and build
cmake --preset debug
cmake --build --preset debug

# Correctness-only static analysis (no style-only checks)
cmake --build --preset debug --target vge_cppcheck

# Full suite with failure output
ctest --preset debug

# Direct doctest binary and useful filters
./build/debug/tests/vge_tests
./build/debug/tests/vge_tests -tc='Anim:*'
./build/debug/tests/vge_tests -tc='ECS:*'

# Sandbox (requires a display, Vulkan 1.3, and VK_EXT_mesh_shader)
./build/debug/app/vge_sandbox
```

Release and sanitizer presets are `release`, `asan`, `ubsan`, and `tsan`.
Configure, build, and test each preset separately:

```bash
for preset in asan ubsan tsan; do
  cmake --preset "$preset"
  cmake --build --preset "$preset"
  ctest --preset "$preset"
done
```

Run the sanitizer relevant to a change: ASan for ownership/lifetime, UBSan for
arithmetic/type/alignment behavior, and TSan for tasking/ECS/scheduler work.
Do not treat a sanitizer or cppcheck correctness finding as environmental
without evidence. Fix the underlying issue rather than suppressing it.

The sandbox currently has a build dependency on `vge_tests` and uses test-owned
shader outputs. Keep tests enabled when building it, or deliberately repair that
CMake coupling before advertising `VGE_BUILD_TESTS=OFF` as supported.

## 4. Repository and target map

| Path | Target | Responsibility |
| --- | --- | --- |
| `engine/math` | `vge::math` | Header-only vectors, matrices, quaternions, SIMD, Vulkan projections. |
| `engine/async` | `vge::async` | Work deque/pool, coroutines, external submission, parallel-for. |
| `engine/core` | `vge::core` | Clock, camera, scene graph, ECS, scheduler, event bus, profiler. |
| `engine/platform` | `vge::platform` | GLFW windows/surfaces and action-based input/replay. |
| `engine/gpu` | `vge::gpu` | Vulkan/VMA objects, commands, synchronization, pipelines, swapchain. |
| `engine/render` | `vge::render` | Frame graph, bindless resources, meshlets/LOD, Hi-Z, CSM/VSM, terrain. |
| `engine/physics` | `vge::physics` | Jolt bridge and engine-safe physics API. |
| `engine/anim` | `vge::anim` | Skeletons, keyframe sampling, pose/skinning matrices. |
| `engine/asset` | `vge::asset` | fastgltf import and engine-native asset structures. |
| `engine/ui` | `vge::ui` | MSDF atlas/layout and dynamic UI batches. |
| `engine/audio` | `vge::audio` | miniaudio decoding/playback, buses, ducking, spatial occlusion. |
| `engine/plugin` | `vge::plugin` | Stable C ABI, SDK, native plugin host and hot reload. |
| `engine/config` | `vge::config` | Typed cvars, archives, console commands/completion. |
| `app` | `vge_sandbox` | Real-time integration demo; not a general editor. |
| `tests` | `vge_tests` | doctests, shader compilation, generated assets, test plugins. |

Public headers are `<vge/<module>/...hpp>` under `include/`; implementation lives
under `src/`. Keep third-party implementation types out of public APIs unless an
existing boundary intentionally exposes them (Vulkan is exposed by `vge::gpu`).

## 5. C++ and CMake rules

- Use standard C++23 with extensions disabled. Prefer the standard library over
  new dependencies; use `std::string_view`, `std::span`, `std::expected`,
  `std::optional`, concepts, and coroutines where they clarify the interface.
- Code must compile warning-clean with `-Werror`, `-Wall`, `-Wextra`,
  `-Wpedantic`, `-Wconversion`, `-Wsign-conversion`, and `-Wold-style-cast`.
  Make numeric conversions explicit and correct; do not silence warnings
  globally.
- Use const-correctness and RAII. Engine resource wrappers are generally
  move-only; do not introduce raw `new`/`delete`, owning raw pointers, or
  copyable Vulkan ownership.
- Recoverable construction/I/O/API failures generally use `std::expected` with
  `[[nodiscard]]`. Handle errors deliberately; use `(void)` only when ignoring a
  result is intentional and safe.
- Use four-space indentation, same-line braces, and the existing
  `vulcanGE::<module>` namespace style. Public CMake aliases are `vge::<module>`.
- Keep target linkage accurate. `PUBLIC` dependencies are part of the header
  contract; `PRIVATE` dependencies are implementation details. Third-party
  headers that would trigger engine warnings are system includes at the CMake
  boundary.
- Add/remove source files and shaders in CMake explicitly. Register new tests in
  `tests/CMakeLists.txt`; add GLSL to `vge_compile_shaders` so its SPIR-V is
  generated under `build/<preset>/shaders/`.
- Do not add a scripting VM, replace GLFW with SDL, introduce RmlUi, or make ray
  tracing mandatory. These are locked project decisions, not open defaults.

## 6. Architecture invariants

### Math, coordinates, and depth

- One engine unit is one meter. Runtime/rendering is Y-up; Blender/glTF export
  work must handle Blender's Z-up conversion without a second unit conversion.
- View space is right-handed and the camera looks down `-Z`. Matrices are
  column-major with column vectors. Camera view construction is `R^T *
  translate(-position)`; test translated cameras, not only rotation at origin.
- Default projection is Vulkan infinite reverse-Z: `D32_SFLOAT`, clear depth
  **0.0**, depth compare **GREATER_OR_EQUAL**, near maps to 1 and infinity to 0.
  Hi-Z reductions and every new depth path must follow the same convention.
- `Matrix4x4` is over-aligned. Do not mix compiler ISA flags across translation
  units. In particular, Jolt's AVX/FMA interface options must remain `PRIVATE`
  to `vge_physics` and must not leak into math consumers.
- Quaternion interpolation must return normalized results and take the shortest
  path. Sampling exactly at a looping clip's duration wraps to time zero.

### Vulkan ownership and frame recording

- Resource lifetime is explicit. Wait for GPU work when required, destroy
  swapchains **before** their `VkSurfaceKHR`, and keep command/sync/allocation
  dependencies alive until their users are gone.
- Present-wait/render-done semaphores are per **swapchain image**, not merely per
  frame in flight. The presentation engine may retain them until that image is
  acquired again.
- Swapchain image layout state is per image. Track each image's first transition;
  do not assume a per-frame layout flag describes every backbuffer.
- Use Synchronization2/dynamic rendering patterns already in `vge::gpu` and the
  frame graph. New barriers must encode the real producer/consumer stages,
  accesses, layouts, and queue ownership.
- Validate changes with actual submission and pixel readback where possible.
  Successful command submission alone does not prove a render pass is correct.

### Tasks, ECS, and frame order

- A `WorkDeque` has one owner/producer. External threads must submit through the
  `TaskSystem` external path, never call the owner deque's local `push()` directly.
  Thread-local worker identity must remain correct when more than one pool exists.
- Do not rely on standalone fences to make TSan understand cross-atomic ordering;
  encode ordering in the atomic operations themselves.
- Join worker `std::jthread`s before destroying their mutexes, condition variables,
  queues, or job storage. Coroutine completion must not race frame destruction;
  the owner and `final_suspend` policy must agree on who destroys the frame.
- ECS columns must honor component alignment, move construction, and destruction.
  Never `memmove` non-trivially-relocatable components during growth/compaction,
  placement-new over a live object, or destroy a moved-from component twice.
- Generational IDs and deferred destruction are safety features. Preserve change
  tick ordering and read/write declarations so scheduler parallelism and queries
  remain deterministic.
- Frame order is input/events -> fixed simulation -> scene/physics sync ->
  render record/submit -> present. Use `GameClock` for fixed ticks, pause, time
  dilation, and interpolation rather than inventing independent timers.
- Input replay must not record events generated by replay itself. Snapshot due
  events before replay to avoid mutating the recording during iteration.

### Physics, plugins, assets, and animation

- Validate engine body handles before constructing a Jolt `BodyID`; an invalid
  ID can assert inside Jolt. Drain/wait for the task pool before destroying Jolt
  job storage.
- Jolt's default masses can be large at meter scale. Use physically meaningful
  forces/impulses and test visible behavior rather than assuming small values
  move a body.
- Plugin boundaries use the versioned C ABI in `vge/plugin/abi.h`. Do not expose
  C++ standard-library layouts or engine RTTI across the shared-library ABI.
  Hot reload must preserve state and retain the previous image if loading a
  replacement fails.
- Keep fastgltf and Jolt types behind their implementation/pimpl boundaries.
  Sample asset paths are compile definitions, not assumptions about the process
  working directory.
- `evaluate_pose()` is the single-clip compatibility wrapper. New blending code
  should reuse `LocalPose` objects through `sample_local_pose()`,
  `blend_local_poses()`, and `compose_skinning()`. Blend before hierarchy and
  inverse-bind composition; preserve normalized rotations, clamped weights, and
  alias-safe pose snapshots. `PoseCrossfade` owns fixed-dt timing/easing and
  interruption continuity. `SkinnedScene` retains all named clips and selects
  by stable IDs; independent channel timelines are merged/resampled on import.
  Joint-parented rigid meshes must retain their bind-world bake, inverse-
  transpose normals, remapped full-weight joint, and named-exclusion behavior.
  `AnimationPlayer` owns loop/once playback and clip-aware transitions. Keep
  clip/skeleton storage alive while players hold pointers, and do not describe
  the sandbox scripts as a deterministic general-purpose state machine.

## 7. Testing and debugging rules

- Add focused headless unit tests for math/logic and end-to-end tests for API
  integration. Preserve existing test names/styles and meaningful assertions.
- GPU tests commonly use `doctest::skip(!vulkan_available())`. They still require
  a working display for window/swapchain cases when Vulkan is available; skipped
  tests are not evidence that the GPU path passed.
- Prefer `ctest --preset <name>` or direct doctest invocation without `-s`.
  Existing `REQUIRE_MESSAGE(condition, expected.error().message())` patterns can
  evaluate the error expression on success under doctest's success-printing mode.
- A doctest `SIGTRAP` can be a failed assertion in this build. Inspect it in a
  debugger instead of assuming a random engine crash.
- Vulkan validation errors are test failures even when doctest exits zero.
  RenderDoc is not the Wayland debugging path; use validation layers, the
  built-in profiler/timestamps/readbacks, or GFXReconstruct.
- Test asset generation requires Python. Test plugin binaries are built beside
  the tests and found through `VGE_TEST_PLUGIN_DIR`; shaders/assets use
  `VGE_SHADER_DIR` and `VGE_ASSET_DIR`.
- Sanitizer suppressions cover known third-party DSO noise only. Never add an
  engine defect to `lsan.supp` or `tsan.supp` to make a run green.

## 8. Completion checklist

Before declaring code work complete:

1. Build the affected targets with GCC and the project's warning flags.
2. Run `vge_cppcheck`, focused CTest/doctest tests, then the relevant full preset
   suite; run sanitizers for the risk area and inspect Vulkan validation output
   for renderer changes.
3. Review `git diff`, confirm no unrelated files changed, and ensure no test or
   demo process was left running.
4. Update `README.md` when supported workflows or current behavior change.
   Update `Plan.md` when the design/roadmap changes. Keep this file's invariants
   and commands accurate.
5. Report what was verified, what was skipped (and why), and any remaining
   limitations honestly.
