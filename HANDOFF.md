# vulcanGE animation handoff / current status

**Resumed:** 2026-12-06 05:36 UTC after the earlier requested pause.
**Automation:** recurring `vulcanGE-plan-progress` task **ID 2** runs every five
minutes with mandatory process hygiene. It does not automatically push or tag.
**Publication:** Lee explicitly requested that this animation checkpoint be
committed and pushed. Use `git log` and `git status` for the latest commit and
any later uncommitted work; do not rely on a static worktree snapshot here.

## Baseline and preservation rules

- Release `v0.1.0` points to `86de5e09d2e2cc3a93407034688beb7f12e22e0e`.
- The first animation checkpoint was committed/pushed as `ce7fcda`.
- The rigid-mesh visual follow-up below was produced for this commit/push request.
  Preserve local work
  and never discard changes with `git reset --hard`, `git clean`, or similar.
- Read `AGENTS.md` before coding. `Plan.md` is the roadmap; README and this file
  describe current behavior. No new dependency was introduced.

## Implemented in this checkpoint

### Animation runtime

- `LocalPose`, reusable sampling, normalized pre-hierarchy TRS blending,
  alias-safe pose snapshots, and skinning composition.
- `PoseCrossfade` with fixed-dt linear/smooth-step timing and interruption from
  the currently displayed pose.
- `AnimationPlayer` with named clip selection, looping/one-shot modes, exact
  final-key clamping, reusable pose buffers, transition progress, and
  `finished()` distinct from fade completion.
- Clip and skeleton storage must outlive players; do not mutate scene clip
  vectors while players hold pointers.

### glTF import

- `SkinnedScene` retains every clip and supports stable name lookup/selection.
  Unnamed clips become `animation_N`; duplicates are rejected.
- Independent translation/rotation source timelines are merged into a sorted
  union and resampled (linear translation, normalized shortest-path nlerp).
  This fixes real KayKit tracks with 33 rotation keys but only 2 translations.
- Key/value counts are validated and missing channels retain the rest pose.
  Static one-key pose clips may legitimately have zero duration.
- Rigid mesh nodes parented to joints are imported as well as smooth-skinned
  primitives. The importer bakes bind-world node transforms, transforms normals
  by inverse transpose, and assigns one full-weight remapped parent joint.
  This fixed the initial Robot "hands only" render and restored the Mage's
  rigid hat/cape/props. Named exclusions select alternate attachments; the demo
  excludes `Spellbook`, `Spellbook_open`, and `2H_Staff` to keep one wand.
- The generated arm fixture now includes a scaled rigid elbow triangle with
  exact bind/animated position assertions. Production tests check exact full
  geometry counts and every vertex's joint range, finite non-negative weights,
  and unit weight sum, preventing another finite-but-invisible mesh regression.

### CC0 assets

- `app/assets/KayKit/Mage.glb`: 76 clips including idle/walk/run, floor
  sit/down/idle/stand, cheer, and hit reactions.
  SHA-256 `cf898585da33fab50c724d31605fb931eb2912e6d2280092141e98ca81ad507d`.
- `app/assets/Quaternius/Robot.glb`: 14 clips including idle/walk/run/dance,
  sitting/standing, wave, and punch.
  SHA-256 `c7c3be864d69b877d1341b52c511d78fca75e560253e77f388cd0ec288f2fd12`.
- License text and `SOURCE.md` beside each asset record author, official page,
  source/mirror revision and path. Existing Fox clips are `Survey`, `Walk`,
  `Run`. Old CesiumMan/BrainStem files remain on disk but are not loaded.
- `tests/demo_asset_tests.cpp` evaluates every production clip at
  start/middle/end and checks finite skinning matrices.

## Sandbox behavior

Fixed-tick playback drives scripted and manual crossfades for Fox, Mage, and
Robot. The scripts exercise locomotion and actions but are **not** the general
deterministic Plan §10.4 state machine.

| Key | Behavior |
| --- | --- |
| `Tab` | Select Fox, Mage, or Robot. |
| `A` | Toggle that character's automatic sequence. |
| `1` / `2` / `3` | Idle or look / walk / run. |
| `4` | Mage or Robot sit/stand; Fox `Survey` (no Fox sit clip bundled). |
| `5` | Mage cheer, Robot dance, Fox survey. |
| `6` | Mage hit reaction, Robot wave, Fox survey. |
| `Esc` | Quit; if the console is open, the first Escape closes it. |

Manual input disables autopilot for the selected character and interrupts the
current blend. Mage sit-down continues to sit-idle; relevant one-shots return
to idle. Robot sitting holds its final key until another action. Pause/time
dilation use the existing fixed GameClock.

The HUD shows active clips, auto/manual state, blend progress, and controls,
with translucent contrast panels. Characters still use solid demo colors;
Mage embedded textures and Robot material factors are not imported. Mage scale
`0.9` and Robot scale `0.5` were checked visually at idle and during actions.

## Verification at this checkpoint

Passed after the rigid-mesh and presentation follow-up:

- GCC/CMake/Ninja debug build, including `vge_sandbox`.
- `vge_cppcheck` correctness target.
- Full debug CTest: **123/123 passed** (50.79 s exact-final run).
- Focused debug and UBSan `Anim:*,glTF:*,DemoAssets:*`:
  **17/17 cases, 184022 assertions**.
- Log scans found no Vulkan validation, sanitizer, assertion-failure, or crash
  diagnostics. No temporary test/build processes or zombies remain.

Visual inspection covered idle, locomotion, Mage sit-idle/cheer, Robot
sitting/dance, scale, grounding, rigid-part attachment, Mage attachment
selection, and top/bottom HUD readability. A temporary, uncommitted
`InputSystem::inject()` self-test exercised Tab, actions 1-6, interrupted
walk/run and sit/stand transitions, auto resume, `anim_speed 0.25`, and
pause/resume. Paused time remained exactly `9.374427004` across the check.
The injected Escape action took the normal quit branch and returned 0 after
630 frames. Instrumentation was removed and the clean sandbox rebuilt.

OS-level physical key injection was not available: the Wayland compositor does
not expose a virtual-keyboard global, `/dev/uinput` is absent, and an Xvfb
fallback could not create a Vulkan window. Do not claim a physical keyboard
test; the verified path is the real InputSystem action mapping plus normal
shutdown. Existing window/input unit tests also pass in the full suite.

No final clean demo is left running during the test cleanup. The final launch
is intentional and should remain open only because Lee requested it.

## Next work

1. Continue Plan §10.4 with a real deterministic data-driven state machine,
   locomotion blend spaces, masked/additive layers, root-motion/events, and
   GPU blended-pose regression coverage. Do not relabel sandbox scripts as
   those systems.
2. Follow `AGENTS.md` verification and process cleanup before ending turns.
   Do not push/tag automatically from the recurring task; Lee must request it.
