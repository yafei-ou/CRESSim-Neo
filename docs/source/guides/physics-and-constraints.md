# Physics and Constraints

The physics solver is based on position-based dynamics (PBD), with compliant
XPBD-style constraints where needed. It supports both rigid collider and
particle-based dynamics. Rigid-body simulation supports sphere, box, capsule,
and proxy particle colliders, as well as ball, spherical, hinge, and slider
joints. Soft bodies can be represented by tetrahedral particle models
with distance and volumetric constraints, meshfree particle models with
k-nearest-neighbor distance constraints, or triangle cloth with XPBD stretch
and bending constraints. Fluids are handled within the same
particle framework using density constraints and viscosity, cohesion, surface
tension, and vorticity terms. The implementations are based largely on the
existing CPU-based [PositionBasedDynamics](https://animation.rwth-aachen.de/software/position-based-dynamics/)
codebase. Strands are modeled using segment, distance, bend, and twist
constraints, enabling cable- and thread-like behavior.

```{figure} ../_static/physics-demo.png
:alt: Representative rigid-body, soft-body, joint, fluid, and suturing scenes.
:width: 100%

Representative physics scenes: (a) large-scale rigid-body simulation; (b) soft
bodies; (c) joints, from left to right: drivable spherical joints, ball joints,
hinge joints, and slider joints; (d) fluids; and (e) suturing with a needle,
thread, and soft body.
```

Physics is authored on the entity world described in {doc}`batched-environments`.
After adding or changing physics components and constraints, prepare and upload
the world as described in {doc}`runtime-lifecycle` before stepping physics.

## Particle Search Preparation

Particle location keys are sorted on the GPU using eight stable four-bit radix
rounds, replacing the previous 32 one-bit rounds. Each 64-particle group writes
16 digit counts; an exclusive prefix sum over digit-major counts provides the
output ranges. Shared integer membership masks preserve input order within each
digit, including equal keys and partially filled groups. No wave-size assumption
is required. The existing key and scan buffers are reused, with no extra
per-particle allocation.

The grid is still rebuilt at the same points in the simulation. Collision tests,
neighbor limits, physics iterations, and the rigid-body sort are unchanged.
`test_physics_particle_radix_sort` compares both GPU algorithms against a stable
CPU reference. Its optional `--benchmark` argument times the sorting work only,
not complete frame time.

## Experimental CUDA surgical backend

The surgical pocket example has an optional **hybrid first stage** of a CUDA
backend. The default remains the existing Vulkan solver. Build and run it with:

```bash
cmake -S . -B build/linux-release \
  -DCRESSIM_NEO_ENABLE_EXPERIMENTAL_CUDA_PHYSICS=ON \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.4/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build/linux-release --target example_physics_fluid_surgical_pocket -j8
./build/linux-release/bin/example_physics_fluid_surgical_pocket \
  --with-tube --with-scissors --experimental-cuda
```

Architecture `89` is for the RTX 4090 used for development; choose the appropriate
architecture for another NVIDIA GPU. A working CUDA toolkit and graphics/CUDA
external-memory support are required. Builds without this optional feature
reject `--experimental-cuda` with an explanatory error. Omit that argument for
the original solver, even in a CUDA-enabled build.

CUDA owns a persistent pool of the same seven calculation points per volumetric
surface triangle. A captured CUDA graph updates them from the current simulated
positions and selects the nearest sixteen boundary references per fluid particle.
Cloth still uses the exact closest point on a triangle. Collision layers, masks,
environments, surface enable flags, support radii and the sixteen-reference limit
are preserved. The search runs at the same point in each substep as before.
Subsequent pressure/contact rounds still evaluate these references against the
current deformed triangle positions.

Positions are shared directly with Vulkan. GPU timeline semaphores order both
APIs; boundary references and cleared cloth-contact support are copied on the
GPU into the existing solver buffers. Normal steps do not read particle data
back to the CPU or synchronize a CUDA stream on the CPU. Topology/filter changes
rebuild the graph and safely drain old allocations; ordinary robot movement
does not rebuild it.

For at most 64 rigid colliders, if every rigid body is static or kinematic and
there are no rigid joints or cables, the backend checks each collider's bounds
directly. This bypasses the rigid sort, BVH construction, and immovable
rigid-versus-rigid response. Particle-versus-tool/wall collisions, complete
triangle tool contacts, and their material response remain active. Other scenes
automatically retain the general rigid pipeline.

The experimental path also reuses identical uniform-buffer uploads within the
same device context and graphics frame. The cache expires at `FinishFrame()`;
changed settings, different buffers and different contexts always upload again.
It conservatively groups particle collision metadata before running generic
particle-versus-particle searching. When masks, phases and triangle-surface
ownership rule out every such contact, that search/response path is skipped.
Fluid density solving, triangle blood contacts and whole-triangle tool contacts
remain active. Scenes with possible particle contacts or suturing retain the
general path.

To exercise repeated tube contact without closing the blades, add
`--auto-release --auto-test-contact --frames 680`. The test visits eight vein
regions with open scissors. Cutting preparation builds a separate CPU cutting
mesh; the live tube stays at its original resolution until an incision opens.
Preparation can still pause briefly for its small readback and CPU geometry work.
GPU topology is rebuilt when a real cut is accepted. Once the current preparation
region is full, the scene skips work that cannot add detail; moving to a new
region discards unused prepared pieces. Actual cut commands retain their separate
budget and processing.

This first stage **does not move the complete physics step into CUDA**. XPBD
elasticity, inversion protection, PBF pressure, viscosity, wetting, attachments,
and velocity response still use the existing Vulkan calculations. Rendering and
scene physical settings are unchanged. Nearest references are sorted with a
deterministic tie rule in CUDA, so floating-point trajectories need not be
bit-for-bit identical. Full-step CUDA graphs and GPU release fitting remain
future stages. No fixed frame-rate guarantee follows from this prototype.

With `BUILD_TESTING=ON`, `test_physics_cuda_boundary` checks actual GPU nearest
selection, live surface movement, filters, ties, partial/empty sets and cloth
closest points. `test_physics_cuda_surface_drag` and
`test_engine_cuda_tool_contact` run the existing contact regressions using the
experimental path, including wetting reaction, moving-wall drag and unchanged
tool collision after closing its blades.
`test_physics_cuda_rigid_fallback` changes a body between kinematic and dynamic
motion and verifies that collision uses the current static floor after switching
back to the general solver.

## Rigid Bodies and Colliders

A {cpp:struct}`RigidBodyComponent <cressim::neo::engine::RigidBodyComponent>`
or {py:class}`RigidBodyComponent <cressim_neo.RigidBodyComponent>` defines a
static, dynamic, or kinematic body, including its mass, inertia, velocities,
and optional kinematic target. Collision geometry is authored separately with
{cpp:struct}`ColliderComponent <cressim::neo::engine::ColliderComponent>` or
{py:class}`ColliderComponent <cressim_neo.ColliderComponent>`. An entity may
have more than one collider. Sphere, box, and capsule primitives are supported,
along with rigid-body proxy particles. Colliders define material properties and
collision layers and masks independently of the rigid body.

| C++ | Python |
| --- | --- |
| {cpp:struct}`RigidBodyComponent <cressim::neo::engine::RigidBodyComponent>` | {py:class}`RigidBodyComponent <cressim_neo.RigidBodyComponent>` |
| {cpp:struct}`ColliderComponent <cressim::neo::engine::ColliderComponent>` | {py:class}`ColliderComponent <cressim_neo.ColliderComponent>` |
| {cpp:func}`World::setRigidBody <cressim::neo::engine::World::setRigidBody>` | {py:meth}`World.set_rigid_body <cressim_neo.World.set_rigid_body>` |
| {cpp:func}`World::addCollider <cressim::neo::engine::World::addCollider>` | {py:meth}`World.add_collider <cressim_neo.World.add_collider>` |

::::{tab-set}

:::{tab-item} C++

```cpp
RigidBodyComponent body{};
body.bodyType = RigidBodyType::Dynamic;
body.inverseMass = 1.0f;
body.inverseInertiaLocal = {1.0f, 1.0f, 1.0f};
world.setRigidBody(entity, body);

ColliderComponent collider{};
collider.shapeType = ColliderShapeType::Box;
collider.shapeParams = {0.5f, 0.5f, 0.5f, 0.0f};
collider.friction = 0.6f;
world.addCollider(entity, collider);
```

:::

:::{tab-item} Python

```python
body = neo.RigidBodyComponent()
body.body_type = neo.RigidBodyType.Dynamic
body.inverse_mass = 1.0
body.inverse_inertia_local = neo.Float3(1.0, 1.0, 1.0)
world.set_rigid_body(entity, body)

collider = neo.ColliderComponent()
collider.shape_type = neo.ColliderShapeType.Box
collider.shape_params = neo.Float4(0.5, 0.5, 0.5, 0.0)
collider.friction = 0.6
world.add_collider(entity, collider)
```

:::

::::

## Soft Bodies

{cpp:struct}`SoftBodyComponent <cressim::neo::engine::SoftBodyComponent>` and
{py:class}`SoftBodyComponent <cressim_neo.SoftBodyComponent>` represent
tetrahedral soft bodies with distance and volumetric constraints, or triangle
cloth selected by `SoftBodySourceKind::ClothMesh`. The
{cpp:struct}`MeshfreeSoftBodyComponent <cressim::neo::engine::MeshfreeSoftBodyComponent>`
and {py:class}`MeshfreeSoftBodyComponent <cressim_neo.MeshfreeSoftBodyComponent>`
represent particle-based soft bodies using k-nearest-neighbor distance
constraints. Both expose particle mass and radius, material parameters,
compliance, self-collision, and collision filtering.

### Triangle cloth

Set `source.kind = SoftBodySourceKind::ClothMesh`, then supply
`source.clothMesh.objectSpaceRestPositions` and `source.clothMesh.triangles`.
Triangles must be nondegenerate, share edges with opposite winding, and have
at most two triangles meeting at an edge. Open boundaries are allowed.

Cloth has three constraint types:

- **Stretch:** one XPBD distance constraint per unique triangle edge;
  `edgeCompliance` controls how easily that edge stretches.
- **Bending:** one XPBD signed-angle constraint between each adjacent triangle
  pair; `source.clothMesh.bendCompliance` controls how easily the sheet folds.
  The initial curved shape is the rest shape.
- **Attachment:** use `World::upsertRigidParticleAttachmentConstraint` with
  `AuthoredParticleReferenceType::SoftBodyParticle` to hold selected points to
  a static or moving rigid support. Its `compliance` controls attachment
  softness. Alternatively, `source.clothMesh.staticParticleIndices` fixes
  points directly in space.

For each compliance, larger means softer; zero requests a rigid constraint,
subject to the solver's finite number of iterations. Cloth has no tetrahedra
and no volume constraints. Regular tetrahedral authoring still creates no
explicit bend constraints.

For a deforming cloth to carry another soft body, use
`World::upsertParticleDistanceConstraint` between their referenced particles.
Set `oneWay = true` (`one_way` in Python): particle B drives particle A, while
this connection applies no correction to B. B remains dynamic for its own
simulation. `restLength = 0` connects initially coincident points; positive
`compliance` permits stretching. The default remains two-way. This deliberate
one-way approximation does not conserve momentum between the two bodies.

The surgical pocket example's `--with-tube` mode uses 85 **two-way** connections along
five rear rows of the vein, including its ends, plus 51 soft rear-clearance
contacts for the adjoining panels. The background forms a groove outside the
vein's hollow channel. In `examples/physics/fluid_surgical_pocket.cpp`,
`kAttachedTubeCenter` controls placement, `kVeinEmbeddedDiameterFraction` controls
embedding depth. `kVeinTissueAttachmentCompliance` in
`examples/helpers/surgical_cloth_response.h` controls attachment softness
and defaults to `0.0000005f`.
The vein's outer radius is `0.27f` (diameter `0.54f`), slightly smaller than
the fully open sharp blade-tip separation of approximately `0.598` scene units.
Scissors start fully open. The inner radius is `0.85 × outer radius`, leaving a
`0.0405` wall at the default size. This thinner wall bends more easily under blood
loading; its mass is derived from its actual material volume at the shared tissue
density. The `3.60 × 0.18 × 0.18` blood spawn supplies 160 particles at `0.09`
spacing, with volume-based mass and clearance inside the larger hollow channel.
The rear attachment and background presets retain their existing values.
Fluid position and velocity contact use the render surface's clockwise outward
normal, `cross(C-A, B-A)`, just like the skinned surface normals. On the inside
of a hollow vein this points into the lumen. Reversing this convention drives
blood into the solid wall, creating persistent shaking and visible blood through
an otherwise opaque vein.
The attached background has a softer interior
backing (`kVeinBackgroundInteriorAttachmentCompliance = 0.01f`) so it can yield
with the vein. Its stretch compliance is `kVeinBackgroundStretchCompliance = 0.0002f`.
The perimeter and foreground retain their existing presets.
The helper `attachVeinToTissue` in `examples/helpers/vein_tissue_attachment.h`
shares movement between the attached rear strip and the surrounding cloth.
The exposed front wall remains free to indent locally, while lifting the vein
transfers movement into its background. The cloth's outer perimeter retains its
existing supports. There is no tool-direction switch or separate loose-centre
attachment preset. Direct blood/cloth collision still applies no force to cloth;
loads reaching the attached vein can now be transmitted through the attachment.
The ordinary material solve keeps its existing relaxation. When enabled two-way
zero-length point attachments exist, one final edge solve/gather pair per
substep projects those attachments after the material, backing, and contact
corrections. Independent point pairs use the full mass-weighted XPBD projection;
shared-point networks remain relaxed according to their attachment degree.
Volume/inversion protection and final blood separation still follow this step.
It reuses the existing edge buffers and adjacency, adding no collision search.
The attached preset uses lower edge/volume compliance than the end-pinned tube
example, so its newly unsupported wall does not collapse under its own weight.
`kVeinWallStretchComplianceScale` and `kVeinWallVolumeComplianceScale` in
`examples/helpers/surgical_cloth_response.h` control that adjustment. Their
values remain `0.30` and `0.0`. `kVeinWallVelocityDamping` controls recovery speed
and is set to `8.0` instead of `2.0`, reducing elastic rebound without changing
the controller's indentation or stretch limits. It uses the existing particle
velocity damping, which damps overall motion as well as deformation; it is a
scene preset, not a calibrated viscoelastic vein model. The standalone tube and
its blood coupling are unchanged.
The surgical vein now uses 32 axial sections (1,188 points, 4,608 tetrahedra)
instead of 16. Shorter contact triangles allow a smaller local dent under a
blade. `kVeinAxialResolutionMultiplier = 2` in the same helper selects this
resolution; `1` restores the coarse tube. The background keeps its original
16-section support grid and 85 rear attachments; each support station maps to
every second tube ring. Total tube mass still follows material volume, and
elastic calibration uses the original 16-section reference, preserving uniform
strain stiffness. Finite-iteration and bending differences between meshes
remain. The controller measures elongation over the original physical span
(`length / 16`), retaining its existing stretch ratio and overlap allowance.
No fixed tube-end particles or additional per-frame attachment searches are used.

To keep fluid from deforming cloth, set `fluidSurfaceCollisionEnabled = true`
and `fluidSurfaceContactOnly = true`. Attach a render mesh whose vertices
match the simulation vertices; its triangle bindings also supply fluid collision
geometry. Contact works on both sides of the sheet and does not apply blood
pressure or contact reactions to it. This deliberately ignores blood loading;
it is not momentum-conserving two-way coupling. Rigid tools can still deform
the cloth through the existing particle-to-collider contacts when their
collision layers and masks allow it.

#### Blood sliding and wetting on cloth

For one-way cloth contact, friction now uses the support supplied by the
position collision step as well as any remaining inward impact. This lets
`material.contact.friction` and `staticFriction` act on supported, resting
blood; they are not restricted to new impacts. With no contact load, dry
friction does not arbitrarily slow a freely sliding particle.

Three optional per-body fields control the extra liquid-surface effects:

| Field | Meaning | Surgical example |
| --- | --- | --- |
| `fluidSurfaceDrag` | Rate at which sliding relative to the soft surface slows, in inverse seconds. Zero disables it. | `6.0f` |
| `fluidSurfaceAdhesion` | Short-range attraction toward the soft surface, in relative world units per second squared. Zero disables it. | Cloth `3.0f`, tube `1.0f` |
| `fluidSurfaceAdhesionRange` | Additional attraction reach beyond contact, in blood-particle radii, clamped to 0–1. Zero disables attraction. | `0.5f` |

Drag and adhesion apply to volumetric soft bodies as well as cloth.
Both strengths default to zero. The tube examples enable `fluidSurfaceDrag = 6.0f`,
weak `fluidSurfaceAdhesion = 1.0f`, and `fluidSurfaceAdhesionRange = 0.5f`.
Their pressure, particle mass, and ordinary friction settings are unchanged.

Drag is applied only at contact, after dry friction, relative to the surface's
local velocity. It uses exponential relaxation, so changing substep count does
not change the intended relaxation rate. It is a lightweight approximation of
liquid-wall viscosity, not a calibrated viscosity coefficient in SI units.

Wetting uses an inward attraction that fades quadratically across its reach.
The attraction is limited so it cannot itself drive the next predicted
position through the contact surface. Drops can escape if their outward motion
overcomes the attraction; blood outside the reach is unaffected. Both sides
of the cloth are treated equally. This approximates adhesion in combination
with the existing liquid cohesion/surface tension; it does not enforce a
specified contact angle or model absorption into tissue.

For one-way cloth, these effects change only blood velocity, never cloth motion.
For volumetric bodies, drag and wetting apply an opposite reaction to the triangle's
corners using `fluidReactionScale`. At one, this conserves momentum; at zero,
only blood responds. Drag only changes sliding motion at contact. Wetting adds
a bounded normal pull within its reach, including on departing drops, but does
not clamp their outward speed to zero. Its bound uses relative blood/wall motion.
No additional surface search or GPU pass is required. Restitution
still controls bounce independently. The velocity changes use the existing
nearest-triangle pass and cached candidates: no new neighbor search, GPU pass,
or per-frame CPU readback. Added storage is one float4 (16 bytes) per allocated
particle for contact support and an extra float4 per soft body for settings.
This does not add continuous collision detection.

In `examples/physics/fluid_surgical_pocket.cpp`, tune
`kBloodClothSurfaceDrag`, `kBloodClothAdhesion`, and
`kBloodClothAdhesionRange`, then rebuild the example. Turn drag and adhesion
to zero to compare against dry contact alone.

The surgical example uses two cloth sheets with compliant perimeter
attachments. There is no cloth cutting or triangle-level self-collision.
Fluid contact is discrete, so extremely fast particles or tools can still
cross a thin sheet between steps; this is not continuous collision detection.

```bash
cmake --build build/linux-debug --target example_physics_fluid_surgical_pocket -j 4
./build/linux-debug/bin/example_physics_fluid_surgical_pocket
./build/linux-debug/bin/example_physics_fluid_surgical_pocket --with-tube
```

Space releases blood; cloth is active from the start. The default is a
photo-inspired surgical composition: a concave rear sheet and a pale rounded
foreground sheet at the lower right. One central blood block drops onto the
tissues and flows toward the broad left pocket; shallow foreground depressions
can retain smaller patches. There are no separately spawned puddles. The
dividing line on the foreground is painted in the texture: it has no slit,
disconnected vertices or extra body.
With `--with-tube`, blood instead starts inside the existing volumetric vein,
positioned above this layout, with its collision/pressure settings unchanged.
`--auto-release` is available for capture/testing.

In attached-vein mode, pressing Space first fits the waiting pool into the
**current deformed** tube, not its original position. The example reads particle
positions once, then finds wall-cleared positions for all 160 blood particles.
It checks both tube and cloth triangles, preserves particle radii/masses and
axial spacing, and uses staggered cross-sections where the original rectangular
block will not fit. Positions and previous positions are reset together and
release velocity starts at zero, avoiding an artificial launch impulse.
This CPU fitting/readback is only performed on a release request; normal physics
still runs on the GPU. If there is insufficient space, the pool remains paused
and a warning explains why (Space can retry). Both tube examples now close the
ends with stiff triangle disks pinned to the inner end rings. This approximates
the blocking effect of surgical clamps, not their instruments or tissue-pinching
mechanics. The seals follow the tube, have one-way blood contact, and do not
change the middle wall's pressure coupling. They add 26 points, 24 triangles,
and 24 one-way pins, with no per-frame CPU work. Their helper is
`examples/helpers/vein_end_seals.h`. The spawn fitting also checks these seals.
The spawn helper is
`examples/helpers/vein_blood_spawn.h`; it is specific to this horizontal
procedural vein, not a general organ-volume emitter.

The reference geometry is in `examples/helpers/surgical_reference_geometry.h`.
It uses 81 background and 143 foreground points. The dark rear tissue uses
`assets/textures/surgical/fascia_background.png` for broad fibres and streaks;
the pale foreground keeps `serosa_reference.png` for fine vessels and the
painted crease. These details are textures, not extra simulated geometry.
The visible and collision triangles match. Six invisible, blood-only static
boxes enclose the pocket, including a backup floor. They do not move
with the camera, and are not a guarantee against arbitrary high-speed tunnelling.
For open blood, the front wall is closer and the left wall follows the camera
edge at an angle, reducing the hidden area into which blood can spread. Tune
`kOpenBloodFrontLimit`, `kOpenBloodLeftIntercept`, and `kOpenBloodLeftSlope`
in the example; these are coordinates before scene scaling. The optional vein
keeps its original enclosure, and both layouts still use six walls.
`--rectangular-view` removes the circular visual mask for inspection.
`--validate-scene` enables slower CPU readback and containment diagnostics;
leave it off for normal viewing. This is a stylized approximation of the
provided photo, not an anatomically reconstructed or calibrated organ.

The default open-blood scene uses 55% of the former dimensions, with the camera
moved proportionally closer to preserve its framing. Particle radius and
spacing stay at 0.05 and 0.10; the single block has 600 particles, versus the
previous 392 spread across three blocks. This increases blood coverage without
requiring thousands of particles, but is not a guarantee of higher FPS. The
cloth, its mass, and the invisible enclosure are scaled together; no new
per-frame simulation passes are added. Tune `kOpenSceneScale`,
`kCentralBloodCenter` (before scaling), and `kCentralBloodSize` (actual simulation
units) in the example. `--with-tube` retains its previous scale and blood setup.

The reference foreground retains its original two shallow depressions. Its
quarter-sphere edge curls upward to contain blood instead of deepening the
pockets. In `examples/helpers/surgical_reference_geometry.h`, tune
`kForegroundRimHeight` (absolute Y before scene scaling),
`kForegroundRimWidth` (width of the transition into the raised edge), and
`kForegroundRimCrestWidth` (width of its flat crest). The curved edge and clipped
ends use the same continuous tissue mesh. This changes both the visible cloth
and its collision surface; no invisible walls or points are added. The mesh
remains 143 points, and the original pocket centers are unchanged.

In `authorSurroundingTissues()` in the surgical example,
`kForegroundSurfaceDrag` slows sliding, `kForegroundAdhesion` keeps blood near
the cloth, and `kForegroundFriction`/`kForegroundStaticFriction` resist sliding
and the onset of sliding. These overrides apply only to the reference
foreground; the background and `--simple-tissues` retain their previous values.
Blood remains simulated and can overflow a filled depression. No particles
are frozen or removed, and blood still does not deform the cloth.

Use `--simple-tissues` to restore the previous two seeded 7-by-5 sheets,
camera, and original blood-spawn location. It can also be combined with
`--with-tube`. The existing user-edited seed settings are retained.

Tune `kClothStretchCompliance`, `kClothBendCompliance`,
`kClothAttachmentCompliance`, `kClothColumns`, `kClothRows`, and the tissue shape/placement table in
`examples/physics/fluid_surgical_pocket.cpp` for the simple layout. The reference
layout uses its own finer mesh and firmer stretch/bend settings to support its
rounded resting shape. Sheet thickness there affects
mass only, not geometry. This is a stylized example, not calibrated tissue.

#### Particle-surface rendering and narrow-range smoothing

The tube and surgical-pocket examples enable `fluidVisuals.useNarrowRangeFilter`.
This follows the approach of the PhysX-for-Unity renderer: draw particle
ellipsoids (stretched or flattened spheres), smooth their visible depth first
horizontally and then vertically, and finish with a small two-dimensional
cleanup. Much nearer surfaces are excluded from smoothing; the influence of
much farther surfaces is limited so they do not pull the visible liquid deeply
backwards. Empty pixels remain empty. This is not a generated triangle mesh or
a tissue-projected film.

Tune the `fluidVisuals` block in either example:

- `filterWorldRadius`: smoothing reach in scene units. The examples use
  `0.3 * kFluidParticleRadius`; increase gradually for wider smoothing.
- `filterRadiusPixels`: maximum reach in image pixels, capped at 20. The actual
  reach depends on camera distance and `filterWorldRadius`.
- `filterDepthThreshold`: depth difference allowed within the same surface,
  initially one particle radius. Excessive values may merge distinct layers.
- `narrowRangeClampRatio`: limits how far a distant sample can pull the result,
  as a fraction of that threshold; initially 0.25.
- `useNarrowRangeFilter = false`: restores the single bilateral filtering pass,
  not the previous particle-shape limits.

The shared particle-shape calculation permits a thin axis in dense sheets,
while isolated airborne particles stay round. It reuses the existing fluid neighbors and
changes rendering data only: physical positions, radii and forces are unchanged.
This shape adjustment applies to all fluid scenes. The narrower shape limits
and smoothing are PhysX-inspired, not an exact reproduction of its internal
shape calculation or Unity lighting.

The three smoothing passes reuse the two existing fluid-depth images; they
allocate no additional full-resolution images. Horizontal/vertical smoothing
avoids a large square search, but there are now three passes instead of one,
so a performance improvement is not guaranteed, especially for small radii.
No extra neighbor search or GPU-to-CPU readback is introduced.

Isolated drops touching contact-only cloth receive additional sideways spreading
in the normal renderer. This extra spreading fades continuously as surrounding
blood increases; dense pools retain their neighbor-derived shape. Neighbor
influence is distance-weighted, replacing the former four-neighbor cutoff.
The displayed drop follows the cloth's local orientation, and its displayed
center is lowered so a fully resting isolated drop does not float above the
cloth after flattening. Physical positions are not moved. Detached drops return
smoothly to their airborne shape as their distance from cloth increases.

Tune the visual constants near the top of
`assets/shaders/physics/fluid/render/physics_fluid_build_render_anisotropy.cs.hlsl`:

- `kIsolatedSurfaceSpread = 1.65`: isolated resting drop's sideways radius divided
  by particle radius. Larger spreads wider and reduces height; isolated ellipsoid
  volume is preserved, rather than increasing the amount of visible liquid.
- `kPoolNeighborWeight = 6.0`: accumulated distance-weighted neighbor influence
  at which extra isolated-drop spreading disappears.
- `kSurfaceDetachRadius = 1.8`: distance from cloth, in particle radii, where the
  cloth-specific shape effect reaches zero.

The transition follows current neighbor distances and cloth proximity; it is
not a time-based spreading simulation. This is a visual wetting approximation,
not a calibrated contact-angle model. No persistent stains are painted, and
volumetric tubes and rigid surfaces do not receive this cloth-specific treatment.
It adds one float4 (16 bytes) per simulated particle for display offsets, plus
at most 16 already-cached cloth-triangle checks per sparse fluid particle per
render-data update, not per collision iteration. Dense pool interiors skip
these checks. No tissue-film images are allocated.

#### Seeded cloth shapes with B-splines

With `--simple-tissues`, the surgical example starts each cloth from a cubic B-spline surface. A B-spline
is a smooth surface shaped by a grid of handles generated from a seed. The handles are not
extra simulated particles: the surface is sampled once, before simulation, at
the existing `kClothColumns` by `kClothRows` positions. Those sampled positions
define both the visible triangles and collision triangles, plus the initial
stretch lengths and bending angles. There is no spline evaluation per frame.

Edit `kDarkClothShape` and `kPinkClothShape` in
`examples/physics/fluid_surgical_pocket.cpp`:

```cpp
constexpr cressim::neo::examples::helpers::ClothShapeSettings kDarkClothShape{
    /* seed */ 1u,
    /* heightVariation */ 0.30f,
    /* outlineVariation */ 0.15f};
```

`seed` selects a repeatable random pattern. The same seed and shape settings
produce the same initial surface across launches, independent of the clock or
which other tissue was generated first. This guarantees the starting shape,
not bit-identical GPU simulation after it starts moving.

`heightVariation` controls bumps and depressions. `outlineVariation` controls
irregular edges. Both are nonnegative distances in local scene units: they
bound the generated handle offsets, and the spline blends those offsets, so
the actual surface changes are usually smaller. Changing either amount keeps
the other random pattern unchanged. Outline variation is capped at 15% of the
smaller half-size to prevent the initial sheet from folding over itself.

Size (`halfWidth`, `halfDepth`), base bowl depth (`rise`), position (`center`),
and tilt remain in the tissue table. Random variation is applied before tilt
and positioning. Setting both variations to zero restores the original bowl;
no manual point editing is needed. The perimeter remains attached to the
generated shape; gravity can still deform the interior. Large height changes
can make steep slopes or move tissues into each other, so placement still
needs checking when changing the shape.

The helper `examples/helpers/cloth_bspline_geometry.h` supports larger control
grids too, using cubic clamped uniform B-splines. The scene's 4-by-4 grid is the
single-span case, mathematically equivalent to a bicubic Bezier patch. More
handles do not automatically increase simulation detail: small sculpted
features still require enough sampled cloth points to represent them. The
default remains 35 points per tissue, with the existing one-way blood contact
and optional volumetric vein unchanged.

### Volumetric and meshfree sources

For tetrahedral soft bodies, the source can be a regular grid, a tetrahedral
mesh, or TetGen files. The regular-grid source is useful for procedural tissue
patches, while imported sources preserve an externally prepared volume. Edge
and volume compliance control the distance and volume constraints respectively.

The surgical vein calibrates `source.tetMesh.elasticReference` once with
`physics::makeTetElasticReference` from `physics/tet_elasticity.h`. Keep this
reference when subdividing or cutting the mesh. Edge compliance then accounts
for edge length and the incident material volume; volume compliance scales
with each tetrahedron's rest volume. Uniform expansion or compression retains the same total
elastic energy after subdivision. Finite solver iterations and changes in
element directions still introduce discretization error. Zero reference
values retain the existing per-constraint settings for other soft bodies.

The surgical scene cuts directly into the current mesh. Plane/edge intersections
and finite blade-footprint boundaries create conforming tetrahedra only where
the incision needs them. Approaching the tube neither subdivides it nor reads
its particle state back to the CPU. Explicit preview subdivision remains available
through `prepareVeinNearBladeTips` for helper users; the scene does not install
that additional neighborhood when making a cut. Pending boundary fits stay on
the CPU until an incision opens material, and inherit the latest live positions,
previous positions and velocities before installation.

The surgical vein opts into `MeshResourceDesc::softBodyDeformationNormals`.
The cutting mesh inherits its original smooth normal field, UVs and tangent data
through the same point interpolation as positions. Separate render components
keep the curved wall and flat end rims distinct; new wound faces receive their
own normals. The GPU transports these reference normals with the local surface
deformation, using rest corner angles, so splitting an unchanged face does not
replace its shading with averages from a different collection of small triangles.
The existing normal-update dispatch is reused. No collision surface, material
constraint, particle position, mass or velocity is modified by this appearance
transfer. Other meshes retain the default area-weighted geometric normals.
`test_physics_vein_surface_appearance` checks interpolation, sharp rims, UVs, new
wound faces, and the actual GPU normal output before and after a volume-preserving
stretch and rotation. It also verifies that repeated cached preparation leaves
the live point/tet counts and render mesh unchanged. `test_physics_vein_preparation`
checks the physical behavior of refined material after it is installed.

Jaw intent advances while Close is held, independently of contact-limited jaw
position. Cutting follows newly requested sharp-edge movement; physical blade
movement still goes through collision checks. Opening reverses immediately from
the actual jaw position, and releasing the control discards the motor backlog.
Pose and jaw requests are checked sequentially when both are active, so a blocked
wrist does not also freeze the jaw motor. Cutting is active before blood release;
Space controls only the blood.

Closing commands retain the furthest requested closure, ignore pose noise within
half the existing contact accuracy, and accumulate unfinished finite footprints.
No new edge movement means no repeated cut attempt. Reopening resets progress.
The blade proxy uses three adjoining thin rails, offset onto the actual material
side of the dVRK blade plate. The former round proxy straddled its sharp plane
and could hit uncut tissue on the opposite side before the edge reached it.
Plane partitioning uses edge-to-tetrahedron adjacency instead of scanning the
entire growing mesh for each intersection. It first tries reusing existing
material points, accepting them only within `kScissorEdgeContactTolerance` and
the existing element-quality checks. This avoids unnecessarily thin elements
without increasing the permitted cutting error. Finite edge contact uses
Euclidean distance to the blade footprint, within that same contact tolerance,
rather than unbounded half-plane expansion of a narrow per-frame strip.

`MeshResourceDesc::softBodyTriangleFlags` marks the actual new wound faces and
their incident outer-wall rim. These flags survive refinement and use the
existing triangle buffer's fourth word. Wound contact follows each face's
oriented material side: two initially coincident wound copies move to opposite
sides of a blade rather than being pushed together. Outer rim faces retain
their ordinary physical contact normals. The motion guard permits wound/rim
yielding while preserving stretch limits and fixed-point blocking; untouched
tube faces retain the normal bounded approach check. No tool/tissue collisions
are switched off after a cut.

The motion guard compares the same material point under the old and proposed
tool poses. A changed closest point is not counted as extra tissue indentation.
Contact normals and both acceptance/bisection comparisons account for roundoff,
including when a capsule line intersects a face. Wound faces and their immediate
rim use contact projection and stretch recovery, rather than requiring clearance
from every old face of an incision. Intact
walls retain their bounded approach clearance. Fixed triangles retain the
geometric crossing guard. Longitudinal vein strain is measured over the original
material spacing: a connected-edge stencil follows refinement but never bridges
a disconnected wound. Actual tool/tissue collision remains enabled throughout.
`--auto-test-cut-contact` places the tool in clear space, approaches through the
normal guarded controls, holds Close, checks complete jaw closure, then withdraws
through the same controls. With `--validate-scene`, failed closure or withdrawal
fails the run. Its timing output measures real wall-clock time, independently of
the simulation timestep. It can run with or without `--auto-release`.

The surgical scene adds a soft recoil response only to newly duplicated cut
points. This is an explicit scene approximation for a resolvable wound opening,
not calibrated vessel pretension. `kVeinWoundOpeningInBloodDiameters` sets its
target in blood-particle diameters, and `kVeinWoundOpeningCompliance` controls
how readily external contact compresses it. Zero opening disables this response.
It acts along the world-space blade-plane normal at the time of the cut, so
sliding the edges past each other cannot satisfy the opening requirement. It
does not attract separated sides, fix their positions, or alter blood forces.
The two cut points receive mass-weighted opposite corrections. Existing XPBD
edge dispatches, buffers, volume preservation and inversion checks are reused;
there is no per-frame CPU correction or new GPU pass. The general authored
distance API exposes `minimumDistance`, `normalSeparation` and
`separationDirection`; defaults preserve ordinary distance constraints. Normal
separation uses a fixed world-space axis, rather than a transported material
frame, which limits this approximation for large subsequent vessel rotations.

The background's lower panel recedes behind the vein instead of sloping forward
under its hollow interior. All five rows of the existing rear curve now attach
to matching outer-wall points. Three adjoining panel rows have soft, two-way
minimum-clearance contacts against the rear of the vein, keeping them behind it
as it sags. The surrounding background plane retains the embedded diameter
fraction. Blood still collides with both tissues and the vein.
`--auto-test-drainage --with-tube --with-scissors --frames 1800` automatically
releases blood, approaches and cuts through the guarded controls, withdraws,
and requires at least 16 of 160 particles below the tube after settling. It also
checks the uncut tube for leakage, verifies positive element volumes, and fails
if any tissue's blood collision is disabled. Add `--experimental-cuda` to test
the CUDA neighbor backend with the same physics.

PSM pushing on the volumetric tube retains a bounded yielding allowance and
longitudinal stretch protection. In `examples/helpers/surgical_cloth_response.h`,
`kTubeToolContactAllowance = 0.080f` permits bounded overlap during ordinary
contact, capped at 80% of the capsule radius. The actual wound and its immediate
rim use contact/stretch recovery rather than requiring greater distance from
every old incision face. Fixed-point blocking,
whole-triangle contact and inversion protection remain active.

`kTubeMaxStretchRatio = 2.0f` stops proposed contact movement that would extend
a longitudinal tube connection beyond twice its rest length. For an elongated
tet mesh, rest-space connections with less than half their direction along its
longest axis are excluded from this controller limit. Short wall-thickness
connections can change during bending without elongating the vein. The volume
solver and local motion guard still protect those elements. Other tet shapes
retain the all-edge check. The query predicts contact
movement on both edge ends, so moving a region together does not count as
stretch. Already excessive stretch can decrease, but a push cannot worsen it;
retreat stays possible. Neighbor/rest-length data is uploaded only when topology
or attachment metadata changes, including after preparation and cuts. This is
an example interaction limit, not a physiological failure model. The attached
vein retains zero wall-volume compliance: a lifting push must not be absorbed
by crushed wall material. The hollow tube's exposed front can still bend inward
without moving its rear strip appreciably. Two-way rear attachments support the
wall and carry lifting motion into the background tissue. The special loose-centre
attachment preset has been removed; blood settings are unchanged.
This bounded allowance is retained because the smaller value stops tool motion
before the joined tube and background can respond to the load.
Supported cloth uses its existing
backing-displacement limit rather than a clearance against its unmoved surface.
A zero-distance contact against movable tissue supplies a fallback normal instead
of unconditionally blocking every movement, including retreat. Only the distal
4 cm of the shaft has a collider in this local scene; the full 36.75 cm shaft
could reach the cropped cloth's pinned boundary outside the working field.
`test_physics_tube_tool_push` compares pushing on identical pinned hollow tubes
with the former and updated guards, and checks excessive stretch, free
translation, pinned ends, positive element volumes, and retreat. Its vertical
variant pushes from above and below with wrist-sized capsules. CUDA-mode
variants are registered when the experimental backend is built.
`test_physics_vein_tissue_attachment` uses the scene's rear-strip helper and
matching tube/cloth geometry, masses, and compliance. Its tool can collide with
the tube only: the test checks a front dent with little background displacement,
up/down loading near the attached rear strip with tube and cloth movement in the
same direction, attachment separation,
anchored cloth edges, and positive element volumes. A CUDA variant runs the
same checks.

Tetrahedron authoring normalizes vertex winding to positive rest volume. The
volume solve uses signed volume, so an inside-out element is not accepted as
having the correct volume. A separate minimum-volume projection resists
compression below 10% of rest volume, independent of elastic compliance. It runs
two local solve/gather rounds after contact and attachment adjustments, rather
than mixing the correction into the earlier elastic solve. Shared vertices
average only active minimum-volume corrections. This is an iterative target;
the swept safeguard below remains the final inversion protection.

Before coupled fluid solves, and after each substep's position solves, a GPU motion safeguard checks the
whole movement from the previous valid positions, not just the endpoint. Each
tet certifies the 16 corners of the box of independent vertex movement fractions.
Signed volume is affine in each vertex separately, so these corner values bound
all combinations inside the box, including the complete motion path. An unsafe
tet shortens its four vertices' movements with a 1% rest-volume safety floor.
Shared vertices take the smallest incident limit; the box bound remains valid
when different vertices receive different limits. A compressed element therefore
cannot freeze a separate region of the same body. The minimum-volume projection
helps avoid repeated local stalls at the floor. The inversion regression covers
shared-vertex motions that would invalidate a naive per-vertex clamp and valid
translation elsewhere within the same body.

Each protection call uses four local-repair dispatches followed by two swept
guard dispatches, only when tetrahedra exist. The last repair gather also resets
the safety scratch, eliminating a separate clear dispatch. Healthy tetrahedra
skip barrier-gradient calculations after the volume check. It reuses tet correction buffers
and a dedicated four-byte motion fraction per particle. Collision/radix scratch
can remain live across solving rounds and is not overwritten by this protection.
There are no new collision searches or CPU readbacks. Coupled fluid/tet scenes check before each fluid iteration as well
as at the end; scenes without this coupling only check at the end of the substep.
It assumes a valid substep start; externally teleported/inverted
states rely on signed-volume recovery. It does not prevent separate parts of a
body from intersecting each other, nor reposition inactive blood inside a
moving tube. Regular tetrahedral authoring still creates no bend constraints.

Blood pressure and ordinary two-way surface contact use the accepted tissue
shape. After final tube protection and velocity reconstruction, two position-only
separation passes repair residual overlaps against cached nearby triangles.
These passes neither modify blood velocity nor push the tissue again; the later
contact-velocity solve still handles actual movement of the wall. This avoids
turning a final geometric repair into an artificial launch speed. It is bounded
discrete overlap repair, not continuous collision detection or a guarantee for
large teleports or arbitrarily narrow gaps.

Soft render positions, normals and drawing bounds are updated only after the
last physics substep. Intermediate copies are not consumed by the solver or
renderer. With four substeps this removes 15 drawing-preparation dispatches
per physics update without changing the final rendered geometry.

| C++ | Python |
| --- | --- |
| {cpp:func}`World::setSoftBody <cressim::neo::engine::World::setSoftBody>` | {py:meth}`World.set_soft_body <cressim_neo.World.set_soft_body>` |
| {cpp:func}`World::setMeshfreeSoftBody <cressim::neo::engine::World::setMeshfreeSoftBody>` | {py:meth}`World.set_meshfree_soft_body <cressim_neo.World.set_meshfree_soft_body>` |

::::{tab-set}

:::{tab-item} C++

```cpp
SoftBodyComponent softBody{};
softBody.source.kind = SoftBodySourceKind::RegularGrid;
softBody.source.regularGrid.size = {2.0f, 0.3f, 2.0f};
softBody.source.regularGrid.targetParticleSpacing = 0.1f;
softBody.particleMass = 0.01f;
softBody.particleRadius = 0.05f;
softBody.edgeCompliance = 4.5e-3f;
softBody.volumeCompliance = 2.6e-3f;
softBody.material.contact.friction = 0.8f;
softBody.selfCollisionEnabled = true;

world.setSoftBody(tissueEntity, softBody);
```

:::

:::{tab-item} Python

```python
soft_body = neo.SoftBodyComponent()
soft_body.source.kind = neo.SoftBodySourceKind.RegularGrid
soft_body.source.regular_grid.size = neo.Float3(2.0, 0.3, 2.0)
soft_body.source.regular_grid.target_particle_spacing = 0.1
soft_body.particle_mass = 0.01
soft_body.particle_radius = 0.05
soft_body.edge_compliance = 4.5e-3
soft_body.volume_compliance = 2.6e-3
soft_body.material.contact.friction = 0.8
soft_body.self_collision_enabled = True

world.set_soft_body(tissue_entity, soft_body)
```

:::

::::

## Fluids

{cpp:struct}`FluidComponent <cressim::neo::engine::FluidComponent>` and
{py:class}`FluidComponent <cressim_neo.FluidComponent>` initialize fluids in
the same particle framework. Their material parameters include density,
viscosity, cohesion, surface tension, and vorticity terms.

Fluid particles are initialized from a regular grid whose size and target
spacing determine the initial particle distribution. Particle radius and mass
must be chosen consistently with the intended scale; fluid material parameters
then control contact, viscosity, cohesion, surface tension, vorticity, and the
gravity scale.

| C++ | Python |
| --- | --- |
| {cpp:func}`World::setFluid <cressim::neo::engine::World::setFluid>` | {py:meth}`World.set_fluid <cressim_neo.World.set_fluid>` |

::::{tab-set}

:::{tab-item} C++

```cpp
FluidComponent fluid{};
fluid.source.kind = FluidSourceKind::RegularGrid;
fluid.source.regularGrid.size = {1.0f, 1.0f, 1.0f};
fluid.source.regularGrid.targetParticleSpacing = 0.08f;
fluid.particleRadius = 0.04f;
fluid.particleMass = 0.01f;
fluid.material.viscosity = 1.5f;
fluid.material.cohesion = 0.8f;
fluid.material.surfaceTension = 1.5f;
fluid.material.vorticityConfinement = 0.25f;
fluid.visualColor = {0.16f, 0.56f, 0.96f, 0.4f};

world.setFluid(fluidEntity, fluid);
```

:::

:::{tab-item} Python

```python
fluid = neo.FluidComponent()
fluid.source.kind = neo.FluidSourceKind.RegularGrid
fluid.source.regular_grid.size = neo.Float3(1.0, 1.0, 1.0)
fluid.source.regular_grid.target_particle_spacing = 0.08
fluid.particle_radius = 0.04
fluid.particle_mass = 0.01
fluid.material.viscosity = 1.5
fluid.material.cohesion = 0.8
fluid.material.surface_tension = 1.5
fluid.material.vorticity_confinement = 0.25
fluid.visual_color = neo.Float4(0.16, 0.56, 0.96, 0.4)

world.set_fluid(fluid_entity, fluid)
```

:::

::::

## Strands

{cpp:struct}`StrandComponent <cressim::neo::engine::StrandComponent>` and
{py:class}`StrandComponent <cressim_neo.StrandComponent>` define rest positions
and stretch, bend, twist, and distance compliance for cable- and thread-like
behavior. Strands support self-collision, collision filtering, and suturing
path tracking.

The rest-position sequence defines the strand topology. Static particle indices
anchor selected strand particles; the compliance parameters independently tune
stretch/shear, bend, twist, and distance behavior.

| C++ | Python |
| --- | --- |
| {cpp:func}`World::setStrand <cressim::neo::engine::World::setStrand>` | {py:meth}`World.set_strand <cressim_neo.World.set_strand>` |

::::{tab-set}

:::{tab-item} C++

```cpp
StrandComponent strand{};
strand.restPositions = {
    {0.0f, 0.0f, 0.0f},
    {0.0f, 0.1f, 0.0f},
    {0.0f, 0.2f, 0.0f},
};
strand.staticParticleIndices = {0u};
strand.particleMass = 0.01f;
strand.particleRadius = 0.02f;
strand.stretchShearCompliance = 1.0e-4f;
strand.bendCompliance = 1.0e-3f;
strand.twistCompliance = 1.0e-3f;

world.setStrand(strandEntity, strand);
```

:::

:::{tab-item} Python

```python
strand = neo.StrandComponent()
strand.rest_positions = [
    neo.Float3(0.0, 0.0, 0.0),
    neo.Float3(0.0, 0.1, 0.0),
    neo.Float3(0.0, 0.2, 0.0),
]
strand.static_particle_indices = [0]
strand.particle_mass = 0.01
strand.particle_radius = 0.02
strand.stretch_shear_compliance = 1.0e-4
strand.bend_compliance = 1.0e-3
strand.twist_compliance = 1.0e-3

world.set_strand(strand_entity, strand)
```

:::

::::

## Joints

Ball, hinge, spherical, and slider joints connect two rigid-body entities.
Their state objects define local anchors and frames, optional limits, and—where
supported—drive targets and compliance. The `World` joint-authoring methods
take entity IDs, resolve the corresponding rigid bodies, and require both
entities to be in the same environment.

```{note}
Author joints through `World`, rather than directly through the underlying
physics world, so entity ownership and environment membership are validated.
```

| C++ | Python |
| --- | --- |
| {cpp:struct}`BallJointState <cressim::neo::physics::BallJointState>` · {cpp:func}`World::upsertBallJoint <cressim::neo::engine::World::upsertBallJoint>` | {py:class}`BallJointState <cressim_neo.BallJointState>` · {py:meth}`World.upsert_ball_joint <cressim_neo.World.upsert_ball_joint>` |
| {cpp:struct}`HingeJointState <cressim::neo::physics::HingeJointState>` · {cpp:func}`World::upsertHingeJoint <cressim::neo::engine::World::upsertHingeJoint>` | {py:class}`HingeJointState <cressim_neo.HingeJointState>` · {py:meth}`World.upsert_hinge_joint <cressim_neo.World.upsert_hinge_joint>` |
| {cpp:struct}`SphericalJointState <cressim::neo::physics::SphericalJointState>` · {cpp:func}`World::upsertSphericalJoint <cressim::neo::engine::World::upsertSphericalJoint>` | {py:class}`SphericalJointState <cressim_neo.SphericalJointState>` · {py:meth}`World.upsert_spherical_joint <cressim_neo.World.upsert_spherical_joint>` |
| {cpp:struct}`SliderJointState <cressim::neo::physics::SliderJointState>` · {cpp:func}`World::upsertSliderJoint <cressim::neo::engine::World::upsertSliderJoint>` | {py:class}`SliderJointState <cressim_neo.SliderJointState>` · {py:meth}`World.upsert_slider_joint <cressim_neo.World.upsert_slider_joint>` |

::::{tab-set}

:::{tab-item} C++

```cpp
HingeJointState joint{};
joint.bodyA = baseEntity;
joint.bodyB = linkEntity;
joint.localAnchorA = {0.0f, 0.5f, 0.0f};
joint.localAnchorB = {0.0f, -0.5f, 0.0f};
joint.limitEnabled = true;
joint.limitMin = -0.5f;
joint.limitMax = 0.5f;

world.upsertHingeJoint(joint);
```

:::

:::{tab-item} Python

```python
joint = neo.HingeJointState()
joint.body_a = base_entity
joint.body_b = link_entity
joint.local_anchor_a = neo.Float3(0.0, 0.5, 0.0)
joint.local_anchor_b = neo.Float3(0.0, -0.5, 0.0)
joint.limit_enabled = True
joint.limit_min = -0.5
joint.limit_max = 0.5

world.upsert_hinge_joint(joint)
```

:::

::::

## Custom Constraints

The engine also supports user-authored constraints for surgical task-specific
simulations. Routed cable constraints enforce a path length across guide points
attached to rigid bodies, which can be used to simulate cable-driven robots.
Rigid-particle and rigid-strand attachment constraints can connect surgical
tools, needles, and threads. Suturing simulation couples strand and rigid proxy
particles with soft tissue through path-following constraints.

| C++ | Python |
| --- | --- |
| {cpp:struct}`AuthoredRoutedCableConstraintState <cressim::neo::physics::AuthoredRoutedCableConstraintState>` · {cpp:func}`World::upsertRoutedCableConstraint <cressim::neo::engine::World::upsertRoutedCableConstraint>` | {py:class}`AuthoredRoutedCableConstraintState <cressim_neo.AuthoredRoutedCableConstraintState>` · {py:meth}`World.upsert_routed_cable_constraint <cressim_neo.World.upsert_routed_cable_constraint>` |
| {cpp:struct}`AuthoredRigidParticleAttachmentConstraintState <cressim::neo::physics::AuthoredRigidParticleAttachmentConstraintState>` · {cpp:func}`World::upsertRigidParticleAttachmentConstraint <cressim::neo::engine::World::upsertRigidParticleAttachmentConstraint>` | {py:class}`AuthoredRigidParticleAttachmentConstraintState <cressim_neo.AuthoredRigidParticleAttachmentConstraintState>` · {py:meth}`World.upsert_rigid_particle_attachment_constraint <cressim_neo.World.upsert_rigid_particle_attachment_constraint>` |
| {cpp:struct}`AuthoredStrandRigidAttachmentConstraintState <cressim::neo::physics::AuthoredStrandRigidAttachmentConstraintState>` · {cpp:func}`World::upsertStrandRigidAttachmentConstraint <cressim::neo::engine::World::upsertStrandRigidAttachmentConstraint>` | {py:class}`AuthoredStrandRigidAttachmentConstraintState <cressim_neo.AuthoredStrandRigidAttachmentConstraintState>` · {py:meth}`World.upsert_strand_rigid_attachment_constraint <cressim_neo.World.upsert_strand_rigid_attachment_constraint>` |
