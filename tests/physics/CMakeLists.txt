add_cressim_test(
    SUITE physics
    NAME world_soa_layout
    SOURCE physics_world_soa_layout.cpp
    LIBS cressim_neo_engine
)

add_cressim_test(
    SUITE physics
    NAME world_rigid_joints
    SOURCE physics_world_rigid_joints.cpp
    LIBS cressim_neo_engine
)

add_cressim_test(
    SUITE physics
    NAME world_joint_suppression_reallocation
    SOURCE physics_world_joint_suppression_reallocation.cpp
    LIBS cressim_neo_engine
)

add_cressim_test(
    SUITE physics
    NAME solver_context_split
    SOURCE physics_solver_context_split.cpp
    LIBS cressim_neo_engine
)

add_cressim_test(
    SUITE physics
    NAME rigid_compute_smoke
    SOURCE physics_rigid_compute_smoke.cpp
    LIBS cressim_neo_engine
)

add_cressim_test(
    SUITE physics
    NAME fluid_compute_smoke
    SOURCE physics_fluid_compute_smoke.cpp
    LIBS cressim_neo_engine
)

add_cressim_test(
    SUITE physics
    NAME solver_broad_phase_overflow
    SOURCE physics_solver_broad_phase_overflow.cpp
    LIBS cressim_neo_engine
)

add_cressim_test(
    SUITE physics
    NAME solver_mixed_shape_contacts
    SOURCE physics_solver_mixed_shape_contacts.cpp
    LIBS cressim_neo_engine
)

add_cressim_test(
    SUITE physics
    NAME rigid_restitution
    SOURCE physics_rigid_restitution.cpp
    LIBS cressim_neo_engine
)

add_cressim_test(
    SUITE physics
    NAME body_types
    SOURCE physics_body_types.cpp
    LIBS cressim_neo_engine
)

add_cressim_test(
    SUITE physics
    NAME soft_body_generation_regular_tet_grid
    SOURCE physics_soft_body_generation_regular_tet_grid.cpp
    LIBS cressim_neo_engine
)

add_cressim_test(
    SUITE physics
    NAME soft_body_authoring_roundtrip
    SOURCE physics_soft_body_authoring_roundtrip.cpp
    LIBS cressim_neo_engine
)

add_cressim_test(
    SUITE physics
    NAME soft_body_authoring_tet_mesh
    SOURCE physics_soft_body_authoring_tet_mesh.cpp
    LIBS cressim_neo_engine
)

add_cressim_test(
    SUITE physics
    NAME soft_body_authoring_tetgen_roundtrip
    SOURCE physics_soft_body_authoring_tetgen_roundtrip.cpp
    LIBS cressim_neo_engine
)

add_cressim_test(
    SUITE physics
    NAME soft_body_authoring_transform
    SOURCE physics_soft_body_authoring_transform.cpp
    LIBS cressim_neo_engine
)

add_cressim_test(
    SUITE physics
    NAME soft_body_authoring_failures
    SOURCE physics_soft_body_authoring_failures.cpp
    LIBS cressim_neo_engine
)

add_cressim_test(
    SUITE physics
    NAME strand_authoring
    SOURCE physics_strand_authoring.cpp
    LIBS cressim_neo_engine
)

add_cressim_test(
    SUITE physics
    NAME rigid_proxy_suturing_authoring
    SOURCE physics_rigid_proxy_suturing_authoring.cpp
    LIBS cressim_neo_engine
)

add_cressim_test(
    SUITE physics
    NAME particle_distance_constraint_authoring
    SOURCE physics_particle_distance_constraint_authoring.cpp
    LIBS cressim_neo_engine
)

add_cressim_test(
    SUITE physics
    NAME rigid_particle_attachment_constraint_authoring
    SOURCE physics_rigid_particle_attachment_constraint_authoring.cpp
    LIBS cressim_neo_engine
)

add_cressim_test(
    SUITE physics
    NAME strand_rigid_attachment_constraint_authoring
    SOURCE physics_strand_rigid_attachment_constraint_authoring.cpp
    LIBS cressim_neo_engine
)

add_cressim_test(
    SUITE physics
    NAME routed_cable_constraint_authoring
    SOURCE physics_routed_cable_constraint_authoring.cpp
    LIBS cressim_neo_engine
)

add_cressim_test(
    SUITE physics
    NAME rigid_distance_constraint_authoring
    SOURCE physics_rigid_distance_constraint_authoring.cpp
    LIBS cressim_neo_engine
)

add_cressim_test(
    SUITE physics
    NAME suturing_sequence_authoring
    SOURCE physics_suturing_sequence_authoring.cpp
    LIBS cressim_neo_engine
)

add_cressim_test(
    SUITE physics
    NAME suturing_runtime_updates
    SOURCE physics_suturing_runtime_updates.cpp
    LIBS cressim_neo_engine
)

add_cressim_test(
    SUITE physics
    NAME soft_gpu_scene_upload
    SOURCE physics_soft_gpu_scene_upload.cpp
    LIBS cressim_neo_engine
)

add_cressim_test(
    SUITE physics
    NAME fluid_unified_particle_pool
    SOURCE physics_fluid_unified_particle_pool.cpp
    LIBS cressim_neo_engine
)

add_cressim_test(
    SUITE physics
    NAME particle_material_tables
    SOURCE physics_particle_material_tables.cpp
    LIBS cressim_neo_engine
)

add_cressim_test(
    SUITE physics
    NAME soft_revision_tracking
    SOURCE physics_soft_revision_tracking.cpp
    LIBS cressim_neo_engine
)

add_cressim_test(SUITE physics NAME cloth SOURCE physics_cloth.cpp
    LIBS cressim_neo_engine)

add_cressim_test(SUITE physics NAME cloth_bspline SOURCE physics_cloth_bspline.cpp
    LIBS cressim_neo_engine)

add_cressim_test(SUITE physics NAME minimum_distance SOURCE physics_minimum_distance.cpp
    LIBS cressim_neo_engine)

add_cressim_test(SUITE physics NAME cloth_surface_material SOURCE physics_cloth_surface_material.cpp
    LIBS cressim_neo_engine)

add_cressim_test(SUITE physics NAME fluid_soft_surface_drag SOURCE physics_fluid_soft_surface_drag.cpp
    LIBS cressim_neo_engine)

add_cressim_test(SUITE physics NAME fluid_final_separation SOURCE physics_fluid_final_separation.cpp
    INCLUDE_SRC LIBS cressim_neo_engine)

add_cressim_test(SUITE physics NAME fluid_tissue_contact_only SOURCE physics_fluid_tissue_contact_only.cpp
    LIBS cressim_neo_engine)

add_cressim_test(SUITE physics NAME fluid_neighbor_search SOURCE physics_fluid_neighbor_search.cpp
    INCLUDE_SRC LIBS cressim_neo_engine)

add_cressim_test(SUITE physics NAME fluid_surface_neighbors SOURCE physics_fluid_surface_neighbors.cpp
    INCLUDE_SRC LIBS cressim_neo_engine)

add_cressim_test(SUITE physics NAME soft_tet_inversion SOURCE physics_soft_tet_inversion.cpp
    LIBS cressim_neo_engine)

target_sources(test_physics_fluid_final_separation PRIVATE
    ${PROJECT_SOURCE_DIR}/src/physics/physics_pass_definitions.cpp)

target_sources(test_physics_fluid_neighbor_search PRIVATE
    ${PROJECT_SOURCE_DIR}/src/physics/physics_pass_definitions.cpp)

target_sources(test_physics_fluid_surface_neighbors PRIVATE
    ${PROJECT_SOURCE_DIR}/src/physics/physics_pass_definitions.cpp)

add_cressim_test(SUITE physics NAME constant_upload_cache SOURCE physics_constant_upload_cache.cpp
    INCLUDE_SRC LIBS cressim_neo_physics)

add_cressim_test(SUITE physics NAME particle_radix_sort SOURCE physics_particle_radix_sort.cpp
    INCLUDE_SRC LIBS cressim_neo_engine)

target_sources(test_physics_particle_radix_sort PRIVATE
    ${PROJECT_SOURCE_DIR}/src/physics/physics_pass_definitions.cpp)

add_cressim_test(SUITE physics NAME particle_contact_eligibility SOURCE physics_particle_contact_eligibility.cpp
    INCLUDE_SRC LIBS cressim_neo_engine)

if(CRESSIM_NEO_ENABLE_EXPERIMENTAL_CUDA_PHYSICS)
    add_test(NAME test_physics_particle_contact_fallback
        COMMAND test_physics_particle_contact_eligibility --gpu)
    add_cressim_test(SUITE physics NAME cuda_boundary SOURCE physics_fluid_surface_neighbors.cpp
        LIBS cressim_neo_engine cressim_neo_cuda_boundary CUDA::cudart INCLUDE_SRC)
    target_compile_definitions(test_physics_cuda_boundary PRIVATE CRESSIM_TEST_CUDA_BOUNDARY=1)
    target_sources(test_physics_cuda_boundary PRIVATE
        ${PROJECT_SOURCE_DIR}/src/physics/physics_pass_definitions.cpp)
    add_cressim_test(SUITE physics NAME cuda_rigid_fallback SOURCE physics_cuda_rigid_fallback.cpp
        LIBS cressim_neo_engine)
    add_test(NAME test_physics_native_rigid_fallback COMMAND test_physics_cuda_rigid_fallback --native)
    set_tests_properties(test_physics_native_rigid_fallback PROPERTIES
        WORKING_DIRECTORY "$<TARGET_FILE_DIR:test_physics_cuda_rigid_fallback>")
    add_test(NAME test_physics_cuda_surface_drag
        COMMAND test_physics_fluid_soft_surface_drag --experimental-cuda)
endif()

add_cressim_test(SUITE physics NAME tool_surface SOURCE physics_tool_surface.cpp
    LIBS cressim_neo_engine)

if(CRESSIM_NEO_ENABLE_EXPERIMENTAL_CUDA_PHYSICS)
    add_test(NAME test_engine_cuda_tool_contact COMMAND test_engine_psm_tool_contact --experimental-cuda)
endif()

add_cressim_test(SUITE physics NAME vein_incision_geometry SOURCE physics_vein_incision_geometry.cpp
    LIBS cressim_neo_engine)

add_cressim_test(SUITE physics NAME vein_preparation SOURCE physics_vein_preparation.cpp
    LIBS cressim_neo_engine)

add_cressim_test(SUITE physics NAME vein_surface_appearance SOURCE physics_vein_surface_appearance.cpp
    LIBS cressim_neo_engine)
