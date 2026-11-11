file(GLOB_RECURSE PROJECT_HEADER CONFIGURE_DEPENDS
    ${PROJECT_SOURCE_DIR}/include/physics/*.h
)

file(GLOB_RECURSE TARGET_HEADER CONFIGURE_DEPENDS
    ${PROJECT_SOURCE_DIR}/src/physics/*.h
)

file(GLOB_RECURSE TARGET_SOURCE CONFIGURE_DEPENDS
    ${PROJECT_SOURCE_DIR}/src/physics/*.cpp
)

set(TARGET_NAME "cressim_neo_physics")

if(ENGINE_STATIC)
    add_library(${TARGET_NAME} STATIC ${TARGET_SOURCE})
else()
    add_library(${TARGET_NAME} SHARED ${TARGET_SOURCE})
    cressim_neo_configure_shared_library(${TARGET_NAME})
    target_compile_definitions(${TARGET_NAME} PRIVATE CRESSIM_NEO_PHYSICS_EXPORT)
    set_target_properties(${TARGET_NAME} PROPERTIES
        VERSION ${PROJECT_VERSION}
        SOVERSION ${PROJECT_VERSION_MAJOR}
    )

    if(WIN32)
        target_sources(${TARGET_NAME} PRIVATE ${CMAKE_BINARY_DIR}/generated/version.rc)
    endif()
endif()

cressim_neo_enable_clang_tidy(${TARGET_NAME})

target_sources(${TARGET_NAME} PRIVATE ${PROJECT_HEADER} ${TARGET_HEADER})

target_include_directories(${TARGET_NAME} PUBLIC
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/extern>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_include_directories(${TARGET_NAME} PRIVATE ${PROJECT_SOURCE_DIR}/src)

target_compile_definitions(${TARGET_NAME} PUBLIC
    CRESSIM_NEO_HAS_ULTRASOUND=$<BOOL:${CRESSIM_NEO_HAS_ULTRASOUND}>
)

target_link_libraries(${TARGET_NAME} PUBLIC cressim_neo_common cressim_neo_gpu cressim_neo_build_settings)
# Diligent assertion helpers are referenced by inline Diligent headers used in
# this library.  Link their platform implementation into this shared object:
# it has hidden visibility and therefore cannot be resolved from another DSO.
target_link_libraries(${TARGET_NAME} PRIVATE Diligent-TargetPlatform)
target_compile_definitions(${TARGET_NAME} PRIVATE
    CRESSIM_NEO_EXPERIMENTAL_CUDA_PHYSICS=$<BOOL:${CRESSIM_NEO_ENABLE_EXPERIMENTAL_CUDA_PHYSICS}>)
if(CRESSIM_NEO_ENABLE_EXPERIMENTAL_CUDA_PHYSICS)
    # Keep the CUDA compiler separate from the engine's C++ warning/tooling flags.
    add_library(cressim_neo_cuda_boundary OBJECT experimental/cuda_boundary.cu)
    set_target_properties(cressim_neo_cuda_boundary PROPERTIES
        POSITION_INDEPENDENT_CODE ON CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
    target_compile_options(cressim_neo_cuda_boundary PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
    target_sources(${TARGET_NAME} PRIVATE $<TARGET_OBJECTS:cressim_neo_cuda_boundary>)
    target_link_libraries(${TARGET_NAME} PRIVATE CUDA::cudart)
endif()
if(CRESSIM_NEO_HAS_ULTRASOUND)
    # cru_interface is an in-tree runtime dependency, not part of the public
    # CRESSim-Neo CMake package.  Keep it out of the installed export while
    # still linking this library in the build tree. Keep the linker file inside
    # BUILD_INTERFACE so cru_interface remains outside the installed package
    # export; add_dependencies() below retains the required build ordering.
    target_link_libraries(${TARGET_NAME} PRIVATE
        "$<BUILD_INTERFACE:$<TARGET_LINKER_FILE:cru_interface>>")
    add_dependencies(${TARGET_NAME} cru_interface)
endif()

set_target_properties(${TARGET_NAME}
    PROPERTIES
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
