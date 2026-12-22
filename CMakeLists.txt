cmake_minimum_required(VERSION 3.23)

project(CyNFS
    VERSION 0.2.0
    DESCRIPTION "Cy Neural Fluid Simulation - real-time neural 3D Eulerian fluid simulation built on CyNNL 0.4 (C++20 + Slang + Vulkan 1.3/1.4)"
    LANGUAGES C CXX
)

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
option(CYNFS_ENABLE_VULKAN      "Build the Vulkan 1.3/1.4 + Slang runtime (cynfs_vk)"        ON)
option(CYNFS_EMBED_SPIRV        "Embed compiled SPIR-V programs into cynfs_vk"               ON)
option(CYNFS_BUILD_TRAINER_CLI  "Build the cynfs-train CLI executable"                       ${PROJECT_IS_TOP_LEVEL})
option(CYNFS_BUILD_TESTS        "Build CPU (and Vulkan) tests"                               ${PROJECT_IS_TOP_LEVEL})
option(CYNFS_BUILD_BENCHMARKS   "Build cynfs-bench (requires Vulkan)"                        ${PROJECT_IS_TOP_LEVEL})
option(CYNFS_WARNINGS_AS_ERRORS "Treat compiler warnings as errors (/WX, -Werror)"           OFF)
option(CYNFS_INSTALL            "Generate install rules and the CyNFS CMake package (requires CYNFS_USE_INSTALLED_CYNNL=ON)" OFF)

set(CYNFS_PUBLIC_SLANG_DIR "${PROJECT_SOURCE_DIR}/shaders/public"
    CACHE PATH "Directory containing the CyNFS public Slang module (import cynfs;)")

if(PROJECT_IS_TOP_LEVEL)
    set(CMAKE_CXX_STANDARD 20)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CXX_EXTENSIONS OFF)
    set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
endif()

include(GNUInstallDirs)

# ---------------------------------------------------------------------------
# CyNNL >= 0.4.2 (cynnl::core, cynnl::vk, cynnl_add_slang_shader()) and doctest for the tests, through
# the import that CyNNL shares with the libraries built on it: several of them fit in one build.
#   - Default: sources of ${CYNNL_DIR} (sibling checkout ../CyNNL).
#   - CYNFS_USE_INSTALLED_CYNNL=ON: installed package.
# ---------------------------------------------------------------------------
option(CYNFS_USE_INSTALLED_CYNNL "Use an installed CyNNL package (find_package) instead of its sources" OFF)
set(CYNNL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../CyNNL" CACHE PATH "Path to the CyNNL source tree")

if(CYNFS_USE_INSTALLED_CYNNL)
    find_package(CyNNL 0.4.2 CONFIG REQUIRED)
    # An installed CyNNL comes without doctest: use the one of its sources when they are there. Otherwise
    # cynnl_import() looks for a doctest package.
    if(CYNFS_BUILD_TESTS AND NOT TARGET doctest::doctest AND EXISTS "${CYNNL_DIR}/third_party/doctest/doctest.h")
        add_library(cynfs_doctest INTERFACE)
        target_include_directories(cynfs_doctest SYSTEM INTERFACE "${CYNNL_DIR}/third_party")
        add_library(doctest::doctest ALIAS cynfs_doctest)
    endif()
elseif(NOT COMMAND cynnl_import)
    get_filename_component(_cynfs_cynnl_dir "${CYNNL_DIR}" ABSOLUTE)
    if(NOT EXISTS "${_cynfs_cynnl_dir}/cmake/ImportCyNNL.cmake")
        message(FATAL_ERROR
            "CyNFS: CyNNL >= 0.4.2 not found at '${_cynfs_cynnl_dir}'. "
            "Pass -DCYNNL_DIR=/path/to/CyNNL or -DCYNFS_USE_INSTALLED_CYNNL=ON.")
    endif()
    include("${_cynfs_cynnl_dir}/cmake/ImportCyNNL.cmake")
endif()
cynnl_import(FOR CyNFS VERSION 0.4.2 VULKAN ${CYNFS_ENABLE_VULKAN} DOCTEST ${CYNFS_BUILD_TESTS})

# ---------------------------------------------------------------------------
# Warning flags helper (PRIVATE so nothing leaks to consumers)
# ---------------------------------------------------------------------------
function(cynfs_configure_target target_name)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4 /permissive- /Zc:__cplusplus /utf-8)
        if(CMAKE_GENERATOR MATCHES "Visual Studio")
            target_compile_options(${target_name} PRIVATE /MP)
        endif()
        if(CYNFS_WARNINGS_AS_ERRORS)
            target_compile_options(${target_name} PRIVATE /WX)
        endif()
        target_compile_definitions(${target_name} PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
    else()
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic -Wno-missing-field-initializers)
        if(CYNFS_WARNINGS_AS_ERRORS)
            target_compile_options(${target_name} PRIVATE -Werror)
        endif()
    endif()
endfunction()

# ---------------------------------------------------------------------------
# Generated version header
# ---------------------------------------------------------------------------
set(CYNFS_GENERATED_INCLUDE_DIR "${PROJECT_BINARY_DIR}/include")
configure_file(include/cynfs/version.hpp.in "${CYNFS_GENERATED_INCLUDE_DIR}/cynfs/version.hpp" @ONLY)

# ---------------------------------------------------------------------------
# Target: cynfs_core (ALIAS cynfs::core) - 100% C++20, zero Vulkan
# ---------------------------------------------------------------------------
add_library(cynfs_core STATIC
    src/core/types.cpp
    src/core/grid.cpp
    src/core/solver.cpp
    src/core/pressure.cpp
    src/core/pyramid.cpp
    src/core/physics_loss.cpp
    src/core/latent.cpp
    src/core/format.cpp
    src/core/scene.cpp
    src/core/cpu_session.cpp
    src/core/slices.cpp
)
add_library(cynfs::core ALIAS cynfs_core)

target_include_directories(cynfs_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<BUILD_INTERFACE:${CYNFS_GENERATED_INCLUDE_DIR}>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_compile_features(cynfs_core PUBLIC cxx_std_20)
target_link_libraries(cynfs_core PUBLIC cynnl::core)
set_target_properties(cynfs_core PROPERTIES EXPORT_NAME core DEBUG_POSTFIX d)
cynfs_configure_target(cynfs_core)

# ---------------------------------------------------------------------------
# Target: cynfs_vk (ALIAS cynfs::vk) - Vulkan 1.3/1.4 + Slang (optional)
# ---------------------------------------------------------------------------
if(CYNFS_ENABLE_VULKAN AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/vk/CMakeLists.txt")
    add_subdirectory(src/vk)
endif()

# ---------------------------------------------------------------------------
# Target: cynfs_train (ALIAS cynfs::train) + CLI cynfs-train
# ---------------------------------------------------------------------------
set(_cynfs_train_sources src/train/dataset.cpp src/train/trainer_cpu.cpp)
if(CYNFS_ENABLE_VULKAN AND TARGET cynfs::vk)
    list(APPEND _cynfs_train_sources src/train/trainer_gpu.cpp)
endif()
add_library(cynfs_train STATIC ${_cynfs_train_sources})
add_library(cynfs::train ALIAS cynfs_train)

target_include_directories(cynfs_train
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<BUILD_INTERFACE:${CYNFS_GENERATED_INCLUDE_DIR}>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_compile_features(cynfs_train PUBLIC cxx_std_20)
target_link_libraries(cynfs_train PUBLIC cynfs::core)
if(CYNFS_ENABLE_VULKAN AND TARGET cynfs::vk)
    target_link_libraries(cynfs_train PUBLIC cynfs::vk)
    target_compile_definitions(cynfs_train PUBLIC CYNFS_HAS_VULKAN=1)
    if(TARGET cynnl::vk_headless)
        target_link_libraries(cynfs_train PUBLIC cynnl::vk_headless)
        target_compile_definitions(cynfs_train PUBLIC CYNFS_HAS_VK_HEADLESS=1)
    else()
        target_compile_definitions(cynfs_train PUBLIC CYNFS_HAS_VK_HEADLESS=0)
    endif()
else()
    target_compile_definitions(cynfs_train PUBLIC CYNFS_HAS_VULKAN=0 CYNFS_HAS_VK_HEADLESS=0)
endif()
set_target_properties(cynfs_train PROPERTIES EXPORT_NAME train DEBUG_POSTFIX d)
cynfs_configure_target(cynfs_train)

if(CYNFS_BUILD_TRAINER_CLI)
    add_executable(cynfs-train src/train/main_cli.cpp)
    target_link_libraries(cynfs-train PRIVATE cynfs::train)
    cynfs_configure_target(cynfs-train)
endif()

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
set(CYNFS_HAS_VK_HEADLESS FALSE)
if(TARGET cynnl::vk_headless)
    set(CYNFS_HAS_VK_HEADLESS TRUE)
endif()

if(CYNFS_BUILD_TESTS)
    enable_testing()

    add_executable(cynfs-tests-cpu
        tests/cpu/main.cpp
        tests/cpu/test_format.cpp
        tests/cpu/test_solver.cpp
        tests/cpu/test_integration.cpp
        tests/cpu/test_latent.cpp
        tests/cpu/test_loss_grad.cpp
        tests/cpu/test_pyramid.cpp
        tests/cpu/test_robustness.cpp
        tests/cpu/test_stability.cpp
        tests/cpu/test_train.cpp
    )
    target_link_libraries(cynfs-tests-cpu PRIVATE cynfs::train doctest::doctest)
    cynfs_configure_target(cynfs-tests-cpu)
    add_test(NAME cynfs-tests-cpu COMMAND cynfs-tests-cpu)

    if(CYNFS_ENABLE_VULKAN AND TARGET cynfs::vk AND CYNFS_HAS_VK_HEADLESS
       AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/vulkan/CMakeLists.txt")
        add_subdirectory(tests/vulkan)
    endif()
endif()

# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------
if(CYNFS_BUILD_BENCHMARKS AND CYNFS_ENABLE_VULKAN AND TARGET cynfs::vk AND CYNFS_HAS_VK_HEADLESS
   AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/CMakeLists.txt")
    add_subdirectory(bench)
endif()

# ---------------------------------------------------------------------------
# Install / Export
# ---------------------------------------------------------------------------
if(CYNFS_INSTALL)
    include(CMakePackageConfigHelpers)

    set(CYNFS_INSTALL_CMAKEDIR "${CMAKE_INSTALL_LIBDIR}/cmake/CyNFS" CACHE STRING
        "Install directory of the CyNFS CMake package")
    set(CYNFS_INSTALL_SLANGDIR "${CMAKE_INSTALL_DATADIR}/cynfs/slang" CACHE STRING
        "Install directory of the public Slang module")

    set(_cynfs_install_targets cynfs_core cynfs_train)
    if(TARGET cynfs_vk)
        list(APPEND _cynfs_install_targets cynfs_vk)
    endif()

    install(TARGETS ${_cynfs_install_targets}
        EXPORT CyNFSTargets
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
    )
    install(DIRECTORY include/cynfs
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
        FILES_MATCHING PATTERN "*.hpp"
    )
    install(FILES "${CYNFS_GENERATED_INCLUDE_DIR}/cynfs/version.hpp"
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/cynfs"
    )
    install(DIRECTORY "${CYNFS_PUBLIC_SLANG_DIR}/"
        DESTINATION "${CYNFS_INSTALL_SLANGDIR}"
        FILES_MATCHING PATTERN "*.slang"
    )
    install(EXPORT CyNFSTargets
        NAMESPACE cynfs::
        FILE CyNFSTargets.cmake
        DESTINATION "${CYNFS_INSTALL_CMAKEDIR}"
    )
    configure_package_config_file(cmake/CyNFSConfig.cmake.in
        "${PROJECT_BINARY_DIR}/CyNFSConfig.cmake"
        INSTALL_DESTINATION "${CYNFS_INSTALL_CMAKEDIR}"
        PATH_VARS CYNFS_INSTALL_SLANGDIR
    )
    write_basic_package_version_file("${PROJECT_BINARY_DIR}/CyNFSConfigVersion.cmake"
        VERSION ${PROJECT_VERSION}
        COMPATIBILITY SameMinorVersion
    )
    install(FILES
        "${PROJECT_BINARY_DIR}/CyNFSConfig.cmake"
        "${PROJECT_BINARY_DIR}/CyNFSConfigVersion.cmake"
        DESTINATION "${CYNFS_INSTALL_CMAKEDIR}"
    )
endif()
