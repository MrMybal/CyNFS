# Copyright (c) 2026 CyNFS Contributors
# SPDX-License-Identifier: MIT

add_executable(cynfs-tests-vulkan
    main.cpp
    test_vk_parity.cpp
    test_vk_robustness.cpp
    test_vk_session.cpp
    test_vk_train.cpp
)
target_include_directories(cynfs-tests-vulkan PRIVATE "${PROJECT_SOURCE_DIR}/tests/cpu")
target_link_libraries(cynfs-tests-vulkan PRIVATE cynfs::train cynfs::vk cynnl::vk_headless doctest::doctest)
cynfs_configure_target(cynfs-tests-vulkan)
add_test(NAME cynfs-tests-vulkan COMMAND cynfs-tests-vulkan)
