# Copyright (c) 2026 CyNFS Contributors
# SPDX-License-Identifier: MIT

add_executable(cynfs-bench main.cpp)
target_link_libraries(cynfs-bench PRIVATE cynfs::train cynfs::vk cynnl::vk_headless)
cynfs_configure_target(cynfs-bench)
