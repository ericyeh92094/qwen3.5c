cmake_minimum_required(VERSION 3.25)
project(runq VERSION 0.1.0 LANGUAGES C)

# Builds the embeddable CPU library. The Makefile and build_msvc.bat still build the CLI.
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
option(RUNQ_OPENMP "Use OpenMP in the CPU kernels" OFF)
option(RUNQ_BUILD_TESTS "Build the kernel and library tests" ${PROJECT_IS_TOP_LEVEL})
option(RUNQ_INSTALL "Install the library and its CMake package" ${PROJECT_IS_TOP_LEVEL})

if(PROJECT_IS_TOP_LEVEL AND NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

add_library(runq STATIC runq.c $<$<BOOL:${WIN32}>:win.c>)
add_library(runq::runq ALIAS runq)
set_target_properties(runq PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED YES)
target_compile_definitions(runq PRIVATE RUNQ_LIBRARY _FILE_OFFSET_BITS=64
    $<$<C_COMPILER_ID:MSVC>:_CRT_SECURE_NO_WARNINGS>)
target_include_directories(runq PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
if(UNIX)
    target_link_libraries(runq PUBLIC m)
endif()
if(RUNQ_OPENMP)
    find_package(OpenMP REQUIRED COMPONENTS C)
    target_link_libraries(runq PRIVATE OpenMP::OpenMP_C)
endif()

if(RUNQ_BUILD_TESTS)
    enable_testing()
    add_executable(runq_library_test tests/test_runq_library.c)
    target_link_libraries(runq_library_test PRIVATE runq)
    add_executable(runq_kernel_test tests/test_runq_kernels.c $<$<BOOL:${WIN32}>:win.c>)
    target_include_directories(runq_kernel_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    if(UNIX)
        target_link_libraries(runq_kernel_test PRIVATE m)
    endif()
    foreach(test IN ITEMS runq_library_test runq_kernel_test)
        set_target_properties(${test} PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED YES)
        target_compile_definitions(${test} PRIVATE _FILE_OFFSET_BITS=64
            $<$<C_COMPILER_ID:MSVC>:_CRT_SECURE_NO_WARNINGS>)
        add_test(NAME ${test} COMMAND ${test})
    endforeach()
endif()

if(RUNQ_INSTALL)
    set(package_dir ${CMAKE_INSTALL_LIBDIR}/cmake/runq)
    install(TARGETS runq EXPORT runqTargets ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
    install(FILES runq.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
    install(EXPORT runqTargets NAMESPACE runq:: DESTINATION ${package_dir})
    configure_package_config_file(cmake/runqConfig.cmake.in
        ${CMAKE_CURRENT_BINARY_DIR}/runqConfig.cmake INSTALL_DESTINATION ${package_dir})
    write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/runqConfigVersion.cmake
        COMPATIBILITY SameMinorVersion)
    install(FILES ${CMAKE_CURRENT_BINARY_DIR}/runqConfig.cmake
        ${CMAKE_CURRENT_BINARY_DIR}/runqConfigVersion.cmake DESTINATION ${package_dir})
endif()
