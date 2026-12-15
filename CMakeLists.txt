cmake_minimum_required(VERSION 3.23)
project(mathlib VERSION 0.1.0 LANGUAGES CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

add_library(mathlib INTERFACE)
add_library(mathlib::mathlib ALIAS mathlib)
target_compile_features(mathlib INTERFACE cxx_std_23)
target_include_directories(mathlib INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)

option(MATHLIB_BUILD_TESTS "Build standalone mathematical regression tests" ${PROJECT_IS_TOP_LEVEL})
option(MATHLIB_BUILD_EXAMPLES "Build examples" ${PROJECT_IS_TOP_LEVEL})
option(MATHLIB_CHECK_HEADERS "Compile every installed header in isolation" ${PROJECT_IS_TOP_LEVEL})
option(MATHLIB_SANITIZERS "Enable address and undefined behavior sanitizers for tests" OFF)
option(MATHLIB_ENABLE_MPFR "Enable the host arbitrary-precision floating-point target" OFF)

if(MATHLIB_ENABLE_MPFR)
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(MATHLIB_MPFR REQUIRED IMPORTED_TARGET GLOBAL mpfr gmp)
    add_library(mathlib_mpfr INTERFACE)
    add_library(mathlib::mpfr ALIAS mathlib_mpfr)
    set_target_properties(mathlib_mpfr PROPERTIES EXPORT_NAME mpfr)
    target_link_libraries(mathlib_mpfr INTERFACE mathlib::mathlib PkgConfig::MATHLIB_MPFR)
endif()

file(GLOB mytest_source CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/mytest.cpp")
if(mytest_source)
    add_executable(mytest ${mytest_source})
    target_link_libraries(mytest PRIVATE mathlib::mathlib)
endif()

if(MATHLIB_BUILD_TESTS)
    enable_testing()
    set(test_sources combinatorics algebra autodiff numeric dg dg_nodal integration format debug debug_release fermi_dirac hermite riemann
            physics/electron_positron adaptive_hermite physics/electron_positron_table
            physics/timmes_helmholtz physics/electron_positron_cold_bridge physics/periodic_table
            tensor/expressions tensor/symmetry tensor/curvature tensor/variance tensor/algebra
            tensor/symbols tensor/autodiff)
    if(MATHLIB_ENABLE_MPFR)
        list(APPEND test_sources mpfr_float)
    endif()
    foreach(source IN LISTS test_sources)
        get_filename_component(module "${source}" NAME)
        if(source MATCHES "^tensor/")
            set(module "tensor_${module}")
        endif()
        add_executable(mathlib_test_${module} tests/${source}.cpp)
        if(module STREQUAL "mpfr_float")
            target_link_libraries(mathlib_test_${module} PRIVATE mathlib::mpfr)
        else()
            target_link_libraries(mathlib_test_${module} PRIVATE mathlib::mathlib)
        endif()
        if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            target_compile_options(mathlib_test_${module} PRIVATE -Wall -Wextra -Wpedantic)
            if(MATHLIB_SANITIZERS)
                target_compile_options(mathlib_test_${module} PRIVATE
                    -fsanitize=address,undefined -fno-omit-frame-pointer)
                target_link_options(mathlib_test_${module} PRIVATE -fsanitize=address,undefined)
            endif()
        endif()
        add_test(NAME mathlib.${module} COMMAND mathlib_test_${module})
        set_tests_properties(mathlib.${module} PROPERTIES TIMEOUT 180)
    endforeach()

    find_package(Python3 3.9 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        file(GLOB_RECURSE fmm_generator_files CONFIGURE_DEPENDS
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/*.py"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/*.in"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/cartesian/generated_notice.txt")
        set(fmm_generator "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_fmm.py")
        foreach(layout IN ITEMS full_quadrupole trace_free)
            set(fmm_dir "${CMAKE_CURRENT_BINARY_DIR}/fmm/${layout}")
            set(fmm_args --degree 4 --plane-wave --no-format --output-dir "${fmm_dir}")
            if(layout STREQUAL "trace_free")
                list(APPEND fmm_args --no-quadrupole-trace)
            endif()
            set(fmm_outputs plane_wave.hpp cartesian_tracefree.hpp cartesian_tracefree_types.hpp
                cartesian_tracefree_config.hpp operation_counts.json)
            foreach(operator IN ITEMS geometry p2m p2l m2m m2p m2l l2l l2p l2l_warp
                    ewald_common ewald_green ewald_m2l)
                list(APPEND fmm_outputs "cartesian_tracefree/${operator}.hpp")
            endforeach()
            list(TRANSFORM fmm_outputs PREPEND "${fmm_dir}/")
            add_custom_command(
                OUTPUT "${fmm_dir}/generated.stamp"
                BYPRODUCTS ${fmm_outputs}
                COMMAND "${Python3_EXECUTABLE}" "${fmm_generator}" ${fmm_args}
                COMMAND ${CMAKE_COMMAND} -E touch "${fmm_dir}/generated.stamp"
                DEPENDS ${fmm_generator_files}
                VERBATIM)
            set(fmm_test mathlib_test_fmm_${layout})
            add_executable(${fmm_test} tests/fmm_plane_wave.cpp tests/fmm_cartesian.cpp
                "${fmm_dir}/generated.stamp")
            target_include_directories(${fmm_test} PRIVATE "${fmm_dir}")
            target_link_libraries(${fmm_test} PRIVATE mathlib::mathlib)
            add_test(NAME mathlib.fmm_${layout} COMMAND ${fmm_test})
            add_test(NAME mathlib.fmm_regenerate_${layout}
                COMMAND "${Python3_EXECUTABLE}" "${fmm_generator}" ${fmm_args} --check)
        endforeach()
    endif()
endif()

if(MATHLIB_CHECK_HEADERS)
    file(GLOB_RECURSE mathlib_headers CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/include/*.hpp")
    set(header_check_sources)
    foreach(header IN LISTS mathlib_headers)
        file(RELATIVE_PATH relative_header "${CMAKE_CURRENT_SOURCE_DIR}/include" "${header}")
        if(relative_header STREQUAL "mathlib/mpfr_float.hpp" AND NOT MATHLIB_ENABLE_MPFR)
            continue()
        endif()
        string(MAKE_C_IDENTIFIER "${relative_header}" header_id)
        set(check_source "${CMAKE_CURRENT_BINARY_DIR}/header_checks/${header_id}.cpp")
        file(WRITE "${check_source}" "#include <${relative_header}>\n")
        list(APPEND header_check_sources "${check_source}")
    endforeach()
    add_library(mathlib_header_checks OBJECT ${header_check_sources})
    target_link_libraries(mathlib_header_checks PRIVATE mathlib::mathlib)
    if(MATHLIB_ENABLE_MPFR)
        target_link_libraries(mathlib_header_checks PRIVATE mathlib::mpfr)
    endif()
endif()

if(MATHLIB_BUILD_EXAMPLES)
    add_executable(mathlib_example examples/first_batch.cpp)
    target_link_libraries(mathlib_example PRIVATE mathlib::mathlib)
    add_executable(mathlib_helmholtz_table_size examples/physics/helmholtz_table_size.cpp)
    target_link_libraries(mathlib_helmholtz_table_size PRIVATE mathlib::mathlib)
    add_executable(mathlib_cold_bridge examples/physics/cold_bridge.cpp)
    target_link_libraries(mathlib_cold_bridge PRIVATE mathlib::mathlib)
    find_package(Threads REQUIRED)
    add_executable(mathlib_generate_timmes_table examples/physics/generate_timmes_table.cpp)
    target_link_libraries(mathlib_generate_timmes_table PRIVATE mathlib::mathlib Threads::Threads)
    if(MATHLIB_SANITIZERS AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(mathlib_example PRIVATE
            -fsanitize=address,undefined -fno-omit-frame-pointer)
        target_link_options(mathlib_example PRIVATE -fsanitize=address,undefined)
    endif()
    if(MATHLIB_BUILD_TESTS)
        add_test(NAME mathlib.example COMMAND mathlib_example)
    endif()
endif()

install(TARGETS mathlib EXPORT mathlibTargets)
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR} PATTERN "mpfr_float.hpp" EXCLUDE)
install(EXPORT mathlibTargets NAMESPACE mathlib:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/mathlib)
if(MATHLIB_ENABLE_MPFR)
    install(FILES include/mathlib/mpfr_float.hpp DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/mathlib)
    install(TARGETS mathlib_mpfr EXPORT mathlibMpfrTargets)
    install(EXPORT mathlibMpfrTargets NAMESPACE mathlib:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/mathlib)
endif()
configure_package_config_file(cmake/mathlibConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/mathlibConfig.cmake"
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/mathlib)
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/mathlibConfigVersion.cmake"
    VERSION ${PROJECT_VERSION} COMPATIBILITY SameMajorVersion)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/mathlibConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/mathlibConfigVersion.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/mathlib)
install(FILES README.md NOTICE.md LICENSE .clang-format DESTINATION ${CMAKE_INSTALL_DATADIR}/mathlib)
install(FILES benchmarks/tensor_compile.cpp DESTINATION ${CMAKE_INSTALL_DATADIR}/mathlib/benchmarks)
install(DIRECTORY licenses provenance docs DESTINATION ${CMAKE_INSTALL_DATADIR}/mathlib)
install(DIRECTORY tools/ DESTINATION ${CMAKE_INSTALL_DATADIR}/mathlib/tools
    PATTERN "__pycache__" EXCLUDE)
