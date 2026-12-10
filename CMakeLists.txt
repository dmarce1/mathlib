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

file(GLOB mytest_source CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/mytest.cpp")
if(mytest_source)
    add_executable(mytest ${mytest_source})
    target_link_libraries(mytest PRIVATE mathlib::mathlib)
endif()

if(MATHLIB_BUILD_TESTS)
    enable_testing()
    foreach(source combinatorics algebra autodiff constexpr_expression numeric dg dg_nodal integration format debug debug_release fermi_dirac hermite riemann
            physics/electron_positron adaptive_hermite physics/electron_positron_table
            physics/timmes_helmholtz physics/electron_positron_cold_bridge physics/periodic_table)
        get_filename_component(module "${source}" NAME)
        add_executable(mathlib_test_${module} tests/${source}.cpp)
        target_link_libraries(mathlib_test_${module} PRIVATE mathlib::mathlib)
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
endif()

if(MATHLIB_CHECK_HEADERS)
    file(GLOB_RECURSE mathlib_headers CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/include/*.hpp")
    set(header_check_sources)
    foreach(header IN LISTS mathlib_headers)
        file(RELATIVE_PATH relative_header "${CMAKE_CURRENT_SOURCE_DIR}/include" "${header}")
        string(MAKE_C_IDENTIFIER "${relative_header}" header_id)
        set(check_source "${CMAKE_CURRENT_BINARY_DIR}/header_checks/${header_id}.cpp")
        file(WRITE "${check_source}" "#include <${relative_header}>\n")
        list(APPEND header_check_sources "${check_source}")
    endforeach()
    add_library(mathlib_header_checks OBJECT ${header_check_sources})
    target_link_libraries(mathlib_header_checks PRIVATE mathlib::mathlib)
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
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT mathlibTargets NAMESPACE mathlib:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/mathlib)
configure_package_config_file(cmake/mathlibConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/mathlibConfig.cmake"
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/mathlib)
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/mathlibConfigVersion.cmake"
    VERSION ${PROJECT_VERSION} COMPATIBILITY SameMajorVersion)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/mathlibConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/mathlibConfigVersion.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/mathlib)
install(FILES README.md NOTICE.md DESTINATION ${CMAKE_INSTALL_DATADIR}/mathlib)
install(DIRECTORY licenses provenance docs DESTINATION ${CMAKE_INSTALL_DATADIR}/mathlib)
