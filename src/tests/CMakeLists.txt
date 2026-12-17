include(EkatCreateUnitTest)

configure_file(${CMAKE_CURRENT_SOURCE_DIR}/mam4_test_config.hpp.in
  ${PROJECT_BINARY_DIR}/include/mam4_test_config.hpp
  @ONLY
)

add_library(mam4xx_tests kohler_verification.cpp
                         atmosphere_utils.cpp
                         testing.cpp)
target_include_directories(mam4xx_tests PUBLIC ${PROJECT_BINARY_DIR}/include)
target_link_libraries(mam4xx_tests mam4xx)

#------------
# Unit Tests
#------------

# We use the EkatCreateUnitTest CMake function to create unit tests that are
# configured properly to work in the Kokkos environment provided by EKAT.
# EkatCreateUnitTest must be called with the following options:
# 1. LIBS mam4xx_tests <-- links against mam4xx
# 2. USER_DEFINED_TEST_SESSION <-- uses mam4xx's setup/breakdown functions

EkatCreateUnitTest(utils_unit_tests
  SOURCES utils_unit_tests.cpp
  LIBS mam4xx_tests USER_DEFINED_TEST_SESSION)
EkatCreateUnitTest(mam4_gasaerexch_unit_tests
  SOURCES mam4_gasaerexch_unit_tests.cpp
  LIBS mam4xx_tests USER_DEFINED_TEST_SESSION)
EkatCreateUnitTest(mam4_coagulation_unit_tests
  SOURCES mam4_coagulation_unit_tests.cpp
  LIBS mam4xx_tests USER_DEFINED_TEST_SESSION)
EkatCreateUnitTest(mam4_convproc_unit_tests
  SOURCES mam4_convproc_unit_tests.cpp
  LIBS mam4xx_tests USER_DEFINED_TEST_SESSION)
EkatCreateUnitTest(mam4_rename_unit_tests
  SOURCES mam4_rename_unit_tests.cpp
  LIBS mam4xx_tests USER_DEFINED_TEST_SESSION)
EkatCreateUnitTest(mam4_aging_unit_tests
  SOURCES mam4_aging_unit_tests.cpp
  LIBS mam4xx_tests USER_DEFINED_TEST_SESSION)
# EkatCreateUnitTest(mam4_amicphys_1gridcell_tests
#   SOURCES mam4_amicphys_1gridcell.cpp
#   LIBS mam4xx_tests USER_DEFINED_TEST_SESSION)
EkatCreateUnitTest(mam4_nucleate_ice_unit_tests
  SOURCES mam4_nucleate_ice_unit_tests.cpp
  LIBS mam4xx_tests USER_DEFINED_TEST_SESSION)
EkatCreateUnitTest(mam4_wet_deposition_unit_tests
  SOURCES mam4_wet_deposition_unit_tests.cpp
  LIBS mam4xx_tests USER_DEFINED_TEST_SESSION)
EkatCreateUnitTest(mam4_dry_deposition_unit_tests
  SOURCES mam4_dry_deposition_unit_tests.cpp
  LIBS mam4xx_tests USER_DEFINED_TEST_SESSION)
EkatCreateUnitTest(mam4_spitfire_transport_unit_tests
  SOURCES mam4_spitfire_transport_unit_tests.cpp
  LIBS mam4xx_tests USER_DEFINED_TEST_SESSION)
EkatCreateUnitTest(mam4_mo_setsox_unit_tests
  SOURCES mam4_mo_setsox_unit_tests.cpp
  LIBS mam4xx_tests USER_DEFINED_TEST_SESSION)
EkatCreateUnitTest(mam4_aero_emissions_unit_tests
  SOURCES mam4_aero_emissions_unit_tests.cpp
  LIBS mam4xx_tests USER_DEFINED_TEST_SESSION)

EkatCreateUnitTest(mam4_photo_setcol
  SOURCES mam4_photo_setcol.cpp
  LIBS mam4xx_tests USER_DEFINED_TEST_SESSION)

if (NOT ${CMAKE_CXX_COMPILER_ID} STREQUAL "Intel") #The Intel compiler always emit a warning for inline functions.
  target_compile_options(utils_unit_tests PRIVATE)
  target_compile_options(mam4_gasaerexch_unit_tests PRIVATE)
  target_compile_options(mam4_coagulation_unit_tests PRIVATE)
  target_compile_options(mam4_convproc_unit_tests PRIVATE)
  # target_compile_options(mam4_amicphys_1gridcell_tests PRIVATE)
  target_compile_options(mam4_rename_unit_tests PRIVATE)
  target_compile_options(mam4_aging_unit_tests PRIVATE)
  target_compile_options(mam4_nucleate_ice_unit_tests PRIVATE)
  target_compile_options(mam4_spitfire_transport_unit_tests PRIVATE)
  target_compile_options(mam4_mo_setsox_unit_tests PRIVATE)
  target_compile_options(mam4_aero_emissions_unit_tests PRIVATE)
endif ()

EkatCreateUnitTest(mam4_ndrop_unit_tests
  SOURCES mam4_ndrop_unit_tests.cpp
  LIBS mam4xx_tests USER_DEFINED_TEST_SESSION)
EkatCreateUnitTest(mam4_ndrop_implicit_mixing_unit_tests
  SOURCES mam4_ndrop_implicit_mixing_unit_tests.cpp
  LIBS mam4xx_tests USER_DEFINED_TEST_SESSION)

# Fatal error paths need separate processes; hidden Catch sections keep them
# out of the normal executable run. Register them explicitly for CI/CTest.
function(ndrop_abort_test section message)
  add_test(NAME ndrop_abort_${section}
    COMMAND ${CMAKE_COMMAND}
      "-DTEST_EXE=$<TARGET_FILE:mam4_ndrop_implicit_mixing_unit_tests>"
      "-DSECTION=${section}" "-DEXPECTED_MESSAGE=${message}"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/expect_ndrop_abort.cmake")
  set_tests_properties(ndrop_abort_${section} PROPERTIES RUN_SERIAL TRUE)
endfunction()
ndrop_abort_test(nonfinite-state "nonfinite input state")
ndrop_abort_test(invalid-geometry "invalid geometry/operator")
ndrop_abort_test(missing-workspace "invalid timestep, levels, buffers or workspace")
ndrop_abort_test(controller-overflow "controller count is not representable")
ndrop_abort_test(invalid-activation "invalid activation operator")
ndrop_abort_test(nonfinite-full-fe "nonfinite Forward Euler result")
ndrop_abort_test(nonfinite-fe-redo "nonfinite Forward Euler redo result")

EkatCreateUnitTest(aero_modes_unit_tests
  SOURCES aero_modes_tests.cpp
  LIBS mam4xx_tests USER_DEFINED_TEST_SESSION)

EkatCreateUnitTest(aero_config_unit_tests
  SOURCES aero_config_unit_tests.cpp
  LIBS mam4xx_tests USER_DEFINED_TEST_SESSION)

EkatCreateUnitTest(conversions_unit_tests
  SOURCES conversions_unit_tests.cpp
  LIBS mam4xx_tests USER_DEFINED_TEST_SESSION)
