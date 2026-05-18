#
# Copyright (c) 2016-present, Facebook, Inc.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#

cmake_minimum_required(VERSION 3.5)

file(READ "${CMAKE_SOURCE_DIR}/build_config.json" CONFIG_JSON)

string(JSON FASTTEXT_VERSION GET ${CONFIG_JSON} "version")
string(JSON PROJECT_NAME GET ${CONFIG_JSON} "project_name")
string(JSON CPP_STANDARD GET ${CONFIG_JSON} "cpp_standard")
string(JSON BUILD_DIR GET ${CONFIG_JSON} "output" "build_dir")
string(JSON EXECUTABLE_NAME GET ${CONFIG_JSON} "output" "executable_name")
string(JSON SHARED_LIB_NAME GET ${CONFIG_JSON} "output" "shared_lib_name")
string(JSON STATIC_LIB_NAME GET ${CONFIG_JSON} "output" "static_lib_name")

string(REGEX MATCH "^([0-9]+)\\.([0-9]+)\\.([0-9]+)" _ ${FASTTEXT_VERSION})
set(FASTTEXT_VERSION_MAJOR ${CMAKE_MATCH_1})
set(FASTTEXT_VERSION_MINOR ${CMAKE_MATCH_2})
set(FASTTEXT_VERSION_PATCH ${CMAKE_MATCH_3})

project(${PROJECT_NAME} VERSION ${FASTTEXT_VERSION})

set(CMAKE_CXX_STANDARD ${CPP_STANDARD})
set(CMAKE_CXX_STANDARD_REQUIRED ON)

string(JSON INCLUDE_DIRS GET ${CONFIG_JSON} "include_dirs")
string(JSON LENGTH LENGTH ${INCLUDE_DIRS})
math(EXPR LENGTH "${LENGTH} - 1")
foreach(IDX RANGE ${LENGTH})
  string(JSON DIR GET ${INCLUDE_DIRS} ${IDX})
  include_directories(${CMAKE_SOURCE_DIR}/${DIR})
endforeach()

string(JSON LIB_SOURCES GET ${CONFIG_JSON} "library_sources")
string(JSON LENGTH LENGTH ${LIB_SOURCES})
math(EXPR LENGTH "${LENGTH} - 1")
set(FASTTEXT_LIB_SOURCES "")
foreach(IDX RANGE ${LENGTH})
  string(JSON SRC GET ${LIB_SOURCES} ${IDX})
  list(APPEND FASTTEXT_LIB_SOURCES ${CMAKE_SOURCE_DIR}/${SRC})
endforeach()

string(JSON LIB_HEADERS GET ${CONFIG_JSON} "library_headers")
string(JSON LENGTH LENGTH ${LIB_HEADERS})
math(EXPR LENGTH "${LENGTH} - 1")
set(FASTTEXT_LIB_HEADERS "")
foreach(IDX RANGE ${LENGTH})
  string(JSON HDR GET ${LIB_HEADERS} ${IDX})
  list(APPEND FASTTEXT_LIB_HEADERS ${CMAKE_SOURCE_DIR}/${HDR})
endforeach()

string(JSON EXE_SOURCES GET ${CONFIG_JSON} "executable_sources")
string(JSON LENGTH LENGTH ${EXE_SOURCES})
math(EXPR LENGTH "${LENGTH} - 1")
set(FASTTEXT_BIN_SOURCES "")
foreach(IDX RANGE ${LENGTH})
  string(JSON SRC GET ${EXE_SOURCES} ${IDX})
  list(APPEND FASTTEXT_BIN_SOURCES ${CMAKE_SOURCE_DIR}/${SRC})
endforeach()

string(JSON FLAGS GET ${CONFIG_JSON} "compile_flags" "common")
string(JSON LENGTH LENGTH ${FLAGS})
math(EXPR LENGTH "${LENGTH} - 1")
set(COMMON_FLAGS "")
foreach(IDX RANGE ${LENGTH})
  string(JSON FLAG GET ${FLAGS} ${IDX})
  list(APPEND COMMON_FLAGS ${FLAG})
endforeach()

string(JSON REL_FLAGS GET ${CONFIG_JSON} "compile_flags" "release")
string(JSON LENGTH LENGTH ${REL_FLAGS})
math(EXPR LENGTH "${LENGTH} - 1")
set(RELEASE_FLAGS "")
foreach(IDX RANGE ${LENGTH})
  string(JSON FLAG GET ${REL_FLAGS} ${IDX})
  list(APPEND RELEASE_FLAGS ${FLAG})
endforeach()

string(JSON DBG_FLAGS GET ${CONFIG_JSON} "compile_flags" "debug")
string(JSON LENGTH LENGTH ${DBG_FLAGS})
math(EXPR LENGTH "${LENGTH} - 1")
set(DEBUG_FLAGS "")
foreach(IDX RANGE ${LENGTH})
  string(JSON FLAG GET ${DBG_FLAGS} ${IDX})
  list(APPEND DEBUG_FLAGS ${FLAG})
endforeach()

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

string(JOIN " " CMAKE_CXX_FLAGS_RELEASE ${COMMON_FLAGS} ${RELEASE_FLAGS})
string(JOIN " " CMAKE_CXX_FLAGS_DEBUG ${COMMON_FLAGS} ${DEBUG_FLAGS})

if (NOT MSVC)
  include(GNUInstallDirs)
  configure_file("fasttext.pc.in" "fasttext.pc" @ONLY)
  install(FILES "${CMAKE_BINARY_DIR}/fasttext.pc" DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)
endif()

add_library(fasttext SHARED ${FASTTEXT_LIB_SOURCES} ${FASTTEXT_LIB_HEADERS})
set_target_properties(fasttext PROPERTIES
  VERSION ${PROJECT_VERSION}
  SOVERSION ${PROJECT_VERSION_MAJOR}
  OUTPUT_NAME ${SHARED_LIB_NAME})
target_compile_options(fasttext PRIVATE ${COMMON_FLAGS})
target_link_libraries(fasttext PRIVATE pthread)

add_library(fasttext_static STATIC ${FASTTEXT_LIB_SOURCES} ${FASTTEXT_LIB_HEADERS})
set_target_properties(fasttext_static PROPERTIES
  OUTPUT_NAME ${STATIC_LIB_NAME}
  POSITION_INDEPENDENT_CODE True)
target_compile_options(fasttext_static PRIVATE ${COMMON_FLAGS})

add_executable(fasttext_bin ${FASTTEXT_BIN_SOURCES})
target_link_libraries(fasttext_bin PRIVATE fasttext_static pthread)
set_target_properties(fasttext_bin PROPERTIES
  OUTPUT_NAME ${EXECUTABLE_NAME}
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})

install(TARGETS fasttext
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(TARGETS fasttext_static
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(TARGETS fasttext_bin
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    PUBLIC_HEADER DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/fasttext)
