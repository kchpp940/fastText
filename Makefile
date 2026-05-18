#
# Copyright (c) 2016-present, Facebook, Inc.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#

CONFIG_FILE := build_config.json
GET_CONFIG := python scripts/get_config.py $(CONFIG_FILE)

VERSION := $(shell $(GET_CONFIG) version)
PROJECT_NAME := $(shell $(GET_CONFIG) project_name)
CPP_STANDARD := $(shell $(GET_CONFIG) cpp_standard)
BUILD_DIR := $(shell $(GET_CONFIG) output build_dir)
OBJ_DIR := $(shell $(GET_CONFIG) output obj_dir)
EXECUTABLE_NAME := $(shell $(GET_CONFIG) output executable_name)
STATIC_LIB_NAME := $(shell $(GET_CONFIG) output static_lib_name)
PYTHON_MODULE_NAME := $(shell $(GET_CONFIG) output python_module_name)

INCLUDE_DIRS := $(shell $(GET_CONFIG) include_dirs)
INCLUDES := $(addprefix -I,$(INCLUDE_DIRS))

LIB_SOURCES := $(shell $(GET_CONFIG) library_sources)
EXE_SOURCES := $(shell $(GET_CONFIG) executable_sources)

LIB_OBJS := $(patsubst src/%.cc,$(OBJ_DIR)/%.o,$(LIB_SOURCES))

COMMON_FLAGS := $(shell $(GET_CONFIG) compile_flags common)
RELEASE_FLAGS := $(shell $(GET_CONFIG) compile_flags release)
DEBUG_FLAGS := $(shell $(GET_CONFIG) compile_flags debug)
COVERAGE_FLAGS := $(shell $(GET_CONFIG) compile_flags coverage)

CXX = c++
CXXFLAGS = $(COMMON_FLAGS) -std=c++$(CPP_STANDARD)

opt: CXXFLAGS += $(RELEASE_FLAGS)
opt: $(BUILD_DIR)/$(EXECUTABLE_NAME)

coverage: CXXFLAGS += $(COVERAGE_FLAGS)
coverage: $(BUILD_DIR)/$(EXECUTABLE_NAME)

debug: CXXFLAGS += $(DEBUG_FLAGS)
debug: $(BUILD_DIR)/$(EXECUTABLE_NAME)

wasm: webassembly/fasttext_wasm.js

wasmdebug: export EMCC_DEBUG=1
wasmdebug: webassembly/fasttext_wasm.js

$(OBJ_DIR):
	mkdir -p $(OBJ_DIR)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(OBJ_DIR)/%.o: src/%.cc | $(OBJ_DIR)
	$(CXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@

$(BUILD_DIR)/$(EXECUTABLE_NAME): $(LIB_OBJS) $(EXE_SOURCES) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(INCLUDES) $(LIB_OBJS) $(EXE_SOURCES) -o $@

clean:
	rm -rf $(BUILD_DIR) *.gcno *.gcda *.bc webassembly/fasttext_wasm.js webassembly/fasttext_wasm.wasm

EMCXX = em++
EMCXXFLAGS = --bind --std=c++11 -s WASM=1 -s ALLOW_MEMORY_GROWTH=1 -s "EXTRA_EXPORTED_RUNTIME_METHODS=['addOnPostRun', 'FS']" -s "DISABLE_EXCEPTION_CATCHING=0" -s "EXCEPTION_DEBUG=1" -s "FORCE_FILESYSTEM=1" -s "MODULARIZE=1" -s "EXPORT_ES6=1" -s 'EXPORT_NAME="FastTextModule"' -Isrc/
EMOBJS = args.bc autotune.bc matrix.bc dictionary.bc loss.bc productquantizer.bc densematrix.bc quantmatrix.bc vector.bc model.bc utils.bc meter.bc fasttext.bc main.bc

main.bc: webassembly/fasttext_wasm.cc
	$(EMCXX) $(EMCXXFLAGS)  webassembly/fasttext_wasm.cc -o main.bc

args.bc: src/args.cc src/args.h
	$(EMCXX) $(EMCXXFLAGS)  src/args.cc -o args.bc

autotune.bc: src/autotune.cc src/autotune.h
	$(EMCXX) $(EMCXXFLAGS)  src/autotune.cc -o autotune.bc

matrix.bc: src/matrix.cc src/matrix.h
	$(EMCXX) $(EMCXXFLAGS) src/matrix.cc -o matrix.bc

dictionary.bc: src/dictionary.cc src/dictionary.h src/args.h
	$(EMCXX) $(EMCXXFLAGS)  src/dictionary.cc -o dictionary.bc

loss.bc: src/loss.cc src/loss.h src/matrix.h src/real.h
	$(EMCXX) $(EMCXXFLAGS) src/loss.cc -o loss.bc

productquantizer.bc: src/productquantizer.cc src/productquantizer.h src/utils.h
	$(EMCXX) $(EMCXXFLAGS)  src/productquantizer.cc -o productquantizer.bc

densematrix.bc: src/densematrix.cc src/densematrix.h src/utils.h src/matrix.h
	$(EMCXX) $(EMCXXFLAGS) src/densematrix.cc -o densematrix.bc

quantmatrix.bc: src/quantmatrix.cc src/quantmatrix.h src/utils.h src/matrix.h
	$(EMCXX) $(EMCXXFLAGS) src/quantmatrix.cc -o quantmatrix.bc

vector.bc: src/vector.cc src/vector.h src/utils.h
	$(EMCXX) $(EMCXXFLAGS)  src/vector.cc -o vector.bc

model.bc: src/model.cc src/model.h src/args.h
	$(EMCXX) $(EMCXXFLAGS)  src/model.cc -o model.bc

utils.bc: src/utils.cc src/utils.h
	$(EMCXX) $(EMCXXFLAGS)  src/utils.cc -o utils.bc

meter.bc: src/meter.cc src/meter.h
	$(EMCXX) $(EMCXXFLAGS)  src/meter.cc -o meter.bc

fasttext.bc: src/fasttext.cc src/*.h
	$(EMCXX) $(EMCXXFLAGS)  src/fasttext.cc -o fasttext.bc

webassembly/fasttext_wasm.js: $(EMOBJS) webassembly/fasttext_wasm.cc Makefile
	$(EMCXX) $(EMCXXFLAGS) $(EMOBJS) -o webassembly/fasttext_wasm.js
