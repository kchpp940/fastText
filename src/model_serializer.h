/**
 * Copyright (c) 2016-present, Facebook, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstdint>
#include <istream>
#include <memory>
#include <ostream>

#include "args.h"
#include "densematrix.h"
#include "dictionary.h"
#include "matrix.h"
#include "quantmatrix.h"

namespace fasttext {

constexpr int32_t FASTTEXT_VERSION_MIN = 11;
constexpr int32_t FASTTEXT_VERSION_MAX = 14;
constexpr int32_t FASTTEXT_VERSION_CURRENT = 12;
constexpr int32_t FASTTEXT_FILEFORMAT_MAGIC_INT32 = 793712314;

struct ModelMetadata {
  int32_t version;
  bool quant_input;
  bool qout;
  bool qnorm;

  ModelMetadata()
      : version(FASTTEXT_VERSION_CURRENT),
        quant_input(false),
        qout(false),
        qnorm(false) {}
};

struct MatrixDimensions {
  int64_t m;
  int64_t n;

  MatrixDimensions() : m(0), n(0) {}
  MatrixDimensions(int64_t m, int64_t n) : m(m), n(n) {}
};

class VersionAdapter {
 public:
  virtual ~VersionAdapter() = default;

  virtual int32_t version() const = 0;

  virtual bool isWritable() const = 0;

  virtual ModelMetadata readMetadata(std::istream& in) const = 0;

  virtual void writeMetadata(
      std::ostream& out,
      const ModelMetadata& metadata) const = 0;

  virtual void applyCompatibility(Args& args) const = 0;
};

class VersionAdapterV11 : public VersionAdapter {
 public:
  int32_t version() const override { return 11; }
  bool isWritable() const override { return false; }
  ModelMetadata readMetadata(std::istream& in) const override;
  void writeMetadata(std::ostream& out, const ModelMetadata& metadata) const override;
  void applyCompatibility(Args& args) const override;
};

class VersionAdapterV12 : public VersionAdapter {
 public:
  int32_t version() const override { return 12; }
  bool isWritable() const override { return true; }
  ModelMetadata readMetadata(std::istream& in) const override;
  void writeMetadata(std::ostream& out, const ModelMetadata& metadata) const override;
  void applyCompatibility(Args& args) const override;
};

class VersionAdapterV13 : public VersionAdapter {
 public:
  int32_t version() const override { return 13; }
  bool isWritable() const override { return true; }
  ModelMetadata readMetadata(std::istream& in) const override;
  void writeMetadata(std::ostream& out, const ModelMetadata& metadata) const override;
  void applyCompatibility(Args& args) const override;
};

class VersionAdapterV14 : public VersionAdapter {
 public:
  int32_t version() const override { return 14; }
  bool isWritable() const override { return true; }
  ModelMetadata readMetadata(std::istream& in) const override;
  void writeMetadata(std::ostream& out, const ModelMetadata& metadata) const override;
  void applyCompatibility(Args& args) const override;
};

class VersionAdapterFactory {
 public:
  static std::unique_ptr<VersionAdapter> getAdapter(int32_t version);
};

struct SaveMatricesContext {
  const std::shared_ptr<Matrix>& input;
  const std::shared_ptr<Matrix>& output;
};

class ModelSerializer {
 public:
  static bool checkMagic(std::istream& in);
  static int32_t readVersion(std::istream& in);
  static void signModel(std::ostream& out);

  static ModelMetadata readMetadata(std::istream& in, int32_t version);

  static ModelMetadata buildMetadata(
      const std::shared_ptr<Matrix>& input,
      const std::shared_ptr<Matrix>& output);

  static void saveMatrices(std::ostream& out, const SaveMatricesContext& ctx);

  static std::shared_ptr<Matrix> loadMatrix(
      std::istream& in,
      bool quantized);

  static MatrixDimensions readMatrixDimensions(
      std::istream& in,
      bool quantized);

  static bool validateMatrixDimensions(
      const MatrixDimensions& inputDims,
      const MatrixDimensions& outputDims,
      const Args& args,
      const Dictionary& dict);
};

} // namespace fasttext
