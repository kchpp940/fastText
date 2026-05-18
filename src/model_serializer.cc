/**
 * Copyright (c) 2016-present, Facebook, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "model_serializer.h"

#include <stdexcept>
#include <string>

namespace fasttext {

std::unique_ptr<VersionAdapter> VersionAdapterFactory::getAdapter(
    int32_t version) {
  switch (version) {
    case 11:
      return std::make_unique<VersionAdapterV11>();
    case 12:
      return std::make_unique<VersionAdapterV12>();
    case 13:
      return std::make_unique<VersionAdapterV13>();
    case 14:
      return std::make_unique<VersionAdapterV14>();
    default:
      throw std::invalid_argument(
          "Unsupported model version: " + std::to_string(version));
  }
}

ModelMetadata VersionAdapterV11::readMetadata(std::istream& in) const {
  ModelMetadata metadata;
  metadata.version = 11;
  in.read((char*)&metadata.quant_input, sizeof(bool));
  return metadata;
}

void VersionAdapterV11::writeMetadata(
    std::ostream& /*out*/,
    const ModelMetadata& /*metadata*/) const {
  throw std::runtime_error("Version 11 is read-only, cannot write.");
}

void VersionAdapterV11::applyCompatibility(Args& args) const {
  if (args.model == model_name::sup) {
    args.maxn = 0;
  }
}

ModelMetadata VersionAdapterV12::readMetadata(std::istream& in) const {
  ModelMetadata metadata;
  metadata.version = 12;
  in.read((char*)&metadata.quant_input, sizeof(bool));
  return metadata;
}

void VersionAdapterV12::writeMetadata(
    std::ostream& out,
    const ModelMetadata& metadata) const {
  out.write((char*)&metadata.quant_input, sizeof(bool));
}

void VersionAdapterV12::applyCompatibility(Args& /*args*/) const {}

ModelMetadata VersionAdapterV13::readMetadata(std::istream& in) const {
  ModelMetadata metadata;
  metadata.version = 13;
  in.read((char*)&metadata.quant_input, sizeof(bool));
  return metadata;
}

void VersionAdapterV13::writeMetadata(
    std::ostream& out,
    const ModelMetadata& metadata) const {
  out.write((char*)&metadata.quant_input, sizeof(bool));
}

void VersionAdapterV13::applyCompatibility(Args& /*args*/) const {}

ModelMetadata VersionAdapterV14::readMetadata(std::istream& in) const {
  ModelMetadata metadata;
  metadata.version = 14;
  in.read((char*)&metadata.quant_input, sizeof(bool));
  return metadata;
}

void VersionAdapterV14::writeMetadata(
    std::ostream& out,
    const ModelMetadata& metadata) const {
  out.write((char*)&metadata.quant_input, sizeof(bool));
}

void VersionAdapterV14::applyCompatibility(Args& /*args*/) const {}

bool ModelSerializer::checkMagic(std::istream& in) {
  int32_t magic;
  in.read((char*)&(magic), sizeof(int32_t));
  return magic == FASTTEXT_FILEFORMAT_MAGIC_INT32;
}

int32_t ModelSerializer::readVersion(std::istream& in) {
  int32_t version;
  in.read((char*)&(version), sizeof(int32_t));
  if (version < FASTTEXT_VERSION_MIN || version > FASTTEXT_VERSION_MAX) {
    throw std::invalid_argument(
        "Model file has incompatible version: " + std::to_string(version));
  }
  return version;
}

void ModelSerializer::signModel(std::ostream& out) {
  const int32_t magic = FASTTEXT_FILEFORMAT_MAGIC_INT32;
  const int32_t version = FASTTEXT_VERSION_CURRENT;
  out.write((char*)&(magic), sizeof(int32_t));
  out.write((char*)&(version), sizeof(int32_t));
}

ModelMetadata ModelSerializer::readMetadata(
    std::istream& in,
    int32_t version) {
  auto adapter = VersionAdapterFactory::getAdapter(version);
  ModelMetadata metadata = adapter->readMetadata(in);
  return metadata;
}

ModelMetadata ModelSerializer::buildMetadata(
    const std::shared_ptr<Matrix>& input,
    const std::shared_ptr<Matrix>& output) {
  ModelMetadata metadata;

  auto quantInput = std::dynamic_pointer_cast<QuantMatrix>(input);
  metadata.quant_input = quantInput != nullptr;
  if (quantInput) {
    metadata.qnorm = quantInput->qnorm();
  }

  auto quantOutput = std::dynamic_pointer_cast<QuantMatrix>(output);
  metadata.qout = quantOutput != nullptr;

  return metadata;
}

void ModelSerializer::saveMatrices(
    std::ostream& out,
    const SaveMatricesContext& ctx) {
  auto adapter = VersionAdapterFactory::getAdapter(FASTTEXT_VERSION_CURRENT);
  if (!adapter->isWritable()) {
    throw std::runtime_error(
        "Current version is not writable: " +
        std::to_string(FASTTEXT_VERSION_CURRENT));
  }

  ModelMetadata metadata = buildMetadata(ctx.input, ctx.output);
  adapter->writeMetadata(out, metadata);

  ctx.input->save(out);

  out.write((char*)&metadata.qout, sizeof(bool));
  ctx.output->save(out);
}

std::shared_ptr<Matrix> ModelSerializer::loadMatrix(
    std::istream& in,
    bool quantized) {
  std::shared_ptr<Matrix> matrix;
  if (quantized) {
    matrix = std::make_shared<QuantMatrix>();
  } else {
    matrix = std::make_shared<DenseMatrix>();
  }
  matrix->load(in);
  return matrix;
}

MatrixDimensions ModelSerializer::readMatrixDimensions(
    std::istream& in,
    bool quantized) {
  std::streampos startPos = in.tellg();

  MatrixDimensions dims;
  if (quantized) {
    bool qnorm;
    in.read((char*)&qnorm, sizeof(qnorm));
    in.read((char*)&dims.m, sizeof(int64_t));
    in.read((char*)&dims.n, sizeof(int64_t));
  } else {
    in.read((char*)&dims.m, sizeof(int64_t));
    in.read((char*)&dims.n, sizeof(int64_t));
  }

  in.seekg(startPos);
  return dims;
}

bool ModelSerializer::validateMatrixDimensions(
    const MatrixDimensions& inputDims,
    const MatrixDimensions& outputDims,
    const Args& args,
    const Dictionary& dict) {
  if (inputDims.n != outputDims.n) {
    return false;
  }

  if (inputDims.n != args.dim) {
    return false;
  }

  int64_t expectedOutputRows =
      (args.model == model_name::sup) ? dict.nlabels() : dict.nwords();
  if (outputDims.m != expectedOutputRows) {
    return false;
  }

  return true;
}

} // namespace fasttext
