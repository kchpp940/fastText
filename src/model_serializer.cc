/**
 * Copyright (c) 2016-present, Facebook, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "model_serializer.h"

#include <cstring>
#include <iostream>
#include <string>

#include "model_version.h"

namespace fasttext {

void ModelSerializer::signModel(std::ostream& out) {
  const ModelVersionRegistry& registry = ModelVersionRegistry::instance();
  const int32_t magic = registry.getFileFormatMagic();
  const int32_t version = registry.getDefaultWriteVersion();
  out.write(reinterpret_cast<const char*>(&magic), sizeof(int32_t));
  out.write(reinterpret_cast<const char*>(&version), sizeof(int32_t));
}

ModelCheckResult ModelSerializer::checkModel(std::istream& in) {
  const ModelVersionRegistry& registry = ModelVersionRegistry::instance();
  ModelCheckResult result;
  result.status = CheckModelResult::UnknownVersion;
  result.version = -1;

  int32_t magic;
  in.read(reinterpret_cast<char*>(&magic), sizeof(int32_t));
  if (magic != registry.getFileFormatMagic()) {
    result.status = CheckModelResult::InvalidMagic;
    result.errorMessage = "Invalid file format. Not a fastText model file.";
    return result;
  }

  int32_t version;
  in.read(reinterpret_cast<char*>(&version), sizeof(int32_t));
  result.version = version;

  if (registry.isVersionReadable(version)) {
    result.status = CheckModelResult::Success;
    result.errorMessage = "";
    return result;
  }

  if (registry.isVersionPlanned(version)) {
    result.status = CheckModelResult::PlannedVersion;
    result.errorMessage = registry.getVersionLoadErrorMessage(version);
    return result;
  }

  if (registry.isVersionUnsupported(version)) {
    result.status = CheckModelResult::UnsupportedVersion;
    result.errorMessage = registry.getVersionLoadErrorMessage(version);
    return result;
  }

  result.status = CheckModelResult::UnknownVersion;
  result.errorMessage = registry.getVersionLoadErrorMessage(version);
  return result;
}

std::string ModelSerializer::getFileMagicString() {
  return std::to_string(ModelVersionRegistry::instance().getFileFormatMagic());
}

} // namespace fasttext
