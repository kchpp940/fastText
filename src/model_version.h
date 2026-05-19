/**
 * Copyright (c) 2016-present, Facebook, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace fasttext {

class Args;

enum class VersionLifecycle {
  Current,
  Deprecated,
  Planned,
  Unsupported,
};

struct VersionInfo {
  int32_t version;
  VersionLifecycle lifecycle;
  std::string shortName;
  std::string description;
  std::string loadMessage;
  std::string upgradeAction;
  std::string deprecationNote;
  std::string unavailableMessage;
};

using CompatibilityHandler = std::function<void(Args& args)>;

class ModelVersionRegistry {
 public:
  static const ModelVersionRegistry& instance();

  int32_t getDefaultWriteVersion() const;
  int32_t getMinReadableVersion() const;
  int32_t getMaxReadableVersion() const;
  int32_t getFileFormatMagic() const;

  const VersionInfo* getVersionInfo(int32_t version) const;
  VersionLifecycle getVersionLifecycle(int32_t version) const;

  bool isVersionReadable(int32_t version) const;
  bool isVersionPlanned(int32_t version) const;
  bool isVersionDeprecated(int32_t version) const;
  bool isVersionCurrent(int32_t version) const;
  bool isVersionUnsupported(int32_t version) const;

  void applyCompatibilityHandlers(int32_t version, Args& args) const;

  std::vector<int32_t> getReadableVersions() const;
  std::vector<int32_t> getPlannedVersions() const;
  std::vector<int32_t> getDeprecatedVersions() const;
  std::vector<int32_t> getAllRegisteredVersions() const;

  std::string getVersionLoadErrorMessage(int32_t version) const;

 private:
  ModelVersionRegistry();
  ~ModelVersionRegistry() = default;
  ModelVersionRegistry(const ModelVersionRegistry&) = delete;
  ModelVersionRegistry& operator=(const ModelVersionRegistry&) = delete;

  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace fasttext
