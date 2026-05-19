/**
 * Copyright (c) 2016-present, Facebook, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "version_adapter.h"

#include <sstream>
#include <stdexcept>

#include "model_version.h"
#include "args.h"

namespace fasttext {

namespace {

class VersionAdapter : public IVersionAdapter {
 public:
  explicit VersionAdapter(int32_t version) : version_(version) {
    const ModelVersionRegistry& registry = ModelVersionRegistry::instance();
    if (!registry.isVersionReadable(version)) {
      throw std::invalid_argument(
          "Cannot create adapter for unreadable version " +
          std::to_string(version) +
          ". This binary supports readable versions " +
          std::to_string(registry.getMinReadableVersion()) +
          " to " +
          std::to_string(registry.getMaxReadableVersion()) +
          ".");
    }
  }

  int32_t getVersion() const override {
    return version_;
  }

  void applyCompatibility(Args& args) const override {
    ModelVersionRegistry::instance().applyCompatibilityHandlers(version_, args);
  }

  bool shouldWarnOnLoad() const override {
    const ModelVersionRegistry& registry = ModelVersionRegistry::instance();
    return registry.isVersionDeprecated(version_);
  }

  std::string getLoadWarning() const override {
    const ModelVersionRegistry& registry = ModelVersionRegistry::instance();
    const VersionInfo* info = registry.getVersionInfo(version_);
    if (!info) {
      return "Unknown model format version.";
    }

    std::ostringstream oss;
    oss << "Warning: " << info->loadMessage;
    if (!info->upgradeAction.empty()) {
      oss << "\n  Action: " << info->upgradeAction;
    }
    if (!info->deprecationNote.empty()) {
      oss << "\n  Note: " << info->deprecationNote;
    }
    return oss.str();
  }

 private:
  int32_t version_;
};

} // namespace

std::unique_ptr<IVersionAdapter> VersionAdapterFactory::create(int32_t version) {
  return std::make_unique<VersionAdapter>(version);
}

} // namespace fasttext
