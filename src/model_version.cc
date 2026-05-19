/**
 * Copyright (c) 2016-present, Facebook, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "model_version.h"

#include <algorithm>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include "args.h"

namespace fasttext {

namespace {

constexpr int32_t kFileFormatMagic = 793712314;
constexpr int32_t kDefaultWriteVersion = 12;
constexpr int32_t kMinReadableVersion = 11;
constexpr int32_t kMaxReadableVersion = 12;

} // namespace

struct ModelVersionRegistry::Impl {
  int32_t defaultWriteVersion;
  int32_t minReadableVersion;
  int32_t maxReadableVersion;
  int32_t fileFormatMagic;
  std::unordered_map<int32_t, VersionInfo> versionInfos;
  std::unordered_map<int32_t, CompatibilityHandler> compatibilityHandlers;

  Impl()
      : defaultWriteVersion(kDefaultWriteVersion),
        minReadableVersion(kMinReadableVersion),
        maxReadableVersion(kMaxReadableVersion),
        fileFormatMagic(kFileFormatMagic) {
    registerVersion(
        14,
        VersionLifecycle::Planned,
        "1d",
        "Planned future version with enhanced quantization and multilingual support",
        "",
        "",
        "",
        "This model was created with a newer version of fastText. "
        "Please upgrade your fastText binary to load this model.");

    registerVersion(
        13,
        VersionLifecycle::Planned,
        "1c",
        "Planned future version with improved subword handling and dictionary pruning",
        "",
        "",
        "",
        "This model was created with a newer version of fastText. "
        "Please upgrade your fastText binary to load this model.");

    registerVersion(
        12,
        VersionLifecycle::Current,
        "1b",
        "Current production version with full quantization support",
        "Model format version 12 (1b)",
        "",
        "",
        "");

    registerVersion(
        11,
        VersionLifecycle::Deprecated,
        "1a",
        "Legacy supervised models without char ngram support",
        "Model format version 11 (1a) - deprecated (compatibility mode enabled)",
        "Re-train the model with current fastText version to enable char ngrams and improved accuracy",
        "This model uses an older format that may limit functionality. Consider re-training for best performance.",
        "");

    for (int32_t v = 1; v <= 10; ++v) {
      registerVersion(
          v,
          VersionLifecycle::Unsupported,
          "pre-" + std::to_string(v),
          "Pre-release version no longer supported",
          "",
          "Please upgrade to a supported model format by re-training",
          "",
          "Model format version " + std::to_string(v) + " is no longer supported. "
          "Please re-train the model with a current version of fastText.");
    }

    registerCompatibilityHandler(11, [](Args& args) {
      if (args.model == model_name::sup) {
        args.maxn = 0;
      }
    });
  }

  void registerVersion(
      int32_t version,
      VersionLifecycle lifecycle,
      const std::string& shortName,
      const std::string& description,
      const std::string& loadMessage,
      const std::string& upgradeAction,
      const std::string& deprecationNote,
      const std::string& unavailableMessage) {
    versionInfos[version] = {
        version, lifecycle, shortName, description,
        loadMessage, upgradeAction, deprecationNote, unavailableMessage};
  }

  void registerCompatibilityHandler(
      int32_t version,
      CompatibilityHandler handler) {
    compatibilityHandlers[version] = handler;
  }
};

ModelVersionRegistry::ModelVersionRegistry()
    : impl_(std::make_unique<Impl>()) {}

const ModelVersionRegistry& ModelVersionRegistry::instance() {
  static ModelVersionRegistry registry;
  return registry;
}

int32_t ModelVersionRegistry::getDefaultWriteVersion() const {
  return impl_->defaultWriteVersion;
}

int32_t ModelVersionRegistry::getMinReadableVersion() const {
  return impl_->minReadableVersion;
}

int32_t ModelVersionRegistry::getMaxReadableVersion() const {
  return impl_->maxReadableVersion;
}

int32_t ModelVersionRegistry::getFileFormatMagic() const {
  return impl_->fileFormatMagic;
}

const VersionInfo* ModelVersionRegistry::getVersionInfo(int32_t version) const {
  auto it = impl_->versionInfos.find(version);
  if (it != impl_->versionInfos.end()) {
    return &(it->second);
  }
  return nullptr;
}

VersionLifecycle ModelVersionRegistry::getVersionLifecycle(
    int32_t version) const {
  const VersionInfo* info = getVersionInfo(version);
  if (info) {
    return info->lifecycle;
  }
  return VersionLifecycle::Unsupported;
}

bool ModelVersionRegistry::isVersionReadable(int32_t version) const {
  VersionLifecycle lifecycle = getVersionLifecycle(version);
  return lifecycle == VersionLifecycle::Current ||
      lifecycle == VersionLifecycle::Deprecated;
}

bool ModelVersionRegistry::isVersionPlanned(int32_t version) const {
  return getVersionLifecycle(version) == VersionLifecycle::Planned;
}

bool ModelVersionRegistry::isVersionDeprecated(int32_t version) const {
  return getVersionLifecycle(version) == VersionLifecycle::Deprecated;
}

bool ModelVersionRegistry::isVersionCurrent(int32_t version) const {
  return getVersionLifecycle(version) == VersionLifecycle::Current;
}

bool ModelVersionRegistry::isVersionUnsupported(int32_t version) const {
  return getVersionLifecycle(version) == VersionLifecycle::Unsupported;
}

void ModelVersionRegistry::applyCompatibilityHandlers(
    int32_t version,
    Args& args) const {
  auto it = impl_->compatibilityHandlers.find(version);
  if (it != impl_->compatibilityHandlers.end()) {
    it->second(args);
  }
}

std::vector<int32_t> ModelVersionRegistry::getReadableVersions() const {
  std::vector<int32_t> versions;
  for (const auto& entry : impl_->versionInfos) {
    if (entry.second.lifecycle == VersionLifecycle::Current ||
        entry.second.lifecycle == VersionLifecycle::Deprecated) {
      versions.push_back(entry.first);
    }
  }
  std::sort(versions.begin(), versions.end());
  return versions;
}

std::vector<int32_t> ModelVersionRegistry::getPlannedVersions() const {
  std::vector<int32_t> versions;
  for (const auto& entry : impl_->versionInfos) {
    if (entry.second.lifecycle == VersionLifecycle::Planned) {
      versions.push_back(entry.first);
    }
  }
  std::sort(versions.begin(), versions.end());
  return versions;
}

std::vector<int32_t> ModelVersionRegistry::getDeprecatedVersions() const {
  std::vector<int32_t> versions;
  for (const auto& entry : impl_->versionInfos) {
    if (entry.second.lifecycle == VersionLifecycle::Deprecated) {
      versions.push_back(entry.first);
    }
  }
  std::sort(versions.begin(), versions.end());
  return versions;
}

std::vector<int32_t> ModelVersionRegistry::getAllRegisteredVersions() const {
  std::vector<int32_t> versions;
  for (const auto& entry : impl_->versionInfos) {
    versions.push_back(entry.first);
  }
  std::sort(versions.begin(), versions.end());
  return versions;
}

std::string ModelVersionRegistry::getVersionLoadErrorMessage(
    int32_t version) const {
  const VersionInfo* info = getVersionInfo(version);
  if (info && !info->unavailableMessage.empty()) {
    return info->unavailableMessage;
  }

  std::ostringstream oss;
  oss << "Model format version " << version << " is not readable by this binary. "
      << "Supported readable versions are " << impl_->minReadableVersion
      << " to " << impl_->maxReadableVersion << ".";
  return oss.str();
}

} // namespace fasttext
