/**
 * Copyright (c) 2016-present, Facebook, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace fasttext {

constexpr const char* kModelBinExt = ".bin";
constexpr const char* kModelFtzExt = ".ftz";
constexpr const char* kVectorsExt = ".vec";
constexpr const char* kOutputVectorsExt = ".output";
constexpr const char* kTempFileSuffix = ".tmp";
constexpr const char* kDefaultTempDir = ".fasttext_tmp";

enum class OverwriteBehavior {
  FailIfExists,
  Overwrite,
  CreateUnique
};

enum class ArtifactType {
  ModelBin,
  ModelFtz,
  Vectors,
  OutputVectors,
  Custom
};

struct ArtifactSpec {
  ArtifactType type;
  std::string customSuffix;
  std::string description;

  static ArtifactSpec make(ArtifactType t) {
    return {t, "", ""};
  }

  static ArtifactSpec makeCustom(const std::string& suffix, const std::string& desc = "") {
    return {ArtifactType::Custom, suffix, desc};
  }
};

class TempDirectory {
 public:
  explicit TempDirectory(const std::string& basePath = "");
  ~TempDirectory();

  TempDirectory(const TempDirectory&) = delete;
  TempDirectory& operator=(const TempDirectory&) = delete;

  const std::string& path() const { return path_; }
  std::string makePath(const std::string& filename) const;

 private:
  std::string path_;
  static std::atomic<int> nextId_;
  static std::mutex mutex_;
};

class ScopedTempFile {
 public:
  explicit ScopedTempFile(const std::string& path);
  ~ScopedTempFile();

  ScopedTempFile(const ScopedTempFile&) = delete;
  ScopedTempFile& operator=(const ScopedTempFile&) = delete;

  const std::string& path() const { return path_; }
  void dismiss() { dismissed_ = true; }

 private:
  std::string path_;
  bool dismissed_;
};

class OutputTransaction;

class OutputPlan {
 public:
  OutputPlan() = default;

  OutputPlan& withOutputPrefix(const std::string& prefix);
  OutputPlan& withOverwriteBehavior(OverwriteBehavior behavior);
  OutputPlan& withArtifact(ArtifactType type);
  OutputPlan& withCustomArtifact(const std::string& suffix, const std::string& desc = "");
  OutputPlan& withSaveOutput(bool save);

  const std::string& outputPrefix() const { return outputPrefix_; }
  OverwriteBehavior overwriteBehavior() const { return behavior_; }
  const std::vector<ArtifactSpec>& artifacts() const { return artifacts_; }
  bool saveOutput() const { return saveOutput_; }

  std::string getTargetPath(ArtifactType type) const;
  std::string getTargetPath(const std::string& customSuffix) const;

  void validate() const;

 private:
  std::string outputPrefix_;
  OverwriteBehavior behavior_ = OverwriteBehavior::FailIfExists;
  std::vector<ArtifactSpec> artifacts_;
  bool saveOutput_ = false;

  std::string getSuffixForType(ArtifactType type) const;
};

class OutputTransaction {
 public:
  explicit OutputTransaction(const OutputPlan& plan);
  ~OutputTransaction();

  OutputTransaction(const OutputTransaction&) = delete;
  OutputTransaction& operator=(const OutputTransaction&) = delete;

  std::string beginWrite(ArtifactType type);
  std::string beginWrite(const std::string& customSuffix);

  void commit(ArtifactType type);
  void commit(const std::string& customSuffix);

  std::string beginWriteBestModel(bool quantized);
  void commitBestModel();

  void commitAll();

  void rollback();

  const OutputPlan& plan() const { return plan_; }
  bool hasBestModel() const { return hasBestModel_; }
  std::string getBestModelPath() const;
  bool isBestModelQuantized() const { return bestModelQuantized_; }

  static bool fileExists(const std::string& path);
  static void removeFile(const std::string& path);
  static void removeDirectory(const std::string& path);
  static std::string getSystemTempDir();

 private:
  struct PendingWrite {
    std::string targetPath;
    std::string tempPath;
    std::unique_ptr<ScopedTempFile> tempFile;
    bool written = false;
  };

  OutputPlan plan_;
  std::unique_ptr<TempDirectory> tempDir_;
  std::unordered_map<std::string, PendingWrite> pending_;
  bool bestModelQuantized_ = false;
  bool hasBestModel_ = false;
  bool rolledBack_ = false;

  std::string getKey(ArtifactType type) const;
  std::string getKey(const std::string& customSuffix) const;
  std::string beginWriteInternal(const std::string& key, const std::string& targetPath);
  void commitInternal(const std::string& key);
  static std::string generateUniquePath(const std::string& path);
};

class OutputPlanBuilder {
 public:
  static OutputPlan forTraining(const std::string& outputPrefix, bool hasAutotune, bool quantizedOutput, bool saveOutput);
  static OutputPlan forQuantize(const std::string& outputPrefix);
  static OutputPlan forDiagnose(const std::string& outputPrefix);
};

} // namespace fasttext
