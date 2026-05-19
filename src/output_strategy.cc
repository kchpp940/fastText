/**
 * Copyright (c) 2016-present, Facebook, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "output_strategy.h"

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <ftw.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace fasttext {

std::atomic<int> TempDirectory::nextId_{0};
std::mutex TempDirectory::mutex_;

namespace {

bool createDirectory(const std::string& path) {
  if (path.empty()) {
    return false;
  }
  mode_t mode = S_IRWXU | S_IRWXG | S_IROTH | S_IXOTH;
  int ret = mkdir(path.c_str(), mode);
  if (ret != 0 && errno == EEXIST) {
    struct stat st;
    if (stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) {
      return true;
    }
    return false;
  }
  return ret == 0;
}

bool createRecursiveDirectories(const std::string& path) {
  if (path.empty() || createDirectory(path)) {
    return true;
  }
  size_t pos = path.find_last_of('/');
  if (pos == std::string::npos) {
    return false;
  }
  std::string parent = path.substr(0, pos);
  if (parent.empty() || parent == path) {
    return false;
  }
  return createRecursiveDirectories(parent) && createDirectory(path);
}

int removeFileCallback(const char* fpath, const struct stat*, int typeflag, struct FTW*) {
  if (typeflag == FTW_DP) {
    return rmdir(fpath);
  } else {
    return unlink(fpath);
  }
}

bool removeRecursive(const std::string& path) {
  return nftw(path.c_str(), removeFileCallback, 64, FTW_DEPTH | FTW_PHYS) == 0;
}

std::string artifactTypeToString(ArtifactType type) {
  switch (type) {
    case ArtifactType::ModelBin: return "ModelBin";
    case ArtifactType::ModelFtz: return "ModelFtz";
    case ArtifactType::Vectors: return "Vectors";
    case ArtifactType::OutputVectors: return "OutputVectors";
    case ArtifactType::Custom: return "Custom";
  }
  return "Unknown";
}

} // namespace

TempDirectory::TempDirectory(const std::string& basePath) {
  std::lock_guard<std::mutex> lock(mutex_);
  int id = nextId_++;
  auto now = std::chrono::system_clock::now();
  auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                now.time_since_epoch())
                .count();

  std::ostringstream oss;
  if (!basePath.empty()) {
    oss << basePath << "/";
  }
  oss << kDefaultTempDir << "_" << ms << "_" << id;
  path_ = oss.str();

  if (!createRecursiveDirectories(path_)) {
    throw std::runtime_error(
        "Failed to create temporary directory: " + path_ +
        " error: " + std::strerror(errno));
  }
}

TempDirectory::~TempDirectory() {
  if (!path_.empty()) {
    removeRecursive(path_);
  }
}

std::string TempDirectory::makePath(const std::string& filename) const {
  return path_ + "/" + filename;
}

ScopedTempFile::ScopedTempFile(const std::string& path)
    : path_(path), dismissed_(false) {}

ScopedTempFile::~ScopedTempFile() {
  if (!dismissed_ && !path_.empty()) {
    unlink(path_.c_str());
  }
}

OutputPlan& OutputPlan::withOutputPrefix(const std::string& prefix) {
  outputPrefix_ = prefix;
  return *this;
}

OutputPlan& OutputPlan::withOverwriteBehavior(OverwriteBehavior behavior) {
  behavior_ = behavior;
  return *this;
}

OutputPlan& OutputPlan::withArtifact(ArtifactType type) {
  artifacts_.push_back(ArtifactSpec::make(type));
  return *this;
}

OutputPlan& OutputPlan::withCustomArtifact(
    const std::string& suffix,
    const std::string& desc) {
  artifacts_.push_back(ArtifactSpec::makeCustom(suffix, desc));
  return *this;
}

OutputPlan& OutputPlan::withSaveOutput(bool save) {
  saveOutput_ = save;
  return *this;
}

std::string OutputPlan::getSuffixForType(ArtifactType type) const {
  switch (type) {
    case ArtifactType::ModelBin: return kModelBinExt;
    case ArtifactType::ModelFtz: return kModelFtzExt;
    case ArtifactType::Vectors: return kVectorsExt;
    case ArtifactType::OutputVectors: return kOutputVectorsExt;
    case ArtifactType::Custom: return "";
  }
  return "";
}

std::string OutputPlan::getTargetPath(ArtifactType type) const {
  if (outputPrefix_.empty()) {
    throw std::invalid_argument("Output prefix not set");
  }
  return outputPrefix_ + getSuffixForType(type);
}

std::string OutputPlan::getTargetPath(const std::string& customSuffix) const {
  if (outputPrefix_.empty()) {
    throw std::invalid_argument("Output prefix not set");
  }
  return outputPrefix_ + customSuffix;
}

void OutputPlan::validate() const {
  if (outputPrefix_.empty()) {
    throw std::invalid_argument("OutputPlan: output prefix is required");
  }
  if (artifacts_.empty()) {
    throw std::invalid_argument("OutputPlan: at least one artifact is required");
  }
}

OutputTransaction::OutputTransaction(const OutputPlan& plan)
    : plan_(plan) {
  plan_.validate();

  if (plan_.overwriteBehavior() == OverwriteBehavior::FailIfExists) {
    for (const auto& spec : plan_.artifacts()) {
      std::string targetPath;
      if (spec.type == ArtifactType::Custom) {
        targetPath = plan_.getTargetPath(spec.customSuffix);
      } else {
        targetPath = plan_.getTargetPath(spec.type);
      }
      if (fileExists(targetPath)) {
        throw std::invalid_argument(
            "Output file already exists: " + targetPath +
            ". Use -overwrite option to overwrite, or specify a different "
            "output prefix.");
      }
    }
  }

  tempDir_ = std::make_unique<TempDirectory>(plan_.outputPrefix());
}

OutputTransaction::~OutputTransaction() {
  if (!rolledBack_) {
    try {
      rollback();
    } catch (...) {
    }
  }
}

std::string OutputTransaction::getKey(ArtifactType type) const {
  return "type:" + artifactTypeToString(type);
}

std::string OutputTransaction::getKey(const std::string& customSuffix) const {
  return "custom:" + customSuffix;
}

std::string OutputTransaction::beginWrite(ArtifactType type) {
  return beginWriteInternal(getKey(type), plan_.getTargetPath(type));
}

std::string OutputTransaction::beginWrite(const std::string& customSuffix) {
  return beginWriteInternal(getKey(customSuffix), plan_.getTargetPath(customSuffix));
}

std::string OutputTransaction::beginWriteInternal(
    const std::string& key,
    const std::string& targetPath) {
  if (pending_.find(key) != pending_.end()) {
    throw std::invalid_argument(
        "Write already in progress for: " + key);
  }

  auto now = std::chrono::system_clock::now();
  auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                now.time_since_epoch())
                .count();
  std::ostringstream oss;
  oss << tempDir_->path() << "/artifact_" << ms << kTempFileSuffix;
  std::string tempPath = oss.str();

  PendingWrite pending;
  pending.targetPath = targetPath;
  pending.tempPath = tempPath;
  pending.tempFile = std::make_unique<ScopedTempFile>(tempPath);
  pending.written = false;

  pending_[key] = std::move(pending);
  return tempPath;
}

void OutputTransaction::commit(ArtifactType type) {
  commitInternal(getKey(type));
}

void OutputTransaction::commit(const std::string& customSuffix) {
  commitInternal(getKey(customSuffix));
}

void OutputTransaction::commitInternal(const std::string& key) {
  auto it = pending_.find(key);
  if (it == pending_.end()) {
    throw std::invalid_argument("No pending write for: " + key);
  }

  auto& pending = it->second;
  if (!fileExists(pending.tempPath)) {
    throw std::runtime_error(
        "Temporary file not found: " + pending.tempPath);
  }

  std::string finalTarget = pending.targetPath;
  if (plan_.overwriteBehavior() == OverwriteBehavior::CreateUnique &&
      fileExists(finalTarget)) {
    finalTarget = generateUniquePath(finalTarget);
  }

  if (fileExists(finalTarget) &&
      plan_.overwriteBehavior() == OverwriteBehavior::Overwrite) {
    unlink(finalTarget.c_str());
  }

  if (rename(pending.tempPath.c_str(), finalTarget.c_str()) != 0) {
    FILE* src = fopen(pending.tempPath.c_str(), "rb");
    if (!src) {
      throw std::runtime_error(
          "Failed to open temp file: " + pending.tempPath);
    }

    FILE* dst = fopen(finalTarget.c_str(), "wb");
    if (!dst) {
      fclose(src);
      throw std::runtime_error(
          "Failed to open target file: " + finalTarget);
    }

    const size_t bufSize = 4096;
    char buf[bufSize];
    size_t n;
    while ((n = fread(buf, 1, bufSize, src)) > 0) {
      if (fwrite(buf, 1, n, dst) != n) {
        fclose(src);
        fclose(dst);
        unlink(finalTarget.c_str());
        throw std::runtime_error(
            "Failed to write to target file: " + finalTarget);
      }
    }

    fclose(src);
    fclose(dst);
    unlink(pending.tempPath.c_str());
  }

  pending.tempFile->dismiss();
  pending.written = true;
  pending_.erase(it);
}

std::string OutputTransaction::getBestModelPath() const {
  if (!hasBestModel_) {
    throw std::invalid_argument("No best model has been committed");
  }
  ArtifactType modelType = bestModelQuantized_ ? ArtifactType::ModelFtz : ArtifactType::ModelBin;
  std::string key = "best:" + artifactTypeToString(modelType);
  auto it = pending_.find(key);
  if (it != pending_.end() && it->second.written) {
    return it->second.tempPath;
  }
  throw std::runtime_error("Best model path not found");
}

void OutputTransaction::commitAll() {
  std::vector<std::string> keys;
  for (const auto& kv : pending_) {
    if (kv.first.find("best:") != 0) {
      keys.push_back(kv.first);
    }
  }
  for (const auto& key : keys) {
    commitInternal(key);
  }
}

std::string OutputTransaction::beginWriteBestModel(bool quantized) {
  ArtifactType modelType = quantized ? ArtifactType::ModelFtz : ArtifactType::ModelBin;
  std::string key = "best:" + artifactTypeToString(modelType);

  auto now = std::chrono::system_clock::now();
  auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                now.time_since_epoch())
                .count();
  std::ostringstream oss;
  oss << tempDir_->path() << "/best_model_" << ms
      << (quantized ? kModelFtzExt : kModelBinExt);
  std::string tempPath = oss.str();

  PendingWrite pending;
  pending.targetPath = plan_.getTargetPath(modelType);
  pending.tempPath = tempPath;
  pending.tempFile = std::make_unique<ScopedTempFile>(tempPath);
  pending.written = false;

  auto it = pending_.find(key);
  if (it != pending_.end()) {
    pending_.erase(it);
  }

  pending_[key] = std::move(pending);
  bestModelQuantized_ = quantized;
  return tempPath;
}

void OutputTransaction::commitBestModel() {
  ArtifactType modelType = bestModelQuantized_ ? ArtifactType::ModelFtz : ArtifactType::ModelBin;
  std::string key = "best:" + artifactTypeToString(modelType);

  auto it = pending_.find(key);
  if (it == pending_.end()) {
    throw std::invalid_argument("No best model write in progress");
  }

  if (!fileExists(it->second.tempPath)) {
    throw std::runtime_error(
        "Temporary best model file not found: " + it->second.tempPath);
  }

  it->second.written = true;
  hasBestModel_ = true;
}

void OutputTransaction::rollback() {
  if (rolledBack_) {
    return;
  }
  rolledBack_ = true;
  pending_.clear();
  hasBestModel_ = false;
  bestModelQuantized_ = false;
  if (tempDir_) {
    tempDir_.reset();
  }
}

bool OutputTransaction::fileExists(const std::string& path) {
  struct stat buffer;
  return stat(path.c_str(), &buffer) == 0;
}

void OutputTransaction::removeFile(const std::string& path) {
  unlink(path.c_str());
}

void OutputTransaction::removeDirectory(const std::string& path) {
  removeRecursive(path);
}

std::string OutputTransaction::getSystemTempDir() {
  const char* tmpDir = std::getenv("TMPDIR");
  if (tmpDir != nullptr) {
    return std::string(tmpDir);
  }
  return "/tmp";
}

std::string OutputTransaction::generateUniquePath(const std::string& path) {
  int counter = 1;
  std::string base = path;
  std::string ext;

  size_t dotPos = path.find_last_of('.');
  if (dotPos != std::string::npos) {
    base = path.substr(0, dotPos);
    ext = path.substr(dotPos);
  }

  std::string candidate;
  do {
    std::ostringstream oss;
    oss << base << "_" << counter << ext;
    candidate = oss.str();
    counter++;
  } while (fileExists(candidate) && counter < 10000);

  if (fileExists(candidate)) {
    throw std::runtime_error(
        "Could not generate unique path for: " + path);
  }

  return candidate;
}

OutputPlan OutputPlanBuilder::forTraining(
    const std::string& outputPrefix,
    bool hasAutotune,
    bool quantizedOutput,
    bool saveOutput) {
  OutputPlan plan;
  plan.withOutputPrefix(outputPrefix);

  if (hasAutotune && quantizedOutput) {
    plan.withArtifact(ArtifactType::ModelFtz);
  } else {
    plan.withArtifact(ArtifactType::ModelBin);
  }
  plan.withArtifact(ArtifactType::Vectors);

  if (saveOutput) {
    plan.withArtifact(ArtifactType::OutputVectors);
    plan.withSaveOutput(true);
  }

  return plan;
}

OutputPlan OutputPlanBuilder::forQuantize(const std::string& outputPrefix) {
  OutputPlan plan;
  plan.withOutputPrefix(outputPrefix);
  plan.withArtifact(ArtifactType::ModelFtz);
  return plan;
}

OutputPlan OutputPlanBuilder::forDiagnose(const std::string& outputPrefix) {
  OutputPlan plan;
  plan.withOutputPrefix(outputPrefix);
  plan.withCustomArtifact("_report.txt", "diagnostics report");
  return plan;
}

} // namespace fasttext
