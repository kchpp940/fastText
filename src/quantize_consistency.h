/**
 * Copyright (c) 2016-present, Facebook, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <string>
#include <vector>
#include "fasttext.h"

namespace fasttext {

struct ConsistencyCheckResult {
  int64_t totalSamples;
  int64_t wordVecTotal;
  int64_t wordVecMismatch;
  real wordVecMaxDiff;
  std::string wordVecMaxDiffWord;
  int64_t top1Mismatch;
  int64_t topkMismatch;
  int64_t probMismatchCount;
  real maxProbDiff;
  bool dimMismatch;
  int32_t origDim;
  int32_t reloadDim;
  int32_t origWords;
  int32_t reloadWords;
  int32_t origLabels;
  int32_t reloadLabels;

  ConsistencyCheckResult()
      : totalSamples(0),
        wordVecTotal(0),
        wordVecMismatch(0),
        wordVecMaxDiff(0.0),
        top1Mismatch(0),
        topkMismatch(0),
        probMismatchCount(0),
        maxProbDiff(0.0),
        dimMismatch(false),
        origDim(0),
        reloadDim(0),
        origWords(0),
        reloadWords(0),
        origLabels(0),
        reloadLabels(0) {}

  bool hasInconsistencies() const {
    return dimMismatch || (wordVecMismatch > 0) || (top1Mismatch > 0) ||
        (topkMismatch > 0);
  }
};

class QuantizeConsistencyChecker {
 public:
  QuantizeConsistencyChecker(
      const std::string& ftzModelPath,
      const std::string& testDataPath,
      int32_t k = 1,
      real threshold = 0.0,
      real wordVecEps = 1e-9,
      real probEps = 1e-9);

  ~QuantizeConsistencyChecker();

  ConsistencyCheckResult runChecks();

  void printReport(const ConsistencyCheckResult& result) const;

  int getExitCode(const ConsistencyCheckResult& result) const;

 private:
  std::string ftzModelPath_;
  std::string testDataPath_;
  int32_t k_;
  real threshold_;
  real wordVecEps_;
  real probEps_;
  std::string tempModelPath_;
  FastText ftzModel_;
  FastText reloadedModel_;
  bool tempFileCreated_;

  void loadModels();
  void createTempFile();
  void cleanupTempFile();
  ConsistencyCheckResult checkWordVectors();
  ConsistencyCheckResult checkPredictions();
  void mergeResults(
      ConsistencyCheckResult& dst,
      const ConsistencyCheckResult& src) const;
};

} // namespace fasttext
