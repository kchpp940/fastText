/**
 * Copyright (c) 2016-present, Facebook, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "quantize_consistency.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <fstream>
#include <set>
#include <stdexcept>
#include <unistd.h>

namespace fasttext {

QuantizeConsistencyChecker::QuantizeConsistencyChecker(
    const std::string& ftzModelPath,
    const std::string& testDataPath,
    int32_t k,
    real threshold,
    real wordVecEps,
    real probEps)
    : ftzModelPath_(ftzModelPath),
      testDataPath_(testDataPath),
      k_(k),
      threshold_(threshold),
      wordVecEps_(wordVecEps),
      probEps_(probEps),
      tempFileCreated_(false) {}

QuantizeConsistencyChecker::~QuantizeConsistencyChecker() {
  cleanupTempFile();
}

void QuantizeConsistencyChecker::createTempFile() {
  char tmpPath[] = "/tmp/ftz_consistency_XXXXXX.ftz";
  int fd = mkstemps(tmpPath, 4);
  if (fd == -1) {
    throw std::runtime_error("Cannot create temporary file for consistency check");
  }
  close(fd);
  tempModelPath_ = std::string(tmpPath);
  tempFileCreated_ = true;
}

void QuantizeConsistencyChecker::cleanupTempFile() {
  if (tempFileCreated_) {
    std::remove(tempModelPath_.c_str());
    tempFileCreated_ = false;
  }
}

void QuantizeConsistencyChecker::loadModels() {
  std::cout << "Loading quantized model: " << ftzModelPath_ << std::endl;
  ftzModel_.loadModel(ftzModelPath_);

  if (!ftzModel_.isQuant()) {
    throw std::invalid_argument(
        ftzModelPath_ + " is not a quantized model");
  }

  createTempFile();
  std::cout << "Saving model to temporary file: " << tempModelPath_ << std::endl;
  ftzModel_.saveModel(tempModelPath_);

  std::cout << "Reloading model from temporary file..." << std::endl;
  reloadedModel_.loadModel(tempModelPath_);
}

ConsistencyCheckResult QuantizeConsistencyChecker::checkWordVectors() {
  ConsistencyCheckResult result;

  auto origDict = ftzModel_.getDictionary();
  auto reloadDict = reloadedModel_.getDictionary();

  result.origDim = ftzModel_.getDimension();
  result.reloadDim = reloadedModel_.getDimension();
  result.origWords = origDict->nwords();
  result.reloadWords = reloadDict->nwords();
  result.origLabels = origDict->nlabels();
  result.reloadLabels = reloadDict->nlabels();

  if (result.origDim != result.reloadDim) {
    result.dimMismatch = true;
  }

  int64_t checkWords = std::min(origDict->nwords(), reloadDict->nwords());
  Vector origVec(ftzModel_.getDimension());
  Vector reloadVec(reloadedModel_.getDimension());

  for (int32_t i = 0; i < checkWords; i++) {
    std::string word = origDict->getWord(i);
    ftzModel_.getWordVector(origVec, word);
    reloadedModel_.getWordVector(reloadVec, word);

    real diff = 0.0;
    for (int64_t j = 0; j < origVec.size(); j++) {
      real d = origVec[j] - reloadVec[j];
      diff += d * d;
    }
    diff = std::sqrt(diff);

    result.wordVecTotal++;
    if (diff > wordVecEps_) {
      result.wordVecMismatch++;
      if (diff > result.wordVecMaxDiff) {
        result.wordVecMaxDiff = diff;
        result.wordVecMaxDiffWord = word;
      }
    }
  }

  return result;
}

ConsistencyCheckResult QuantizeConsistencyChecker::checkPredictions() {
  ConsistencyCheckResult result;

  std::ifstream ifs;
  bool inputIsStdIn = testDataPath_ == "-";
  if (!inputIsStdIn) {
    ifs.open(testDataPath_);
    if (!ifs.is_open()) {
      throw std::invalid_argument(
          "Test file cannot be opened: " + testDataPath_);
    }
  }
  std::istream& in = inputIsStdIn ? std::cin : ifs;

  std::vector<std::pair<real, std::string>> origPredictions;
  std::vector<std::pair<real, std::string>> reloadPredictions;

  in.clear();
  in.seekg(0, std::ios_base::beg);

  while (true) {
    std::streampos pos = in.tellg();
    if (!inputIsStdIn) {
      std::string sampleLine;
      if (!std::getline(in, sampleLine)) {
        break;
      }
      in.seekg(pos);
    }

    origPredictions.clear();
    reloadPredictions.clear();

    bool origOk = ftzModel_.predictLine(in, origPredictions, k_, threshold_);
    if (!origOk) {
      break;
    }

    if (!inputIsStdIn) {
      in.seekg(pos);
    } else {
      std::cerr << "Warning: stdin input cannot be re-read for second prediction"
                << std::endl;
      break;
    }

    bool reloadOk =
        reloadedModel_.predictLine(in, reloadPredictions, k_, threshold_);
    if (!reloadOk) {
      break;
    }

    result.totalSamples++;

    if (origPredictions.empty() != reloadPredictions.empty()) {
      result.top1Mismatch++;
      continue;
    }
    if (origPredictions.empty() && reloadPredictions.empty()) {
      continue;
    }

    if (origPredictions[0].second != reloadPredictions[0].second) {
      result.top1Mismatch++;
    }

    std::set<std::string> origTopK;
    std::set<std::string> reloadTopK;
    for (const auto& p : origPredictions) {
      origTopK.insert(p.second);
    }
    for (const auto& p : reloadPredictions) {
      reloadTopK.insert(p.second);
    }
    if (origTopK != reloadTopK) {
      result.topkMismatch++;
    }

    for (size_t i = 0;
         i < std::min(origPredictions.size(), reloadPredictions.size());
         i++) {
      if (origPredictions[i].second == reloadPredictions[i].second) {
        real probDiff =
            std::abs(origPredictions[i].first - reloadPredictions[i].first);
        if (probDiff > result.maxProbDiff) {
          result.maxProbDiff = probDiff;
        }
        if (probDiff > probEps_) {
          result.probMismatchCount++;
        }
      }
    }
  }

  if (ifs.is_open()) {
    ifs.close();
  }

  return result;
}

void QuantizeConsistencyChecker::mergeResults(
    ConsistencyCheckResult& dst,
    const ConsistencyCheckResult& src) const {
  dst.dimMismatch = dst.dimMismatch || src.dimMismatch;
  dst.origDim = src.origDim;
  dst.reloadDim = src.reloadDim;
  dst.origWords = src.origWords;
  dst.reloadWords = src.reloadWords;
  dst.origLabels = src.origLabels;
  dst.reloadLabels = src.reloadLabels;
  dst.wordVecTotal = src.wordVecTotal;
  dst.wordVecMismatch += src.wordVecMismatch;
  if (src.wordVecMaxDiff > dst.wordVecMaxDiff) {
    dst.wordVecMaxDiff = src.wordVecMaxDiff;
    dst.wordVecMaxDiffWord = src.wordVecMaxDiffWord;
  }
  dst.totalSamples = src.totalSamples;
  dst.top1Mismatch += src.top1Mismatch;
  dst.topkMismatch += src.topkMismatch;
  dst.probMismatchCount += src.probMismatchCount;
  if (src.maxProbDiff > dst.maxProbDiff) {
    dst.maxProbDiff = src.maxProbDiff;
  }
}

ConsistencyCheckResult QuantizeConsistencyChecker::runChecks() {
  loadModels();

  ConsistencyCheckResult result;

  std::cout << std::endl;
  std::cout << "=== Model Information ===" << std::endl;

  auto vecResult = checkWordVectors();
  std::cout << "Original in-memory dimension: " << vecResult.origDim << std::endl;
  std::cout << "Reloaded dimension: " << vecResult.reloadDim << std::endl;
  std::cout << "In-memory model words: " << vecResult.origWords << std::endl;
  std::cout << "Reloaded model words: " << vecResult.reloadWords << std::endl;
  std::cout << "In-memory model labels: " << vecResult.origLabels << std::endl;
  std::cout << "Reloaded model labels: " << vecResult.reloadLabels << std::endl;

  if (vecResult.origWords != vecResult.reloadWords) {
    std::cerr << "WARNING: Word count mismatch between models!" << std::endl;
  }
  if (vecResult.origLabels != vecResult.reloadLabels) {
    std::cerr << "WARNING: Label count mismatch between models!" << std::endl;
  }

  std::cout << std::endl;
  std::cout << "=== Word Vector Consistency Check ===" << std::endl;
  std::cout << "Words checked: " << vecResult.wordVecTotal << std::endl;
  std::cout << "Words with vector difference > " << wordVecEps_ << ": "
            << vecResult.wordVecMismatch << std::endl;
  if (vecResult.wordVecMismatch > 0) {
    std::cout << "Max word vector difference: " << vecResult.wordVecMaxDiff
              << " (word: " << vecResult.wordVecMaxDiffWord << ")" << std::endl;
  }

  std::cout << std::endl;
  std::cout << "=== Prediction Consistency Check ===" << std::endl;
  auto predResult = checkPredictions();
  std::cout << "Samples checked: " << predResult.totalSamples << std::endl;
  std::cout << "Top-1 label mismatches: " << predResult.top1Mismatch
            << std::endl;
  std::cout << "Top-" << k_ << " set mismatches: " << predResult.topkMismatch
            << std::endl;
  std::cout << "Label probability diff > " << probEps_ << " count: "
            << predResult.probMismatchCount << std::endl;
  if (predResult.maxProbDiff > 0) {
    std::cout << "Max probability difference: " << predResult.maxProbDiff
              << std::endl;
  }

  mergeResults(result, vecResult);
  mergeResults(result, predResult);

  return result;
}

void QuantizeConsistencyChecker::printReport(
    const ConsistencyCheckResult& result) const {
  std::cout << std::endl;
  std::cout << "=== Summary ===" << std::endl;

  if (result.hasInconsistencies()) {
    std::cout << "INCONSISTENCIES DETECTED after save/load cycle:" << std::endl;
    if (result.dimMismatch) {
      std::cout << "  - Dimension mismatch" << std::endl;
    }
    if (result.wordVecMismatch > 0) {
      std::cout << "  - Word vector mismatches: " << result.wordVecMismatch
                << std::endl;
    }
    if (result.top1Mismatch > 0) {
      std::cout << "  - Top-1 prediction mismatches: " << result.top1Mismatch
                << std::endl;
    }
    if (result.topkMismatch > 0) {
      std::cout << "  - Top-" << k_ << " set mismatches: "
                << result.topkMismatch << std::endl;
    }
  } else {
    std::cout
        << "All checks passed. In-memory model is consistent with "
        << "saved/reloaded model." << std::endl;
  }
}

int QuantizeConsistencyChecker::getExitCode(
    const ConsistencyCheckResult& result) const {
  return result.hasInconsistencies() ? EXIT_FAILURE : EXIT_SUCCESS;
}

} // namespace fasttext
