/**
 * Copyright (c) 2016-present, Facebook, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cmath>
#include <cstdio>
#include <istream>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "args.h"
#include "fasttext.h"

namespace fasttext {

enum class TrialResult {
  Success,
  Failed,
  Timeout,
  Aborted,
  InvalidMetric,
  EmptyValidation,
  SizeConstraintFailed
};

struct Trial {
  Args args;
  double score;
  TrialResult result;
  std::string modelPath;
  bool isTemp;

  Trial()
      : args(),
        score(-1.0),
        result(TrialResult::Failed),
        modelPath(),
        isTemp(true) {}

  bool isSuccess() const {
    return result == TrialResult::Success && !std::isnan(score) &&
        !modelPath.empty();
  }

  void cleanup() const {
    if (isTemp && !modelPath.empty()) {
      std::remove(modelPath.c_str());
      std::remove((modelPath + ".vec").c_str());
    }
  }

  bool promote(const std::string& targetPath) {
    if (!isSuccess() || modelPath.empty()) {
      return false;
    }
    if (std::rename(modelPath.c_str(), targetPath.c_str()) != 0) {
      return false;
    }
    modelPath = targetPath;
    isTemp = false;
    return true;
  }
};

class AutotuneStrategy {
 private:
  Args bestArgs_;
  int maxDuration_;
  std::minstd_rand rng_;
  int trials_;
  int bestMinnIndex_;
  int bestDsubExponent_;
  int bestNonzeroBucket_;
  int originalBucket_;
  std::vector<int> minnChoices_;
  int getIndex(int val, const std::vector<int>& choices);

 public:
  explicit AutotuneStrategy(
      const Args& args,
      std::minstd_rand::result_type seed);
  Args ask(double elapsed);
  void updateBest(const Args& args);
};

class Autotune {
 protected:
  std::shared_ptr<FastText> fastText_;
  double elapsed_;
  Trial bestTrial_;
  int32_t trials_;
  int32_t sizeConstraintFailed_;
  std::atomic<bool> continueTraining_;
  std::unique_ptr<AutotuneStrategy> strategy_;
  std::thread timer_;

  bool keepTraining(double maxDuration) const;
  void printInfo(double maxDuration);
  void timer(
      const std::chrono::steady_clock::time_point& start,
      double maxDuration);
  void abort();
  void startTimer(const Args& args);
  double getMetricScore(
      Meter& meter,
      const metric_name& metricName,
      const double metricValue,
      const std::string& metricLabel) const;
  void printArgs(const Args& args, const Args& autotuneArgs);
  void printSkippedArgs(const Args& autotuneArgs);
  bool quantize(Args& args, const Args& autotuneArgs);
  int getCutoffForFileSize(bool qout, bool qnorm, int dsub, int64_t fileSize)
      const;

  class TimeoutError : public std::runtime_error {
   public:
    TimeoutError() : std::runtime_error("Autotune timed out.") {}
  };

 public:
  Autotune() = delete;
  explicit Autotune(const std::shared_ptr<FastText>& fastText);
  Autotune(const Autotune&) = delete;
  Autotune(Autotune&&) = delete;
  Autotune& operator=(const Autotune&) = delete;
  Autotune& operator=(Autotune&&) = delete;
  ~Autotune() noexcept {
    bestTrial_.cleanup();
  }

  void train(const Args& args);
};

} // namespace fasttext
