/**
 * Copyright (c) 2016-present, Facebook, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <istream>
#include <memory>
#include <random>
#include <thread>
#include <vector>

#include "args.h"
#include "fasttext.h"

namespace fasttext {

class ElapsedTimeMarker {
  std::chrono::steady_clock::time_point start_;

 public:
  ElapsedTimeMarker();
  double getElapsed();
};

enum class TrialState {
  Created,
  Sampling,
  Training,
  Quantizing,
  Validating,
  Completed,
  Failed,
  Timeout,
  Aborted
};

struct TrialResult {
  double score;
  Args args;
  std::string errorMessage;
  std::string tempModelPath;
  std::string report;
  double duration;
  TrialState finalState;
  bool isNewBest;

  bool isSuccess() const {
    return finalState == TrialState::Completed;
  }

  bool shouldUpdateBest() const {
    return isSuccess() && isNewBest;
  }
};

class Trial {
 public:
  Trial(
      int32_t id,
      const Args& args,
      const std::shared_ptr<FastText>& fastText,
      std::istream& validationFile,
      const Args& autotuneArgs,
      double currentBestScore);

  TrialResult execute();

  int32_t getId() const { return id_; }
  TrialState getState() const { return state_; }

 private:
  int32_t id_;
  Args args_;
  std::shared_ptr<FastText> fastText_;
  std::istream& validationFile_;
  const Args& autotuneArgs_;
  double currentBestScore_;
  TrialState state_;
  ElapsedTimeMarker timer_;
  std::string tempModelPath_;

  void sample();
  void train();
  bool quantize();
  double validate();
  std::string generateTempModelPath() const;
  std::string buildReport(double score, bool sizeConstraintOK) const;
  bool isScoreNewBest(double score) const;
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
  double bestScore_;
  int32_t trials_;
  int32_t sizeConstraintFailed_;
  std::atomic<bool> continueTraining_;
  std::unique_ptr<AutotuneStrategy> strategy_;
  std::thread timer_;
  Args bestTrainArgs_;
  bool sizeConstraintWarning_;
  std::string bestTempModelPath_;

  bool keepTraining(double maxDuration) const;
  void printInfo(double maxDuration);
  void timer(
      const std::chrono::steady_clock::time_point& start,
      double maxDuration);
  void abort();
  void startTimer(const Args& args);
  void printSkippedArgs(const Args& autotuneArgs);
  TrialResult runTrial(
      int32_t trialId,
      std::istream& validationFile,
      const Args& autotuneArgs);
  void consumeTrialResult(const TrialResult& result, const Args& autotuneArgs);
  void cleanupBestTempModel();
  void trainFinalModel(const Args& autotuneArgs, int verbose);

 public:
  class TimeoutError : public std::runtime_error {
   public:
    TimeoutError() : std::runtime_error("Autotune timed out.") {}
  };
  Autotune() = delete;
  explicit Autotune(const std::shared_ptr<FastText>& fastText);
  Autotune(const Autotune&) = delete;
  Autotune(Autotune&&) = delete;
  Autotune& operator=(const Autotune&) = delete;
  Autotune& operator=(Autotune&&) = delete;
  ~Autotune() noexcept = default;

  void train(const Args& args);
};

} // namespace fasttext
