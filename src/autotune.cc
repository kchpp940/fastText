/**
 * Copyright (c) 2016-present, Facebook, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "autotune.h"

#include <algorithm>
#include <cmath>
#include <csignal>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <random>
#include <thread>

#define LOG_VAL(name, val)                        \
  if (autotuneArgs.verbose > 2) {                 \
    std::cout << #name " = " << val << std::endl; \
  }
#define LOG_VAL_NAN(name, val)                      \
  if (autotuneArgs.verbose > 2) {                   \
    if (std::isnan(val)) {                          \
      std::cout << #name " = NaN" << std::endl;     \
    } else {                                        \
      std::cout << #name " = " << val << std::endl; \
    }                                               \
  }

namespace {

std::function<void()> interruptSignalHandler;

void signalHandler(int signal) {
  if (signal == SIGINT) {
    interruptSignalHandler();
  }
}

class ElapsedTimeMarker {
  std::chrono::steady_clock::time_point start_;

 public:
  ElapsedTimeMarker() {
    start_ = std::chrono::steady_clock::now();
  }
  double getElapsed() {
    return fasttext::utils::getDuration(
        start_, std::chrono::steady_clock::now());
  }
};

} // namespace

namespace fasttext {

constexpr double kUnknownBestScore = -1.0;
constexpr int kCutoffLimit = 256;

template <typename T>
T getArgGauss(
    T val,
    std::minstd_rand& rng,
    double startSigma,
    double endSigma,
    double t,
    bool linear) {
  T returnValue;
  const double stddev = startSigma -
      ((startSigma - endSigma) / 0.5) *
          std::min(0.5, std::max((t - 0.25), 0.0));

  std::normal_distribution<double> normal(0.0, stddev);

  const double coeff = normal(rng);
  double updateCoeff = 0.0;

  if (linear) {
    updateCoeff = coeff;
    returnValue = static_cast<T>(updateCoeff + val);
  } else {
    updateCoeff = std::pow(2.0, coeff);
    returnValue = static_cast<T>(updateCoeff * val);
  }

  return returnValue;
}

template <typename T>
T updateArgGauss(
    T val,
    T min,
    T max,
    double startSigma,
    double endSigma,
    double t,
    bool linear,
    std::minstd_rand& rng) {
  T retVal = getArgGauss(val, rng, startSigma, endSigma, t, linear);
  if (retVal > max) {
    retVal = max;
  }
  if (retVal < min) {
    retVal = min;
  }
  return retVal;
}

AutotuneStrategy::AutotuneStrategy(
    const Args& originalArgs,
    std::minstd_rand::result_type seed)
    : bestArgs_(),
      maxDuration_(originalArgs.autotuneDuration),
      rng_(seed),
      trials_(0),
      bestMinnIndex_(0),
      bestDsubExponent_(1),
      bestNonzeroBucket_(2000000),
      originalBucket_(originalArgs.bucket) {
  minnChoices_ = {0, 2, 3};
  updateBest(originalArgs);
}

Args AutotuneStrategy::ask(double elapsed) {
  const double t = std::min(1.0, elapsed / maxDuration_);
  trials_++;

  if (trials_ == 1) {
    return bestArgs_;
  }

  Args args = bestArgs_;

  if (!args.isManual("epoch")) {
    args.epoch = updateArgGauss(args.epoch, 1, 100, 2.8, 2.5, t, false, rng_);
  }
  if (!args.isManual("lr")) {
    args.lr = updateArgGauss(args.lr, 0.01, 5.0, 1.9, 1.0, t, false, rng_);
  };
  if (!args.isManual("dim")) {
    args.dim = updateArgGauss(args.dim, 1, 1000, 1.4, 0.3, t, false, rng_);
  }
  if (!args.isManual("wordNgrams")) {
    args.wordNgrams =
        updateArgGauss(args.wordNgrams, 1, 5, 4.3, 2.4, t, true, rng_);
  }
  if (!args.isManual("dsub")) {
    int dsubExponent =
        updateArgGauss(bestDsubExponent_, 1, 4, 2.0, 1.0, t, true, rng_);
    args.dsub = (1 << dsubExponent);
  }
  if (!args.isManual("minn")) {
    int minnIndex = updateArgGauss(
        bestMinnIndex_,
        0,
        static_cast<int>(minnChoices_.size() - 1),
        4.0,
        1.4,
        t,
        true,
        rng_);
    args.minn = minnChoices_[minnIndex];
  }
  if (!args.isManual("maxn")) {
    if (args.minn == 0) {
      args.maxn = 0;
    } else {
      args.maxn = args.minn + 3;
    }
  }
  if (!args.isManual("bucket")) {
    int nonZeroBucket = updateArgGauss(
        bestNonzeroBucket_, 10000, 10000000, 2.0, 1.5, t, false, rng_);
    args.bucket = nonZeroBucket;
  } else {
    args.bucket = originalBucket_;
  }
  if (args.wordNgrams <= 1 && args.maxn == 0) {
    args.bucket = 0;
  }
  if (!args.isManual("loss")) {
    args.loss = loss_name::softmax;
  }

  return args;
}

int AutotuneStrategy::getIndex(int val, const std::vector<int>& choices) {
  auto found = std::find(choices.begin(), choices.end(), val);
  int ind = 0;
  if (found != choices.end()) {
    ind = std::distance(choices.begin(), found);
  }
  return ind;
}

void AutotuneStrategy::updateBest(const Args& args) {
  bestArgs_ = args;
  bestMinnIndex_ = getIndex(args.minn, minnChoices_);
  bestDsubExponent_ = log2(args.dsub);
  if (args.bucket != 0) {
    bestNonzeroBucket_ = args.bucket;
  }
}

Autotune::Autotune(const std::shared_ptr<FastText>& fastText)
    : fastText_(fastText),
      elapsed_(0.),
      bestScore_(0.),
      trials_(0),
      sizeConstraintFailed_(0),
      continueTraining_(false),
      strategy_(),
      timer_(),
      trialRecords_() {}

void Autotune::printInfo(double maxDuration) {
  double progress = elapsed_ * 100 / maxDuration;
  progress = std::min(progress, 100.0);

  std::cerr << "\r";
  std::cerr << std::fixed;
  std::cerr << "Progress: ";
  std::cerr << std::setprecision(1) << std::setw(5) << progress << "%";
  std::cerr << " Trials: " << std::setw(4) << trials_;
  std::cerr << " Best score: " << std::setw(9) << std::setprecision(6);
  if (bestScore_ == kUnknownBestScore) {
    std::cerr << "unknown";
  } else {
    std::cerr << bestScore_;
  }
  std::cerr << " ETA: "
            << utils::ClockPrint(std::max(maxDuration - elapsed_, 0.0));
  std::cerr << std::flush;
}

void Autotune::timer(
    const std::chrono::steady_clock::time_point& start,
    double maxDuration) {
  elapsed_ = 0.0;
  while (keepTraining(maxDuration)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    elapsed_ = utils::getDuration(start, std::chrono::steady_clock::now());
    printInfo(maxDuration);
  }
  abort();
}

bool Autotune::keepTraining(double maxDuration) const {
  return continueTraining_ && elapsed_ < maxDuration;
}

void Autotune::abort() {
  if (continueTraining_) {
    continueTraining_ = false;
    fastText_->abort();
  }
}

void Autotune::startTimer(const Args& args) {
  std::chrono::steady_clock::time_point start =
      std::chrono::steady_clock::now();
  timer_ = std::thread([=]() { timer(start, args.autotuneDuration); });
  bestScore_ = kUnknownBestScore;
  trials_ = 0;
  continueTraining_ = true;

  auto previousSignalHandler = std::signal(SIGINT, signalHandler);
  interruptSignalHandler = [&]() {
    std::signal(SIGINT, previousSignalHandler);
    std::cerr << std::endl << "Aborting autotune..." << std::endl;
    abort();
  };
}

double Autotune::getMetricScore(
    Meter& meter,
    const metric_name& metricName,
    const double metricValue,
    const std::string& metricLabel) const {
  double score = 0.0;
  int32_t labelId = -1;
  if (!metricLabel.empty()) {
    labelId = fastText_->getLabelId(metricLabel);
    if (labelId == -1) {
      throw std::runtime_error("Unknown autotune metric label");
    }
  }
  if (metricName == metric_name::f1score) {
    score = meter.f1Score();
  } else if (metricName == metric_name::f1scoreLabel) {
    score = meter.f1Score(labelId);
  } else if (metricName == metric_name::precisionAtRecall) {
    score = meter.precisionAtRecall(metricValue);
  } else if (metricName == metric_name::precisionAtRecallLabel) {
    score = meter.precisionAtRecall(labelId, metricValue);
  } else if (metricName == metric_name::recallAtPrecision) {
    score = meter.recallAtPrecision(metricValue);
  } else if (metricName == metric_name::recallAtPrecisionLabel) {
    score = meter.recallAtPrecision(labelId, metricValue);
  } else {
    throw std::runtime_error("Unknown metric");
  }
  return score;
}

void Autotune::printArgs(const Args& args, const Args& autotuneArgs) {
  LOG_VAL(epoch, args.epoch)
  LOG_VAL(lr, args.lr)
  LOG_VAL(dim, args.dim)
  LOG_VAL(minCount, args.minCount)
  LOG_VAL(wordNgrams, args.wordNgrams)
  LOG_VAL(minn, args.minn)
  LOG_VAL(maxn, args.maxn)
  LOG_VAL(bucket, args.bucket)
  LOG_VAL(dsub, args.dsub)
  LOG_VAL(loss, args.lossToString(args.loss))
}

int Autotune::getCutoffForFileSize(
    bool qout,
    bool qnorm,
    int dsub,
    int64_t fileSize) const {
  int64_t outModelSize = 0;
  const int64_t outM = fastText_->getOutputMatrix()->size(0);
  const int64_t outN = fastText_->getOutputMatrix()->size(1);
  if (qout) {
    const int64_t outputPqSize = 16 + 4 * (outN * (1 << 8));
    outModelSize =
        21 + (outM * ((outN + 2 - 1) / 2)) + outputPqSize + (qnorm ? outM : 0);
  } else {
    outModelSize = 16 + 4 * (outM * outN);
  }
  const int64_t dim = fastText_->getInputMatrix()->size(1);

  int target = (fileSize - (107) - 4 * (1 << 8) * dim - outModelSize);
  int cutoff = target / ((dim + dsub - 1) / dsub + (qnorm ? 1 : 0) + 10);

  return std::max(cutoff, kCutoffLimit);
}

int64_t Autotune::getModelSize(const Args& args) const {
  int64_t inputSize = 0;
  int64_t outputSize = 0;
  const auto inputMatrix = fastText_->getInputMatrix();
  const auto outputMatrix = fastText_->getOutputMatrix();
  const int64_t inM = inputMatrix->size(0);
  const int64_t inN = inputMatrix->size(1);
  const int64_t outM = outputMatrix->size(0);
  const int64_t outN = outputMatrix->size(1);

  if (fastText_->isQuant()) {
    const int64_t outputPqSize =
        args.qout ? (16 + 4 * (outN * (1 << 8))) : 0;
    outputSize = args.qout
        ? (21 + (outM * ((outN + 2 - 1) / 2)) + outputPqSize +
           (args.qnorm ? outM : 0))
        : (16 + 4 * (outM * outN));
    int64_t inputPqSize = 4 * (1 << 8) * inN;
    int64_t inputCodebook = args.cutoff * ((inN + args.dsub - 1) / args.dsub);
    int64_t normSize = args.qnorm ? args.cutoff : 0;
    inputSize = 16 + inputPqSize + inputCodebook + normSize +
                (args.cutoff * (sizeof(int32_t) + sizeof(int32_t)));
  } else {
    inputSize = 16 + 4 * (inM * inN);
    outputSize = 16 + 4 * (outM * outN);
  }

  return inputSize + outputSize + 256;
}

std::string Autotune::trialStatusToString(TrialStatus status) const {
  switch (status) {
    case TrialStatus::SUCCESS:
      return "";
    case TrialStatus::SIZE_CONSTRAINT_FAILED:
      return "Model size constraint failed";
    case TrialStatus::NAN_ERROR:
      return "Encountered NaN error (diverging loss)";
    case TrialStatus::BAD_ALLOC:
      return "Memory allocation failed";
    case TrialStatus::TIMEOUT:
      return "Autotune timed out";
    case TrialStatus::ABORTED:
      return "Autotune aborted";
    case TrialStatus::INVALID_METRIC:
      return "Invalid metric value";
    case TrialStatus::EXCEPTION:
      return "Unknown exception";
  }
  return "Unknown status";
}

std::string Autotune::trialStageToString(TrialStage stage) const {
  switch (stage) {
    case TrialStage::TRAIN:
      return "train";
    case TrialStage::QUANTIZE:
      return "quantize";
    case TrialStage::EVALUATE:
      return "evaluate";
    case TrialStage::COMPLETED:
      return "completed";
  }
  return "unknown";
}

int32_t Autotune::findBestTrialId() const {
  int32_t bestId = -1;
  double bestScore = kUnknownBestScore;
  for (const auto& record : trialRecords_) {
    if (record.status == TrialStatus::SUCCESS &&
        !std::isnan(record.metricScore) &&
        (bestScore == kUnknownBestScore || record.metricScore > bestScore)) {
      bestScore = record.metricScore;
      bestId = record.trialId;
    }
  }
  return bestId;
}

void Autotune::finalizeTrialRecord(
    TrialRecord& record,
    TrialStatus status,
    TrialStage stage,
    double metricScore,
    int64_t modelSize,
    double duration,
    bool eligibleForBest,
    const std::string& bestRejectReason) {
  record.status = status;
  record.stage = stage;
  record.metricScore = metricScore;
  record.modelSize = modelSize;
  record.duration = duration;
  record.eligibleForBest = eligibleForBest;
  record.bestRejectReason = bestRejectReason;
  trialRecords_.push_back(record);
}

bool Autotune::quantize(Args& args, const Args& autotuneArgs) {
  if (autotuneArgs.getAutotuneModelSize() == Args::kUnlimitedModelSize) {
    return true;
  }
  auto outputSize = fastText_->getOutputMatrix()->size(0);

  args.qnorm = true;
  args.qout = (outputSize >= kCutoffLimit);
  args.retrain = true;
  args.cutoff = getCutoffForFileSize(
      args.qout, args.qnorm, args.dsub, autotuneArgs.getAutotuneModelSize());
  LOG_VAL(cutoff, args.cutoff);
  if (args.cutoff == kCutoffLimit) {
    return false;
  }
  fastText_->quantize(args);

  return true;
}

void Autotune::printSkippedArgs(const Args& autotuneArgs) {
  std::unordered_set<std::string> argsToCheck = {"epoch",
                                                 "lr",
                                                 "dim",
                                                 "wordNgrams",
                                                 "loss",
                                                 "bucket",
                                                 "minn",
                                                 "maxn",
                                                 "dsub"};
  for (const auto& arg : argsToCheck) {
    if (autotuneArgs.isManual(arg)) {
      std::cerr << "Warning : " << arg
                << " is manually set to a specific value. "
                << "It will not be automatically optimized." << std::endl;
    }
  }
}

void Autotune::train(const Args& autotuneArgs) {
  std::ifstream validationFileStream(autotuneArgs.autotuneValidationFile);
  if (!validationFileStream.is_open()) {
    throw std::invalid_argument("Validation file cannot be opened!");
  }
  printSkippedArgs(autotuneArgs);

  bool sizeConstraintWarning = false;
  int verbose = autotuneArgs.verbose;
  Args bestTrainArgs(autotuneArgs);
  Args trainArgs(autotuneArgs);
  trainArgs.verbose = 0;
  strategy_ = std::unique_ptr<AutotuneStrategy>(
      new AutotuneStrategy(trainArgs, autotuneArgs.seed));
  startTimer(autotuneArgs);

  while (keepTraining(autotuneArgs.autotuneDuration)) {
    trials_++;
    TrialRecord record;
    record.trialId = trials_;

    trainArgs = strategy_->ask(elapsed_);
    record.args = trainArgs;
    LOG_VAL(Trial, trials_)
    printArgs(trainArgs, autotuneArgs);
    ElapsedTimeMarker elapsedTimeMarker;
    double currentScore = std::numeric_limits<double>::quiet_NaN();
    int64_t modelSize = -1;
    TrialStatus status = TrialStatus::SUCCESS;
    TrialStage stage = TrialStage::COMPLETED;
    bool eligibleForBest = false;
    std::string bestRejectReason = "";
    bool shouldBreak = false;

    try {
      stage = TrialStage::TRAIN;
      fastText_->train(trainArgs);

      stage = TrialStage::QUANTIZE;
      bool sizeConstraintOK = quantize(trainArgs, autotuneArgs);
      if (sizeConstraintOK) {
        stage = TrialStage::EVALUATE;
        const auto& metricLabel = autotuneArgs.getAutotuneMetricLabel();
        Meter meter(!metricLabel.empty());
        fastText_->test(
            validationFileStream, autotuneArgs.autotunePredictions, 0.0, meter);

        currentScore = getMetricScore(
            meter,
            autotuneArgs.getAutotuneMetric(),
            autotuneArgs.getAutotuneMetricValue(),
            metricLabel);

        if (std::isnan(currentScore)) {
          status = TrialStatus::INVALID_METRIC;
          bestRejectReason = "invalid_metric";
        } else {
          modelSize = getModelSize(trainArgs);
          eligibleForBest = true;
          if (bestScore_ == kUnknownBestScore) {
            bestRejectReason = "first_successful_trial";
            bestTrainArgs = trainArgs;
            bestScore_ = currentScore;
            strategy_->updateBest(bestTrainArgs);
          } else if (currentScore > bestScore_) {
            bestRejectReason = "new_best_score";
            bestTrainArgs = trainArgs;
            bestScore_ = currentScore;
            strategy_->updateBest(bestTrainArgs);
          } else {
            bestRejectReason = "score_lower_than_best";
          }
        }
      } else {
        status = TrialStatus::SIZE_CONSTRAINT_FAILED;
        bestRejectReason = "size_constraint_failed";
        sizeConstraintFailed_++;
        if (!sizeConstraintWarning && trials_ > 10 &&
            sizeConstraintFailed_ > (trials_ / 2)) {
          sizeConstraintWarning = true;
          std::cerr << std::endl
                    << "Warning : requested model size is probably too small. "
                       "You may want to increase `autotune-modelsize`."
                    << std::endl;
        }
      }
    } catch (DenseMatrix::EncounteredNaNError&) {
      status = TrialStatus::NAN_ERROR;
      bestRejectReason = "nan_error_during_" + trialStageToString(stage);
    } catch (std::bad_alloc&) {
      status = TrialStatus::BAD_ALLOC;
      bestRejectReason = "memory_allocation_failed_during_" + trialStageToString(stage);
    } catch (TimeoutError&) {
      status = TrialStatus::TIMEOUT;
      bestRejectReason = "timed_out_during_" + trialStageToString(stage);
      shouldBreak = true;
    } catch (FastText::AbortError&) {
      status = TrialStatus::ABORTED;
      bestRejectReason = "aborted_during_" + trialStageToString(stage);
      shouldBreak = true;
    } catch (std::exception&) {
      status = TrialStatus::EXCEPTION;
      bestRejectReason = "exception_during_" + trialStageToString(stage);
    }

    finalizeTrialRecord(
        record,
        status,
        stage,
        currentScore,
        modelSize,
        elapsedTimeMarker.getElapsed(),
        eligibleForBest,
        bestRejectReason);

    LOG_VAL_NAN(currentScore, currentScore)
    LOG_VAL(train took, elapsedTimeMarker.getElapsed())

    if (shouldBreak) {
      break;
    }
  }
  if (timer_.joinable()) {
    timer_.join();
  }

  if (!autotuneArgs.autotuneReportFile.empty()) {
    saveReport(autotuneArgs);
  }

  if (bestScore_ == kUnknownBestScore) {
    std::string errorMessage;
    if (sizeConstraintWarning) {
      errorMessage =
          "Couldn't fulfil model size constraint: please increase "
          "`autotune-modelsize`.";
    } else {
      errorMessage =
          "Didn't have enough time to train once: please increase "
          "`autotune-duration`.";
    }
    throw std::runtime_error(errorMessage);
  } else {
    std::cerr << std::endl;
    std::cerr << "Training again with best arguments" << std::endl;
    bestTrainArgs.verbose = verbose;
    LOG_VAL(Best selected args, 0)
    printArgs(bestTrainArgs, autotuneArgs);
    fastText_->train(bestTrainArgs);
    quantize(bestTrainArgs, autotuneArgs);
  }
}

void Autotune::saveReport(const Args& autotuneArgs) const {
  std::ofstream ofs(autotuneArgs.autotuneReportFile);
  if (!ofs.is_open()) {
    std::cerr << "Warning: Could not open report file "
              << autotuneArgs.autotuneReportFile << " for writing."
              << std::endl;
    return;
  }

  int32_t bestTrialId = findBestTrialId();

  ofs << "{" << std::endl;
  ofs << "  \"autotune_config\": {" << std::endl;
  ofs << "    \"validation_file\": \"" << autotuneArgs.autotuneValidationFile << "\"," << std::endl;
  ofs << "    \"metric\": \"" << autotuneArgs.autotuneMetric << "\"," << std::endl;
  ofs << "    \"predictions\": " << autotuneArgs.autotunePredictions << "," << std::endl;
  ofs << "    \"duration\": " << autotuneArgs.autotuneDuration << "," << std::endl;
  ofs << "    \"model_size\": \"" << autotuneArgs.autotuneModelSize << "\"," << std::endl;
  ofs << "    \"total_trials\": " << trials_ << "," << std::endl;
  ofs << "    \"best_trial_id\": " << bestTrialId << "," << std::endl;
  ofs << "    \"best_score\": ";
  if (bestScore_ == kUnknownBestScore) {
    ofs << "null";
  } else {
    ofs << std::fixed << std::setprecision(6) << bestScore_;
  }
  ofs << std::endl;
  ofs << "  }," << std::endl;

  ofs << "  \"trials\": [" << std::endl;
  for (size_t i = 0; i < trialRecords_.size(); i++) {
    const auto& record = trialRecords_[i];
    std::string failureReason = trialStatusToString(record.status);
    ofs << "    {" << std::endl;
    ofs << "      \"trial_id\": " << record.trialId << "," << std::endl;
    ofs << "      \"is_best\": " << (record.trialId == bestTrialId ? "true" : "false") << "," << std::endl;
    ofs << "      \"status\": \"";
    switch (record.status) {
      case TrialStatus::SUCCESS: ofs << "success"; break;
      case TrialStatus::SIZE_CONSTRAINT_FAILED: ofs << "size_constraint_failed"; break;
      case TrialStatus::NAN_ERROR: ofs << "nan_error"; break;
      case TrialStatus::BAD_ALLOC: ofs << "bad_alloc"; break;
      case TrialStatus::TIMEOUT: ofs << "timeout"; break;
      case TrialStatus::ABORTED: ofs << "aborted"; break;
      case TrialStatus::INVALID_METRIC: ofs << "invalid_metric"; break;
      case TrialStatus::EXCEPTION: ofs << "exception"; break;
    }
    ofs << "\"," << std::endl;
    ofs << "      \"stage\": \"" << trialStageToString(record.stage) << "\"," << std::endl;
    ofs << "      \"eligible_for_best\": " << (record.eligibleForBest ? "true" : "false") << "," << std::endl;
    ofs << "      \"best_reject_reason\": \"" << record.bestRejectReason << "\"," << std::endl;
    ofs << "      \"duration\": " << std::fixed << std::setprecision(2)
        << record.duration << "," << std::endl;
    ofs << "      \"metric_score\": ";
    if (std::isnan(record.metricScore)) {
      ofs << "null";
    } else {
      ofs << std::fixed << std::setprecision(6) << record.metricScore;
    }
    ofs << "," << std::endl;
    ofs << "      \"model_size\": " << record.modelSize << "," << std::endl;
    ofs << "      \"failure_reason\": ";
    if (failureReason.empty()) {
      ofs << "null";
    } else {
      ofs << "\"" << failureReason << "\"";
    }
    ofs << "," << std::endl;
    ofs << "      \"params\": {" << std::endl;
    ofs << "        \"epoch\": " << record.args.epoch << "," << std::endl;
    ofs << "        \"lr\": " << std::fixed << std::setprecision(4)
        << record.args.lr << "," << std::endl;
    ofs << "        \"dim\": " << record.args.dim << "," << std::endl;
    ofs << "        \"wordNgrams\": " << record.args.wordNgrams << "," << std::endl;
    ofs << "        \"minn\": " << record.args.minn << "," << std::endl;
    ofs << "        \"maxn\": " << record.args.maxn << "," << std::endl;
    ofs << "        \"bucket\": " << record.args.bucket << "," << std::endl;
    ofs << "        \"dsub\": " << record.args.dsub << "," << std::endl;
    ofs << "        \"loss\": \"" << record.args.lossToString(record.args.loss) << "\"," << std::endl;
    ofs << "        \"minCount\": " << record.args.minCount << "," << std::endl;
    ofs << "        \"neg\": " << record.args.neg << "," << std::endl;
    ofs << "        \"ws\": " << record.args.ws << "," << std::endl;
    ofs << "        \"qout\": " << (record.args.qout ? "true" : "false") << "," << std::endl;
    ofs << "        \"qnorm\": " << (record.args.qnorm ? "true" : "false") << "," << std::endl;
    ofs << "        \"retrain\": " << (record.args.retrain ? "true" : "false") << "," << std::endl;
    ofs << "        \"cutoff\": " << record.args.cutoff << std::endl;
    ofs << "      }" << std::endl;
    ofs << "    }";
    if (i < trialRecords_.size() - 1) {
      ofs << ",";
    }
    ofs << std::endl;
  }
  ofs << "  ]" << std::endl;
  ofs << "}" << std::endl;
  ofs.close();
  std::cerr << "Autotune report saved to: " << autotuneArgs.autotuneReportFile << std::endl;
}

} // namespace fasttext
