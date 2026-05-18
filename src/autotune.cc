/**
 * Copyright (c) 2016-present, Facebook, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "autotune.h"

#include <algorithm>
#include <cstdio>
#include <csignal>
#include <functional>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <thread>
#include <unistd.h>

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

} // namespace

namespace fasttext {

ElapsedTimeMarker::ElapsedTimeMarker() {
  start_ = std::chrono::steady_clock::now();
}

double ElapsedTimeMarker::getElapsed() {
  return fasttext::utils::getDuration(
      start_, std::chrono::steady_clock::now());
}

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
      bestTrainArgs_(),
      sizeConstraintWarning_(false),
      bestTempModelPath_() {}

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

  int verbose = autotuneArgs.verbose;
  Args trainArgs(autotuneArgs);
  trainArgs.verbose = 0;
  strategy_ = std::unique_ptr<AutotuneStrategy>(
      new AutotuneStrategy(trainArgs, autotuneArgs.seed));
  bestTrainArgs_ = trainArgs;
  startTimer(autotuneArgs);

  try {
    while (keepTraining(autotuneArgs.autotuneDuration)) {
      trials_++;

      TrialResult result = runTrial(trials_, validationFileStream, autotuneArgs);
      consumeTrialResult(result, autotuneArgs);
    }
  } catch (TimeoutError&) {
    // Timeout, exit gracefully
  } catch (FastText::AbortError&) {
    // Aborted by user, exit gracefully
  }

  if (timer_.joinable()) {
    timer_.join();
  }

  if (bestScore_ == kUnknownBestScore) {
    std::string errorMessage;
    if (sizeConstraintWarning_) {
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
    trainFinalModel(autotuneArgs, verbose);
  }
}

Trial::Trial(
    int32_t id,
    const Args& args,
    const std::shared_ptr<FastText>& fastText,
    std::istream& validationFile,
    const Args& autotuneArgs,
    double currentBestScore)
    : id_(id),
      args_(args),
      fastText_(fastText),
      validationFile_(validationFile),
      autotuneArgs_(autotuneArgs),
      currentBestScore_(currentBestScore),
      state_(TrialState::Created) {}

std::string Trial::generateTempModelPath() const {
  char tempPath[] = "/tmp/fasttext_autotune_XXXXXX";
  int fd = mkstemp(tempPath);
  if (fd != -1) {
    close(fd);
    std::remove(tempPath);
  }
  return std::string(tempPath);
}

bool Trial::isScoreNewBest(double score) const {
  return currentBestScore_ == kUnknownBestScore || score > currentBestScore_;
}

std::string Trial::buildReport(double score, bool sizeConstraintOK) const {
  std::ostringstream report;
  report << "Trial " << id_ << " ";
  if (!sizeConstraintOK) {
    report << "SKIPPED (size constraint)";
  } else if (std::isnan(score)) {
    report << "FAILED (NaN score)";
  } else {
    report << "score = " << std::fixed << std::setprecision(6) << score;
    if (isScoreNewBest(score)) {
      report << " [NEW BEST]";
    }
  }
  return report.str();
}

void Trial::sample() {
  state_ = TrialState::Sampling;
  args_.verbose = 0;
}

void Trial::train() {
  state_ = TrialState::Training;
  fastText_->train(args_);
}

bool Trial::quantize() {
  state_ = TrialState::Quantizing;
  const Args& autotuneArgs = autotuneArgs_;
  if (autotuneArgs.getAutotuneModelSize() == Args::kUnlimitedModelSize) {
    return true;
  }
  auto outputSize = fastText_->getOutputMatrix()->size(0);

  args_.qnorm = true;
  args_.qout = (outputSize >= kCutoffLimit);
  args_.retrain = true;

  int64_t outModelSize = 0;
  const int64_t outM = fastText_->getOutputMatrix()->size(0);
  const int64_t outN = fastText_->getOutputMatrix()->size(1);
  if (args_.qout) {
    const int64_t outputPqSize = 16 + 4 * (outN * (1 << 8));
    outModelSize =
        21 + (outM * ((outN + 2 - 1) / 2)) + outputPqSize + (args_.qnorm ? outM : 0);
  } else {
    outModelSize = 16 + 4 * (outM * outN);
  }
  const int64_t dim = fastText_->getInputMatrix()->size(1);

  int target = (autotuneArgs.getAutotuneModelSize() - (107) - 4 * (1 << 8) * dim - outModelSize);
  int cutoff = target / ((dim + args_.dsub - 1) / args_.dsub + (args_.qnorm ? 1 : 0) + 10);
  args_.cutoff = std::max(cutoff, kCutoffLimit);

  LOG_VAL(cutoff, args_.cutoff);
  if (args_.cutoff == kCutoffLimit) {
    return false;
  }
  fastText_->quantize(args_);

  return true;
}

double Trial::validate() {
  state_ = TrialState::Validating;
  const auto& metricLabel = autotuneArgs_.getAutotuneMetricLabel();
  Meter meter(!metricLabel.empty());
  fastText_->test(
      validationFile_, autotuneArgs_.autotunePredictions, 0.0, meter);

  double score = 0.0;
  int32_t labelId = -1;
  if (!metricLabel.empty()) {
    labelId = fastText_->getLabelId(metricLabel);
    if (labelId == -1) {
      throw std::runtime_error("Unknown autotune metric label");
    }
  }
  auto metricName = autotuneArgs_.getAutotuneMetric();
  auto metricValue = autotuneArgs_.getAutotuneMetricValue();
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

TrialResult Trial::execute() {
  TrialResult result;
  result.args = args_;
  result.score = std::numeric_limits<double>::quiet_NaN();
  result.finalState = TrialState::Created;
  result.duration = 0.0;
  result.isNewBest = false;
  result.tempModelPath = "";

  ElapsedTimeMarker trialTimer;
  bool sizeConstraintOK = false;

  try {
    sample();
    train();
    sizeConstraintOK = quantize();
    if (sizeConstraintOK) {
      result.score = validate();
    }
    state_ = TrialState::Completed;
    result.finalState = TrialState::Completed;

    if (sizeConstraintOK && !std::isnan(result.score)) {
      result.isNewBest = isScoreNewBest(result.score);
      if (result.isNewBest) {
        tempModelPath_ = generateTempModelPath();
        fastText_->saveModel(tempModelPath_);
        result.tempModelPath = tempModelPath_;
      }
    }
  } catch (DenseMatrix::EncounteredNaNError& e) {
    state_ = TrialState::Failed;
    result.finalState = TrialState::Failed;
    result.errorMessage = "Encountered NaN error: " + std::string(e.what());
  } catch (std::bad_alloc& e) {
    state_ = TrialState::Failed;
    result.finalState = TrialState::Failed;
    result.errorMessage = "Memory allocation failed: " + std::string(e.what());
  } catch (Autotune::TimeoutError& e) {
    state_ = TrialState::Timeout;
    result.finalState = TrialState::Timeout;
    result.errorMessage = e.what();
    throw;
  } catch (FastText::AbortError& e) {
    state_ = TrialState::Aborted;
    result.finalState = TrialState::Aborted;
    result.errorMessage = e.what();
    throw;
  } catch (std::exception& e) {
    state_ = TrialState::Failed;
    result.finalState = TrialState::Failed;
    result.errorMessage = e.what();
  }

  result.duration = trialTimer.getElapsed();
  result.args = args_;
  result.report = buildReport(result.score, sizeConstraintOK);

  if (!result.isNewBest && !tempModelPath_.empty()) {
    std::remove(tempModelPath_.c_str());
    result.tempModelPath = "";
  }

  return result;
}

TrialResult Autotune::runTrial(
    int32_t trialId,
    std::istream& validationFile,
    const Args& autotuneArgs) {
  Args trainArgs = strategy_->ask(elapsed_);
  LOG_VAL(Trial, trialId)
  printArgs(trainArgs, autotuneArgs);

  Trial trial(
      trialId,
      trainArgs,
      fastText_,
      validationFile,
      autotuneArgs,
      bestScore_);
  return trial.execute();
}

void Autotune::consumeTrialResult(
    const TrialResult& result,
    const Args& autotuneArgs) {
  if (autotuneArgs.verbose > 2) {
    std::cout << result.report << std::endl;
    std::cout << "train took = " << result.duration << std::endl;
    if (!result.errorMessage.empty()) {
      std::cout << "error = " << result.errorMessage << std::endl;
    }
  }

  if (result.shouldUpdateBest()) {
    cleanupBestTempModel();
    bestTrainArgs_ = result.args;
    bestScore_ = result.score;
    bestTempModelPath_ = result.tempModelPath;
    strategy_->updateBest(bestTrainArgs_);
  } else if (result.finalState == TrialState::Completed &&
             result.report.find("size constraint") != std::string::npos) {
    sizeConstraintFailed_++;
    if (!sizeConstraintWarning_ && trials_ > 10 &&
        sizeConstraintFailed_ > (trials_ / 2)) {
      sizeConstraintWarning_ = true;
      std::cerr << std::endl
                << "Warning : requested model size is probably too small. "
                   "You may want to increase `autotune-modelsize`."
                << std::endl;
    }
  }
}

void Autotune::cleanupBestTempModel() {
  if (!bestTempModelPath_.empty()) {
    std::remove(bestTempModelPath_.c_str());
    bestTempModelPath_.clear();
  }
}

void Autotune::trainFinalModel(const Args& autotuneArgs, int verbose) {
  cleanupBestTempModel();
  std::cerr << std::endl;
  std::cerr << "Training again with best arguments" << std::endl;
  bestTrainArgs_.verbose = verbose;
  LOG_VAL(Best selected args, 0)
  printArgs(bestTrainArgs_, autotuneArgs);
  fastText_->train(bestTrainArgs_);
  quantize(bestTrainArgs_, autotuneArgs);
}

} // namespace fasttext
