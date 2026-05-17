#include "label_diagnosis.h"

#include <algorithm>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

#include "dictionary.h"
#include "args.h"

namespace fasttext {

LabelDiagnosisResult::LabelDiagnosisResult()
    : totalLines(0),
      linesWithLabels(0),
      linesWithoutLabels(0),
      totalRawLabelInstances(0),
      distinctRawLabels(0),
      nValidLabels(0),
      nFilteredLabels(0),
      validLabelInstances(0),
      filteredLabelInstances(0),
      minCountLabel(0),
      imbalanceRatio(0.0),
      longTailCount(0),
      longTailRatio(0.0),
      hasWarning(false) {}

std::shared_ptr<LabelDiagnosisResult> LabelDiagnosis::run(
    const std::string& inputFile,
    const std::shared_ptr<Dictionary>& dict,
    const std::shared_ptr<Args>& args) {
  auto result = std::make_shared<LabelDiagnosisResult>();

  if (args->model != model_name::sup) {
    return result;
  }

  result->minCountLabel = args->minCountLabel;

  std::ifstream ifs(inputFile);
  if (!ifs.is_open()) {
    result->warnings.push_back("Cannot open input file for diagnosis.");
    result->hasWarning = true;
    return result;
  }

  std::unordered_map<std::string, int64_t> allLabelCounts;
  std::string token;
  int64_t currentLineHasLabel = 0;

  ifs.clear();
  ifs.seekg(0, std::ios_base::beg);

  while (dict->readWord(ifs, token)) {
    if (token == Dictionary::EOS) {
      result->totalLines++;
      if (currentLineHasLabel > 0) {
        result->linesWithLabels++;
      }
      currentLineHasLabel = 0;
      continue;
    }
    if (token.find(args->label) == 0) {
      allLabelCounts[token]++;
      result->totalRawLabelInstances++;
      currentLineHasLabel++;
    }
  }

  result->linesWithoutLabels = result->totalLines - result->linesWithLabels;
  result->distinctRawLabels = static_cast<int32_t>(allLabelCounts.size());

  std::vector<int64_t> validLabelCounts = dict->getCounts(entry_type::label);
  result->nValidLabels = dict->nlabels();

  std::unordered_set<std::string> validLabels;
  for (int32_t i = 0; i < result->nValidLabels; i++) {
    validLabels.insert(dict->getLabel(i));
    result->validLabelInstances += validLabelCounts[i];
  }

  std::vector<std::pair<std::string, int64_t>> filteredLabels;
  for (const auto& pair : allLabelCounts) {
    if (validLabels.find(pair.first) == validLabels.end()) {
      result->filteredLabelInstances += pair.second;
      filteredLabels.push_back(pair);
    }
  }
  result->nFilteredLabels = static_cast<int32_t>(filteredLabels.size());

  std::sort(filteredLabels.begin(), filteredLabels.end(),
      [](const std::pair<std::string, int64_t>& a,
         const std::pair<std::string, int64_t>& b) {
        return a.second > b.second;
      });
  result->filteredLabels = std::move(filteredLabels);

  if (result->nValidLabels == 0) {
    result->warnings.push_back(
        "No valid labels found after filtering! Try reducing minCountLabel.");
    result->hasWarning = true;
    return result;
  }

  std::vector<LabelInfo> validLabelInfos;
  int64_t maxValidCount = 0;
  int64_t minValidCount = result->validLabelInstances;
  std::string maxValidLabel, minValidLabel;

  for (int32_t i = 0; i < result->nValidLabels; i++) {
    double ratio = result->validLabelInstances > 0
        ? static_cast<double>(validLabelCounts[i]) / result->validLabelInstances
        : 0.0;
    std::string labelName = dict->getLabel(i);
    validLabelInfos.push_back({labelName, validLabelCounts[i], ratio});

    if (validLabelCounts[i] > maxValidCount) {
      maxValidCount = validLabelCounts[i];
      maxValidLabel = labelName;
    }
    if (validLabelCounts[i] < minValidCount) {
      minValidCount = validLabelCounts[i];
      minValidLabel = labelName;
    }
    if (ratio < 0.01) {
      result->longTailCount++;
    }
  }

  std::sort(validLabelInfos.begin(), validLabelInfos.end(),
      [](const LabelInfo& a, const LabelInfo& b) {
        return a.ratio > b.ratio;
      });

  int32_t topN = std::min(5, result->nValidLabels);
  for (int32_t i = 0; i < topN; i++) {
    result->topValidLabels.push_back(validLabelInfos[i]);
  }

  if (result->nValidLabels > 5) {
    for (int32_t i = result->nValidLabels - 5; i < result->nValidLabels; i++) {
      result->bottomValidLabels.push_back(validLabelInfos[i]);
    }
  }

  result->mostFrequentValid = {maxValidLabel, maxValidCount,
      result->validLabelInstances > 0
          ? static_cast<double>(maxValidCount) / result->validLabelInstances
          : 0.0};
  result->leastFrequentValid = {minValidLabel, minValidCount,
      result->validLabelInstances > 0
          ? static_cast<double>(minValidCount) / result->validLabelInstances
          : 0.0};
  result->imbalanceRatio = minValidCount > 0
      ? static_cast<double>(maxValidCount) / minValidCount
      : 0.0;
  result->longTailRatio = result->nValidLabels > 0
      ? static_cast<double>(result->longTailCount) / result->nValidLabels
      : 0.0;

  if (result->totalLines > 0 &&
      result->linesWithoutLabels > result->totalLines * 0.1) {
    std::ostringstream oss;
    oss << result->linesWithoutLabels << " lines ("
        << std::fixed << std::setprecision(2)
        << static_cast<double>(result->linesWithoutLabels) / result->totalLines * 100
        << "%) have no labels. These lines will be skipped during training.";
    result->warnings.push_back(oss.str());
    result->hasWarning = true;
  }

  if (result->totalRawLabelInstances > 0 &&
      result->filteredLabelInstances > result->totalRawLabelInstances * 0.2) {
    std::ostringstream oss;
    oss << result->filteredLabelInstances << " label instances ("
        << std::fixed << std::setprecision(2)
        << static_cast<double>(result->filteredLabelInstances) / result->totalRawLabelInstances * 100
        << "%) were filtered out by minCountLabel=" << result->minCountLabel
        << ". Consider reducing minCountLabel if this is unexpected.";
    result->warnings.push_back(oss.str());
    result->hasWarning = true;
  }

  if (result->imbalanceRatio > 100) {
    std::ostringstream oss;
    oss << "Extreme class imbalance detected! "
        << "Ratio of most to least frequent label is "
        << std::fixed << std::setprecision(2) << result->imbalanceRatio
        << ". Consider using oversampling, undersampling, or class weights.";
    result->warnings.push_back(oss.str());
    result->hasWarning = true;
  }

  if (result->longTailRatio > 0.3) {
    std::ostringstream oss;
    oss << "Heavy-tailed distribution detected! "
        << result->longTailCount << " labels ("
        << std::fixed << std::setprecision(2)
        << result->longTailRatio * 100
        << "%) have less than 1% frequency. These labels may not be learned well.";
    result->warnings.push_back(oss.str());
    result->hasWarning = true;
  }

  if (minValidCount < 5) {
    std::ostringstream oss;
    oss << "Some valid labels have very few samples (< 5). "
        << "Consider increasing training data or increasing minCountLabel to filter them out.";
    result->warnings.push_back(oss.str());
    result->hasWarning = true;
  }

  if (result->nValidLabels > 0 && result->mostFrequentValid.ratio > 0.5) {
    std::ostringstream oss;
    oss << "Majority class dominates! '" << result->mostFrequentValid.name
        << "' accounts for " << std::fixed << std::setprecision(2)
        << result->mostFrequentValid.ratio * 100
        << "% of all valid labels. The model may be biased.";
    result->warnings.push_back(oss.str());
    result->hasWarning = true;
  }

  return result;
}

std::shared_ptr<LabelDiagnosisResult> LabelDiagnosis::runFromFile(
    const std::string& inputFile,
    const std::shared_ptr<Args>& args) {
  auto result = std::make_shared<LabelDiagnosisResult>();

  if (args->model != model_name::sup) {
    return result;
  }

  result->minCountLabel = args->minCountLabel;

  std::ifstream ifs(inputFile);
  if (!ifs.is_open()) {
    result->warnings.push_back("Cannot open input file for diagnosis.");
    result->hasWarning = true;
    return result;
  }

  std::unordered_map<std::string, int64_t> allLabelCounts;
  std::string token;
  int64_t currentLineHasLabel = 0;

  ifs.clear();
  ifs.seekg(0, std::ios_base::beg);

  auto readToken = [](std::istream& in, std::string& word) {
    int c;
    std::streambuf& sb = *in.rdbuf();
    word.clear();
    while ((c = sb.sbumpc()) != EOF) {
      if (c == ' ' || c == '\n' || c == '\r' || c == '\t' || c == '\v' ||
          c == '\f' || c == '\0') {
        if (word.empty()) {
          if (c == '\n') {
            word = "</s>";
            return true;
          }
          continue;
        } else {
          if (c == '\n') {
            sb.sungetc();
          }
          return true;
        }
      }
      word.push_back(c);
    }
    in.get();
    return !word.empty();
  };

  while (readToken(ifs, token)) {
    if (token == "</s>") {
      result->totalLines++;
      if (currentLineHasLabel > 0) {
        result->linesWithLabels++;
      }
      currentLineHasLabel = 0;
      continue;
    }
    if (token.find(args->label) == 0) {
      allLabelCounts[token]++;
      result->totalRawLabelInstances++;
      currentLineHasLabel++;
    }
  }

  ifs.close();

  result->linesWithoutLabels = result->totalLines - result->linesWithLabels;
  result->distinctRawLabels = static_cast<int32_t>(allLabelCounts.size());

  for (const auto& pair : allLabelCounts) {
    if (pair.second >= args->minCountLabel) {
      result->nValidLabels++;
      result->validLabelInstances += pair.second;
    } else {
      result->nFilteredLabels++;
      result->filteredLabelInstances += pair.second;
      result->filteredLabels.push_back(pair);
    }
  }

  std::sort(result->filteredLabels.begin(), result->filteredLabels.end(),
      [](const std::pair<std::string, int64_t>& a,
         const std::pair<std::string, int64_t>& b) {
        return a.second > b.second;
      });

  if (result->nValidLabels == 0) {
    result->warnings.push_back(
        "No valid labels found after filtering! Try reducing minCountLabel.");
    result->hasWarning = true;
    return result;
  }

  std::vector<LabelInfo> validLabelInfos;
  int64_t maxValidCount = 0;
  int64_t minValidCount = result->validLabelInstances;
  std::string maxValidLabel, minValidLabel;

  for (const auto& pair : allLabelCounts) {
    if (pair.second >= args->minCountLabel) {
      double ratio = result->validLabelInstances > 0
          ? static_cast<double>(pair.second) / result->validLabelInstances
          : 0.0;
      validLabelInfos.push_back({pair.first, pair.second, ratio});

      if (pair.second > maxValidCount) {
        maxValidCount = pair.second;
        maxValidLabel = pair.first;
      }
      if (pair.second < minValidCount) {
        minValidCount = pair.second;
        minValidLabel = pair.first;
      }
      if (ratio < 0.01) {
        result->longTailCount++;
      }
    }
  }

  std::sort(validLabelInfos.begin(), validLabelInfos.end(),
      [](const LabelInfo& a, const LabelInfo& b) {
        return a.ratio > b.ratio;
      });

  int32_t topN = std::min(5, result->nValidLabels);
  for (int32_t i = 0; i < topN; i++) {
    result->topValidLabels.push_back(validLabelInfos[i]);
  }

  if (result->nValidLabels > 5) {
    for (int32_t i = result->nValidLabels - 5; i < result->nValidLabels; i++) {
      result->bottomValidLabels.push_back(validLabelInfos[i]);
    }
  }

  result->mostFrequentValid = {maxValidLabel, maxValidCount,
      result->validLabelInstances > 0
          ? static_cast<double>(maxValidCount) / result->validLabelInstances
          : 0.0};
  result->leastFrequentValid = {minValidLabel, minValidCount,
      result->validLabelInstances > 0
          ? static_cast<double>(minValidCount) / result->validLabelInstances
          : 0.0};
  result->imbalanceRatio = minValidCount > 0
      ? static_cast<double>(maxValidCount) / minValidCount
      : 0.0;
  result->longTailRatio = result->nValidLabels > 0
      ? static_cast<double>(result->longTailCount) / result->nValidLabels
      : 0.0;

  if (result->totalLines > 0 &&
      result->linesWithoutLabels > result->totalLines * 0.1) {
    std::ostringstream oss;
    oss << result->linesWithoutLabels << " lines ("
        << std::fixed << std::setprecision(2)
        << static_cast<double>(result->linesWithoutLabels) / result->totalLines * 100
        << "%) have no labels. These lines will be skipped during training.";
    result->warnings.push_back(oss.str());
    result->hasWarning = true;
  }

  if (result->totalRawLabelInstances > 0 &&
      result->filteredLabelInstances > result->totalRawLabelInstances * 0.2) {
    std::ostringstream oss;
    oss << result->filteredLabelInstances << " label instances ("
        << std::fixed << std::setprecision(2)
        << static_cast<double>(result->filteredLabelInstances) / result->totalRawLabelInstances * 100
        << "%) were filtered out by minCountLabel=" << result->minCountLabel
        << ". Consider reducing minCountLabel if this is unexpected.";
    result->warnings.push_back(oss.str());
    result->hasWarning = true;
  }

  if (result->imbalanceRatio > 100) {
    std::ostringstream oss;
    oss << "Extreme class imbalance detected! "
        << "Ratio of most to least frequent label is "
        << std::fixed << std::setprecision(2) << result->imbalanceRatio
        << ". Consider using oversampling, undersampling, or class weights.";
    result->warnings.push_back(oss.str());
    result->hasWarning = true;
  }

  if (result->longTailRatio > 0.3) {
    std::ostringstream oss;
    oss << "Heavy-tailed distribution detected! "
        << result->longTailCount << " labels ("
        << std::fixed << std::setprecision(2)
        << result->longTailRatio * 100
        << "%) have less than 1% frequency. These labels may not be learned well.";
    result->warnings.push_back(oss.str());
    result->hasWarning = true;
  }

  if (minValidCount < 5) {
    std::ostringstream oss;
    oss << "Some valid labels have very few samples (< 5). "
        << "Consider increasing training data or increasing minCountLabel to filter them out.";
    result->warnings.push_back(oss.str());
    result->hasWarning = true;
  }

  if (result->nValidLabels > 0 && result->mostFrequentValid.ratio > 0.5) {
    std::ostringstream oss;
    oss << "Majority class dominates! '" << result->mostFrequentValid.name
        << "' accounts for " << std::fixed << std::setprecision(2)
        << result->mostFrequentValid.ratio * 100
        << "% of all valid labels. The model may be biased.";
    result->warnings.push_back(oss.str());
    result->hasWarning = true;
  }

  return result;
}

std::string LabelDiagnosis::formatReport(
    const std::shared_ptr<LabelDiagnosisResult>& result) {
  if (!result || result->totalLines == 0) {
    return "";
  }

  std::ostringstream oss;
  oss << std::fixed << std::setprecision(4);
  oss << "\n=== Label Distribution Diagnosis (Pre-training) ===" << std::endl;
  oss << "Total lines in input: " << result->totalLines << std::endl;
  oss << "Lines with labels: " << result->linesWithLabels
      << " (" << (result->totalLines > 0
          ? static_cast<double>(result->linesWithLabels) / result->totalLines * 100
          : 0) << "%)" << std::endl;
  oss << "Lines without labels: " << result->linesWithoutLabels
      << " (" << (result->totalLines > 0
          ? static_cast<double>(result->linesWithoutLabels) / result->totalLines * 100
          : 0) << "%)" << std::endl;
  oss << "Total raw label instances: " << result->totalRawLabelInstances << std::endl;

  oss << "\n--- Filtering Summary ---" << std::endl;
  oss << "Distinct raw labels: " << result->distinctRawLabels << std::endl;
  oss << "Valid labels (after minCountLabel=" << result->minCountLabel << "): "
      << result->nValidLabels << std::endl;
  oss << "Filtered labels: " << result->nFilteredLabels << std::endl;
  oss << "Valid label instances: " << result->validLabelInstances
      << " (" << (result->totalRawLabelInstances > 0
          ? static_cast<double>(result->validLabelInstances) / result->totalRawLabelInstances * 100
          : 0) << "%)" << std::endl;
  oss << "Filtered label instances: " << result->filteredLabelInstances
      << " (" << (result->totalRawLabelInstances > 0
          ? static_cast<double>(result->filteredLabelInstances) / result->totalRawLabelInstances * 100
          : 0) << "%)" << std::endl;

  if (result->nValidLabels == 0) {
    oss << "\nWarnings:" << std::endl;
    for (const auto& w : result->warnings) {
      oss << "⚠️  WARNING: " << w << std::endl;
    }
    oss << "====================================\n" << std::endl;
    return oss.str();
  }

  oss << "\n--- Valid Label Distribution ---" << std::endl;
  oss << "Top " << result->topValidLabels.size() << " most frequent labels:" << std::endl;
  for (const auto& label : result->topValidLabels) {
    oss << "  " << label.name << ": " << label.count
        << " (" << label.ratio * 100 << "%)" << std::endl;
  }

  if (!result->bottomValidLabels.empty()) {
    oss << "\nBottom 5 least frequent labels:" << std::endl;
    for (const auto& label : result->bottomValidLabels) {
      oss << "  " << label.name << ": " << label.count
          << " (" << label.ratio * 100 << "%)" << std::endl;
    }
  }

  oss << "\nMost frequent valid label: " << result->mostFrequentValid.name
      << " (" << result->mostFrequentValid.count << " samples)" << std::endl;
  oss << "Least frequent valid label: " << result->leastFrequentValid.name
      << " (" << result->leastFrequentValid.count << " samples)" << std::endl;
  oss << "Imbalance ratio (max/min): " << result->imbalanceRatio << std::endl;
  oss << "Labels with < 1% frequency: " << result->longTailCount
      << " (" << result->longTailRatio * 100 << "% of valid labels)" << std::endl;

  if (!result->filteredLabels.empty()) {
    oss << "\n--- Top Filtered Labels (count < minCountLabel="
        << result->minCountLabel << ") ---" << std::endl;
    int32_t showN = std::min(5, (int)result->filteredLabels.size());
    for (int32_t i = 0; i < showN; i++) {
      oss << "  " << result->filteredLabels[i].first << ": "
          << result->filteredLabels[i].second << std::endl;
    }
    if (result->filteredLabels.size() > 5) {
      oss << "  ... and " << (result->filteredLabels.size() - 5)
          << " more filtered labels" << std::endl;
    }
  }

  oss << "\n--- Warnings ---" << std::endl;
  if (result->warnings.empty()) {
    oss << "✅ Label distribution looks reasonable." << std::endl;
  } else {
    for (const auto& w : result->warnings) {
      oss << "⚠️  WARNING: " << w << std::endl;
    }
  }

  oss << "====================================\n" << std::endl;
  return oss.str();
}

} // namespace fasttext
