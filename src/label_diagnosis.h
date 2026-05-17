#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <utility>
#include <memory>

namespace fasttext {

class Dictionary;
class Args;

struct LabelInfo {
  std::string name;
  int64_t count;
  double ratio;
};

struct LabelDiagnosisResult {
  int64_t totalLines;
  int64_t linesWithLabels;
  int64_t linesWithoutLabels;
  int64_t totalRawLabelInstances;
  int32_t distinctRawLabels;
  int32_t nValidLabels;
  int32_t nFilteredLabels;
  int64_t validLabelInstances;
  int64_t filteredLabelInstances;
  int32_t minCountLabel;

  std::vector<LabelInfo> topValidLabels;
  std::vector<LabelInfo> bottomValidLabels;
  std::vector<std::pair<std::string, int64_t>> filteredLabels;

  LabelInfo mostFrequentValid;
  LabelInfo leastFrequentValid;
  double imbalanceRatio;
  int32_t longTailCount;
  double longTailRatio;

  std::vector<std::string> warnings;
  bool hasWarning;

  LabelDiagnosisResult();
};

class LabelDiagnosis {
 public:
  static std::shared_ptr<LabelDiagnosisResult> run(
      const std::string& inputFile,
      const std::shared_ptr<Dictionary>& dict,
      const std::shared_ptr<Args>& args);

  static std::shared_ptr<LabelDiagnosisResult> runFromFile(
      const std::string& inputFile,
      const std::shared_ptr<Args>& args);

  static std::string formatReport(
      const std::shared_ptr<LabelDiagnosisResult>& result);
};

} // namespace fasttext
