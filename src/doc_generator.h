/**
 * Copyright (c) 2016-present, Facebook, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree. An additional grant
 * of patent rights can be found in the PATENTS file in the same directory.
 */

#ifndef DOC_GENERATOR_H
#define DOC_GENERATOR_H

#include "args.h"

namespace fasttext {

enum class DocType {
  Options,
  Autotune
};

class DocGenerator {
 public:
  explicit DocGenerator(const Args& args);

  void generateDocs(DocType type, std::ostream& out = std::cout);
  void generateAllDocs(const std::string& outputDir);

 private:
  const Args& args_;

  void generateOptionsDocs(std::ostream& out);
  void generateAutotuneDocs(std::ostream& out);

  std::string getDocFilename(DocType type) const;

  std::string getAutotuneValidationExample() const;
  std::string getAutotuneDurationDefault() const;
  std::string getAutotuneDurationExample() const;
  std::string getAutotuneMetricPythonName() const;
  std::string getAutotunePredictionsPythonName() const;
  std::string getAutotuneModelsizePythonName() const;
  std::string getAutotuneValidationPythonName() const;
  std::string getAutotuneDurationPythonName() const;
};

} // namespace fasttext

#endif
