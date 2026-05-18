/**
 * Copyright (c) 2016-present, Facebook, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "label_detector.h"

namespace fasttext {

LabelDetector::LabelDetector(const std::string& labelPrefix)
    : labelPrefix_(labelPrefix) {}

bool LabelDetector::isLabel(const std::string_view token) const {
  return token.find(labelPrefix_) == 0;
}

entry_type LabelDetector::getType(const std::string_view token) const {
  return isLabel(token) ? entry_type::label : entry_type::word;
}

const std::string& LabelDetector::getLabelPrefix() const {
  return labelPrefix_;
}

} // namespace fasttext
