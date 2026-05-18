/**
 * Copyright (c) 2016-present, Facebook, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <string>
#include <string_view>

#include "real.h"

namespace fasttext {

enum class entry_type : int8_t { word = 0, label = 1 };

class LabelDetector {
 public:
  explicit LabelDetector(const std::string& labelPrefix);

  bool isLabel(const std::string_view token) const;

  entry_type getType(const std::string_view token) const;

  const std::string& getLabelPrefix() const;

 private:
  const std::string& labelPrefix_;
};

} // namespace fasttext
