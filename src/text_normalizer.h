/**
 * Copyright (c) 2016-present, Facebook, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstddef>
#include <string>

namespace fasttext {

class TextNormalizer {
 public:
  static bool isUtf8Continuation(char c);

  static size_t advanceUtf8Char(const std::string& str, size_t pos);

  static bool isBowEowBoundary(size_t i, size_t j, size_t wordSize);
};

} // namespace fasttext
