/**
 * Copyright (c) 2016-present, Facebook, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "text_normalizer.h"

namespace fasttext {

bool TextNormalizer::isUtf8Continuation(char c) {
  return (c & 0xC0) == 0x80;
}

size_t TextNormalizer::advanceUtf8Char(const std::string& str, size_t pos) {
  size_t j = pos;
  while (j < str.size() && isUtf8Continuation(str[j])) {
    j++;
  }
  return j;
}

bool TextNormalizer::isBowEowBoundary(size_t i, size_t j, size_t wordSize) {
  return i == 0 || j == wordSize;
}

} // namespace fasttext
