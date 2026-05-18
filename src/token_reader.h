/**
 * Copyright (c) 2016-present, Facebook, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <istream>
#include <string>
#include <string_view>

namespace fasttext {

class TokenReader {
 public:
  static const std::string_view WHITESPACE;

  static bool isWhitespace(char c);

  bool readWord(std::istream& in, std::string& word, const std::string& eos)
      const;

  bool readWordNoNewline(std::string_view& in, std::string_view& word) const;
};

} // namespace fasttext
