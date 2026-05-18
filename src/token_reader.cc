/**
 * Copyright (c) 2016-present, Facebook, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "token_reader.h"

namespace fasttext {

const std::string_view TokenReader::WHITESPACE(" \n\r\t\v\f\0");

bool TokenReader::isWhitespace(char c) {
  return c == ' ' || c == '\n' || c == '\r' || c == '\t' || c == '\v' ||
      c == '\f' || c == '\0';
}

bool TokenReader::readWord(
    std::istream& in,
    std::string& word,
    const std::string& eos) const {
  int c;
  std::streambuf& sb = *in.rdbuf();
  word.clear();
  while ((c = sb.sbumpc()) != EOF) {
    if (isWhitespace(c)) {
      if (word.empty()) {
        if (c == '\n') {
          word += eos;
          return true;
        }
        continue;
      } else {
        if (c == '\n')
          sb.sungetc();
        return true;
      }
    }
    word.push_back(c);
  }
  in.get();
  return !word.empty();
}

bool TokenReader::readWordNoNewline(
    std::string_view& in,
    std::string_view& word) const {
  std::string_view::size_type begin = in.find_first_not_of(WHITESPACE);
  if (begin == std::string_view::npos) {
    in.remove_prefix(in.size());
    return false;
  }
  in.remove_prefix(begin);
  word = in.substr(0, in.find_first_of(WHITESPACE));
  in.remove_prefix(word.size());
  return true;
}

} // namespace fasttext
