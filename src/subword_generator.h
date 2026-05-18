/**
 * Copyright (c) 2016-present, Facebook, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>
#include <functional>

namespace fasttext {

class Args;

class SubwordGenerator {
 public:
  using HashFunc = std::function<uint32_t(const std::string_view)>;
  using PushHashFunc = std::function<void(std::vector<int32_t>&, int32_t)>;
  using GetSubwordsFunc =
      std::function<const std::vector<int32_t>&(int32_t)>;

  SubwordGenerator(
      const Args& args,
      HashFunc hashFunc,
      PushHashFunc pushHashFunc,
      GetSubwordsFunc getSubwordsFunc,
      const std::string& bow,
      const std::string& eow,
      const std::string& eos);

  void computeSubwords(
      const std::string& word,
      std::vector<int32_t>& ngrams,
      std::vector<std::string>* substrings = nullptr) const;

  void addSubwords(
      std::vector<int32_t>& line,
      const std::string_view token,
      int32_t wid) const;

 private:
  const Args& args_;
  HashFunc hashFunc_;
  PushHashFunc pushHashFunc_;
  GetSubwordsFunc getSubwordsFunc_;
  const std::string& bow_;
  const std::string& eow_;
  const std::string& eos_;
};

} // namespace fasttext
