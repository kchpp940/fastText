/**
 * Copyright (c) 2016-present, Facebook, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "subword_generator.h"

#include "args.h"
#include "text_normalizer.h"

namespace fasttext {

SubwordGenerator::SubwordGenerator(
    const Args& args,
    HashFunc hashFunc,
    PushHashFunc pushHashFunc,
    GetSubwordsFunc getSubwordsFunc,
    const std::string& bow,
    const std::string& eow,
    const std::string& eos)
    : args_(args),
      hashFunc_(std::move(hashFunc)),
      pushHashFunc_(std::move(pushHashFunc)),
      getSubwordsFunc_(std::move(getSubwordsFunc)),
      bow_(bow),
      eow_(eow),
      eos_(eos) {}

void SubwordGenerator::computeSubwords(
    const std::string& word,
    std::vector<int32_t>& ngrams,
    std::vector<std::string>* substrings) const {
  for (size_t i = 0; i < word.size(); i++) {
    std::string ngram;
    if (TextNormalizer::isUtf8Continuation(word[i])) {
      continue;
    }
    for (size_t j = i, n = 1; j < word.size() && n <= args_.maxn; n++) {
      ngram.push_back(word[j++]);
      while (j < word.size() && TextNormalizer::isUtf8Continuation(word[j])) {
        ngram.push_back(word[j++]);
      }
      if (n >= args_.minn &&
          !(n == 1 && TextNormalizer::isBowEowBoundary(i, j, word.size()))) {
        int32_t h = hashFunc_(ngram) % args_.bucket;
        pushHashFunc_(ngrams, h);
        if (substrings) {
          substrings->push_back(ngram);
        }
      }
    }
  }
}

void SubwordGenerator::addSubwords(
    std::vector<int32_t>& line,
    const std::string_view token,
    int32_t wid) const {
  if (wid < 0) {
    if (token != eos_) {
      std::string concat;
      concat.reserve(bow_.size() + token.size() + eow_.size());
      concat += bow_;
      concat.append(token.data(), token.size());
      concat += eow_;
      computeSubwords(concat, line);
    }
  } else {
    if (args_.maxn <= 0) {
      line.push_back(wid);
    } else {
      const std::vector<int32_t>& ngrams = getSubwordsFunc_(wid);
      line.insert(line.end(), ngrams.cbegin(), ngrams.cend());
    }
  }
}

} // namespace fasttext
