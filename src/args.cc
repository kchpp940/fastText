/**
 * Copyright (c) 2016-present, Facebook, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "args.h"

#include <cstdlib>
#include <cstdint>

#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <iomanip>
#include <sstream>

namespace fasttext {

Args::Args() {
  lr = 0.05;
  dim = 100;
  ws = 5;
  epoch = 5;
  minCount = 5;
  minCountLabel = 0;
  neg = 5;
  wordNgrams = 1;
  loss = loss_name::ns;
  model = model_name::sg;
  bucket = 2000000;
  minn = 3;
  maxn = 6;
  thread = 12;
  lrUpdateRate = 100;
  t = 1e-4;
  label = "__label__";
  verbose = 2;
  pretrainedVectors = "";
  saveOutput = false;
  seed = 0;

  qout = false;
  retrain = false;
  qnorm = false;
  cutoff = 0;
  dsub = 2;

  autotuneValidationFile = "";
  autotuneMetric = "f1";
  autotunePredictions = 1;
  autotuneDuration = 60 * 5;
  autotuneModelSize = "";

  registerArgs();
  registerCommands();
}

void Args::registerArgs() {
  argRegistry_.push_back({"input", "training file path", "", ArgCategory::Basic, false, "", "", "",
    [this](const std::string& val) { input = val; },
    [this]() { return input; }});

  argRegistry_.push_back({"output", "output file path", "", ArgCategory::Basic, false, "", "", "",
    [this](const std::string& val) { output = val; },
    [this]() { return output; }});

  argRegistry_.push_back({"verbose", "verbosity level", "2", ArgCategory::Basic, false, "", "", "",
    [this](const std::string& val) { verbose = std::stoi(val); },
    [this]() { return std::to_string(verbose); }});

  argRegistry_.push_back({"minCount", "minimal number of word occurences", "5", ArgCategory::Dictionary, false, "", "", "",
    [this](const std::string& val) { minCount = std::stoi(val); },
    [this]() { return std::to_string(minCount); }});

  argRegistry_.push_back({"minCountLabel", "minimal number of label occurences", "0", ArgCategory::Dictionary, false, "", "", "",
    [this](const std::string& val) { minCountLabel = std::stoi(val); },
    [this]() { return std::to_string(minCountLabel); }});

  argRegistry_.push_back({"wordNgrams", "max length of word ngram", "1", ArgCategory::Dictionary, false, "", "", "",
    [this](const std::string& val) { wordNgrams = std::stoi(val); },
    [this]() { return std::to_string(wordNgrams); }});

  argRegistry_.push_back({"bucket", "number of buckets", "2000000", ArgCategory::Dictionary, false, "", "", "",
    [this](const std::string& val) { bucket = std::stoi(val); },
    [this]() { return std::to_string(bucket); }});

  argRegistry_.push_back({"minn", "min length of char ngram", "3", ArgCategory::Dictionary, false, "", "", "",
    [this](const std::string& val) { minn = std::stoi(val); },
    [this]() { return std::to_string(minn); }});

  argRegistry_.push_back({"maxn", "max length of char ngram", "6", ArgCategory::Dictionary, false, "", "", "",
    [this](const std::string& val) { maxn = std::stoi(val); },
    [this]() { return std::to_string(maxn); }});

  argRegistry_.push_back({"t", "sampling threshold", "0.0001", ArgCategory::Dictionary, false, "", "", "",
    [this](const std::string& val) { t = std::stof(val); },
    [this]() {
      std::ostringstream oss;
      oss << t;
      return oss.str();
    }});

  argRegistry_.push_back({"label", "labels prefix", "__label__", ArgCategory::Dictionary, false, "", "", "",
    [this](const std::string& val) { label = val; },
    [this]() { return label; }});

  argRegistry_.push_back({"lr", "learning rate", "0.05", ArgCategory::Training, false, "", "", "",
    [this](const std::string& val) { lr = std::stof(val); },
    [this]() {
      std::ostringstream oss;
      oss << lr;
      return oss.str();
    }});

  argRegistry_.push_back({"lrUpdateRate", "change the rate of updates for the learning rate", "100", ArgCategory::Training, false, "", "", "",
    [this](const std::string& val) { lrUpdateRate = std::stoi(val); },
    [this]() { return std::to_string(lrUpdateRate); }});

  argRegistry_.push_back({"dim", "size of word vectors", "100", ArgCategory::Training, false, "", "", "",
    [this](const std::string& val) { dim = std::stoi(val); },
    [this]() { return std::to_string(dim); }});

  argRegistry_.push_back({"ws", "size of the context window", "5", ArgCategory::Training, false, "", "", "",
    [this](const std::string& val) { ws = std::stoi(val); },
    [this]() { return std::to_string(ws); }});

  argRegistry_.push_back({"epoch", "number of epochs", "5", ArgCategory::Training, false, "", "", "",
    [this](const std::string& val) { epoch = std::stoi(val); },
    [this]() { return std::to_string(epoch); }});

  argRegistry_.push_back({"neg", "number of negatives sampled", "5", ArgCategory::Training, false, "", "", "",
    [this](const std::string& val) { neg = std::stoi(val); },
    [this]() { return std::to_string(neg); }});

  argRegistry_.push_back({"loss", "loss function", "ns", ArgCategory::Training, false, "{ns, hs, softmax, one-vs-all}", "", "",
    [this](const std::string& val) {
      if (val == "hs") {
        loss = loss_name::hs;
      } else if (val == "ns") {
        loss = loss_name::ns;
      } else if (val == "softmax") {
        loss = loss_name::softmax;
      } else if (val == "one-vs-all" || val == "ova") {
        loss = loss_name::ova;
      } else {
        throw std::invalid_argument("Unknown loss: " + val);
      }
    },
    [this]() { return lossToString(loss); }});

  argRegistry_.push_back({"thread", "number of threads (set to 1 to ensure reproducible results)", "12", ArgCategory::Training, false, "", "", "",
    [this](const std::string& val) { thread = std::stoi(val); },
    [this]() { return std::to_string(thread); }});

  argRegistry_.push_back({"pretrainedVectors", "pretrained word vectors for supervised learning", "", ArgCategory::Training, false, "", "", "",
    [this](const std::string& val) { pretrainedVectors = val; },
    [this]() { return pretrainedVectors; }});

  argRegistry_.push_back({"saveOutput", "whether output params should be saved", "false", ArgCategory::Training, true, "", "", "",
    [this](const std::string&) { saveOutput = true; },
    [this]() { return boolToString(saveOutput); }});

  argRegistry_.push_back({"seed", "random generator seed", "0", ArgCategory::Training, false, "", "", "",
    [this](const std::string& val) { seed = std::stoi(val); },
    [this]() { return std::to_string(seed); }});

  argRegistry_.push_back({"cutoff", "number of words and ngrams to retain", "0", ArgCategory::Quantization, false, "", "", "",
    [this](const std::string& val) { cutoff = std::stoi(val); },
    [this]() { return std::to_string(cutoff); }});

  argRegistry_.push_back({"retrain", "whether embeddings are finetuned if a cutoff is applied", "false", ArgCategory::Quantization, true, "", "", "",
    [this](const std::string&) { retrain = true; },
    [this]() { return boolToString(retrain); }});

  argRegistry_.push_back({"qnorm", "whether the norm is quantized separately", "false", ArgCategory::Quantization, true, "", "", "",
    [this](const std::string&) { qnorm = true; },
    [this]() { return boolToString(qnorm); }});

  argRegistry_.push_back({"qout", "whether the classifier is quantized", "false", ArgCategory::Quantization, true, "", "", "",
    [this](const std::string&) { qout = true; },
    [this]() { return boolToString(qout); }});

  argRegistry_.push_back({"dsub", "size of each sub-vector", "2", ArgCategory::Quantization, false, "", "", "",
    [this](const std::string& val) { dsub = std::stoi(val); },
    [this]() { return std::to_string(dsub); }});

  argRegistry_.push_back({"autotune-validation", "validation file to be used for evaluation", "", ArgCategory::Autotune, false, "", "autotuneValidationFile", "cooking.valid",
    [this](const std::string& val) { autotuneValidationFile = val; },
    [this]() { return autotuneValidationFile; }});

  argRegistry_.push_back({"autotune-metric", "metric objective", "f1", ArgCategory::Autotune, false, "{f1, f1:labelname, precisionAtRecall:XX, recallAtPrecision:XX}", "autotuneMetric", "f1:__label__baking, precisionAtRecall:30, recallAtPrecision:30:__label__baking",
    [this](const std::string& val) {
      autotuneMetric = val;
      getAutotuneMetric();
      getAutotuneMetricLabel();
    },
    [this]() { return autotuneMetric; }});

  argRegistry_.push_back({"autotune-predictions", "number of predictions used for evaluation", "1", ArgCategory::Autotune, false, "", "autotunePredictions", "2",
    [this](const std::string& val) { autotunePredictions = std::stoi(val); },
    [this]() { return std::to_string(autotunePredictions); }});

  argRegistry_.push_back({"autotune-duration", "maximum duration in seconds", "300", ArgCategory::Autotune, false, "", "autotuneDuration", "600",
    [this](const std::string& val) { autotuneDuration = std::stoi(val); },
    [this]() { return std::to_string(autotuneDuration); }});

  argRegistry_.push_back({"autotune-modelsize", "constraint model file size (empty = do not quantize)", "", ArgCategory::Autotune, false, "", "autotuneModelSize", "2M, 100K, 500000",
    [this](const std::string& val) { autotuneModelSize = val; },
    [this]() { return autotuneModelSize; }});
}

std::string Args::categoryToString(ArgCategory cat) const {
  switch (cat) {
    case ArgCategory::Basic: return "Basic";
    case ArgCategory::Dictionary: return "Dictionary";
    case ArgCategory::Training: return "Training";
    case ArgCategory::Autotune: return "Autotune";
    case ArgCategory::Quantization: return "Quantization";
  }
  return "Unknown";
}

std::string Args::getCategoryHeader(ArgCategory cat) const {
  switch (cat) {
    case ArgCategory::Basic:
      return "The following arguments are mandatory:";
    case ArgCategory::Dictionary:
      return "The following arguments for the dictionary are optional:";
    case ArgCategory::Training:
      return "The following arguments for training are optional:";
    case ArgCategory::Autotune:
      return "The following arguments are for autotune:";
    case ArgCategory::Quantization:
      return "The following arguments for quantization are optional:";
  }
  return "";
}

std::string Args::commandTypeToString(CommandType type) const {
  switch (type) {
    case CommandType::Training: return "Training";
    case CommandType::Inference: return "Inference";
    case CommandType::Utility: return "Utility";
  }
  return "Unknown";
}

void Args::registerCommands() {
  commandRegistry_.push_back({
    "supervised",
    "train a supervised classifier",
    CommandType::Training,
    {},
    {ArgCategory::Basic, ArgCategory::Dictionary, ArgCategory::Training, ArgCategory::Autotune, ArgCategory::Quantization},
    "supervised-models",
    true
  });

  commandRegistry_.push_back({
    "skipgram",
    "train a skipgram model",
    CommandType::Training,
    {},
    {ArgCategory::Basic, ArgCategory::Dictionary, ArgCategory::Training, ArgCategory::Autotune, ArgCategory::Quantization},
    "unsupervised-tutorials",
    true
  });

  commandRegistry_.push_back({
    "cbow",
    "train a cbow model",
    CommandType::Training,
    {},
    {ArgCategory::Basic, ArgCategory::Dictionary, ArgCategory::Training, ArgCategory::Autotune, ArgCategory::Quantization},
    "unsupervised-tutorials",
    true
  });

  commandRegistry_.push_back({
    "quantize",
    "quantize a model to reduce the memory usage",
    CommandType::Training,
    {},
    {ArgCategory::Basic, ArgCategory::Dictionary, ArgCategory::Training, ArgCategory::Quantization},
    "cheatsheet#quantization",
    true
  });

  commandRegistry_.push_back({
    "test",
    "evaluate a supervised classifier",
    CommandType::Inference,
    {
      {"model", "model filename", false, ""},
      {"test-data", "test data filename (if -, read from stdin)", false, ""},
      {"k", "predict top k labels", true, "1"},
      {"th", "probability threshold", true, "0.0"}
    },
    {},
    "supervised-tutorial",
    false
  });

  commandRegistry_.push_back({
    "test-label",
    "print labels with precision and recall scores",
    CommandType::Inference,
    {
      {"model", "model filename", false, ""},
      {"test-data", "test data filename", false, ""},
      {"k", "predict top k labels", true, "1"},
      {"th", "probability threshold", true, "0.0"}
    },
    {},
    "supervised-tutorial",
    false
  });

  commandRegistry_.push_back({
    "predict",
    "predict most likely labels",
    CommandType::Inference,
    {
      {"model", "model filename", false, ""},
      {"test-data", "test data filename (if -, read from stdin)", false, ""},
      {"k", "predict top k labels", true, "1"},
      {"th", "probability threshold", true, "0.0"}
    },
    {},
    "supervised-tutorial",
    false
  });

  commandRegistry_.push_back({
    "predict-prob",
    "predict most likely labels with probabilities",
    CommandType::Inference,
    {
      {"model", "model filename", false, ""},
      {"test-data", "test data filename (if -, read from stdin)", false, ""},
      {"k", "predict top k labels", true, "1"},
      {"th", "probability threshold", true, "0.0"}
    },
    {},
    "supervised-tutorial",
    false
  });

  commandRegistry_.push_back({
    "print-word-vectors",
    "print word vectors given a trained model",
    CommandType::Inference,
    {
      {"model", "model filename", false, ""}
    },
    {},
    "english-vectors",
    false
  });

  commandRegistry_.push_back({
    "print-sentence-vectors",
    "print sentence vectors given a trained model",
    CommandType::Inference,
    {
      {"model", "model filename", false, ""}
    },
    {},
    "english-vectors",
    false
  });

  commandRegistry_.push_back({
    "print-ngrams",
    "print ngrams given a trained model and word",
    CommandType::Inference,
    {
      {"model", "model filename", false, ""},
      {"word", "word to print", false, ""}
    },
    {},
    "english-vectors",
    false
  });

  commandRegistry_.push_back({
    "nn",
    "query for nearest neighbors",
    CommandType::Inference,
    {
      {"model", "model filename", false, ""},
      {"k", "predict top k labels", true, "10"}
    },
    {},
    "english-vectors",
    false
  });

  commandRegistry_.push_back({
    "analogies",
    "query for analogies",
    CommandType::Inference,
    {
      {"model", "model filename", false, ""},
      {"k", "predict top k labels", true, "10"}
    },
    {},
    "english-vectors",
    false
  });

  commandRegistry_.push_back({
    "dump",
    "dump arguments,dictionary,input/output vectors",
    CommandType::Utility,
    {
      {"model", "model filename", false, ""},
      {"option", "option from args,dict,input,output", false, ""}
    },
    {},
    "options",
    false
  });

  commandRegistry_.push_back({
    "print-docs",
    "print options documentation in markdown",
    CommandType::Utility,
    {},
    {},
    "options",
    false
  });

  commandRegistry_.push_back({
    "print-autotune-docs",
    "print autotune documentation in markdown",
    CommandType::Utility,
    {},
    {},
    "autotune",
    false
  });
}

std::string Args::lossToString(loss_name ln) const {
  switch (ln) {
    case loss_name::hs:
      return "hs";
    case loss_name::ns:
      return "ns";
    case loss_name::softmax:
      return "softmax";
    case loss_name::ova:
      return "one-vs-all";
  }
  return "Unknown loss!";
}

std::string Args::boolToString(bool b) const {
  if (b) {
    return "true";
  } else {
    return "false";
  }
}

std::string Args::modelToString(model_name mn) const {
  switch (mn) {
    case model_name::cbow:
      return "cbow";
    case model_name::sg:
      return "sg";
    case model_name::sup:
      return "sup";
  }
  return "Unknown model name!";
}

std::string Args::metricToString(metric_name mn) const {
  switch (mn) {
    case metric_name::f1score:
      return "f1score";
    case metric_name::f1scoreLabel:
      return "f1scoreLabel";
    case metric_name::precisionAtRecall:
      return "precisionAtRecall";
    case metric_name::precisionAtRecallLabel:
      return "precisionAtRecallLabel";
    case metric_name::recallAtPrecision:
      return "recallAtPrecision";
    case metric_name::recallAtPrecisionLabel:
      return "recallAtPrecisionLabel";
  }
  return "Unknown metric name!";
}

void Args::parseArgs(const std::vector<std::string>& args) {
  const std::string& command(args[1]);
  if (command == "supervised") {
    model = model_name::sup;
    loss = loss_name::softmax;
    minCount = 1;
    minn = 0;
    maxn = 0;
    lr = 0.1;
  } else if (command == "cbow") {
    model = model_name::cbow;
  }

  std::unordered_map<std::string, ArgMetadata*> argMap;
  for (auto& arg : argRegistry_) {
    argMap[arg.name] = &arg;
  }

  for (int ai = 2; ai < args.size(); ai++) {
    if (args[ai][0] != '-') {
      std::cerr << "Provided argument without a dash! Usage:" << std::endl;
      printHelp();
      exit(EXIT_FAILURE);
    }
    try {
      std::string argName = args[ai].substr(1);
      setManual(argName);

      if (argName == "h") {
        std::cerr << "Here is the help! Usage:" << std::endl;
        printHelp();
        exit(EXIT_FAILURE);
      }

      auto it = argMap.find(argName);
      if (it == argMap.end()) {
        std::cerr << "Unknown argument: " << args[ai] << std::endl;
        printHelp();
        exit(EXIT_FAILURE);
      }

      ArgMetadata* argMeta = it->second;
      if (argMeta->isBoolean) {
        argMeta->parser("");
      } else {
        if (ai + 1 >= args.size()) {
          throw std::out_of_range("missing argument");
        }
        argMeta->parser(args.at(ai + 1));
        ai++;
      }
    } catch (std::out_of_range) {
      std::cerr << args[ai] << " is missing an argument" << std::endl;
      printHelp();
      exit(EXIT_FAILURE);
    } catch (const std::exception& e) {
      std::cerr << e.what() << std::endl;
      printHelp();
      exit(EXIT_FAILURE);
    }
  }
  if (input.empty() || output.empty()) {
    std::cerr << "Empty input or output path." << std::endl;
    printHelp();
    exit(EXIT_FAILURE);
  }
  if (wordNgrams <= 1 && maxn == 0 && !hasAutotune()) {
    bucket = 0;
  }
}

void Args::printHelp(std::ostream& out) {
  printHelpForCategory(ArgCategory::Basic, out);
  printHelpForCategory(ArgCategory::Dictionary, out);
  printHelpForCategory(ArgCategory::Training, out);
  printHelpForCategory(ArgCategory::Autotune, out);
  printHelpForCategory(ArgCategory::Quantization, out);
}

void Args::printHelpForCategory(ArgCategory cat, std::ostream& out) {
  std::vector<const ArgMetadata*> categoryArgs;
  for (const auto& arg : argRegistry_) {
    if (arg.category == cat) {
      categoryArgs.push_back(&arg);
    }
  }
  if (categoryArgs.empty()) {
    return;
  }

  size_t maxNameLen = 0;
  for (const auto* arg : categoryArgs) {
    maxNameLen = std::max(maxNameLen, arg->name.length());
  }

  out << "\n" << getCategoryHeader(cat) << "\n";
  for (const auto* arg : categoryArgs) {
    std::string argLine = "  -" + arg->name;
    size_t padding = maxNameLen + 2 - (argLine.length() - 2);
    argLine += std::string(padding, ' ');
    out << argLine << " " << arg->description;
    if (!arg->options.empty()) {
      out << " " << arg->options;
    }
    if (!arg->isBoolean && !arg->defaultValue.empty()) {
      out << " [" << arg->valueToString() << "]";
    } else if (arg->isBoolean) {
      out << " [" << arg->valueToString() << "]";
    }
    if (arg->name == "autotune-modelsize") {
      out << " (empty = do not quantize)";
    }
    out << "\n";
  }
}

void Args::printUsage(std::ostream& out) {
  out << "usage: fasttext <command> <args>\n\n"
      << "The commands supported by fasttext are:\n\n";

  size_t maxNameLen = 0;
  for (const auto& cmd : commandRegistry_) {
    maxNameLen = std::max(maxNameLen, cmd.name.length());
  }

  std::vector<CommandType> typeOrder = {
    CommandType::Training,
    CommandType::Inference,
    CommandType::Utility
  };

  for (const auto& type : typeOrder) {
    for (const auto& cmd : commandRegistry_) {
      if (cmd.type == type) {
        std::string line = "  " + cmd.name;
        line += std::string(maxNameLen + 2 - cmd.name.length(), ' ');
        out << line << cmd.description << "\n";
      }
    }
  }
  out << "\n";
}

void Args::printHelpForCommand(const std::string& command, std::ostream& out) {
  for (const auto& cmd : commandRegistry_) {
    if (cmd.name == command) {
      out << "usage: fasttext " << cmd.name;
      for (const auto& param : cmd.params) {
        if (param.isOptional) {
          out << " [{" << param.name << "}]";
        } else {
          out << " <" << param.name << ">";
        }
      }
      if (cmd.usesArgsParser) {
        out << " <args>";
      }
      out << "\n\n";

      if (!cmd.params.empty()) {
        size_t maxNameLen = 0;
        for (const auto& param : cmd.params) {
          maxNameLen = std::max(maxNameLen, param.name.length());
        }
        for (const auto& param : cmd.params) {
          std::string line = "  <" + param.name + ">";
          line += std::string(maxNameLen + 4 - param.name.length(), ' ');
          out << line << param.description;
          if (param.isOptional && !param.defaultValue.empty()) {
            out << " (optional; " << param.defaultValue << " by default)";
          }
          out << "\n";
        }
        out << "\n";
      }
      return;
    }
  }
}

const std::vector<CommandMetadata>& Args::getCommands() const {
  return commandRegistry_;
}

const std::vector<ArgMetadata>& Args::getArgsRegistry() const {
  return argRegistry_;
}

void Args::save(std::ostream& out) {
  out.write((char*)&(dim), sizeof(int));
  out.write((char*)&(ws), sizeof(int));
  out.write((char*)&(epoch), sizeof(int));
  out.write((char*)&(minCount), sizeof(int));
  out.write((char*)&(neg), sizeof(int));
  out.write((char*)&(wordNgrams), sizeof(int));
  out.write((char*)&(loss), sizeof(loss_name));
  out.write((char*)&(model), sizeof(model_name));
  out.write((char*)&(bucket), sizeof(int));
  out.write((char*)&(minn), sizeof(int));
  out.write((char*)&(maxn), sizeof(int));
  out.write((char*)&(lrUpdateRate), sizeof(int));
  out.write((char*)&(t), sizeof(double));
}

void Args::load(std::istream& in) {
  in.read((char*)&(dim), sizeof(int));
  in.read((char*)&(ws), sizeof(int));
  in.read((char*)&(epoch), sizeof(int));
  in.read((char*)&(minCount), sizeof(int));
  in.read((char*)&(neg), sizeof(int));
  in.read((char*)&(wordNgrams), sizeof(int));
  in.read((char*)&(loss), sizeof(loss_name));
  in.read((char*)&(model), sizeof(model_name));
  in.read((char*)&(bucket), sizeof(int));
  in.read((char*)&(minn), sizeof(int));
  in.read((char*)&(maxn), sizeof(int));
  in.read((char*)&(lrUpdateRate), sizeof(int));
  in.read((char*)&(t), sizeof(double));
}

void Args::dump(std::ostream& out) const {
  out << "dim"
      << " " << dim << std::endl;
  out << "ws"
      << " " << ws << std::endl;
  out << "epoch"
      << " " << epoch << std::endl;
  out << "minCount"
      << " " << minCount << std::endl;
  out << "neg"
      << " " << neg << std::endl;
  out << "wordNgrams"
      << " " << wordNgrams << std::endl;
  out << "loss"
      << " " << lossToString(loss) << std::endl;
  out << "model"
      << " " << modelToString(model) << std::endl;
  out << "bucket"
      << " " << bucket << std::endl;
  out << "minn"
      << " " << minn << std::endl;
  out << "maxn"
      << " " << maxn << std::endl;
  out << "lrUpdateRate"
      << " " << lrUpdateRate << std::endl;
  out << "t"
      << " " << t << std::endl;
}

bool Args::hasAutotune() const {
  return !autotuneValidationFile.empty();
}

bool Args::isManual(const std::string& argName) const {
  return (manualArgs_.count(argName) != 0);
}

void Args::setManual(const std::string& argName) {
  manualArgs_.emplace(argName);
}

metric_name Args::getAutotuneMetric() const {
  if (autotuneMetric.substr(0, 3) == "f1:") {
    return metric_name::f1scoreLabel;
  } else if (autotuneMetric == "f1") {
    return metric_name::f1score;
  } else if (autotuneMetric.substr(0, 18) == "precisionAtRecall:") {
    size_t semicolon = autotuneMetric.find(':', 18);
    if (semicolon != std::string::npos) {
      return metric_name::precisionAtRecallLabel;
    }
    return metric_name::precisionAtRecall;
  } else if (autotuneMetric.substr(0, 18) == "recallAtPrecision:") {
    size_t semicolon = autotuneMetric.find(':', 18);
    if (semicolon != std::string::npos) {
      return metric_name::recallAtPrecisionLabel;
    }
    return metric_name::recallAtPrecision;
  }
  throw std::runtime_error("Unknown metric : " + autotuneMetric);
}

std::string Args::getAutotuneMetricLabel() const {
  metric_name metric = getAutotuneMetric();
  std::string label;
  if (metric == metric_name::f1scoreLabel) {
    label = autotuneMetric.substr(3);
  } else if (
      metric == metric_name::precisionAtRecallLabel ||
      metric == metric_name::recallAtPrecisionLabel) {
    size_t semicolon = autotuneMetric.find(':', 18);
    label = autotuneMetric.substr(semicolon + 1);
  } else {
    return label;
  }

  if (label.empty()) {
    throw std::runtime_error("Empty metric label : " + autotuneMetric);
  }
  return label;
}

double Args::getAutotuneMetricValue() const {
  metric_name metric = getAutotuneMetric();
  double value = 0.0;
  if (metric == metric_name::precisionAtRecallLabel ||
      metric == metric_name::precisionAtRecall ||
      metric == metric_name::recallAtPrecisionLabel ||
      metric == metric_name::recallAtPrecision) {
    size_t firstSemicolon = 18;
    size_t secondSemicolon = autotuneMetric.find(':', firstSemicolon);
    const std::string valueStr =
        autotuneMetric.substr(firstSemicolon, secondSemicolon - firstSemicolon);
    value = std::stof(valueStr) / 100.0;
  }
  return value;
}

int64_t Args::getAutotuneModelSize() const {
  std::string modelSize = autotuneModelSize;
  if (modelSize.empty()) {
    return Args::kUnlimitedModelSize;
  }
  std::unordered_map<char, int> units = {
      {'k', 1000},
      {'K', 1000},
      {'m', 1000000},
      {'M', 1000000},
      {'g', 1000000000},
      {'G', 1000000000},
  };
  uint64_t multiplier = 1;
  char lastCharacter = modelSize.back();
  if (units.count(lastCharacter)) {
    multiplier = units[lastCharacter];
    modelSize = modelSize.substr(0, modelSize.size() - 1);
  }
  uint64_t size = 0;
  size_t nonNumericCharacter = 0;
  bool parseError = false;
  try {
    size = std::stol(modelSize, &nonNumericCharacter);
  } catch (std::invalid_argument&) {
    parseError = true;
  }
  if (!parseError && nonNumericCharacter != modelSize.size()) {
    parseError = true;
  }
  if (parseError) {
    throw std::invalid_argument(
        "Unable to parse model size " + autotuneModelSize);
  }

  return size * multiplier;
}

} // namespace fasttext
