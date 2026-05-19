/**
 * Copyright (c) 2016-present, Facebook, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree. An additional grant
 * of patent rights can be found in the PATENTS file in the same directory.
 */

#include "doc_generator.h"

#include <fstream>
#include <iostream>
#include <sstream>
#include <unordered_map>
#include <vector>

namespace fasttext {

DocGenerator::DocGenerator(const Args& args) : args_(args) {}

void DocGenerator::generateDocs(DocType type, std::ostream& out) {
  switch (type) {
    case DocType::Options:
      generateOptionsDocs(out);
      break;
    case DocType::Autotune:
      generateAutotuneDocs(out);
      break;
  }
}

std::string DocGenerator::getDocFilename(DocType type) const {
  switch (type) {
    case DocType::Options:
      return "options.md";
    case DocType::Autotune:
      return "autotune.md";
  }
  return "";
}

void DocGenerator::generateAllDocs(const std::string& outputDir) {
  std::vector<DocType> allTypes = {DocType::Options, DocType::Autotune};
  for (auto type : allTypes) {
    std::string filepath = outputDir + "/" + getDocFilename(type);
    std::ofstream out(filepath);
    if (!out.is_open()) {
      std::cerr << "Error: cannot open file " << filepath << " for writing" << std::endl;
      continue;
    }
    generateDocs(type, out);
    out.close();
    std::cout << "Generated " << filepath << std::endl;
  }
}

std::string DocGenerator::getAutotuneValidationExample() const {
  for (const auto& arg : args_.getArgsRegistry()) {
    if (arg.name == "autotune-validation") {
      return arg.examples;
    }
  }
  return "cooking.valid";
}

std::string DocGenerator::getAutotuneDurationDefault() const {
  for (const auto& arg : args_.getArgsRegistry()) {
    if (arg.name == "autotune-duration") {
      return arg.defaultValue;
    }
  }
  return "300";
}

std::string DocGenerator::getAutotuneDurationExample() const {
  for (const auto& arg : args_.getArgsRegistry()) {
    if (arg.name == "autotune-duration") {
      return arg.examples;
    }
  }
  return "600";
}

std::string DocGenerator::getAutotuneMetricPythonName() const {
  for (const auto& arg : args_.getArgsRegistry()) {
    if (arg.name == "autotune-metric") {
      return arg.pythonName;
    }
  }
  return "autotuneMetric";
}

std::string DocGenerator::getAutotunePredictionsPythonName() const {
  for (const auto& arg : args_.getArgsRegistry()) {
    if (arg.name == "autotune-predictions") {
      return arg.pythonName;
    }
  }
  return "autotunePredictions";
}

std::string DocGenerator::getAutotuneModelsizePythonName() const {
  for (const auto& arg : args_.getArgsRegistry()) {
    if (arg.name == "autotune-modelsize") {
      return arg.pythonName;
    }
  }
  return "autotuneModelSize";
}

std::string DocGenerator::getAutotuneValidationPythonName() const {
  for (const auto& arg : args_.getArgsRegistry()) {
    if (arg.name == "autotune-validation") {
      return arg.pythonName;
    }
  }
  return "autotuneValidationFile";
}

std::string DocGenerator::getAutotuneDurationPythonName() const {
  for (const auto& arg : args_.getArgsRegistry()) {
    if (arg.name == "autotune-duration") {
      return arg.pythonName;
    }
  }
  return "autotuneDuration";
}

void DocGenerator::generateOptionsDocs(std::ostream& out) {
  out << "---\nid: options\ntitle: List of options\n---\n\n";
  out << "Invoke a command without arguments to list available arguments and their default values:\n\n";
  out << "```bash\n$ ./fasttext supervised\n";
  out << "Empty input or output path.\n\n";

  std::vector<ArgCategory> categories = {
    ArgCategory::Basic,
    ArgCategory::Dictionary,
    ArgCategory::Training,
    ArgCategory::Quantization
  };

  Args supervisedArgs;
  supervisedArgs.model = model_name::sup;
  supervisedArgs.loss = loss_name::softmax;
  supervisedArgs.minCount = 1;
  supervisedArgs.minn = 0;
  supervisedArgs.maxn = 0;
  supervisedArgs.lr = 0.1;

  std::unordered_map<std::string, const ArgMetadata*> supervisedArgMap;
  for (const auto& arg : supervisedArgs.getArgsRegistry()) {
    supervisedArgMap[arg.name] = &arg;
  }

  for (const auto& cat : categories) {
    std::vector<const ArgMetadata*> categoryArgs;
    for (const auto& arg : args_.getArgsRegistry()) {
      if (arg.category == cat) {
        categoryArgs.push_back(&arg);
      }
    }

    size_t maxNameLen = 0;
    for (const auto* arg : categoryArgs) {
      maxNameLen = std::max(maxNameLen, arg->name.length());
    }

    out << args_.getCategoryHeader(cat) << "\n";
    for (const auto* arg : categoryArgs) {
      std::string argLine = "  -" + arg->name;
      size_t padding = maxNameLen + 2 - (argLine.length() - 2);
      argLine += std::string(padding, ' ');
      out << argLine << " " << arg->description;
      if (!arg->options.empty()) {
        out << " " << arg->options;
      }
      if (!arg->isBoolean && !arg->defaultValue.empty()) {
        auto it = supervisedArgMap.find(arg->name);
        if (it != supervisedArgMap.end()) {
          out << " [" << it->second->valueToString() << "]";
        } else {
          out << " [" << arg->valueToString() << "]";
        }
      } else if (arg->isBoolean) {
        out << " [" << arg->valueToString() << "]";
      }
      out << "\n";
    }
    out << "\n";
  }

  out << "```\n\n";
  out << "Defaults may vary by mode. (Word-representation modes `skipgram` and `cbow` use a default `-minCount` of 5.)\n\n";
  out << "Hyperparameter optimization (autotune) is activated when you provide a validation file with `-autotune-validation` argument.\n";
  out << "```text\n";
  out << args_.getCategoryHeader(ArgCategory::Autotune) << "\n";
  {
    std::vector<const ArgMetadata*> categoryArgs;
    for (const auto& arg : args_.getArgsRegistry()) {
      if (arg.category == ArgCategory::Autotune) {
        categoryArgs.push_back(&arg);
      }
    }

    size_t maxNameLen = 0;
    for (const auto* arg : categoryArgs) {
      maxNameLen = std::max(maxNameLen, arg->name.length());
    }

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
  out << "```\n\n";

  out << "## Commands\n\n";
  out << "fastText supports the following commands, grouped by category:\n\n";

  std::vector<CommandType> typeOrder = {
    CommandType::Training,
    CommandType::Inference,
    CommandType::Utility
  };

  for (const auto& type : typeOrder) {
    out << "### " << args_.commandTypeToString(type) << "\n\n";
    for (const auto& cmd : args_.getCommands()) {
      if (cmd.type == type) {
        out << "#### `" << cmd.name << "`\n\n";
        out << cmd.description << "\n\n";

        if (!cmd.params.empty() || cmd.usesArgsParser) {
          out << "**Usage:**\n\n";
          out << "```bash\n";
          out << "fasttext " << cmd.name;
          for (const auto& param : cmd.params) {
            if (param.isOptional) {
              out << " [" << param.name << "]";
            } else {
              out << " <" << param.name << ">";
            }
          }
          if (cmd.usesArgsParser) {
            out << " [options]";
          }
          out << "\n```\n\n";
        }

        if (!cmd.params.empty()) {
          out << "**Arguments:**\n\n";
          out << "| Argument | Description | Default |\n";
          out << "|----------|-------------|---------|\n";
          for (const auto& param : cmd.params) {
            out << "| `" << param.name << "` | " << param.description << " | ";
            if (param.isOptional) {
              out << param.defaultValue;
            } else {
              out << "required";
            }
            out << " |\n";
          }
          out << "\n";
        }

        if (cmd.usesArgsParser) {
          out << "**Options:**\n\n";
          for (const auto& cat : cmd.argCategories) {
            out << "- **" << args_.categoryToString(cat) << "**: ";
            bool first = true;
            for (const auto& arg : args_.getArgsRegistry()) {
              if (arg.category == cat) {
                if (!first) out << ", ";
                out << "`-" << arg.name << "`";
                first = false;
              }
            }
            out << "\n";
          }
          out << "\n";
        }

        if (!cmd.docAnchor.empty()) {
          out << "See also: [" << cmd.docAnchor << "](/docs/en/" << cmd.docAnchor << ".html)\n\n";
        }
      }
    }
  }
}

void DocGenerator::generateAutotuneDocs(std::ostream& out) {
  out << "---\n"
      << "id: autotune\n"
      << "title: Automatic hyperparameter optimization\n"
      << "---\n\n";

  out << "As we saw in [the tutorial](/docs/en/supervised-tutorial.html#more-epochs-and-larger-learning-rate), finding the best hyperparameters is crucial for building efficient models. However, searching the best hyperparameters manually is difficult. Parameters are dependent and the effect of each parameter vary from one dataset to another.\n\n"
      << "FastText's autotune feature allows you to find automatically the best hyperparameters for your dataset.\n\n"
      << "# How to use it\n\n"
      << "In order to activate hyperparameter optimization, we must provide a validation file with the `-autotune-validation` argument.\n\n";

  const ArgMetadata* validationArg = nullptr;
  const ArgMetadata* durationArg = nullptr;
  const ArgMetadata* metricArg = nullptr;
  const ArgMetadata* predictionsArg = nullptr;
  const ArgMetadata* modelsizeArg = nullptr;

  for (const auto& arg : args_.getArgsRegistry()) {
    if (arg.name == "autotune-validation") validationArg = &arg;
    else if (arg.name == "autotune-duration") durationArg = &arg;
    else if (arg.name == "autotune-metric") metricArg = &arg;
    else if (arg.name == "autotune-predictions") predictionsArg = &arg;
    else if (arg.name == "autotune-modelsize") modelsizeArg = &arg;
  }

  if (validationArg) {
    out << "For example, using the same data as our [tutorial example](/docs/en/supervised-tutorial.html#our-first-classifier), the autotune can be used in the following way:\n\n"
        << "<!--DOCUSAURUS_CODE_TABS-->\n"
        << "<!--Command line-->\n"
        << "```sh\n"
        << ">> ./fasttext supervised -input cooking.train -output model_cooking -autotune-validation " << validationArg->examples << "\n"
        << "```\n"
        << "<!--Python-->\n"
        << "```py\n"
        << ">>> import fasttext\n"
        << ">>> model = fasttext.train_supervised(input='cooking.train', " << validationArg->pythonName << "='" << validationArg->examples << "')\n"
        << "```\n"
        << "<!--END_DOCUSAURUS_CODE_TABS-->\n\n"
        << "Then, fastText will search the hyperparameters that gives the best f1-score on `" << validationArg->examples << "` file:\n"
        << "```sh\n"
        << "Progress: 100.0% Trials:   27 Best score:  0.406763 ETA:   0h 0m 0s\n"
        << "```\n\n"
        << "Now we can test the obtained model with:\n"
        << "<!--DOCUSAURUS_CODE_TABS-->\n"
        << "<!--Command line-->\n"
        << "```sh\n"
        << ">> ./fasttext test model_cooking.bin cooking.valid\n"
        << "N       3000\n"
        << "P@1     0.666\n"
        << "R@1     0.288\n"
        << "```\n"
        << "<!--Python-->\n"
        << "```py\n"
        << ">>> model.test(\"cooking.valid\")\n"
        << "(3000L, 0.666, 0.288)\n"
        << "```\n"
        << "<!--END_DOCUSAURUS_CODE_TABS-->\n\n";
  }

  if (durationArg) {
    out << "By default, the search will take " << durationArg->defaultValue << " seconds (" << (std::stoi(durationArg->defaultValue) / 60) << " minutes). You can set the timeout in seconds with the `-autotune-duration` argument. For example, if you want to set the limit to " << (std::stoi(durationArg->examples) / 60) << " minutes:\n\n"
        << "<!--DOCUSAURUS_CODE_TABS-->\n"
        << "<!--Command line-->\n"
        << "```sh\n"
        << ">> ./fasttext supervised -input cooking.train -output model_cooking -autotune-validation cooking.valid -autotune-duration " << durationArg->examples << "\n"
        << "```\n"
        << "<!--Python-->\n"
        << "```py\n"
        << ">>> import fasttext\n"
        << ">>> model = fasttext.train_supervised(input='cooking.train', autotuneValidationFile='cooking.valid', " << durationArg->pythonName << "=" << durationArg->examples << ")\n"
        << "```\n"
        << "<!--END_DOCUSAURUS_CODE_TABS-->\n\n";
  }

  out << "While autotuning, fastText displays the best f1-score found so far. If we decide to stop the tuning before the time limit, we can send one `SIGINT` signal (via `CTLR-C` for example). FastText will then finish the current training, and retrain with the best parameters found so far.\n\n"
      << "# Constrain model size\n\n"
      << "As you may know, fastText can compress the model with [quantization](/docs/en/cheatsheet.html#quantization). However, this compression task comes with its own [hyperparameters](/docs/en/options.html) (`-cutoff`, `-retrain`, `-qnorm`, `-qout`, `-dsub`) that have a consequence on the accuracy and the size of the final model.\n\n"
      << "Fortunately, autotune can also find the hyperparameters for this compression task while targeting the desired model size. To this end, we can set the `-autotune-modelsize` argument:\n\n";

  if (modelsizeArg) {
    std::string exampleSize = "2M";
    size_t pos = modelsizeArg->examples.find("2M");
    if (pos != std::string::npos) {
      exampleSize = "2M";
    }

    out << "<!--DOCUSAURUS_CODE_TABS-->\n"
        << "<!--Command line-->\n"
        << "```sh\n"
        << ">> ./fasttext supervised -input cooking.train -output model_cooking -autotune-validation cooking.valid -autotune-modelsize " << exampleSize << "\n"
        << "```\n"
        << "This will produce a `.ftz` file with the best accuracy having the desired size:\n"
        << "```sh\n"
        << ">> ls -la model_cooking.ftz\n"
        << "-rw-r--r--. 1 celebio users 1990862 Aug 25 05:39 model_cooking.ftz\n"
        << ">> ./fasttext test model_cooking.ftz cooking.valid\n"
        << "N       3000\n"
        << "P@1     0.57\n"
        << "R@1     0.246\n"
        << "```\n"
        << "<!--Python-->\n"
        << "```py\n"
        << ">>> import fasttext\n"
        << ">>> model = fasttext.train_supervised(input='cooking.train', autotuneValidationFile='cooking.valid', " << modelsizeArg->pythonName << "=\"" << exampleSize << "\")\n"
        << "```\n"
        << "If you save the model, you will obtain a model file with the desired size:\n"
        << "```py\n"
        << ">>> model.save_model(\"model_cooking.ftz\")\n"
        << ">>> import os\n"
        << ">>> os.stat(\"model_cooking.ftz\").st_size\n"
        << "1990862\n"
        << ">>> model.test(\"cooking.valid\")\n"
        << "(3000L, 0.57, 0.246)\n"
        << "```\n"
        << "<!--END_DOCUSAURUS_CODE_TABS-->\n\n";
  }

  out << "# How to set the optimization metric?\n\n"
      << "<!--DOCUSAURUS_CODE_TABS-->\n"
      << "<!--Command line-->\n"
      << "<br />\n";

  if (metricArg) {
    out << "By default, autotune will test the validation file you provide, exactly the same way as `./fasttext test model_cooking.bin cooking.valid` and try to optimize to get the highest [f1-score](https://en.wikipedia.org/wiki/F1_score).\n\n"
        << "But, if we want to optimize the score of a specific label, say `__label__baking`, we can set the `-autotune-metric` argument:\n\n"
        << "```sh\n"
        << ">> ./fasttext supervised -input cooking.train -output model_cooking -autotune-validation cooking.valid -autotune-metric f1:__label__baking\n"
        << "```\n\n"
        << "This is equivalent to manually optimize the f1-score we get when we test with `./fasttext test-label model_cooking.bin cooking.valid | grep __label__baking` in command line.\n\n";
  }

  if (predictionsArg) {
    out << "Sometimes, you may be interested in predicting more than one label. For example, if you were optimizing the hyperparameters manually to get the best score to predict two labels, you would test with `./fasttext test model_cooking.bin cooking.valid 2`. You can also tell autotune to optimize the parameters by testing two labels with the `-autotune-predictions` argument.\n";
  }

  out << "<!--Python-->\n"
      << "<br />\n";

  if (metricArg) {
    out << "By default, autotune will test the validation file you provide, exactly the same way as `model.test(\"cooking.valid\")` and try to optimize to get the highest [f1-score](https://en.wikipedia.org/wiki/F1_score).\n\n"
        << "But, if we want to optimize the score of a specific label, say `__label__baking`, we can set the `" << metricArg->pythonName << "` argument:\n\n"
        << "```py\n"
        << ">>> import fasttext\n"
        << ">>> model = fasttext.train_supervised(input='cooking.train', autotuneValidationFile='cooking.valid', " << metricArg->pythonName << "=\"f1:__label__baking\")\n"
        << "```\n\n"
        << "This is equivalent to manually optimize the f1-score we get when we test with `model.test_label('cooking.valid')['__label__baking']`.\n\n";
  }

  if (predictionsArg) {
    out << "Sometimes, you may be interested in predicting more than one label. For example, if you were optimizing the hyperparameters manually to get the best score to predict two labels, you would test with `model.test(\"cooking.valid\", k=2)`. You can also tell autotune to optimize the parameters by testing two labels with the `" << predictionsArg->pythonName << "` argument.\n";
  }

  out << "<!--END_DOCUSAURUS_CODE_TABS-->\n\n";

  if (metricArg) {
    out << "You can also force autotune to optimize for the best precision for a given recall, or the best recall for a given precision, for all labels, or for a specific label:\n\n"
        << "For example, in order to get the best precision at recall = `30%`:\n"
        << "```sh\n"
        << ">> ./fasttext supervised [...] -autotune-metric precisionAtRecall:30\n"
        << "```\n"
        << "And to get the best precision at recall = `30%` for the label `__label__baking`:\n"
        << "```sh\n"
        << ">> ./fasttext supervised [...] -autotune-metric precisionAtRecall:30:__label__baking\n"
        << "```\n\n"
        << "Similarly, you can use `recallAtPrecision`:\n"
        << "```sh\n"
        << ">> ./fasttext supervised [...] -autotune-metric recallAtPrecision:30\n"
        << ">> ./fasttext supervised [...] -autotune-metric recallAtPrecision:30:__label__baking\n"
        << "```\n\n";
  }

  out << "## Autotune Parameters Reference\n\n"
      << "| Parameter | CLI argument | Python API | Default | Description |\n"
      << "|-----------|--------------|------------|---------|-------------|\n";

  for (const auto& arg : args_.getArgsRegistry()) {
    if (arg.category == ArgCategory::Autotune) {
      out << "| " << arg.name << " | `-" << arg.name << "` | `" << arg.pythonName << "` | "
          << (arg.defaultValue.empty() ? "required" : arg.defaultValue) << " | "
          << arg.description;
      if (!arg.options.empty()) {
        out << " (" << arg.options << ")";
      }
      out << " |\n";
    }
  }
}

} // namespace fasttext
