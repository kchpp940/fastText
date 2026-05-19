---
id: options
title: List of options
---

Invoke a command without arguments to list available arguments and their default values:

```bash
$ ./fasttext supervised
Empty input or output path.

The following arguments are mandatory:
  -input    training file path
  -output   output file path
  -verbose  verbosity level [2]

The following arguments for the dictionary are optional:
  -minCount       minimal number of word occurences [1]
  -minCountLabel  minimal number of label occurences [0]
  -wordNgrams     max length of word ngram [1]
  -bucket         number of buckets [2000000]
  -minn           min length of char ngram [0]
  -maxn           max length of char ngram [0]
  -t              sampling threshold [0.0001]
  -label          labels prefix [__label__]

The following arguments for training are optional:
  -lr                 learning rate [0.1]
  -lrUpdateRate       change the rate of updates for the learning rate [100]
  -dim                size of word vectors [100]
  -ws                 size of the context window [5]
  -epoch              number of epochs [5]
  -neg                number of negatives sampled [5]
  -loss               loss function {ns, hs, softmax, one-vs-all} [softmax]
  -thread             number of threads (set to 1 to ensure reproducible results) [12]
  -pretrainedVectors  pretrained word vectors for supervised learning
  -saveOutput         whether output params should be saved [false]
  -seed               random generator seed [0]

The following arguments for quantization are optional:
  -cutoff   number of words and ngrams to retain [0]
  -retrain  whether embeddings are finetuned if a cutoff is applied [false]
  -qnorm    whether the norm is quantized separately [false]
  -qout     whether the classifier is quantized [false]
  -dsub     size of each sub-vector [2]

```

Defaults may vary by mode. (Word-representation modes `skipgram` and `cbow` use a default `-minCount` of 5.)

Hyperparameter optimization (autotune) is activated when you provide a validation file with `-autotune-validation` argument.
```text
The following arguments are for autotune:
  -autotune-validation   validation file to be used for evaluation
  -autotune-metric       metric objective {f1, f1:labelname, precisionAtRecall:XX, recallAtPrecision:XX} [f1]
  -autotune-predictions  number of predictions used for evaluation [1]
  -autotune-duration     maximum duration in seconds [300]
  -autotune-modelsize    constraint model file size (empty = do not quantize) (empty = do not quantize)
```

## Commands

fastText supports the following commands, grouped by category:

### Training

#### `supervised`

train a supervised classifier

**Usage:**

```bash
fasttext supervised [options]
```

**Options:**

- **Basic**: `-input`, `-output`, `-verbose`
- **Dictionary**: `-minCount`, `-minCountLabel`, `-wordNgrams`, `-bucket`, `-minn`, `-maxn`, `-t`, `-label`
- **Training**: `-lr`, `-lrUpdateRate`, `-dim`, `-ws`, `-epoch`, `-neg`, `-loss`, `-thread`, `-pretrainedVectors`, `-saveOutput`, `-seed`
- **Autotune**: `-autotune-validation`, `-autotune-metric`, `-autotune-predictions`, `-autotune-duration`, `-autotune-modelsize`
- **Quantization**: `-cutoff`, `-retrain`, `-qnorm`, `-qout`, `-dsub`

See also: [supervised-models](/docs/en/supervised-models.html)

#### `skipgram`

train a skipgram model

**Usage:**

```bash
fasttext skipgram [options]
```

**Options:**

- **Basic**: `-input`, `-output`, `-verbose`
- **Dictionary**: `-minCount`, `-minCountLabel`, `-wordNgrams`, `-bucket`, `-minn`, `-maxn`, `-t`, `-label`
- **Training**: `-lr`, `-lrUpdateRate`, `-dim`, `-ws`, `-epoch`, `-neg`, `-loss`, `-thread`, `-pretrainedVectors`, `-saveOutput`, `-seed`
- **Autotune**: `-autotune-validation`, `-autotune-metric`, `-autotune-predictions`, `-autotune-duration`, `-autotune-modelsize`
- **Quantization**: `-cutoff`, `-retrain`, `-qnorm`, `-qout`, `-dsub`

See also: [unsupervised-tutorials](/docs/en/unsupervised-tutorials.html)

#### `cbow`

train a cbow model

**Usage:**

```bash
fasttext cbow [options]
```

**Options:**

- **Basic**: `-input`, `-output`, `-verbose`
- **Dictionary**: `-minCount`, `-minCountLabel`, `-wordNgrams`, `-bucket`, `-minn`, `-maxn`, `-t`, `-label`
- **Training**: `-lr`, `-lrUpdateRate`, `-dim`, `-ws`, `-epoch`, `-neg`, `-loss`, `-thread`, `-pretrainedVectors`, `-saveOutput`, `-seed`
- **Autotune**: `-autotune-validation`, `-autotune-metric`, `-autotune-predictions`, `-autotune-duration`, `-autotune-modelsize`
- **Quantization**: `-cutoff`, `-retrain`, `-qnorm`, `-qout`, `-dsub`

See also: [unsupervised-tutorials](/docs/en/unsupervised-tutorials.html)

#### `quantize`

quantize a model to reduce the memory usage

**Usage:**

```bash
fasttext quantize [options]
```

**Options:**

- **Basic**: `-input`, `-output`, `-verbose`
- **Dictionary**: `-minCount`, `-minCountLabel`, `-wordNgrams`, `-bucket`, `-minn`, `-maxn`, `-t`, `-label`
- **Training**: `-lr`, `-lrUpdateRate`, `-dim`, `-ws`, `-epoch`, `-neg`, `-loss`, `-thread`, `-pretrainedVectors`, `-saveOutput`, `-seed`
- **Quantization**: `-cutoff`, `-retrain`, `-qnorm`, `-qout`, `-dsub`

See also: [cheatsheet#quantization](/docs/en/cheatsheet#quantization.html)

### Inference

#### `test`

evaluate a supervised classifier

**Usage:**

```bash
fasttext test <model> <test-data> [k] [th]
```

**Arguments:**

| Argument | Description | Default |
|----------|-------------|---------|
| `model` | model filename | required |
| `test-data` | test data filename (if -, read from stdin) | required |
| `k` | predict top k labels | 1 |
| `th` | probability threshold | 0.0 |

See also: [supervised-tutorial](/docs/en/supervised-tutorial.html)

#### `test-label`

print labels with precision and recall scores

**Usage:**

```bash
fasttext test-label <model> <test-data> [k] [th]
```

**Arguments:**

| Argument | Description | Default |
|----------|-------------|---------|
| `model` | model filename | required |
| `test-data` | test data filename | required |
| `k` | predict top k labels | 1 |
| `th` | probability threshold | 0.0 |

See also: [supervised-tutorial](/docs/en/supervised-tutorial.html)

#### `predict`

predict most likely labels

**Usage:**

```bash
fasttext predict <model> <test-data> [k] [th]
```

**Arguments:**

| Argument | Description | Default |
|----------|-------------|---------|
| `model` | model filename | required |
| `test-data` | test data filename (if -, read from stdin) | required |
| `k` | predict top k labels | 1 |
| `th` | probability threshold | 0.0 |

See also: [supervised-tutorial](/docs/en/supervised-tutorial.html)

#### `predict-prob`

predict most likely labels with probabilities

**Usage:**

```bash
fasttext predict-prob <model> <test-data> [k] [th]
```

**Arguments:**

| Argument | Description | Default |
|----------|-------------|---------|
| `model` | model filename | required |
| `test-data` | test data filename (if -, read from stdin) | required |
| `k` | predict top k labels | 1 |
| `th` | probability threshold | 0.0 |

See also: [supervised-tutorial](/docs/en/supervised-tutorial.html)

#### `print-word-vectors`

print word vectors given a trained model

**Usage:**

```bash
fasttext print-word-vectors <model>
```

**Arguments:**

| Argument | Description | Default |
|----------|-------------|---------|
| `model` | model filename | required |

See also: [english-vectors](/docs/en/english-vectors.html)

#### `print-sentence-vectors`

print sentence vectors given a trained model

**Usage:**

```bash
fasttext print-sentence-vectors <model>
```

**Arguments:**

| Argument | Description | Default |
|----------|-------------|---------|
| `model` | model filename | required |

See also: [english-vectors](/docs/en/english-vectors.html)

#### `print-ngrams`

print ngrams given a trained model and word

**Usage:**

```bash
fasttext print-ngrams <model> <word>
```

**Arguments:**

| Argument | Description | Default |
|----------|-------------|---------|
| `model` | model filename | required |
| `word` | word to print | required |

See also: [english-vectors](/docs/en/english-vectors.html)

#### `nn`

query for nearest neighbors

**Usage:**

```bash
fasttext nn <model> [k]
```

**Arguments:**

| Argument | Description | Default |
|----------|-------------|---------|
| `model` | model filename | required |
| `k` | predict top k labels | 10 |

See also: [english-vectors](/docs/en/english-vectors.html)

#### `analogies`

query for analogies

**Usage:**

```bash
fasttext analogies <model> [k]
```

**Arguments:**

| Argument | Description | Default |
|----------|-------------|---------|
| `model` | model filename | required |
| `k` | predict top k labels | 10 |

See also: [english-vectors](/docs/en/english-vectors.html)

### Utility

#### `dump`

dump arguments,dictionary,input/output vectors

**Usage:**

```bash
fasttext dump <model> <option>
```

**Arguments:**

| Argument | Description | Default |
|----------|-------------|---------|
| `model` | model filename | required |
| `option` | option from args,dict,input,output | required |

See also: [options](/docs/en/options.html)

#### `print-docs`

print options documentation in markdown

See also: [options](/docs/en/options.html)

#### `print-autotune-docs`

print autotune documentation in markdown

See also: [autotune](/docs/en/autotune.html)

