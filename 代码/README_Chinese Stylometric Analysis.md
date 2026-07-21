 **StyloAI 中文多分类文本风格分析复现实验项目**：

* `styloai_zh_multiclass_repro.py`：词汇丰富度特征（UniqueWordCount、TTR、Hapax、StopWord等）
* `styloai_zh_multiclass_sentiment_repro.py`：情感风格特征（Emotion、Polarity、Subjectivity、VaderCompound）
* `styloai_zh_multiclass_readability_named_repro.py`：可读性与人称实体特征（Flesch、FirstPerson、Named Entity等）
* `styloai_zh_multiclass_discourse_pos_repro.py`：篇章结构和词性分布特征（连接词、POS比例、重复词等）
* `styloai_zh_multiclass_sentence_punct_repro.py`：句式与标点特征（平均句长、问号、感叹号等）
* `styloai_zh_unified_multiclass_20000_pipeline.py`：统一实验流水线，负责20k采样、特征融合、多分类RandomForest评估以及宏观指标分析


```markdown
# StyloAI-ZH: Chinese Stylometric Analysis for AI-Generated Text Detection

<p align="center">

A Chinese adaptation and reproduction framework of  
**"StyloAI: Distinguishing AI-Generated Content with Stylometric Analysis"**

for multi-class AI-generated text detection.

</p>


## 📌 Overview

This repository provides a complete Chinese stylometric analysis pipeline for distinguishing different categories of generated and human-written texts.

Inspired by **StyloAI**, this project adapts classical English stylometric features into Chinese scenarios by introducing:

- Chinese word segmentation
- Chinese POS tagging
- Chinese sentiment lexicons
- Chinese discourse pattern analysis
- Chinese readability estimation
- Literary expression analysis


The framework extracts multiple levels of writing style features and evaluates their effectiveness through multi-class classification.


## ✨ Features

The pipeline contains six major feature groups:

| Category | Description |
|----------|-------------|
| Lexical Features | Vocabulary richness and lexical diversity |
| Sentiment Features | Emotional tendency and subjective expression |
| Readability & Entity Features | Complexity, first-person usage, named entities |
| Discourse & POS Features | Logical structure and grammatical distribution |
| Sentence & Punctuation Features | Sentence length and punctuation style |
| Deep Expression Features | Literary expression and writing techniques |


---

# 📂 Project Structure


```

.
├── styloai_zh_multiclass_repro.py
├── styloai_zh_multiclass_sentiment_repro.py
├── styloai_zh_multiclass_readability_named_repro.py
├── styloai_zh_multiclass_discourse_pos_repro.py
├── styloai_zh_multiclass_sentence_punct_repro.py
│
├── styloai_zh_unified_multiclass_20000_pipeline.py
│

```


---

# 🔬 Methodology


## 1. Dataset Processing

The unified pipeline:

1. Loads original train/validation/test datasets
2. Merges all samples
3. Randomly samples:

```

5000 samples × 4 labels = 20000 texts

```

4. Splits into:

```

train / validation / test

```

5. Performs feature extraction


The sampling and experiment workflow are implemented in:

```

styloai_zh_unified_multiclass_20000_pipeline.py

```

:contentReference[oaicite:6]{index=6}


---

# 🧩 Feature Extraction


## 1. Lexical Features

File:

```

styloai_zh_multiclass_repro.py

```


Extracted features:

- UniqueWordCount
- Type Token Ratio (TTR)
- Hapax Legomenon Rate
- StopWord Count


Example:

| Feature | Meaning |
|-|-|
| TTR | Vocabulary diversity |
| Hapax Rate | Rare word usage |
| StopWord Count | Function word preference |


:contentReference[oaicite:7]{index=7}


---

## 2. Sentiment Features


File:

```

styloai_zh_multiclass_sentiment_repro.py

```


Features:

- EmotionWordCount
- Polarity
- Subjectivity
- VaderCompound


Chinese sentiment analysis is implemented using:

```

cnsenti

```


:contentReference[oaicite:8]{index=8}


---

## 3. Readability & Named Entity Features


File:

```

styloai_zh_multiclass_readability_named_repro.py

```


Features:

- Chinese Flesch readability proxy
- First-person usage
- Direct addressing
- Person entities


The readability score is adapted for Chinese by using:

- sentence complexity
- token length
- word statistics


:contentReference[oaicite:9]{index=9}


---

## 4. Discourse and POS Features


File:

```

styloai_zh_multiclass_discourse_pos_repro.py

```


Features include:

### Lexical repetition

- repeated_word_ratio


### Logical organization

- connective_ratio
- transition_sentence_ratio
- conclusion_sentence_ratio


### POS distribution

- noun_ratio
- verb_ratio
- adjective_ratio
- adverb_ratio
- function_word_ratio


:contentReference[oaicite:10]{index=10}


---

## 5. Sentence and Punctuation Features


File:

```

styloai_zh_multiclass_sentence_punct_repro.py

````


Features:

- Average sentence length
- Punctuation frequency
- Question count
- Exclamation count


:contentReference[oaicite:11]{index=11}


---

# ⚙️ Installation


## Requirements

Python >= 3.10


Install dependencies:


```bash
pip install pandas
pip install scikit-learn
pip install jieba
pip install cnsenti
````

---

# 🚀 Usage

## Step 1: Feature Extraction

Example:

```bash
python styloai_zh_multiclass_repro.py \
--dataset-dir ./data \
--output-dir ./outputs/lexical
```

Other feature extractors:

```bash
python styloai_zh_multiclass_sentiment_repro.py

python styloai_zh_multiclass_readability_named_repro.py

python styloai_zh_multiclass_discourse_pos_repro.py

python styloai_zh_multiclass_sentence_punct_repro.py
```

---

## Step 2: Run Unified Pipeline

The complete experiment:

```bash
python styloai_zh_unified_multiclass_20000_pipeline.py
```

The pipeline automatically:

* samples 20k balanced texts
* extracts all features
* merges feature tables
* trains classifiers
* evaluates classification performance



---

# 📊 Classification

Classifier:

```
Random Forest
```

Evaluation metrics:

* Accuracy
* Precision
* Recall
* F1-score

The framework supports:

## Single Feature Evaluation

Example:

```
TTR
Polarity
Sentence Length
Connective Ratio
```

## Feature Group Evaluation

Eight macro feature groups:

1. Vocabulary & POS
2. Sentiment
3. Literary expression
4. Description style
5. Sentence structure
6. Discourse organization
7. Human interaction features
8. Readability complexity

---

# 🔄 Reproducibility

All feature extraction scripts support:

* checkpoint saving
* resumable execution
* CSV incremental writing
* multiprocessing acceleration

Progress files record:

```json
{
 "processed_rows": 10000,
 "completed": false
}
```

This allows experiments to resume after interruption.



---

# 📝 Citation

If this repository helps your research, please cite:

```
@article{styloai,
 title={StyloAI: Distinguishing AI-Generated Content with Stylometric Analysis}
}
```

---

# 📌 Notes

## Chinese Adaptation Differences

Compared with original StyloAI:

| Original                  | Chinese Version           |
| ------------------------- | ------------------------- |
| English tokenizer         | Jieba segmentation        |
| VADER sentiment           | cnsenti sentiment         |
| English POS               | Chinese jieba POS         |
| English readability       | Chinese readability proxy |
| English discourse markers | Chinese discourse lexicon |

---

# 📧 Contact

For questions and collaboration:

Please open an issue or contact the authors.

```

