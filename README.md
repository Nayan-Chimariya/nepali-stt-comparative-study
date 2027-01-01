# Automatic Speech Recognition for Nepali

A comparative study of speech-to-text models for Nepali. Some learn from scratch, others start from a pretrained model and are fine-tuned. The main question is **how much pretraining is worth** when there are only about 100 hours of Nepali speech to learn from.

The project has two pipelines. Each prepares its own data and trains its own models:

| Pipeline | Code                           | Models                                                                           |
| -------- | ------------------------------ | -------------------------------------------------------------------------------- |
| Nayan    | `src/`, `notebooks/`, `colab/` | CNN + BiGRU and Conformer from scratch, wav2vec 2.0, Whisper with LoRA and QLoRA |
| Bikin    | `notebook_bikin/`              | Conformer from scratch, Whisper-small with full fine-tuning                      |

## Data

All datasets are public.

| Dataset        | What it is                                               | Used for                                            | Clips                 | Licence      | Downloaded from                                                                                                                                           |
| -------------- | -------------------------------------------------------- | --------------------------------------------------- | --------------------- | ------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **SLR54**      | Short phrases recorded by many volunteers (Google, 2018) | Training, validation, test                          | 136,083               | CC BY-SA 4.0 | [iamTangsang/OpenSLR54-Nepali-ASR](https://huggingface.co/datasets/iamTangsang/OpenSLR54-Nepali-ASR), a copy of [openslr.org/54](https://openslr.org/54/) |
| **Open Bible** | Bible verses read by 3 narrators                         | Training only, Bikin's pipeline only                | 9,077 (30 h selected) | CC BY-SA 4.0 | [multilingual-tts/open-bible](https://huggingface.co/datasets/multilingual-tts/open-bible), Nepali                                                        |
| **FLEURS**     | Full sentences read aloud (Google, 2022)                 | Choosing settings (dev) and testing, never training | 305 dev, 726 test     | CC BY 4.0    | [google/fleurs](https://huggingface.co/datasets/google/fleurs), `ne_np`                                                                                   |

The splits supplied with SLR54 share speakers and sentences between training and test, which makes scores look better than they are. Both pipelines therefore make their own splits, where training shares no speaker and no sentence with the SLR54 validation and test sets.

|                  | Nayan           | Bikin                                  |
| ---------------- | --------------- | -------------------------------------- |
| Training         | 85.0 h of SLR54 | 80.8 h of SLR54 + 26.9 h of Open Bible |
| SLR54 validation | 3,889 clips     | 6,308 clips                            |
| SLR54 test       | 3,891 clips     | 6,608 clips                            |

**Preparation:** punctuation and Latin letters are removed from the text, digits are written as 0-9, and silence at both ends of each clip is cut to 0.2 seconds.

**Pretrained models:** [hindi_base_wav2vec2](https://huggingface.co/Harveenchadha/hindi_base_wav2vec2), [whisper-small](https://huggingface.co/openai/whisper-small) and [whisper-medium](https://huggingface.co/openai/whisper-medium).

Citations and related papers are in [DATA_AND_REFERENCES.md](DATA_AND_REFERENCES.md).

## What has been done

- [x] Explored the data and found the overlap in the supplied splits
- [x] Cleaned the text, trimmed silence and made new splits
- [x] Trained three models from scratch: one CNN + BiGRU and two Conformers
- [x] Fine-tuned wav2vec 2.0 and Whisper, and compared full fine-tuning with LoRA and QLoRA
- [x] Added a 3-gram language model to the wav2vec 2.0 and Nayan's scratch models
- [x] Scored all models on the same test clips
- [x] Built a Streamlit app to try the models

### Results

**WER** (word error rate) is the share of words a model gets wrong, in %. Lower is better. No language model is used here.

| Model                                       | Training audio | SLR54    | FLEURS   |
| ------------------------------------------- | -------------- | -------- | -------- |
| **Whisper-small, full fine-tuning** (Bikin) | 108 h          | **16.8** | **30.1** |
| wav2vec 2.0, full fine-tuning (Nayan)       | 85 h           | 19.1     | 38.9     |
| Conformer from scratch (Nayan)              | 85 h           | 22.3     | 50.2     |
| wav2vec 2.0, full fine-tuning (Nayan)       | 15 h           | 26.6     | 40.0     |
| Conformer from scratch (Bikin)              | 108 h          | 28.0     | 50.3     |
| Whisper-medium + QLoRA (Nayan)              | 15 h           | 29.7     | 41.2     |
| Whisper-medium + LoRA (Nayan)               | 15 h           | 30.4     | 42.1     |
| wav2vec 2.0 + LoRA (Nayan)                  | 15 h           | 35.3     | 46.4     |
| Whisper-small + LoRA (Nayan)                | 15 h           | 40.2     | 51.4     |
| CNN + BiGRU from scratch (Nayan)            | 85 h           | 47.6     | 84.4     |
| Whisper-medium, before fine-tuning          | none           | 114.3    | 111.2    |
| Whisper-small, before fine-tuning           | none           | 172.6    | 130.1    |

- **SLR54** is the 3,304 clips that are in both pipelines' test sets. **FLEURS** is the 533 test clips without digits or Latin letters.
- WER passes 100% when a model writes many extra words.
- The amount of training audio differs, so compare models with the same hours to judge the method alone.

**Main findings**

- The best fine-tuned models beat every model trained from scratch, most clearly on FLEURS, which is unlike most of the training data.
- On the same 15 hours, full fine-tuning of wav2vec 2.0 beats LoRA.
- Every trained model does much worse on FLEURS than on SLR54, so a good SLR54 score alone says little about other speech.

More scores: [results.csv](reports/results.csv), [results_lm.csv](reports/results_lm.csv) (language model) and the [figures](reports/figures).

## Setup

You need Python 3.11 or newer, [uv](https://docs.astral.sh/uv/), and free disk space for the data: about 25 GB for Bikin's pipeline, plus about 12 GB more for Nayan's. The project was developed on an Apple Silicon Mac. Some scripts in `src/` run only on a Mac's GPU.

### 1. Install

The repository is private, so your GitHub account needs access to it.

```bash
git clone https://github.com/Nayan-Chimariya/nepali-stt-comparative-study.git
cd nepali-stt-comparative-study
uv sync
```

The training notebooks also draw the models, which needs Graphviz:

```bash
brew install graphviz
```

### 2. Download the data

The data is not in git. Run these from the project folder.

SLR54 (6 GB):

```bash
uv run hf download iamTangsang/OpenSLR54-Nepali-ASR --repo-type dataset --include "data/*.parquet" --local-dir data/download/slr54
mkdir -p data/raw/slr54 && mv data/download/slr54/data/*.parquet data/raw/slr54/
```

FLEURS, test and dev (0.6 GB):

```bash
uv run hf download google/fleurs data/ne_np/test.tsv data/ne_np/audio/test.tar.gz data/ne_np/dev.tsv data/ne_np/audio/dev.tar.gz --repo-type dataset --local-dir data/download/fleurs
mkdir -p data/raw/fleurs data/raw/fleurs_dev
mv data/download/fleurs/data/ne_np/test.tsv data/download/fleurs/data/ne_np/audio/test.tar.gz data/raw/fleurs/
mv data/download/fleurs/data/ne_np/dev.tsv data/download/fleurs/data/ne_np/audio/dev.tar.gz data/raw/fleurs_dev/
```

Open Bible (1.6 GB), only for Bikin's pipeline. The first command picks the same 30 hours we used, the second downloads them. If the download stops, run the second command again:

```bash
uv run python notebook_bikin/download_open_bible.py select
uv run python notebook_bikin/download_open_bible.py
```

### 3. Get the trained models

Trained weights are not in git either. Ask the authors for `models/nayan/` and `models/bikin/`, or train the models as described below.

## Usage

### Try the models

With the data prepared and the weights in `models/`:

```bash
uv run python src/compare_sections.py
```

```bash
uv run streamlit run streamlit/app.py
```

The first command writes the scores for the app's comparison page, and is needed only once. The app transcribes an uploaded file, a microphone recording or a test clip. Some models download their pretrained base the first time (up to 3 GB).

### Train the models

Training takes hours, so run one at a time. Interrupted training continues from the last saved state.

**Bikin's pipeline:** start Jupyter with `uv run jupyter lab`, then run the notebooks in `notebook_bikin/` in this order:

1. `data_processing.ipynb`: collects all datasets into one table
2. `eda.ipynb`: explores the data
3. `preprocessing.ipynb`: cleans, trims and splits
4. `scratch_conformer.ipynb`: trains the Conformer
5. `finetune_whisper.ipynb`: fine-tunes Whisper-small

**Nayan's pipeline:**

1. Run `notebooks/01_eda.ipynb` and `notebooks/02_preprocess.ipynb`.
2. Prepare the FLEURS dev set: `uv run python src/fleurs_dev.py`
3. Train with `src/train.py` or `src/whisper_lora.py`. The `src/queue_*.sh` scripts hold the exact settings of the runs. Each run is saved in `models/<name>/`; the app looks in `models/nayan/<name>/`, so move it there to use it in the app.
4. Run `notebooks/03_results.ipynb` for the tables and figures.

Whisper-medium can also be trained on Google Colab with `colab/whisper_medium_colab.ipynb`.

## Folders

| Folder             | Contents                                                                                            |
| ------------------ | --------------------------------------------------------------------------------------------------- |
| `notebook_bikin/`  | Bikin's pipeline, from raw data to trained models                                                   |
| `notebooks/`       | Nayan's data exploration, preprocessing and results                                                 |
| `src/`             | Nayan's models, training and scoring, the Open Bible download, and the comparison of both pipelines |
| `colab/`           | Whisper-medium training on Google Colab                                                             |
| `streamlit/`       | The app                                                                                             |
| `reports/`         | Scores, predictions and figures                                                                     |
| `data/`, `models/` | Datasets and trained weights, not in git                                                            |
