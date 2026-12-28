# Data Sources and Reference Papers

For the project *Automatic Speech Recognition for Nepali: A Comparative Study of From-Scratch and Fine-Tuned Models*.

Two error measures appear below. **WER** (word error rate) is the share of words a model gets wrong. **CER** (character error rate) is the same for characters. Lower is better for both.

## 1. Where our data comes from

We use two public datasets. One trains the models, and the other checks whether they work on speech unlike the training data.

| | SLR54 | FLEURS (Nepali) |
|---|---|---|
| **What it is** | Short Nepali phrases recorded by many volunteers | Full Nepali sentences read aloud |
| **Made by** | Google, released 2018 | Google, released 2022 |
| **Our use** | Training, validation and the main test | Testing only, never training |
| **Clips we use** | 136,083 | 726 test, 305 dev |
| **Audio after trimming silence** | 100.8 hours | 2.13 hours test, 0.84 hours dev |
| **Typical clip** | About 3 seconds, 2 to 3 words | About 10 seconds |
| **Licence** | CC BY-SA 4.0 | CC BY 4.0 |
| **Original page** | [openslr.org/54](https://openslr.org/54/) | [google/fleurs](https://huggingface.co/datasets/google/fleurs), `ne_np` |
| **Copy we downloaded** | [iamTangsang/OpenSLR54-Nepali-ASR](https://huggingface.co/datasets/iamTangsang/OpenSLR54-Nepali-ASR) | Same page |

We used the Hugging Face copy of SLR54 because the original site was unavailable when we started. The original lists about 157,000 recordings, so this copy is slightly smaller.

### Why we made our own splits

The downloaded copy comes already divided into training, validation and test sets, but those sets overlap:

- **Every test speaker** also appears in training.
- **64% of test clips** have a sentence that also appears in training.

A model can then score well by remembering voices and sentences. In our splits, training shares no speaker and no sentence with validation or test.

| Our split | Clips | Hours | Speakers | Purpose |
|---|---|---|---|---|
| Training | 114,823 | 85.0 | 482 | Teach the models |
| Validation | 3,889 | 2.8 | 15 | Choose settings during training |
| Test | 3,891 | 3.0 | 30 | Final scores |
| Set aside | 13,480 | 9.9 | | Would cause overlap; part is kept for an experiment that measures its effect |

### How we prepared it

1. **Text:** removed punctuation and Latin letters, used one consistent Unicode form, and wrote all digits as 0-9. Vowel signs and halant were kept.
2. **Audio:** cut silence from both ends of each clip, leaving 0.2 seconds.
3. **Digits:** SLR54 text has no digits but FLEURS does. We also report FLEURS scores without the clips that contain digits.

### Pretrained models

These are models we start from, not data we collected.

| Model | Trained by its authors on | Our use |
|---|---|---|
| [hindi_base_wav2vec2](https://huggingface.co/Harveenchadha/hindi_base_wav2vec2) (Vakyansh project, Apache 2.0) | Hindi speech | Fine-tuned on Nepali |
| [Whisper-small](https://huggingface.co/openai/whisper-small) and [Whisper-medium](https://huggingface.co/openai/whisper-medium) (OpenAI) | Many languages | Fine-tuning planned |

## 2. Papers on Nepali speech recognition

Results from different papers are **not directly comparable**, because their training data and test sets differ.

| Paper | What they did | Main result | Keep in mind |
|---|---|---|---|
| [Paudel and Sayami, 2026](https://arxiv.org/abs/2608.12327) | Compared six pretrained models under the same training setup | Best WER on SLR54: Whisper-Large-v3-Turbo 14.76%, IndicWav2Vec 14.89% | Both do much worse on FLEURS: 39.56% and 40.68% |
| [Chongbang et al., 2026](https://arxiv.org/abs/2602.21647) | Nepali speech to English text, using XLS-R for the speech part | 2.72% CER on SLR54 | Cites the SLR54 copy whose sets share speakers and sentences |
| [Rijal et al., 2024](https://arxiv.org/abs/2411.12587) | Fine-tuned several Whisper sizes on public and self-recorded data | FLEURS WER fell from 69.5% to 36.2% (small) and 54.4% to 23.8% (medium) | FLEURS data was also used in training |
| [Pandit et al., 2026](https://aclanthology.org/2026.chipsal-1.16/) | Whisper, with a learned filter for noisy training data | 4.89% WER | Tested on their own YouTube data |
| [Ghimire et al., 2023](https://aclanthology.org/2023.icon-1.9/) | Chose the most useful clips to label (active learning) | 6.77% CER | |
| [Ghimire et al., 2024](https://aclanthology.org/2024.icon-1.47/) | Fine-tuned Whisper cheaply with LoRA | 27.9% WER | |
| [Ghimire et al., 2025](https://aclanthology.org/2025.chipsal-1.6/) | Added Nepali character rules to the training objective | WER fell from 47.1% to 23.41% | |
| [Subedi, 2026](https://arxiv.org/abs/2609.01737) | Whisper with LoRA for spoken payment commands | WER fell from 129.95% to 42.58% | Only 403 recordings |
| [F. Paudel, 2026](https://arxiv.org/abs/2610.30860) | Podcasts mixing Nepali and English | New 15.45-hour benchmark | Different task from ours |

**What we took from them**

- **Good scores on SLR54 do not carry over to other speech.** This is why we test every model on FLEURS as well.
- **A model pretrained on Hindi can match a much larger one.** Paudel and Sayami found this, and it is why we fine-tune a Hindi model.
- **Overlapping splits can make results look better than they are.** This is why we built our own.

## 3. Papers behind our methods

| Paper | Idea | Where we use it |
|---|---|---|
| Graves et al., 2006, *Connectionist Temporal Classification* | Learn from audio and text without marking when each letter is spoken | v1, v2 and wav2vec 2.0 |
| [Amodei et al., 2015](https://arxiv.org/abs/1512.02595), Deep Speech 2 | Convolution and recurrent layers; start training on shorter clips | v1 design; short clips first in v2 |
| [Gulati et al., 2020](https://arxiv.org/abs/2005.08100), Conformer | Combine attention with convolution | v2 design |
| [Su et al., 2021](https://arxiv.org/abs/2104.09864), RoFormer | Encode position by rotating vectors | v2 attention layers |
| [Park et al., 2019](https://arxiv.org/abs/1904.08779), SpecAugment | Hide random parts of the sound picture during training | v2 |
| [Ko et al., 2015](https://doi.org/10.21437/Interspeech.2015-711), *Audio Augmentation for Speech Recognition* | Play clips slightly faster or slower | v2 and wav2vec 2.0 |
| [Baevski et al., 2020](https://arxiv.org/abs/2006.11477), wav2vec 2.0 | Learn from unlabelled speech, then fine-tune | Fine-tuned model |
| [Chadha et al., 2022](https://arxiv.org/abs/2203.16512), Vakyansh | Speech models for Indian languages | Source of our Hindi model |
| [Javed et al., 2021](https://arxiv.org/abs/2111.03945), IndicWav2Vec | Pretraining across Indian languages | Background for choosing a related language |
| [Hu et al., 2021](https://arxiv.org/abs/2106.09685), LoRA | Train small added layers and leave the model frozen | Full fine-tuning vs LoRA |
| [Dettmers et al., 2023](https://arxiv.org/abs/2305.14314), QLoRA | LoRA on a 4-bit model to save memory | Planned for Whisper-medium |
| [Radford et al., 2022](https://arxiv.org/abs/2212.04356), Whisper | One model trained on many languages | Whisper experiments |
| [Heafield, 2011](https://aclanthology.org/W11-2123/), KenLM | Fast word-sequence language model | Planned for decoding |
| [Manohar et al., 2024](https://arxiv.org/abs/2409.02449) | Common text cleaning removes Indic vowel signs and makes scores look better | Why we wrote our own text cleaning |

**LoRA compared with full fine-tuning, in other languages.** [Alshehri et al., 2026](https://aclanthology.org/2026.abjadnlp-1.40/) study this for Arabic and [Andrade et al., 2026](https://aclanthology.org/2026.rail-1.7/) for Cape Verdean Creole.

## 4. How closely each paper has been read

Read a paper in full before relying on it in the report.

| Depth so far | Papers |
|---|---|
| Large part of the paper | Paudel and Sayami 2026 |
| Opening pages and the passages on data, splits and results | The other papers in section 2, and Manohar et al. 2024 |
| Search results only | Alshehri et al. 2026, Andrade et al. 2026 |
| Used for well-known methods; paper not opened during this project | The rest of section 3 |

Links, titles and authors were checked on 27 December 2026, except Graves et al. 2006, which still needs a link.

## 5. Dataset citations

- **SLR54:** Kjartansson, O., Sarin, S., Pipatsrisawat, K., Jansche, M., and Ha, L. (2018). *Crowd-Sourced Speech Corpora for Javanese, Sundanese, Sinhala, Nepali, and Bangladeshi Bengali.* Proc. SLTU, 52-55. [doi:10.21437/SLTU.2018-11](https://doi.org/10.21437/SLTU.2018-11)
- **FLEURS:** Conneau, A., et al. (2022). *FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech.* [arXiv:2205.12446](https://arxiv.org/abs/2205.12446)
