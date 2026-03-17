# ASR Fine-tuning: Wav2Vec2 and WavLM on LibriSpeech

Fine-tuning experiments comparing Wav2Vec2 and WavLM foundation models for automatic 
speech recognition on the LibriSpeech 10-hour subset, trained with CTC loss.

## Results

| Model / Configuration | Test-clean WER (%) | Test-other WER (%) |
|---|---|---|
| Wav2Vec2 baseline | 12.26 | 21.49 |
| Wav2Vec2 frozen + two-layer head | 11.39 | 20.56 |
| WavLM (10–30–60 schedule) | 11.65 | 19.95 |
| WavLM frozen + two-layer head | 11.59 | 19.74 |
| **WavLM frozen + two-layer head + paper masking** | **10.62** | **18.28** |

Best result (10.62% test-clean WER) achieved by combining frozen WavLM backbone, 
two-layer feedforward head, and masking probabilities from the WavLM paper 
(time: 0.075, feature: 0.008).

## What I Explored

**Model architecture:** Compared single linear projection vs two-layer feedforward 
head (Linear → ReLU → Dropout → Linear) for both Wav2Vec2 and WavLM.

**Layer selection:** Evaluated representations from different transformer layers 
(8, 10, 12) and learned weighted combinations across all 12 layers. Later layers 
(10–12) consistently outperformed earlier ones, and weighted combination did not 
improve over the best single layer.

**Freezing strategies:** Tested freezing 0, 6, 9, and all 12 transformer blocks. 
Freezing lower layers had minimal impact, suggesting early layers capture general 
acoustic features that transfer well. Full backbone freezing with a stronger head 
yielded the best Wav2Vec2 result.

**Learning rate scheduling:** Evaluated warmup + constant + linear decay schedules. 
10–30–60 (10% warmup, 30% constant, 60% decay) performed best across both datasets.

**WavLM vs Wav2Vec2:** WavLM's denoising pretraining gives a clear advantage on 
noisy speech (test-other), with full gains only realised when paper masking 
augmentation is combined with the architectural choices identified in ablations.

## Implementation

Core modules written from scratch: model architectures (`models.py`), 
character-level data pipeline (`dataloader.py`), CTC decoder with word 
reconstruction (`decoder.py`).

Training loop and experiment configuration (`trainer.py`, `run.py`) extended 
from course scaffold. Additions include warmup/constant/decay LR scheduling 
and freeze/unfreeze backbone logic.

## Setup
```bash
pip install -r requirements.txt
```

Experiments run on Cambridge HPC (Wilkes3, A100 GPUs).

LibriSpeech data not included. Download from [openslr.org/12](https://openslr.org/12).

## Data

LibriSpeech 10-hour training subset, dev and test-clean/test-other splits. 
`data/` is not included in this repo.

---
*Cambridge MPhil, Advanced Speech Recognition*