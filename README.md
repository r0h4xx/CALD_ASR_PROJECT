CALD ASR Project
Measuring and reducing Automatic Speech Recognition (ASR) performance gaps for South Asian English speakers in Australia.

Overview
Most commercial ASR systems are trained predominantly on Standard American and British English, leading to systematically higher error rates for speakers from culturally and linguistically diverse (CALD) backgrounds.
This project benchmarks OpenAI's Whisper base model across five South Asian English accent groups in Australia — Indian, Bengali, Pakistani, Sri Lankan, and Nepali — and tests whether targeted fine-tuning and data augmentation can close the performance gap.

Key Findings
Accent GroupBaseline WERFine-tuned WERControl (Native English)12.7%19.6%Indian16.1%24.0%Nepali13.8%21.2%Sri Lankan16.8%24.2%Bengali21.4%28.2%Pakistani29.7%37.1%

WER = Word Error Rate — lower is better.

At baseline, South Asian speakers had a mean WER of 19.2% vs 12.7% for the control group (~1.5× gap). Fine-tuning on a small community-collected dataset did not reduce the gap under these low-resource conditions, highlighting the sensitivity of accent adaptation to dataset size and quality.

Dataset

58 recordings of the phonetically rich "Please Call Stella" passage
5 South Asian accent groups + 1 native English control group
Collected from community participants across varied devices and recording environments
Audio standardised to 16 kHz mono WAV for model compatibility
464 augmented samples generated via pitch shifting, time stretching, Gaussian noise, and room impulse response simulation


⚠️ Raw audio data and participant recordings are not included in this repository to protect participant privacy.


Pipeline — Three Configurations
ConfigurationDescriptionConfig A — BaselineUnmodified Whisper base evaluated on all 58 recordingsConfig B — Fine-tunedWhisper encoder fine-tuned on 52 South Asian recordings (5 epochs)Config C — AugmentedConfig B extended with 464 synthetically augmented training samples

Repository Structure
CALD-ASR-PROJECT/
├── configs/
│   ├── config_a_baseline.py       # Baseline Whisper transcription setup
│   ├── config_b_finetuned.py      # Fine-tuning configuration
│   └── config_c_augmented.py      # Augmented fine-tuning configuration
└── README.md

The full pipeline (data preprocessing, training scripts, audio files, and results) is not included in this repository.


Tech Stack

openai-whisper — ASR model (base variant)
jiwer — WER calculation
pydub + ffmpeg — audio format conversion
torchaudio + librosa + audiomentations — data augmentation
pandas — results aggregation
Python 3.12 / VS Code


Limitations

Small dataset (6–15 speakers per group) — results are indicative, not statistically robust
All recordings used a single fixed passage (read speech only, no spontaneous speech)
Fine-tuning and test sets overlap due to dataset size constraints
Config C results reflect robustness to noisy input and are not directly comparable to Configs A & B


Authors
Developed as part of a university research project examining ASR fairness for CALD communities in Australia.

References

Banerjee & Ramasubramanian (2025). Accent-robust speech recognition using Manifold Mixup. EURASIP Journal on Audio, Speech, and Music Processing.
Radford et al. (2023). Robust Speech Recognition via Large-Scale Weak Supervision. ICML 2023.
Soria et al. (2025). Assessing smartphone speech recognition across diverse English accents. L'Analisi Linguistica e Letteraria.