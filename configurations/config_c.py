import os
import whisper
import pandas as pd

from jiwer import wer
from metadata import REFERENCE_TEXT



AUDIO_FOLDER = "augmented_wav"

OUTPUT_FOLDER = "results"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)



print("\nLoading Whisper model...\n")

from transformers import WhisperProcessor, WhisperForConditionalGeneration
import librosa
import torch

processor = WhisperProcessor.from_pretrained(
    "whisper_finetuned"
)

model = WhisperForConditionalGeneration.from_pretrained(
    "whisper_finetuned"
)

device = "cuda" if torch.cuda.is_available() else "cpu"

model.to(device)



results = []



supported_formats = (".wav",)

for file_name in os.listdir(AUDIO_FOLDER):

    if not file_name.lower().endswith(supported_formats):
        continue

    print(f"Processing: {file_name}")

    file_path = os.path.join(
        AUDIO_FOLDER,
        file_name
    )

    

    try:

        audio, sr = librosa.load(
            file_path,
            sr=16000
        )

        input_features = processor(
            audio,
            sampling_rate=16000,
            return_tensors="pt"
        ).input_features.to(device)

        predicted_ids = model.generate(
            input_features
        )

        predicted_text = processor.batch_decode(
            predicted_ids,
            skip_special_tokens=True
        )[0]

        predicted_text = predicted_text.strip().lower()

    except Exception as e:

        print(f"FAILED: {file_name}")
        print(e)

        predicted_text = ""

    

    error = wer(
        REFERENCE_TEXT,
        predicted_text
    )

    

    results.append({

        "file": file_name,

        "reference_text": REFERENCE_TEXT,

        "predicted_text": predicted_text,

        "wer": round(error, 4)
    })

    print(f"WER: {error:.4f}\n")



results_df = pd.DataFrame(results)

output_path = os.path.join(
    OUTPUT_FOLDER,
    "config_c_results.csv"
)

results_df.to_csv(
    output_path,
    index=False
)



print("\n===================================")
print("CONFIG C COMPLETE")
print("===================================")

print(f"\nResults saved to:")
print(output_path)

if len(results_df) > 0:

    avg_wer = results_df["wer"].mean()

    print(f"\nAverage WER: {avg_wer:.4f}")