import os
import whisper
import pandas as pd

from jiwer import wer
from metadata import REFERENCE_TEXT

AUDIO_FOLDER = "wav_files"

OUTPUT_FOLDER = "results"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

print("\nLoading Whisper model...\n")

model = whisper.load_model("base")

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

        transcription = model.transcribe(file_path)

        predicted_text = (
            transcription["text"]
            .strip()
            .lower()
        )

    except Exception as e:

        print(f"FAILED: {file_name}")
        print(e)

        predicted_text = ""

    current_wer = wer(
        REFERENCE_TEXT,
        predicted_text
    )

    results.append({

        "file": file_name,
        "reference_text": REFERENCE_TEXT,
        "predicted_text": predicted_text,
        "wer": round(current_wer, 4)
    })

    print(f"WER: {current_wer:.4f}\n")



results_df = pd.DataFrame(results)

output_path = os.path.join(
    OUTPUT_FOLDER,
    "config_a_results.csv"
)

results_df.to_csv(
    output_path,
    index=False
)



print("\n===================================")
print("CONFIG A COMPLETE")
print("===================================")

print(f"\nResults saved to:")
print(output_path)

if len(results_df) > 0:

    average_wer = results_df["wer"].mean()

    print(f"\nAverage WER: {average_wer:.4f}")