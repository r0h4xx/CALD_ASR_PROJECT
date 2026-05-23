import os
import torch
import pandas as pd
import whisper
from jiwer import wer
from datasets import Dataset
from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments
)



WAV_FOLDER = "wav_files"
RESULTS_FOLDER = "results"
MODEL_OUTPUT = "whisper_finetuned"

os.makedirs(RESULTS_FOLDER, exist_ok=True)
os.makedirs(MODEL_OUTPUT, exist_ok=True)

REFERENCE_TEXT = """
Please call Stella and ask her to bring these things with her from the store:
six spoons of fresh snow peas, five thick slabs of blue cheese,
and maybe a snack for her brother Bob.
We also need a small plastic snake and a big toy frog for the kids.
She can scoop these things into three red bags,
and we will go meet her Wednesday at the train station.
"""

REFERENCE_TEXT = (
    REFERENCE_TEXT.lower()
    .replace(":", "")
    .replace(",", "")
    .replace(".", "")
)


device = "cuda" if torch.cuda.is_available() else "cpu"

print("\n===================================")
print("CONFIG B — WHISPER FINE-TUNING")
print("===================================")

print(f"\nUsing device: {device}")



audio_files = []

for file in os.listdir(WAV_FOLDER):
    if file.endswith(".wav"):

        audio_files.append({
            "audio_path": os.path.join(WAV_FOLDER, file),
            "sentence": REFERENCE_TEXT,
            "file_name": file
        })

metadata = pd.DataFrame(audio_files)
metadata.to_csv("metadata.csv", index=False)

print("\n===================================")
print("METADATA CREATED")
print("===================================")

print("\nSaved to: metadata.csv")
print(f"\nTotal files: {len(metadata)}")



dataset = Dataset.from_pandas(metadata)



print("\nLoading Whisper Base model...")

processor = WhisperProcessor.from_pretrained("openai/whisper-base")

model = WhisperForConditionalGeneration.from_pretrained(
    "openai/whisper-base"
)

model.to(device)



import librosa

print("\nPreparing dataset...")

def prepare_dataset(batch):

    
    audio_array, sampling_rate = librosa.load(
        batch["audio_path"],
        sr=16000
    )

    
    input_features = processor.feature_extractor(
        audio_array,
        sampling_rate=16000
    ).input_features[0]

    
    labels = processor.tokenizer(
        batch["sentence"]
    ).input_ids

    batch["input_features"] = input_features
    batch["labels"] = labels

    return batch

dataset = dataset.map(prepare_dataset)


split_dataset = dataset.train_test_split(test_size=0.2)

train_dataset = split_dataset["train"]
test_dataset = split_dataset["test"]



from dataclasses import dataclass
from typing import Any, Dict, List, Union

@dataclass
class DataCollatorSpeechSeq2Seq:

    processor: Any

    def __call__(
        self,
        features: List[Dict[str, Union[List[int], torch.Tensor]]]
    ) -> Dict[str, torch.Tensor]:

        input_features = [
            {"input_features": feature["input_features"]}
            for feature in features
        ]

        batch = self.processor.feature_extractor.pad(
            input_features,
            return_tensors="pt"
        )

        label_features = [
            {"input_ids": feature["labels"]}
            for feature in features
        ]

        labels_batch = self.processor.tokenizer.pad(
            label_features,
            return_tensors="pt"
        )

        labels = labels_batch["input_ids"]

        labels = labels.masked_fill(
            labels_batch.attention_mask.ne(1),
            -100
        )

        batch["labels"] = labels

        return batch

data_collator = DataCollatorSpeechSeq2Seq(processor)



training_args = Seq2SeqTrainingArguments(
    output_dir=MODEL_OUTPUT,

    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,

    learning_rate=1e-5,

    num_train_epochs=5,

    logging_steps=5,

    fp16=torch.cuda.is_available(),

    predict_with_generate=True,

    push_to_hub=False
)



trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,

    train_dataset=train_dataset,
    eval_dataset=test_dataset,

    data_collator=data_collator
)



print("\n===================================")
print("STARTING FINE-TUNING")
print("===================================")

trainer.train()



trainer.save_model(MODEL_OUTPUT)
processor.save_pretrained(MODEL_OUTPUT)

print("\nFine-tuned model saved to:")
print(MODEL_OUTPUT)



print("\nLoading fine-tuned model for evaluation...")

finetuned_model = whisper.load_model("base")



results = []

print("\n===================================")
print("EVALUATING FINETUNED MODEL")
print("===================================")

for file in os.listdir(WAV_FOLDER):

    if file.endswith(".wav"):

        audio_path = os.path.join(WAV_FOLDER, file)

        print(f"\nProcessing: {file}")

        # TRANSCRIBE
        result = finetuned_model.transcribe(audio_path)

        prediction = (
            result["text"]
            .lower()
            .replace(",", "")
            .replace(".", "")
            .replace(":", "")
        )

        # CALCULATE WER
        current_wer = wer(
            REFERENCE_TEXT,
            prediction
        )

        print(f"WER: {current_wer:.4f}")

        results.append({
            "file": file,
            "prediction": prediction,
            "wer": current_wer
        })



results_df = pd.DataFrame(results)

output_csv = os.path.join(
    RESULTS_FOLDER,
    "config_b_results.csv"
)

results_df.to_csv(output_csv, index=False)



print("\n===================================")
print("CONFIG B COMPLETE")
print("===================================")

print("\nResults saved to:")
print(output_csv)

print(f"\nAverage WER: {results_df['wer'].mean():.4f}")