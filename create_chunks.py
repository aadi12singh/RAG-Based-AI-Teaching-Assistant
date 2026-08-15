import whisper
import json
import os

model = whisper.load_model("large-v2")

audios = os.listdir("audio")

for audio in audios:
    if audio.endswith(".mp3"):
        print("Processing:", audio)
        result = model.transcribe(audio=f"audio/{audio}", language="hi", task="translate", word_timestamps=False)

        chunks = []
        for segment in result["segments"]:
            chunks.append({"start": segment["start"], "end": segment["end"], "text": segment["text"]})

        output_file = f"output_{os.path.splitext(audio)[0]}.json"
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(chunks, f)

        print(f"Transcription completed for {audio}! Output saved to {output_file}")

print("All audio files processed successfully!")