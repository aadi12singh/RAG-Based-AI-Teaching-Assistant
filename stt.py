import whisper
import json

model = whisper.load_model("large-v2")

result = model.transcribe(audio="audio/1_video.mp3", language="hi", task="translate", word_timestamps=False)

chunks = []
for segment in result["segments"]:
    chunks.append({"start": segment["start"], "end": segment["end"], "text": segment["text"]})

print(chunks)

with open("output.json", "w", encoding="utf-8") as f:
    json.dump(chunks, f)