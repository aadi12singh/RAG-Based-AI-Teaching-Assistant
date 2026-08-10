# Converts the videos to mp3 
import os
import subprocess

# Create audio folder if it doesn't exist
os.makedirs("audio", exist_ok=True)

# Get all files from video folder
files = os.listdir("video")

for file in files:
    if file.endswith(".mp4"):

        # Get filename without extension
        file_name = os.path.splitext(file)[0]

        print("Processing:", file_name)

        # Convert video to MP3
        subprocess.run([
            "ffmpeg",
            "-i",
            f"video/{file}",
            f"audio/{file_name}.mp3"
        ])

print("All videos converted successfully!")