import requests
import json
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


# Load saved embeddings
with open("embeddings.json", encoding="utf-8") as f:
    my_dicts = json.load(f)


df = pd.DataFrame.from_records(my_dicts)

# Create embedding only for the question
def create_embedding(text):

    r = requests.post(
        "http://localhost:11434/api/embed",
        json={
            "model": "bge-m3",
            "input": [text]
        }
    )

    r.raise_for_status()

    return r.json()["embeddings"][0]

def inference(prompt):
    r = requests.post("http://localhost:11434/api/generate", json={
        "model": "llama3.2:3b",
        "prompt": prompt,
        "stream": False
    })

    response = r.json()
    print(response)
    return response



# Ask question
incoming_query = input("Ask a Question: ")


question_embedding = create_embedding(
    incoming_query
)


# Calculate similarity
similarities = cosine_similarity(
    np.vstack(df["embedding"].values),
    [question_embedding]
).flatten()


# Top 3 results
top_results = 3

max_indx = similarities.argsort()[::-1][:top_results]

new_df = df.iloc[max_indx]


print("\nTop Results:\n")


prompt = f"""I am a teaching assistant for the Sigma Web Development Course.

Here are video subtitle chunks containing:
- title = video title
- number = video number
- start = start timestamp in seconds
- end = end timestamp in seconds
- text = subtitle content

VIDEO CHUNKS:
{new_df[['title', 'number', 'text', 'start', 'end']].to_json(orient="records")}

USER QUESTION:
"{incoming_query}"

Answer the user's question using ONLY the information provided in the VIDEO CHUNKS.

IMPORTANT RULES:
1. Use the "number" field exactly as provided. It is the VIDEO NUMBER.
2. Use the "title" field exactly as provided. It is the VIDEO TITLE.
3. Use the "start" and "end" fields to identify the timestamp.
4. NEVER invent a video number, title, timestamp, or other information.
5. NEVER use chunk_id or any number appearing inside the text as the video number.
6. If multiple chunks are relevant, mention all relevant videos and timestamps.
7. Explain briefly what is taught in the relevant chunk.
8. Guide the user to the specific video and timestamp.
9. If the question is unrelated to the Sigma Web Development Course, say:
   "I can only answer questions related to the Sigma Web Development Course."

Give the answer in this format:

Video Number: <number>
Title: <title>
Timestamp: <start> - <end> seconds

What is taught:
<brief explanation>

Recommendation:
Watch Video <number>, "<title>", around <start> seconds.
"""

with open("prompt.txt", "w",) as f:
    f.write(prompt)

response = inference(prompt)["response"]
print(response)

with open("response.txt", "w",) as f:
    f.write(response)
