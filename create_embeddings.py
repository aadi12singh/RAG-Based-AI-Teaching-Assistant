import requests
import os
import json


def create_embeddings(text_list):

    all_embeddings = []
    batch_size = 10

    for i in range(0, len(text_list), batch_size):

        batch = text_list[i:i + batch_size]

        r = requests.post(
            "http://localhost:11434/api/embed",
            json={
                "model": "bge-m3",
                "input": batch
            }
        )

        r.raise_for_status()

        data = r.json()

        embeddings = data["embeddings"]

        all_embeddings.extend(embeddings)

        print(
            f"Embedded "
            f"{min(i + batch_size, len(text_list))}"
            f"/{len(text_list)} chunks"
        )

    return all_embeddings


jsons = os.listdir("jsons")

my_dicts = []
chunk_id = 0


for json_file in jsons:

    if not json_file.endswith(".json"):
        continue

    with open(
        f"jsons/{json_file}",
        encoding="utf-8"
    ) as f:

        content = json.load(f)

    print(f"\nCreating Embeddings for {json_file}")

    texts = [c["text"] for c in content]

    embeddings = create_embeddings(texts)

    for i, chunk in enumerate(content):

        chunk["chunk_id"] = chunk_id
        chunk["embedding"] = embeddings[i]

        chunk_id += 1

        my_dicts.append(chunk)

    print(f"Completed: {json_file}")


with open(
    "embeddings.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        my_dicts,
        f,
        ensure_ascii=False
    )


print("\nAll embeddings saved!")
print("Total chunks:", len(my_dicts))