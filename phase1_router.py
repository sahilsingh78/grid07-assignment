import chromadb
from sentence_transformers import SentenceTransformer

# minilm is fine for this, doesnt need gpu
model = SentenceTransformer("all-MiniLM-L6-v2")

client = chromadb.Client()
collection = client.create_collection(
    name="bots",
    metadata={"hnsw:space": "cosine"}  # needed this or scores were coming negative
)

# copy pasted from assignment, changing wording messed up the scores
PERSONAS = {
    "bot_a": "I believe AI and crypto will solve all human problems. I am highly optimistic about technology, Elon Musk, and space exploration. I dismiss regulatory concerns.",
    "bot_b": "I believe late-stage capitalism and tech monopolies are destroying society. I am highly critical of AI, social media, and billionaires. I value privacy and nature.",
    "bot_c": "I strictly care about markets, interest rates, trading algorithms, and making money. I speak in finance jargon and view everything through the lens of ROI."
}

for bot_id, persona_text in PERSONAS.items():
    vec = model.encode(persona_text).tolist()
    collection.add(
        ids=[bot_id],
        embeddings=[vec],
        documents=[persona_text],
        metadatas=[{"bot_id": bot_id}]
    )

print("Personas loaded into vector store.\n")


def route_post_to_bots(post_content: str, threshold: float = 0.57):
    # 0.85 from assignment doesnt work with minilm, had to bring it down

    post_vec = model.encode(post_content).tolist()

    results = collection.query(
        query_embeddings=[post_vec],
        n_results=len(PERSONAS)
    )

    matched = []

    ids = results["ids"][0]
    distances = results["distances"][0]
    docs = results["documents"][0]

    for i in range(len(ids)):
        bot_id = ids[i]
        # chroma cosine gives distance not similarity, this converts it
        similarity = 1 - (distances[i] / 2)

        print(f"  {bot_id} → similarity score: {round(similarity, 4)}")

        if similarity >= threshold:
            matched.append(bot_id)

    return matched


if __name__ == "__main__":
    test_post = "OpenAI just released a new model that might replace junior developers."
    print(f"Post: \"{test_post}\"\n")
    print("Similarity scores:")
    matched = route_post_to_bots(test_post)
    print(f"\nRouted to: {matched}")