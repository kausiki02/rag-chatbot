# ── IMPORTS ──────────────────────────────────────
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
import anthropic
import uuid
import os

# ── STEP 1: LOAD PDF ─────────────────────────────
reader = PdfReader("resume.pdf")
text = ""
for page in reader.pages:
    text += page.extract_text()

print(f"✅ PDF loaded!")
print(f"📄 Total pages: {len(reader.pages)}")
print(f"📝 Total characters: {len(text)}")
print(f"First 200 chars: {text[:200]}")

# ── STEP 2: CHUNK THE TEXT ───────────────────────
# Split 2.3 million characters into small pieces
# chunk_size=500 → each chunk is ~500 characters
# chunk_overlap=50 → chunks share 50 chars at edges
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=50
)
chunks = splitter.split_text(text)

print(f"\n✅ Text chunked!")
print(f"📦 Total chunks: {len(chunks)}")
print(f"📝 First chunk:\n{chunks[0]}")
print(f"📝 Second chunk:\n{chunks[1]}")

# ── STEP 3: CONNECT TO QDRANT ────────────────────
# Connect to Qdrant running on localhost
qdrant = QdrantClient("localhost", port=6333)

# Load the embedding model
# This converts text → numbers (vectors)
model = SentenceTransformer("all-MiniLM-L6-v2")

# Create a collection (like a table in a database)
# size=384 because this model creates 384 numbers per chunk
qdrant.recreate_collection(
    collection_name="resume",
    vectors_config=VectorParams(
        size=384,
        distance=Distance.COSINE
    )
)
print("\n✅ Collection created in Qdrant!")

# Convert ALL chunks to embeddings and store
print("⏳ Embedding chunks... (this takes a minute)")
embeddings = model.encode(chunks)

points = [
    PointStruct(
        id=str(uuid.uuid4()),
        vector=emb.tolist(),
        payload={"text": chunk}
    )
    for chunk, emb in zip(chunks, embeddings)
]

# Upload in batches of 100 to avoid size limit
batch_size = 100
for i in range(0, len(points), batch_size):
    batch = points[i:i + batch_size]
    qdrant.upsert(collection_name="resume", points=batch)
    print(f"⏳ Uploaded {min(i + batch_size, len(points))}/{len(points)} chunks...")

print(f"✅ All {len(points)} chunks stored in Qdrant!")

# ── STEP 4: SEARCH FUNCTION ──────────────────────
def search(question: str, top_k: int = 8):
    query_vector = model.encode([question])[0]

    results = qdrant.query_points(
        collection_name="resume",
        query=query_vector.tolist(),
        limit=top_k
    )

    return [r.payload["text"] for r in results.points]

# ── STEP 5: RAG ANSWER WITH CLAUDE ───────────────
def ask(question: str) -> str:
    # Get relevant chunks
    chunks = search(question)
    context = "\n\n".join(chunks)
    
    # Build prompt with context injected
    prompt = f"""You are a helpful assistant answering questions about a person's resume.
Answer ONLY using the context below.
If the answer is not in the context, say "I don't know".

Context: {context}

Question: {question}"""
    
    # Ask Claude
    client = anthropic.Anthropic(
        api_key="ANTHROPIC_API_KEY"
    )
    response = client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=500,
        messages=[{"role": "user", "content": prompt}]
    )
    return response.content[0].text

# ── STEP 6: RUN THE CHATBOT ──────────────────────
print("\n🤖 Resume Chatbot Ready!")
print("Ask questions about the resume (type 'quit' to exit)\n")

while True:
    question = input("You: ")
    if question.lower() == "quit":
        break
    answer = ask(question)
    print(f"\nBot: {answer}\n")