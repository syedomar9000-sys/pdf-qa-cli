import os

import pymupdf
from sentence_transformers import SentenceTransformer
import chromadb
from dotenv import load_dotenv
from groq import Groq


load_dotenv()
client = chromadb.PersistentClient(path="./chroma_db")
if any(collection.name == "pdf_chunks" for collection in client.list_collections()):
    client.delete_collection(name="pdf_chunks")
collection = client.get_or_create_collection(name="pdf_chunks")

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
groq_api_key = os.getenv("GROQ_API_KEY")
if not groq_api_key:
    raise RuntimeError("GROQ_API_KEY is not set. Add it to a .env file.")

groq_client = Groq(api_key=groq_api_key)

path = os.environ.get("PDF_PATH", "sample.pdf")

def extract_pdf_text(pdf_path):
    doc = pymupdf.open(pdf_path)
    
    text = ""
    
    for page in doc:
        text += page.get_text()
        
    return text


def split_text_into_chunks(text):
    chunk_size = 1000
    chunks = []
    
    for i in range(0, len(text), chunk_size):
        chunk = text[i:i + chunk_size]
        chunks.append(chunk)
        
    return chunks


def create_embeddings(chunks):
    embeddings = embedding_model.encode(chunks)
    return embeddings
    

def store_chunks(chunks,embeddings):
    ids = [f"chunk_{i}" for i in range(len(chunks))]
    embeddings_list = embeddings.tolist()
    
    collection.add(
        ids=ids,
        documents=chunks,
        embeddings=embeddings_list
    )
    
    print(f"Successfully stored {len(chunks)} chunks in ChromaDB.")


def search_chunks(question):
    question_embedding = embedding_model.encode([question])
    results = collection.query(
        query_embeddings=question_embedding.tolist(),
        n_results=3
    )
    
    return results["documents"]


def generate_answer(question, retrieved_documents):
    context = "\n\n".join(retrieved_documents)
    response = groq_client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer the user's question using only the provided context. "
                    "Give a clear, concise, and refined answer. If the context "
                    "does not contain enough information, say so."
                ),
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {question}",
            },
        ],
    )

    return response.choices[0].message.content
    
text = extract_pdf_text(path)

chunks = split_text_into_chunks(text)

embeddings = create_embeddings(chunks)

store_chunks(chunks, embeddings)

question = "What is the Personal Legend in The Alchemist?"
retrieved_documents = search_chunks(question)[0]
answer = generate_answer(question, retrieved_documents)

print("Answer:")
print(answer)

# print("Number of chunks:", len(chunks))
# print("Embeddings shape:", embeddings.shape)