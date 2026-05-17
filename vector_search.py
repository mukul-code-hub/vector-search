import chromadb
from sentence_transformers import SentenceTransformer

# Prepare Sample data
records = [
    {
        "id": "doc1",
        "text": "Customers can return products within 30 days of delivery.",
        "metadata": {"category": "returns", "source": "policy"}
    },
    {
        "id": "doc2",
        "text": "Refunds are processed within 5 to 7 business days after the return is approved.",
        "metadata": {"category": "returns", "source": "policy"}
    },
    {
        "id": "doc3",
        "text": "Orders above 499 rupees qualify for free shipping.",
        "metadata": {"category": "shipping", "source": "faq"}
    },
    {
        "id": "doc4",
        "text": "You can reset your password from the account settings page.",
        "metadata": {"category": "account", "source": "help_center"}
    },
    {
        "id": "doc5",
        "text": "Express delivery orders usually arrive within 24 to 48 hours.",
        "metadata": {"category": "shipping", "source": "faq"}
    },
    {
        "id": "doc6",
        "text": "If your payment fails, try another card or use UPI.",
        "metadata": {"category": "payments", "source": "help_center"}
    }
]

# Load the embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

documents = [record['text'] for record in records]
doc_ids = [record['id'] for record in records]
doc_metadatas = [record['metadata'] for record in records]

document_embedding = model.encode(documents,convert_to_numpy=True).tolist()

# Create the chromaDB
client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_or_create_collection("Knowledge_vector_search",embedding_function=None)
collection.upsert(ids=doc_ids, documents=documents, metadatas=doc_metadatas,embeddings=document_embedding)