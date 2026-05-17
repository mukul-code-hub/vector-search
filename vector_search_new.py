import chromadb
from sentence_transformers import SentenceTransformer

# Data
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

model = SentenceTransformer('all-MiniLM-L6-v2')
vector_documents = [record["text"] for record in records]
vector_ids = [record["id"] for record in records]
vector_metadatas = [record["metadata"] for record in records]

#Convert document to embedding
document_embedding = model.encode(vector_documents,convert_to_numpy=True).tolist()

#Store the embedding into database
client = chromadb.PersistentClient(path="./chromadb")
collection = client.get_or_create_collection("Knowledge_database",embedding_function=None)
collection.upsert(ids=vector_ids, documents=vector_documents,metadatas=vector_metadatas,embeddings=document_embedding)

query = "update me the password change details"
query_embedded = model.encode([query],convert_to_numpy=True).tolist()

result = collection.query(query_embeddings=query_embedded, n_results=3)

print("====================================")
print("The result is : ", result)

new_record = {
    "id": "doc7",
    "text": "Password can be changed while logging to platform",
    "metadata": {"category": "account", "source": "help_center"}
}

new_record_embbedding = model.encode(new_record["text"],convert_to_numpy=True).tolist()

collection.upsert(ids=new_record["id"],
                  metadatas=new_record["metadata"],
                  documents=new_record["text"],
                  embeddings=new_record_embbedding)

result = collection.query(query_embeddings=query_embedded, n_results=3)

print("====================================")
print("====================================")
print("The result is : ", result)
