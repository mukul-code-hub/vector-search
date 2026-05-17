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

document = [record['text'] for record in records]
doc_ids = [record['id'] for record in records]
doc_metadatas = [record['metadata'] for record in records]

# Generate the embedding of the documents
document_embedding = model.encode(document,convert_to_numpy=True).tolist()


# Create the database
client = chromadb.PersistentClient(path="./chroma_db")

# Create the collection
collection = client.get_or_create_collection(name="knowledge_vector_search", embedding_function=None)

# strore the embedding into chromaDB
collection.upsert(ids=doc_ids,documents=document,metadatas=doc_metadatas,embeddings=document_embedding)

# Print the record in the collection
print("Number of the record int he collection : ", collection.count())
print("The record in the document", collection.peek())


# User search
query = "I want to return my shoes and need to get my money back"

query_embedding = model.encode([query],convert_to_numpy=True).tolist()

#Do similarty Search

result = collection.query(query_embeddings=query_embedding,
                          n_results=1
                        )
print("=============================================")
print("The top results are ", result)