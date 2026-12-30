from pathlib import Path
import logging
from openai import OpenAI
from dotenv import load_dotenv
import chromadb

load_dotenv(override=True)

BASE_DIR = Path(__file__).parent.parent
DB_NAME = str(BASE_DIR / "vectorstore")

MODEL ='gpt-6-luna'
EMBEDDING_MODEL = 'text-embedding-3-large'
COLLECTION_NAME = "firebolt-dataset"

openai_client = OpenAI()

def get_collection():

    client = chromadb.PersistentClient(
        path=DB_NAME
    )

    collection = client.get_collection(
        name=COLLECTION_NAME
    )

    return collection

def generate_query_embedding(question: str):

    response = openai_client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=question
    )

    return response.data[0].embedding

def retrieve_documents(
    question: str,
    k: int = 5
):

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    collection = get_collection()

    if collection.count() == 0:
        return []

    query_embedding = generate_query_embedding(
        question
    )

    results = collection.query(

        query_embeddings=[query_embedding],

        n_results=min(k, collection.count()),

        include=[
            "documents",
            "metadatas",
            "distances"
        ]

    )

    retrieved_documents = []

    for index, content in enumerate(
        results["documents"][0]
    ):

        retrieved_documents.append({

            "content": content,

            "metadata": results["metadatas"][0][index],

            "distance": results["distances"][0][index],

        })

    return retrieved_documents


if __name__ == "__main__":

    question = "What is Transformers?"

    results = retrieve_documents(
        question,
        k=5
    )

    print(results)

    # for index, result in enumerate(results, start=1):

    #     print(f"\n{'=' * 60}")
    #     print(f"RESULT {index}")
    #     print(f"{'=' * 60}")

    #     print(f"Distance: {result['distance']}")

    #     print(f"Filename: {result['metadata']['filename']}")

    #     print(f"Topic: {result['metadata']['topic']}")

    #     print(f"Content:\n{result['content']}")

