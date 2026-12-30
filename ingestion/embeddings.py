from tqdm import tqdm
from openai import OpenAI
from splitter import generate_chunk_id
import logging
from dotenv import load_dotenv
from utils import create_retry_decorator

load_dotenv(override=True)

EMBEDDING_MODEL = "text-embedding-3-large"
EMBEDDING_BATCH_SIZE = 100

openai_client = OpenAI()

retry_api = create_retry_decorator()
logger = logging.getLogger(__name__)

@retry_api
def request_embeddings(texts: list[str]) -> list[list[float]]:

    response = openai_client.embeddings.create(

        model=EMBEDDING_MODEL,

        input=texts,

    )

    # Preserve the original input ordering explicitly.
    ordered_data = sorted(
        response.data,
        key=lambda item: item.index,
    )

    return [
        item.embedding
        for item in ordered_data
    ]


def generate_embeddings(texts: list[str], batch_size=EMBEDDING_BATCH_SIZE):

    embeddings = []

    for start in tqdm(
        range(0, len(texts), batch_size),
        desc="Generating embeddings",
        unit="batch",
    ):

        batch = texts[
            start:start + batch_size
        ]

        batch_embeddings = request_embeddings(
            batch
        )

        embeddings.extend(
            batch_embeddings
        )

    return embeddings


def upsert_chunks(collection, chunks):

    if not chunks:
        logger.warning("No chunks available for embedding.")
        return 0

    ids = [
        generate_chunk_id(chunk)
        for chunk in chunks
    ]

    texts = [
        chunk.page_content
        for chunk in chunks
    ]

    metadatas = [
        chunk.metadata
        for chunk in chunks
    ]

    embeddings = generate_embeddings(
        texts
    )

    for start in tqdm(
        range(0, len(chunks), EMBEDDING_BATCH_SIZE),
        desc="Updating ChromaDB",
        unit="batch",
    ):

        end = start + EMBEDDING_BATCH_SIZE

        collection.upsert(

            ids=ids[start:end],

            embeddings=embeddings[start:end],

            documents=texts[start:end],

            metadatas=metadatas[start:end],

        )

    return len(chunks)

