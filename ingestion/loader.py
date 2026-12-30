import logging
import pickle
import unicodedata
from pathlib import Path
from typing import Literal

import chromadb
import emoji

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_community.document_loaders import (
    TextLoader,
)

from langchain_openai import ChatOpenAI
from tqdm import tqdm

from splitter import create_chunks, generate_chunk_id, get_file_hash
from embeddings import upsert_chunks
from utils import create_retry_decorator


#CONFIGURATION

BASE_DIR = Path(__file__).parent.parent

KNOWLEDGE_BASE = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

CACHE_FILE = PROCESSED_DIR / "documents_cache.pkl"

DB_NAME = str(BASE_DIR / "vectorstore")

COLLECTION_NAME = "firebolt-dataset"

LLM_MODEL = "gpt-6-luna"


SOURCE_NAME = "firebolt_documentation"

# Increment this whenever classification logic changes.
CLASSIFIER_VERSION = "1"

# Increment this whenever chunking configuration changes.
CHUNKER_VERSION = "1"


#INITIALIZATION

load_dotenv(override=True)

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
Path(DB_NAME).mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO,format="%(asctime)s | %(levelname)s | %(message)s",)
logger = logging.getLogger(__name__)
llm = ChatOpenAI(model=LLM_MODEL)
structured_llm = llm.with_structured_output(DocumentClassification) if False else None





retry_api = create_retry_decorator()

class DocumentClassification(BaseModel):
    doc_type: Literal[
        "guide",
        "tutorial",
        "reference",
        "concepts",
        "troubleshooting",
        "examples",
        "configuration",
    ] = Field(
        description="The type of documentation"
    )

    topic: str = Field(
        description="The main subject of the document"
    )

    description: str = Field(
        description="A short description of the document"
    )


structured_llm = llm.with_structured_output(DocumentClassification)


@retry_api
def classify_document(content: str) -> DocumentClassification:

    prompt = f"""
    Analyze the following Markdown documentation.

    It will be used in a Retrieval-Augmented Generation
    application for Firebolt documentation.

    Classify it based on its actual content.

    Allowed doc_type values:

    - guide
    - tutorial
    - reference
    - concepts
    - troubleshooting
    - examples
    - configuration

    Identify its main topic.

    Write a concise description of the document.

    Do not classify based solely on its filename.

    Documentation:

    {content[:12000]}
    """

    return structured_llm.invoke(prompt)


#FILE UTILITIES

def clean_filename(filename: str) -> str:

    filename = emoji.replace_emoji(
        filename,
        replace="",
    )

    filename = unicodedata.normalize(
        "NFC",
        filename,
    )

    return filename.strip()

def normalize_filenames():

    for file_path in KNOWLEDGE_BASE.rglob("*.md"):

        cleaned_name = clean_filename(
            file_path.name
        )

        if cleaned_name == file_path.name:
            continue

        new_path = file_path.with_name(
            cleaned_name
        )

        if new_path.exists():
            logger.warning(
                "Skipped filename normalization: %s already exists",
                new_path,
            )
            continue

        file_path.rename(new_path)

        logger.info(
            "Renamed %s -> %s",
            file_path.name,
            cleaned_name,
        )


#CACHE MANAGEMENT

def load_cache() -> dict:

    if not CACHE_FILE.exists():
        return {}

    try:

        with open(CACHE_FILE, "rb") as file:
            cache = pickle.load(file)

        if not isinstance(cache, dict):
            logger.warning("Invalid cache format. Rebuilding.")
            return {}

        return cache

    except (pickle.PickleError, EOFError, OSError):
        logger.exception("Failed to load document cache.")
        return {}


def save_cache(cache: dict):

    temporary_file = CACHE_FILE.with_suffix(".tmp")

    with open(temporary_file, "wb") as file:
        pickle.dump(
            cache,
            file,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    temporary_file.replace(CACHE_FILE)


#DOCUMENT LOADING AND CLASSIFICATION

def fetch_documents(force_reload=False):

    normalize_filenames()

    cached_documents = load_cache()

    if force_reload:
        cached_documents = {}

    file_paths = sorted(KNOWLEDGE_BASE.rglob("*.md"))

    current_documents = {}

    statistics = {
        "unchanged": 0,
        "modified": 0,
        "new": 0,
        "deleted": 0,
    }

    current_sources = {str(path.resolve()) for path in file_paths}

    for file_path in tqdm(file_paths, desc="Loading documents", unit="doc"):

        source = str(file_path.resolve())

        file_hash = get_file_hash(file_path)

        cached = cached_documents.get(source)

        if (
            cached
            and cached.get("file_hash") == file_hash
            and cached.get("classifier_version") == CLASSIFIER_VERSION
        ):

            current_documents[source] = cached["document"]

            statistics["unchanged"] += 1

            continue

        loader = TextLoader(
            str(file_path),
            encoding="utf-8",
        )

        document = loader.load()[0]

        classification = classify_document(document.page_content)

        document.metadata.update(
            {
                "filename": file_path.name,
                "source": source,
                "file_hash": file_hash,
                "doc_type": classification.doc_type,
                "topic": classification.topic,
                "description": classification.description,
                "source_name": SOURCE_NAME,
            }
        )

        current_documents[source] = document

        if cached:
            statistics["modified"] += 1
        else:
            statistics["new"] += 1

    deleted_sources = set(cached_documents.keys()) - current_sources

    statistics["deleted"] = len(deleted_sources)

    save_cache(
        {
            source: {
                "file_hash": get_file_hash(Path(source)),
                "classifier_version": CLASSIFIER_VERSION,
                "document": document,
            }
            for source, document in current_documents.items()
        }
    )

    logger.info("Document statistics: %s", statistics)

    return (
        list(current_documents.values()),
        statistics,
    )

#VECTOR DATABASE
def get_collection(force_reload=False):

    client = chromadb.PersistentClient(path=DB_NAME)

    existing_names = {collection.name for collection in client.list_collections()}

    if (COLLECTION_NAME in existing_names and force_reload):

        logger.info("Deleting existing collection...")

        client.delete_collection(name=COLLECTION_NAME)

    collection = client.get_or_create_collection(

        name=COLLECTION_NAME,

        metadata={"hnsw:space": "cosine"},

    )

    return client, collection

#REMOVE STALE CHUNKS

def sync_collection(collection, chunks):

    expected_ids = {generate_chunk_id(chunk) for chunk in chunks}

    existing_ids = set()

    total = collection.count()

    if total:

        # Read existing IDs without retrieving embeddings.
        for offset in range(0, total, 1000):

            result = collection.get(limit=1000, offset=offset, include=[])

            existing_ids.update(result["ids"])

    stale_ids = existing_ids - expected_ids

    if stale_ids:

        logger.info("Removing %s stale chunks.", len(stale_ids))

        stale_ids = list(stale_ids)

        for start in range(0, len(stale_ids), 1000):

            collection.delete(ids=stale_ids[start:start + 1000])


#INGESTION PIPELINE

def ingest(force_reload=False):

    logger.info("Starting Firebolt ingestion...")

    documents, statistics = fetch_documents(force_reload=force_reload)

    if not documents:

        logger.warning("No Markdown documents found.")

        return

    chunks = create_chunks(documents)

    if not chunks:
        logger.warning("No chunks generated.")
        return

    client, collection = get_collection(force_reload=force_reload)

    upserted = upsert_chunks(collection, chunks)

    sync_collection(collection,chunks)

    logger.info("=" * 50)

    logger.info("INGESTION SUMMARY")

    logger.info("Documents: %s", len(documents))

    logger.info("New: %s", statistics["new"])

    logger.info("Modified: %s", statistics["modified"])

    logger.info("Unchanged: %s", statistics["unchanged"])

    logger.info("Deleted: %s", statistics["deleted"])

    logger.info("Chunks: %s", len(chunks))

    logger.info("Upserted: %s", upserted)

    logger.info(
        "Vector database count: %s",
        collection.count(),
    )

    logger.info("=" * 50)

    return collection


#EXECUTION

if __name__ == "__main__":

    try:

        ingest(
            force_reload=False
        )

        logger.info(
            "Ingestion completed successfully."
        )

    except Exception:

        logger.exception(
            "Document ingestion pipeline failed."
        )

        raise SystemExit(1)
