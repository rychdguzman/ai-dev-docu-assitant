from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
import logging
import hashlib
from pathlib import Path

CHUNK_SIZE = 800
CHUNK_OVERLAP = 120
CHUNKER_VERSION = "1"

logging.basicConfig(level=logging.INFO,format="%(asctime)s | %(levelname)s | %(message)s",)

logger = logging.getLogger(__name__)


def create_chunks(documents):

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            "",
        ],
        add_start_index=True,
    )

    chunks = text_splitter.split_documents(documents)

    logger.info(
        "Generated %s chunks from %s documents.",
        len(chunks),
        len(documents)
    )

    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = index
        chunk.metadata["chunker_version"] = CHUNKER_VERSION

    return chunks
def sha256_hash(content: bytes) -> str:

    return hashlib.sha256(content).hexdigest()


def get_file_hash(file_path: Path) -> str:

    return sha256_hash(file_path.read_bytes())


def generate_chunk_id(chunk: Document) -> str:

    source = chunk.metadata["source"]

    chunk_index = chunk.metadata["chunk_index"]

    content_hash = sha256_hash(chunk.page_content.encode("utf-8"))

    unique_string = (
        f"{source}:"
        f"{chunk_index}:"
        f"{CHUNKER_VERSION}:"
        f"{content_hash}"
    )

    return sha256_hash(
        unique_string.encode("utf-8")
    )
