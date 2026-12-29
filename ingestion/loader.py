import os
import glob
from pathlib import Path
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv


MODEL = 'gpt-6-luna'
KNOWLEDGE_BASE = str(Path(__file__).parent.parent / 'data' / 'raw')

load_dotenv(override=True)