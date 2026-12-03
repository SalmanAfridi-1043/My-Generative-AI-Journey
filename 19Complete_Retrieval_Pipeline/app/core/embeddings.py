import os

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings

load_dotenv()


def embeddings() -> OpenAIEmbeddings:
    """
    Initialize and return the OpenRouter embedding model.
    """

    embedding_model = OpenAIEmbeddings(
        model="openai/text-embedding-3-small",
        api_key=os.getenv("OPENROUTER_API_KEY"),
        base_url="https://openrouter.ai/api/v1",
    )

    return embedding_model
