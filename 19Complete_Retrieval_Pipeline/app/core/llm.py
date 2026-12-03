import os

from dotenv import load_dotenv
from langchain_openrouter import ChatOpenRouter

load_dotenv()


def model() -> ChatOpenRouter:
    """
    Initialize and return the OpenRouter chat model.
    """

    model = ChatOpenRouter(
        model=os.getenv("OPENAI_MODEL"),
        api_key=os.getenv("OPENROUTER_API_KEY"),
    )

    return model
