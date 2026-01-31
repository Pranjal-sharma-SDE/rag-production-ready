
from google import genai
import os

class RAGChat:
    def __init__(self, api_key: str, model="gemini-2.5-flash"):
        # client = genai.Client(api_key=api_key,model=model,temprature=0)
        self.client = genai.Client(api_key=api_key)
        self.model=model


    def answer(self, query: str, contexts: list[str]):
        context_text = "\n\n".join(contexts)

        prompt = f"""
You are a helpful assistant.
Answer ONLY from the context below.
If the answer is not present, say "Not found in document".

Context:
{context_text}

Question:
{query}
"""

        response = self.client.models.generate_content(model=self.model,contents=prompt )
        return response.text
