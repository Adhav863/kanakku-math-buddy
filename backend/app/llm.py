"""The only file that talks to Gemini.

Keeping it separate means tests can swap in a fake, and changing AI provider
later touches this file and the message types in agent.py.
"""
import time

import numpy as np
from google import genai
from google.genai import errors, types

RETRY_CODES = {429, 500, 503}  # rate limited, or a temporary server problem


class GeminiLLM:
    def __init__(self, api_key: str, chat_model: str, embed_model: str, dims: int):
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is missing. Add it to backend/.env")
        self.client = genai.Client(api_key=api_key)
        self.chat_model = chat_model
        self.embed_model = embed_model
        self.dims = dims

    def _retry(self, call, attempts: int = 4):
        """Exponential backoff: wait 2s, 4s, 8s between attempts."""
        for i in range(attempts):
            try:
                return call()
            except errors.APIError as e:
                if e.code not in RETRY_CODES or i == attempts - 1:
                    raise
                time.sleep(2 ** (i + 1))

    def generate(self, contents, system: str, tools=None, allow_tools: bool = True) -> types.Content:
        """One LLM call. Returns text, or a request to run one or more tools."""
        config = types.GenerateContentConfig(system_instruction=system)
        if tools:
            config.tools = [types.Tool(function_declarations=tools)]
            # We run the tools ourselves in agent.py, so turn the SDK's auto mode off.
            config.automatic_function_calling = types.AutomaticFunctionCallingConfig(disable=True)
            if not allow_tools:
                config.tool_config = types.ToolConfig(
                    function_calling_config=types.FunctionCallingConfig(mode="NONE"))
        r = self._retry(lambda: self.client.models.generate_content(
            model=self.chat_model, contents=contents, config=config))
        if not r.candidates or not r.candidates[0].content:
            return types.Content(role="model", parts=[])
        return r.candidates[0].content

    # gemini-embedding-2 is told the task through a text prefix, and the prefix
    # differs for documents and questions.
    def embed_documents(self, items: list[tuple[str, str]]) -> np.ndarray:
        return self._embed([f"title: {title} | text: {text}" for title, text in items])

    def embed_query(self, query: str) -> np.ndarray:
        return self._embed([f"task: search result | query: {query}"])[0]

    def _embed(self, texts: list[str], batch: int = 20) -> np.ndarray:
        vectors = []
        for i in range(0, len(texts), batch):
            # One Content per text. A plain list of strings would come back as
            # a single combined vector.
            contents = [types.Content(role="user", parts=[types.Part.from_text(text=t)])
                        for t in texts[i:i + batch]]
            r = self._retry(lambda: self.client.models.embed_content(
                model=self.embed_model, contents=contents,
                config=types.EmbedContentConfig(output_dimensionality=self.dims)))
            vectors += [e.values for e in r.embeddings]
        if len(vectors) != len(texts):
            raise RuntimeError(f"Expected {len(texts)} embeddings, got {len(vectors)}")
        return np.array(vectors, dtype=np.float32)
