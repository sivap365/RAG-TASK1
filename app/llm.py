from openai import OpenAI


class AnswerGenerator:
    def __init__(self, api_key: str | None, model_name: str, max_context_chars: int) -> None:
        self.api_key = api_key
        self.model_name = model_name
        self.max_context_chars = max_context_chars

    def generate(self, question: str, contexts: list[str]) -> str:
        context_text = "\n\n".join(contexts)[: self.max_context_chars]
        if not context_text:
            return "I could not find relevant context in uploaded documents."

        if not self.api_key:
            return (
                "LLM key not configured. Returning extractive response from retrieved chunks:\n\n"
                f"{context_text[:700]}"
            )

        client = OpenAI(api_key=self.api_key)
        prompt = (
            "You are a retrieval QA assistant. Use only the given context.\n"
            "If the context is insufficient, say so clearly.\n\n"
            f"Context:\n{context_text}\n\nQuestion: {question}"
        )
        response = client.responses.create(
            model=self.model_name,
            input=prompt,
            temperature=0.2,
        )
        return response.output_text
