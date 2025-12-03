import ollama, json

OLLAMA_MODEL = "qwen3:4b"
SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the question using ONLY the "
    "provided context. If the context is insufficient, say 'Yeterli bilgi yok'."
)

def build_prompt(context: list[str], question: str) -> str:
    ctx = "\n\n".join(context)
    return f"Context:\n{ctx}\n\nQuestion: {question}\nAnswer:"

def ask_ollama(context: list[str], question: str) -> str:
    prompt = build_prompt(context, question)
    resp = ollama.generate(
        model=OLLAMA_MODEL,
        prompt=prompt,
        options={"temperature": 0.3, "stop": ["</s>", "Human:", "Assistant:"]},
    )
    return resp["response"].strip()