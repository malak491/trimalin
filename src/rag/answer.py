"""Réponse avec sources (F7) ou « information non trouvée » (F8)."""
from src.rag.prompts import NOT_FOUND, build_messages

LLM = "Qwen/Qwen2.5-1.5B-Instruct"
THRESHOLD = 0.80  # utilisé si la recherche ne fournit pas son propre seuil


def load_llm():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(LLM)
    model = AutoModelForCausalLM.from_pretrained(LLM).to(device).eval()

    def generate(messages):
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt").to(device)
        output = model.generate(**inputs, max_new_tokens=180, do_sample=False)
        return tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    return generate


def format_sources(passages):
    """Les sources sont écrites par le code, jamais inventées par le LLM."""
    lines = [f"[{n}] {p['titre']} ({p['organisme']}), date : {p['date']}, {p['repere']}, {p['lien']}"
             for n, p in enumerate(passages, 1)]
    return "\n".join(lines)


def answer(question, retriever, generate, strategy="zero_shot", k=3, threshold=None):
    passages = retriever.search(question, k)
    if threshold is None:
        threshold = getattr(retriever, "threshold", THRESHOLD)
    if not passages or passages[0]["score"] < threshold:
        return {"answer": NOT_FOUND, "sources": "", "passages": passages}
    text = generate(build_messages(question, passages, strategy))
    if NOT_FOUND in text.lower():
        return {"answer": NOT_FOUND, "sources": "", "passages": passages}
    return {"answer": text, "sources": format_sources(passages), "passages": passages}
