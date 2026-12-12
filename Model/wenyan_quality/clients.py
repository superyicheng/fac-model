"""
wenyan_quality.clients — real LLMClient implementations for the pipeline.

Two providers:
  • AnthropicClient      — Claude (default model claude-opus-4-8). Adaptive thinking,
                           effort control, NO sampling params (they 400 on 4.8+).
  • OpenAICompatClient   — Qwen (DashScope), DeepSeek, GLM, or OpenAI via the
                           OpenAI-compatible API. Research says Qwen leads modern→文言文.

The A-gate's adequacy leg uses a SEPARATE model from the generator, as designed:
the generator produces 文言文, a back-translation is scored for meaning against the
source with a LOCAL multilingual embedding model (sentence-transformers) — never the
same model that wrote the translation.

Auth: AnthropicClient uses the standard credential chain (ANTHROPIC_API_KEY, or an
`ant auth login` profile). OpenAI-compat needs the provider's key + base_url.
No key is required to import this module or to run the pipeline in mock mode.
"""

from __future__ import annotations

import json
import os

from pipeline import render_prompt


# --------------------------------------------------------- adequacy embedding
_EMBED = None
_EMBED_WARNED = False


def _embedder():
    global _EMBED
    if _EMBED is None:
        from sentence_transformers import SentenceTransformer  # heavy; lazy
        # device="cpu" avoids the "Cannot copy out of meta tensor" load error on newer torch
        # (accelerate's low-mem meta-device init doesn't materialize weights otherwise).
        _EMBED = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2", device="cpu")
    return _EMBED


def embed_sim(a: str, b: str) -> float:
    """Cosine similarity of two texts under a multilingual embedding model.
    Falls back to a char-Jaccard proxy if the model can't be loaded (offline)."""
    global _EMBED_WARNED
    try:
        import numpy as np
        va, vb = _embedder().encode([a, b])
        return float(np.dot(va, vb) / ((np.linalg.norm(va) * np.linalg.norm(vb)) + 1e-9))
    except Exception as e:  # noqa: BLE001 — degrade, don't crash the pipeline
        if not _EMBED_WARNED:
            print(f"[adequacy] embedding model unavailable ({e}); using lexical proxy")
            _EMBED_WARNED = True
        A, B = set(a), set(b)
        return len(A & B) / len(A | B) if A | B else 0.0


_NAT_SCHEMA = {
    "type": "object",
    "properties": {
        "score": {"type": "number"},          # 0..1 classical grammar / naturalness
        "grammatical": {"type": "boolean"},
        "issues": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["score", "grammatical", "issues"],
    "additionalProperties": False,
}

_NAT_PROMPT = (
    "You are an expert philologist of Classical Chinese (文言文). Rate how "
    "grammatical and NATURAL the following passage is as authentic 文言文 — real "
    "classical grammar and idiom, not modern Mandarin dressed up with 之乎者也. "
    "Score 1.0 = indistinguishable from a classical text; 0.0 = modern Chinese. "
    "Judge grammar and naturalness ONLY, not whether the meaning is correct. "
    "Protected foreign/technical loanwords (English terms, proper nouns) are fine "
    "and should not lower the score.\n\nPassage:\n{wy}\n\nReturn JSON."
)

_BACKTRANSLATE = (
    "Translate this Classical Chinese (文言文) into plain {lang}. Output only the translation, "
    "preserving any English/technical terms verbatim.\n\n{wy}"
)


def _strip_label(text: str) -> str:
    text = text.strip()
    for lead in ("文言文：", "文言文:", "文言：", "译文：", "译文:"):
        if text.startswith(lead):
            text = text[len(lead):].strip()
    return text


# ------------------------------------------------------------------ Anthropic
class AnthropicClient:
    """Claude-backed generator + naturalness judge. Adequacy via embed_sim."""

    def __init__(self, gen_model: str = "claude-opus-4-8",
                 judge_model: str = "claude-opus-4-8",
                 effort: str = "high", max_tokens: int = 4000):
        import anthropic
        self.c = anthropic.Anthropic()          # resolves ANTHROPIC_API_KEY / profile
        self.gen_model = gen_model
        self.judge_model = judge_model
        self.effort = effort
        self.max_tokens = max_tokens

    def _text(self, resp) -> str:
        return next((b.text for b in resp.content if b.type == "text"), "").strip()

    def translate(self, source, glossary, feedback):
        prompt = render_prompt(source, glossary, feedback,
                               src_lang=("English" if source.isascii() else "modern Chinese"))
        resp = self.c.messages.create(
            model=self.gen_model,
            max_tokens=self.max_tokens,
            thinking={"type": "adaptive"},           # adaptive is opt-in on 4.8
            output_config={"effort": self.effort},   # no temperature — it 400s on 4.8+
            system="You translate modern text into authentic Classical Chinese (文言文).",
            messages=[{"role": "user", "content": prompt}],
        )
        return _strip_label(self._text(resp))

    def backtranslate(self, wenyan, lang="modern Chinese"):
        resp = self.c.messages.create(
            model=self.gen_model, max_tokens=self.max_tokens,
            messages=[{"role": "user", "content": _BACKTRANSLATE.format(wy=wenyan, lang=lang)}],
        )
        return self._text(resp)

    def sem_sim(self, a, b):
        return embed_sim(a, b)

    def naturalness(self, wenyan):
        resp = self.c.messages.create(
            model=self.judge_model, max_tokens=512,
            output_config={"format": {"type": "json_schema", "schema": _NAT_SCHEMA}},
            messages=[{"role": "user", "content": _NAT_PROMPT.format(wy=wenyan)}],
        )
        try:
            return float(json.loads(self._text(resp))["score"])
        except Exception:
            return 0.5

    def ner(self, source):
        return []


# --------------------------------------------------- OpenAI-compatible (Qwen…)
# Recommended per research: Qwen2.5-72B-Instruct on DashScope.
PROVIDER_PRESETS = {
    "qwen": ("https://dashscope.aliyuncs.com/compatible-mode/v1", "DASHSCOPE_API_KEY",
             "qwen2.5-72b-instruct"),
    "deepseek": ("https://api.deepseek.com/v1", "DEEPSEEK_API_KEY", "deepseek-chat"),
    "openai": (None, "OPENAI_API_KEY", "gpt-4o"),
    "glm": ("https://open.bigmodel.cn/api/paas/v4", "ZHIPUAI_API_KEY", "glm-4-plus"),
}


class OpenAICompatClient:
    """Qwen / DeepSeek / GLM / OpenAI via the OpenAI-compatible chat API."""

    def __init__(self, provider: str = "qwen", model: str | None = None,
                 max_tokens: int = 2048):
        import openai
        base_url, key_env, default_model = PROVIDER_PRESETS[provider]
        # Allow a per-provider endpoint / model override (e.g. an Alibaba Model
        # Studio DEDICATED deployment has its own base_url and deployment name).
        base_env = key_env.replace("_API_KEY", "_BASE_URL")
        model_env = key_env.replace("_API_KEY", "_MODEL")
        base_url = os.environ.get(base_env) or base_url
        self.model = model or os.environ.get(model_env) or default_model
        self.max_tokens = max_tokens
        # sentinel so construction never crashes when the key is unset; a real
        # call then fails with a clean 401 telling the user which env var to set.
        self._key_env = key_env
        self.client = openai.OpenAI(base_url=base_url,
                                    api_key=os.environ.get(key_env) or "UNSET")

    def _chat(self, prompt, max_tokens=None):
        r = self.client.chat.completions.create(
            model=self.model, max_tokens=max_tokens or self.max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return (r.choices[0].message.content or "").strip()

    def translate(self, source, glossary, feedback):
        prompt = render_prompt(source, glossary, feedback,
                               src_lang=("English" if source.isascii() else "modern Chinese"))
        return _strip_label(self._chat(prompt))

    def backtranslate(self, wenyan, lang="modern Chinese"):
        return self._chat(_BACKTRANSLATE.format(wy=wenyan, lang=lang))

    def sem_sim(self, a, b):
        return embed_sim(a, b)

    def naturalness(self, wenyan):
        out = self._chat(_NAT_PROMPT.format(wy=wenyan) + " Only output the JSON.", 256)
        try:
            start, end = out.index("{"), out.rindex("}") + 1
            return float(json.loads(out[start:end])["score"])
        except Exception:
            return 0.5

    def ner(self, source):
        return []


def make_client(provider: str, **kw):
    if provider == "anthropic":
        return AnthropicClient(**{k: v for k, v in kw.items()
                                  if k in ("gen_model", "judge_model", "effort", "max_tokens")})
    if provider in PROVIDER_PRESETS:
        return OpenAICompatClient(provider=provider,
                                  model=kw.get("model"), max_tokens=kw.get("max_tokens", 2048))
    raise ValueError(f"unknown provider: {provider}")
