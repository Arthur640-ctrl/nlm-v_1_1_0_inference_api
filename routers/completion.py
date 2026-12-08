import time
import uuid
from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel, Field

from config import load_config
from inference_motor.services import generate

router = APIRouter(prefix="/v1", tags=["OpenAI Compatible"])
config = load_config()

class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = Field(default_factory=lambda: config.get("model_id", "nlm/v_1_1_0"))
    messages: list[ChatMessage]
    temperature: float = 0.3
    max_tokens: int = 256
    seq_model_enable: bool = True


def format_messages_to_prompt(messages: list[ChatMessage]) -> str:
    """Convertit la liste messages OpenAI vers le format de prompt du modèle."""
    parts: list[str] = []

    for msg in messages:
        if msg.role == "system":
            parts.append(f"<instructions>\n{msg.content}\n</instructions>\n")
        elif msg.role == "user":
            parts.append(f"<utilisateur>\n{msg.content}\n</utilisateur>\n")
        elif msg.role == "assistant":
            parts.append(f"<assistant>\n{msg.content}\n</assistant>\n")

    parts.append("<assistant>\n\n")
    return "\n".join(parts)


@router.post("/chat/completions")
def chat_completions(req: ChatCompletionRequest):
    prompt = format_messages_to_prompt(req.messages)

    gen_kwargs: dict = {}
    if req.temperature is not None:
        gen_kwargs["output_temperature"] = req.temperature
    if req.max_tokens is not None:
        gen_kwargs["max_output_token"] = req.max_tokens
    if req.seq_model_enable is not None:
        gen_kwargs["seq_model_enable"] = req.seq_model_enable

    res = generate(prompt=prompt, **gen_kwargs)

    # Gestion simple si le modèle n'est pas chargé
    if isinstance(res.get("result"), str) and res.get("metrics") is None:
        content = res["result"]
        completion_tokens = 0
        finish_reason = "stop"
    else:
        metrics = res.get("metrics", {}) if isinstance(res.get("metrics"), dict) else {}
        content = res.get("result", "")
        metrics = res.get("metrics", {})
        completion_tokens = int(metrics.get("tokens_generated", 0))
        finish_reason = "stop" if metrics.get("stop_reason") == "eos" else "length"

    prompt_tokens = len(prompt.split())

    return {
        "object": "chat.completion",
        "created": int(time.time()),
        "model": req.model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": content,
                },
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
        "metrics": metrics
    }