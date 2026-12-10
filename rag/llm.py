"""Pick the language model: OpenAI when a key is set, otherwise a free local Hugging Face model."""

from __future__ import annotations

from langchain_core.language_models import BaseLanguageModel

from rag.config import Settings


def get_llm(settings: Settings) -> BaseLanguageModel:
    if settings.llm_backend == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=settings.openai_model,
            api_key=settings.openai_api_key,
            temperature=0,
        )

    from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

    pipeline = HuggingFacePipeline.from_model_id(
        model_id=settings.local_llm,
        task="text-generation",
        # "auto" keeps the checkpoint's own precision (bfloat16 for Qwen2.5), which
        # halves memory versus float32 so it fits small free-tier cloud machines.
        model_kwargs={"dtype": "auto", "low_cpu_mem_usage": True},
        pipeline_kwargs={
            "max_new_tokens": settings.max_new_tokens,
            "do_sample": False,
            "return_full_text": False,
        },
    )
    # Wrap in the chat interface so the model's own chat template is applied
    # (instruct models answer and stop cleanly instead of rambling).
    return ChatHuggingFace(llm=pipeline)
