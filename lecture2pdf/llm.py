"""Клиенты к локальной LLM: Ollama (по умолчанию), MLX, CUDA и vLLM.

Поддерживаемые Gemma 4 и Qwen 3.6 мультимодальны, поэтому слайд можно
отдавать картинкой —
это заметно лучше OCR на формулах и графиках. Через Ollama это работает
из коробки; для MLX нужен mlx-vlm, и если его нет, класс честно откатывается
на текстовый режим (модель получит только OCR слайда и расшифровку).
"""

from __future__ import annotations

import base64
import io
import json
import logging
import re
from pathlib import Path
from typing import Callable, Iterable, Protocol

import httpx

from .config import Settings
from .support import require_supported_llm
from .utils import ensure_lzma

log = logging.getLogger("lecture2pdf.llm")

TokenFn = Callable[[str], None]
THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)
VLLM_CONTEXT_RE = re.compile(
    r"maximum context length is ([\d,]+) tokens.*?prompt contains at least ([\d,]+) input tokens",
    re.DOTALL,
)


class LLMError(RuntimeError):
    pass


def _vllm_retry_max_tokens(error_text: str, requested: int) -> int | None:
    """Fit generation into vLLM's context after an exact token-count rejection."""
    match = VLLM_CONTEXT_RE.search(error_text or "")
    if not match:
        return None
    context = int(match.group(1).replace(",", ""))
    prompt = int(match.group(2).replace(",", ""))
    # Multimodal preprocessing can add a handful of image placeholder tokens
    # between validation attempts. Keep a real cushion instead of fitting to
    # the single-token boundary reported by the first rejection.
    fitted = context - prompt - 256
    if fitted < 64 or fitted >= requested:
        return None
    return fitted


def _drop_last_vllm_image(messages: list[dict]) -> bool:
    """Drop one vision block while leaving its OCR/reference text intact."""
    for message in reversed(messages):
        content = message.get("content")
        if not isinstance(content, list):
            continue
        image_positions = [
            i for i, block in enumerate(content)
            if isinstance(block, dict) and block.get("type") == "image_url"
        ]
        if not image_positions:
            continue
        content.pop(image_positions[-1])
        return True
    return False


def _trim_largest_vllm_text(messages: list[dict], remove_chars: int = 4000) -> bool:
    """Remove a middle transcript span while preserving instructions and ending context."""
    candidates: list[tuple[int, list | dict, int | str, str]] = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            candidates.append((len(content), message, "content", content))
        elif isinstance(content, list):
            for i, block in enumerate(content):
                if isinstance(block, dict) and block.get("type") == "text":
                    value = block.get("text")
                    if isinstance(value, str):
                        candidates.append((len(value), content, i, value))
    if not candidates:
        return False
    length, owner, key, value = max(candidates, key=lambda item: item[0])
    if length <= remove_chars + 2000:
        return False
    left = (length - remove_chars) * 2 // 3
    shortened = value[:left] + "\n[…часть расшифровки сокращена из-за окна контекста…]\n" + value[left + remove_chars :]
    if isinstance(owner, list):
        owner[int(key)]["text"] = shortened
    else:
        owner[str(key)] = shortened
    return True


# --------------------------------------------------------------------------- #
# Картинки
# --------------------------------------------------------------------------- #
def encode_image(path: Path, max_width: int) -> str:
    """JPEG в base64 с ограничением по ширине — экономит prefill на десятках слайдов."""
    from PIL import Image

    with Image.open(path) as img:
        img = img.convert("RGB")
        if img.width > max_width:
            height = round(img.height * max_width / img.width)
            img = img.resize((max_width, height), Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def strip_thinking(text: str) -> str:
    text = THINK_RE.sub("", text)
    # незакрытый <think> при обрыве генерации
    if "<think>" in text and "</think>" not in text:
        text = text.split("<think>", 1)[0]
    return text.strip()


# --------------------------------------------------------------------------- #
# Интерфейс
# --------------------------------------------------------------------------- #
class LLMClient(Protocol):
    def chat(
        self,
        messages: list[dict],
        images: list[Path] | None = None,
        max_tokens: int | None = None,
        on_token: TokenFn | None = None,
    ) -> str: ...

    def check(self) -> str: ...


# --------------------------------------------------------------------------- #
# Ollama
# --------------------------------------------------------------------------- #
class OllamaClient:
    def __init__(self, cfg: Settings):
        self.cfg = cfg
        self.host = cfg.ollama_host.rstrip("/")
        self.model = cfg.ollama_model
        # часть сборок не принимает параметр think — узнаём это по первой ошибке
        self._think_ok = True

    # ---- служебное ----
    def list_models(self) -> list[str]:
        try:
            r = httpx.get(f"{self.host}/api/tags", timeout=10.0)
            r.raise_for_status()
        except httpx.HTTPError as exc:
            raise LLMError(f"Ollama не отвечает на {self.host}: {exc}") from exc
        return sorted(m["name"] for m in r.json().get("models", []))

    def check(self) -> str:
        models = self.list_models()
        if self.model in models:
            return f"OK: {self.model}"
        base = self.model.split(":")[0]
        near = [m for m in models if m.split(":")[0] == base]
        if near:
            return f"модели «{self.model}» нет, но есть похожие: {', '.join(near)}"
        raise LLMError(
            f"Модель «{self.model}» не скачана.\n"
            f"Выполните: ollama pull {self.model}\n"
            f"Установлены: {', '.join(models) or '—'}"
        )

    # ---- генерация ----
    def chat(
        self,
        messages: list[dict],
        images: list[Path] | None = None,
        max_tokens: int | None = None,
        on_token: TokenFn | None = None,
    ) -> str:
        payload_messages = [dict(m) for m in messages]
        if images:
            encoded = [encode_image(p, self.cfg.vision_max_width) for p in images]
            for msg in reversed(payload_messages):
                if msg["role"] == "user":
                    msg["images"] = encoded
                    break

        body = {
            "model": self.model,
            "messages": payload_messages,
            "stream": True,
            "options": {
                "num_ctx": self.cfg.num_ctx,
                "temperature": self.cfg.temperature,
                "num_predict": max_tokens or self.cfg.max_tokens,
            },
        }
        if self._think_ok:
            body["think"] = bool(self.cfg.thinking)

        try:
            return self._stream(body, on_token)
        except LLMError as exc:
            if self._think_ok and "think" in str(exc).lower():
                log.warning("модель не поддерживает параметр think, повторяю без него")
                self._think_ok = False
                body.pop("think", None)
                return self._stream(body, on_token)
            raise

    def _stream(self, body: dict, on_token: TokenFn | None) -> str:
        chunks: list[str] = []
        try:
            with httpx.stream(
                "POST",
                f"{self.host}/api/chat",
                json=body,
                timeout=httpx.Timeout(self.cfg.llm_timeout, connect=15.0),
            ) as response:
                if response.status_code >= 400:
                    detail = response.read().decode("utf-8", "replace")
                    raise LLMError(f"Ollama {response.status_code}: {detail[:500]}")
                for line in response.iter_lines():
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if "error" in data:
                        raise LLMError(f"Ollama: {data['error']}")
                    piece = (data.get("message") or {}).get("content") or ""
                    if piece:
                        chunks.append(piece)
                        if on_token:
                            on_token(piece)
                    if data.get("done"):
                        break
        except httpx.HTTPError as exc:
            raise LLMError(f"Ошибка связи с Ollama: {exc}") from exc
        return strip_thinking("".join(chunks))


# --------------------------------------------------------------------------- #
# MLX
# --------------------------------------------------------------------------- #
_MLX_CACHE: dict[str, tuple] = {}


class MLXClient:
    """Локальный запуск через mlx-lm / mlx-vlm.

    Модель держим в модульном кэше: перезагружать 20 ГБ на каждый раздел — не вариант.
    """

    def __init__(self, cfg: Settings):
        self.cfg = cfg
        self.model_id = cfg.mlx_model
        self.vision_ok = False

    # ---- загрузка ----
    def _load_text(self):
        key = f"text::{self.model_id}"
        if key not in _MLX_CACHE:
            try:
                from mlx_lm import load
            except ImportError as exc:
                raise LLMError(
                    "mlx-lm не установлен: uv sync --extra mlx"
                ) from exc
            log.info("загружаю MLX-модель %s", self.model_id)
            _MLX_CACHE[key] = load(self.model_id)
        return _MLX_CACHE[key]

    def _load_vlm(self):
        key = f"vlm::{self.model_id}"
        if key not in _MLX_CACHE:
            from mlx_vlm import load as vlm_load  # может отсутствовать — ловим выше

            log.info("загружаю MLX-VLM модель %s", self.model_id)
            _MLX_CACHE[key] = vlm_load(self.model_id)
        return _MLX_CACHE[key]

    def check(self) -> str:
        try:
            import mlx_lm  # noqa: F401
        except ImportError as exc:
            raise LLMError("mlx-lm не установлен: uv sync --extra mlx") from exc
        if self.cfg.use_vision:
            try:
                import mlx_vlm  # noqa: F401
            except ImportError:
                return (
                    f"{self.model_id}: mlx-vlm не установлен — слайды пойдут "
                    "только текстом (OCR). Для картинок: uv sync --extra mlx-vision "
                    "или бэкенд Ollama"
                )
        return f"OK: {self.model_id}"

    # ---- генерация ----
    def chat(
        self,
        messages: list[dict],
        images: list[Path] | None = None,
        max_tokens: int | None = None,
        on_token: TokenFn | None = None,
    ) -> str:
        if images and self.cfg.use_vision:
            try:
                return self._chat_vision(messages, images, max_tokens, on_token)
            except Exception as exc:  # noqa: BLE001 — падать из-за картинок не хочется
                log.warning("MLX vision недоступен (%s), продолжаю текстом", exc)
        return self._chat_text(messages, max_tokens, on_token)

    def _apply_template(self, tokenizer, messages: list[dict]) -> str:
        kwargs = {"add_generation_prompt": True, "tokenize": False}
        try:
            return tokenizer.apply_chat_template(
                messages, enable_thinking=bool(self.cfg.thinking), **kwargs
            )
        except TypeError:
            return tokenizer.apply_chat_template(messages, **kwargs)

    def _chat_text(
        self, messages: list[dict], max_tokens: int | None, on_token: TokenFn | None
    ) -> str:
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler

        model, tokenizer = self._load_text()
        prompt = self._apply_template(tokenizer, messages)
        sampler = make_sampler(temp=self.cfg.temperature)
        chunks: list[str] = []
        for response in stream_generate(
            model,
            tokenizer,
            prompt,
            max_tokens=max_tokens or self.cfg.max_tokens,
            sampler=sampler,
        ):
            piece = response.text
            chunks.append(piece)
            if on_token:
                on_token(piece)
        return strip_thinking("".join(chunks))

    def _chat_vision(
        self,
        messages: list[dict],
        images: list[Path],
        max_tokens: int | None,
        on_token: TokenFn | None,
    ) -> str:
        from mlx_vlm import generate as vlm_generate
        from mlx_vlm.prompt_utils import apply_chat_template

        model, processor = self._load_vlm()
        config = getattr(model, "config", None)
        prompt = apply_chat_template(
            processor, config, messages, num_images=len(images)
        )
        result = vlm_generate(
            model,
            processor,
            prompt,
            [str(p) for p in images],
            max_tokens=max_tokens or self.cfg.max_tokens,
            temperature=self.cfg.temperature,
            verbose=False,
        )
        text = result if isinstance(result, str) else getattr(result, "text", str(result))
        if on_token:
            on_token(text)
        self.vision_ok = True
        return strip_thinking(text)


# --------------------------------------------------------------------------- #
# Hugging Face + CUDA
# --------------------------------------------------------------------------- #
_HF_CACHE: dict[str, tuple] = {}


class HFClient:
    """Модель из кэша Hugging Face через transformers.

    Путь для машин с NVIDIA: там, где Ollama или MLX не подходят — нужны
    веса, которых нет в реестре Ollama, своя квантизация или конкретная
    ревизия репозитория.

    Модель держим в модульном кэше: перезагружать десятки гигабайт на каждый
    раздел бессмысленно.
    """

    def __init__(self, cfg: Settings):
        self.cfg = cfg
        self.model_id = cfg.hf_model

    # ---- служебное ----
    def _device_note(self) -> str:
        import torch

        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            total = torch.cuda.get_device_properties(0).total_memory / 1e9
            return f"CUDA: {name}, {total:.0f} ГБ"
        if torch.backends.mps.is_available():
            return "CUDA не найдена, будет MPS (медленнее, чем MLX)"
        return "ни CUDA, ни MPS — счёт пойдёт на процессоре, это очень долго"

    def check(self) -> str:
        if not self.model_id:
            raise LLMError(
                "Не выбрана модель. Скачайте её и обновите страницу:\n"
                "uv run hf download Qwen/Qwen3.6-35B-A3B"
            )
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except ImportError as exc:
            raise LLMError(
                "transformers не установлен: uv sync --extra cuda"
            ) from exc

        note = self._device_note()
        quantization = self.cfg.hf_quantization
        if quantization != "bf16":
            try:
                import bitsandbytes  # noqa: F401
            except ImportError:
                return (
                    f"{self.model_id}: {quantization}-загрузка выбрана, но bitsandbytes "
                    f"не установлен — веса пойдут в bf16. {note}"
                )
        if not note.startswith("CUDA"):
            return f"{self.model_id}: {note}"
        return f"OK: {self.model_id} ({note})"

    # ---- загрузка ----
    def _load(self, vision: bool):
        # torchvision imports stdlib lzma while constructing Gemma4Processor;
        # minimal CUDA images may only provide the binary-compatible backport.
        ensure_lzma()
        quantization = self.cfg.hf_quantization
        key = f"{'vlm' if vision else 'lm'}::{self.model_id}::{quantization}"
        if key in _HF_CACHE:
            return _HF_CACHE[key]

        # Мультимодальная модель умеет обслуживать и обычные текстовые запросы.
        # После первого запроса со слайдом не загружаем те же десятки гигабайт
        # повторно ради аннотации или раздела без картинок.
        if not vision:
            vision_key = f"vlm::{self.model_id}::{quantization}"
            if vision_key in _HF_CACHE:
                _HF_CACHE[key] = _HF_CACHE[vision_key]
                return _HF_CACHE[key]

        import torch
        from transformers import AutoProcessor, AutoTokenizer

        kwargs: dict = {"dtype": torch.bfloat16, "device_map": self.cfg.hf_device}
        if quantization == "int4":
            try:
                from transformers import BitsAndBytesConfig

                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_quant_type="nf4",
                )
                kwargs.pop("dtype")
            except ImportError:
                log.warning("bitsandbytes недоступен, гружу в bf16")
        elif quantization == "int8":
            try:
                from transformers import BitsAndBytesConfig

                kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
            except ImportError:
                log.warning("bitsandbytes недоступен, гружу в bf16")

        log.info(
            "загружаю %s (%s, %s)",
            self.model_id,
            "vision" if vision else "text",
            quantization,
        )
        if vision:
            from transformers import AutoModelForImageTextToText

            model = AutoModelForImageTextToText.from_pretrained(self.model_id, **kwargs)
            handler = AutoProcessor.from_pretrained(self.model_id)
        else:
            from transformers import AutoModelForCausalLM

            model = AutoModelForCausalLM.from_pretrained(self.model_id, **kwargs)
            handler = AutoTokenizer.from_pretrained(self.model_id)

        model.eval()
        _HF_CACHE[key] = (model, handler)
        return _HF_CACHE[key]

    # ---- генерация ----
    def chat(
        self,
        messages: list[dict],
        images: list[Path] | None = None,
        max_tokens: int | None = None,
        on_token: TokenFn | None = None,
    ) -> str:
        vision = bool(images) and self.cfg.use_vision
        model, handler = self._load(vision)
        payload = self._to_multimodal(messages, images) if vision else messages

        template_kwargs = {"add_generation_prompt": True}
        try:
            inputs = handler.apply_chat_template(
                payload,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                enable_thinking=bool(self.cfg.thinking),
                **template_kwargs,
            )
        except TypeError:
            inputs = handler.apply_chat_template(
                payload, tokenize=True, return_dict=True, return_tensors="pt", **template_kwargs
            )
        inputs = inputs.to(model.device)

        return self._generate(model, handler, inputs, max_tokens, on_token)

    @staticmethod
    def _to_multimodal(messages: list[dict], images: list[Path] | None) -> list[dict]:
        """Картинки кладём в последнее сообщение пользователя блоками контента."""
        payload = [dict(m) for m in messages]
        for message in reversed(payload):
            if message["role"] == "user":
                message["content"] = [
                    {"type": "image", "url": str(path)} for path in (images or [])
                ] + [{"type": "text", "text": message["content"]}]
                break
        return payload

    def _generate(self, model, handler, inputs, max_tokens: int | None, on_token) -> str:
        import threading

        import torch
        from transformers import TextIteratorStreamer

        tokenizer = getattr(handler, "tokenizer", handler)
        streamer = TextIteratorStreamer(
            tokenizer, skip_prompt=True, skip_special_tokens=True
        )
        kwargs = dict(
            **inputs,
            max_new_tokens=max_tokens or self.cfg.max_tokens,
            do_sample=self.cfg.temperature > 0,
            temperature=max(self.cfg.temperature, 1e-4),
            streamer=streamer,
        )
        thread = threading.Thread(
            target=lambda: torch.inference_mode()(model.generate)(**kwargs), daemon=True
        )
        thread.start()

        chunks: list[str] = []
        for piece in streamer:
            chunks.append(piece)
            if on_token:
                on_token(piece)
        thread.join()
        return strip_thinking("".join(chunks))


# --------------------------------------------------------------------------- #
# vLLM OpenAI-compatible server
# --------------------------------------------------------------------------- #
class VLLMClient:
    """Thin HTTP client for a separately managed vLLM server.

    Keeping the server out of this process lets vLLM own the GPU and batch
    requests arriving from several section workers continuously.
    """

    def __init__(self, cfg: Settings):
        self.cfg = cfg
        self.model_id = cfg.hf_model
        self.base_url = cfg.vllm_base_url.rstrip("/")
        self.headers = {
            "Authorization": f"Bearer {cfg.vllm_api_key or 'EMPTY'}",
            "Content-Type": "application/json",
        }

    def check(self) -> str:
        if not self.model_id:
            raise LLMError("Не выбрана Hugging Face модель для vLLM")
        try:
            response = httpx.get(
                f"{self.base_url}/models", headers=self.headers, timeout=10.0
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise LLMError(f"vLLM не отвечает на {self.base_url}: {exc}") from exc
        available = [item.get("id", "") for item in response.json().get("data", [])]
        if self.model_id not in available:
            raise LLMError(
                f"vLLM обслуживает {', '.join(available) or 'неизвестную модель'}, "
                f"а выбрана {self.model_id}"
            )
        return f"OK: {self.model_id} через {self.base_url}"

    def _messages(self, messages: list[dict], images: list[Path] | None) -> list[dict]:
        payload = [dict(message) for message in messages]
        if not images or not self.cfg.use_vision:
            return payload
        blocks = [
            {
                "type": "image_url",
                "image_url": {
                    "url": "data:image/jpeg;base64,"
                    + encode_image(path, self.cfg.vision_max_width)
                },
            }
            for path in images
        ]
        for message in reversed(payload):
            if message["role"] == "user":
                content = message["content"]
                message["content"] = blocks + [
                    {"type": "text", "text": content if isinstance(content, str) else str(content)}
                ]
                break
        return payload

    def chat(
        self,
        messages: list[dict],
        images: list[Path] | None = None,
        max_tokens: int | None = None,
        on_token: TokenFn | None = None,
    ) -> str:
        body = {
            "model": self.model_id,
            "messages": self._messages(messages, images),
            "max_tokens": max_tokens or self.cfg.max_tokens,
            "temperature": self.cfg.temperature,
            "top_p": 1.0,
            "top_k": -1,
            "stream": True,
            "chat_template_kwargs": {"enable_thinking": bool(self.cfg.thinking)},
        }
        try:
            for attempt in range(5):
                chunks: list[str] = []
                with httpx.stream(
                    "POST",
                    f"{self.base_url}/chat/completions",
                    headers=self.headers,
                    json=body,
                    timeout=self.cfg.llm_timeout,
                ) as response:
                    if response.status_code >= 400:
                        error_text = response.read().decode("utf-8", errors="replace")
                        fitted = _vllm_retry_max_tokens(error_text, int(body["max_tokens"]))
                        if attempt < 4 and fitted is not None:
                            if _drop_last_vllm_image(body["messages"]):
                                log.warning(
                                    "vLLM prompt почти заполнил контекст; повторяю без последней "
                                    "картинки (OCR и ссылка на слайд сохранены)"
                                )
                                continue
                            if _trim_largest_vllm_text(body["messages"]):
                                log.warning(
                                    "vLLM prompt почти заполнил контекст; сокращаю среднюю часть "
                                    "расшифровки на 4000 символов"
                                )
                                continue
                            log.warning(
                                "vLLM prompt почти заполнил контекст; уменьшаю max_tokens %d -> %d",
                                body["max_tokens"], fitted,
                            )
                            body["max_tokens"] = fitted
                            continue
                    response.raise_for_status()
                    for line in response.iter_lines():
                        if not line.startswith("data: "):
                            continue
                        data = line[6:]
                        if data == "[DONE]":
                            break
                        event = json.loads(data)
                        choices = event.get("choices") or []
                        piece = choices[0].get("delta", {}).get("content") if choices else None
                        if not piece:
                            continue
                        chunks.append(piece)
                        if on_token:
                            on_token(piece)
                return strip_thinking("".join(chunks))
        except (httpx.HTTPError, json.JSONDecodeError) as exc:
            raise LLMError(f"Ошибка запроса к vLLM: {exc}") from exc
        raise LLMError("vLLM не вернул ответ после повторного запроса")


# --------------------------------------------------------------------------- #
def make_client(cfg: Settings) -> LLMClient:
    try:
        require_supported_llm(cfg.llm_model_id)
    except ValueError as exc:
        raise LLMError(str(exc)) from exc
    if cfg.llm_backend == "mlx":
        return MLXClient(cfg)
    if cfg.llm_backend == "cuda":
        return HFClient(cfg)
    if cfg.llm_backend == "vllm":
        return VLLMClient(cfg)
    return OllamaClient(cfg)


def supports_vision(cfg: Settings) -> bool:
    if not cfg.use_vision:
        return False
    if cfg.llm_backend == "ollama":
        return True
    if cfg.llm_backend in {"cuda", "vllm"}:
        if cfg.llm_backend == "vllm":
            return True
        try:
            from transformers import AutoModelForImageTextToText  # noqa: F401
        except ImportError:
            return False
        return True
    try:
        import mlx_vlm  # noqa: F401
    except ImportError:
        return False
    return True
