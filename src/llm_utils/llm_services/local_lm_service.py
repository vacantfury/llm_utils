"""
Local language model service using HuggingFace Transformers.

This service runs models locally on your hardware and automatically detects:
- MPS (Apple Silicon M1/M2/M3/M4)
- CUDA (NVIDIA GPUs)
- CPU (fallback)
"""
import os
from collections.abc import Mapping
from typing import List, Tuple, Optional, Any

from ..base_llm_service import (
    BaseLLMService, make_mechanism_error, require_unique_ids, text_or_empty_output,
)
from ..llm_model import LLMModel
from ..constants import DEFAULT_LOCAL_BATCH_SIZE
from .._logging import get_logger
from .ordered_parts import OrderedParts

try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False

logger = get_logger(__name__)


class LocalLMService(BaseLLMService):
    """
    Service for local models using HuggingFace Transformers.

    Automatically uses the best available device:
    - MPS on M4 Mac
    - CUDA on Linux cluster with NVIDIA GPUs
    - CPU as fallback
    """

    def __init__(self, model: LLMModel, **kwargs):
        """
        Initialize local LM service.

        Args:
            model: The LLM model to use
            **kwargs: Additional parameters
                - temperature (float): Sampling temperature
                - max_tokens (int): Maximum tokens to generate
                - device (str): Force specific device ('cuda', 'mps', 'cpu')
                               If not specified, auto-detects best available
                - revision (str): HF revision for both model and tokenizer
                - cache_dir (str): HF model/tokenizer cache directory
                - local_files_only (bool): Load only locally cached files
                - torch_dtype (torch.dtype or str): Override loading precision
                - chat_template_kwargs (dict): Extra tokenizer template options;
                  also accepted per chat/batch_chat call (call values win)
        """
        super().__init__(
            max_concurrency=kwargs.pop("max_concurrency", 20),
            max_retries=kwargs.pop("max_retries", 5),
            batch_poll_interval=kwargs.pop("batch_poll_interval", 30),
            batch_timeout=kwargs.pop("batch_timeout", 3600),
        )
        self.model = model
        self.temperature = kwargs.get('temperature', 0.0)
        self.max_tokens = kwargs.get('max_tokens', 4096)
        self.top_p = kwargs.get('top_p', 1.0)
        self.pretrained_kwargs = {
            key: kwargs[key] for key in ("revision", "cache_dir", "local_files_only")
            if key in kwargs
        }
        self.torch_dtype = kwargs.get("torch_dtype")
        self.chat_template_kwargs = self._validate_chat_template_kwargs(
            kwargs.get("chat_template_kwargs"))

        # Import required libraries
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
            self.torch = torch
            self.AutoModelForCausalLM = AutoModelForCausalLM
            self.AutoTokenizer = AutoTokenizer
            self.pipeline_fn = pipeline
        except ImportError:
            raise ImportError(
                "Required packages not installed. Install with: "
                "pip install 'llm_utils[local]'"
            )

        # Detect or set device
        self.device = kwargs.get('device') or self._detect_device()
        logger.info(f"Using device: {self.device}")

        # Load model and tokenizer
        logger.info(f"Loading model: {model.model_id}")
        self._load_model()
        logger.info("Model loaded successfully")
        self._warned_images = False

    def _resolved_destination(self, call_kwargs: dict):
        """Inference runs in this process."""
        return "self", "in-process local model"

    def _detect_device(self) -> str:
        """Detect best available device."""
        if self.torch.cuda.is_available():
            return "cuda"
        elif hasattr(self.torch.backends, 'mps') and self.torch.backends.mps.is_available():
            return "mps"
        else:
            return "cpu"

    def _load_model(self):
        """Load model and tokenizer."""
        model_id = self.model.model_id

        # HuggingFace token for gated models (e.g. meta-llama). Read at load
        # time — not import time — so a token exported after `import llm_utils`
        # still works; HF_TOKEN is the library's own conventional name.
        hf_token = os.getenv("HUGGINGFACE_TOKEN") or os.getenv("HF_TOKEN")
        load_kwargs = {"token": hf_token, **self.pretrained_kwargs}

        # Load tokenizer
        self.tokenizer = self.AutoTokenizer.from_pretrained(
            model_id,
            **load_kwargs,
        )

        # Set pad token if not set
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # CRITICAL: Set padding side to LEFT for decoder-only models (like Llama)
        # Right-padding can cause generation to hang or produce incorrect results
        self.tokenizer.padding_side = 'left'
        logger.info("Set tokenizer padding_side to 'left' for decoder-only model")

        # Preserve existing precision defaults unless the caller chooses one.
        if self.torch_dtype is not None:
            load_kwargs["torch_dtype"] = self.torch_dtype
        elif self.device in ("cuda", "mps"):
            load_kwargs["torch_dtype"] = self.torch.float16
        if self.device == "cuda":
            load_kwargs["device_map"] = "auto"
        self.model_instance = self.AutoModelForCausalLM.from_pretrained(
            model_id, **load_kwargs)
        if self.device != "cuda":
            self.model_instance = self.model_instance.to(self.device)

        # Create pipeline for easier generation
        # Note: Override model's default generation_config to avoid warnings
        self.model_instance.generation_config.temperature = None
        self.model_instance.generation_config.top_p = None
        self.model_instance.generation_config.do_sample = None

        # When the model was loaded with device_map="auto" (the CUDA path),
        # accelerate owns device placement and the pipeline must NOT get a
        # `device` argument — transformers raises ValueError on that combo.
        pipeline_kwargs = {}
        if getattr(self.model_instance, "hf_device_map", None) is None:
            pipeline_kwargs["device"] = self.device
        self.pipeline = self.pipeline_fn(
            "text-generation",
            model=self.model_instance,
            tokenizer=self.tokenizer,
            **pipeline_kwargs,
        )

    @staticmethod
    def _validate_chat_template_kwargs(options) -> dict:
        if options is None:
            return {}
        if not isinstance(options, Mapping):
            raise TypeError("chat_template_kwargs must be a mapping")
        # The text-generation pipeline requires a rendered string, with its
        # conversation supplied by the service rather than a template option.
        reserved = {"tokenize", "return_tensors", "return_dict", "conversation"}
        conflicts = reserved.intersection(options)
        if conflicts:
            raise ValueError(
                "chat_template_kwargs cannot override " + ", ".join(sorted(conflicts)))
        return dict(options)

    def _render_prompt(
        self,
        conv_data: Tuple[str, List[Tuple[str, Any]]],
        system_message: Optional[str],
        chat_template_kwargs: Optional[dict] = None,
    ) -> Tuple[str, str]:
        """Render one conversation to the model's prompt string.

        Instruct/chat models get their own chat template
        (``tokenizer.apply_chat_template``) so role markers match training;
        models without a template fall back to newline-joining. Images are
        not supported on the local text pipeline and are skipped with one
        warning per service instance. An ``OrderedParts`` message is its text
        parts in order, joined by a newline; its images are skipped the same way.
        """
        conv_id, messages = conv_data
        texts = []
        for message in messages:
            if isinstance(message, OrderedParts):
                text = "\n".join(message.texts)
                image = message.images or None
            else:
                text, image = message
            if image is not None and not self._warned_images:
                self._warned_images = True
                logger.warning(
                    "LocalLMService is text-only — images in conversations "
                    "are ignored")
            texts.append(text)

        template_options = chat_template_kwargs or {}
        if getattr(self.tokenizer, "chat_template", None):
            chat = []
            if system_message:
                chat.append({"role": "system", "content": system_message})
            chat.extend({"role": "user", "content": t} for t in texts)
            try:
                prompt = self.tokenizer.apply_chat_template(
                    chat, **{"add_generation_prompt": True, **template_options},
                    tokenize=False)
                if not isinstance(prompt, str):
                    raise TypeError("chat template did not return a string")
                return (conv_id, prompt)
            except Exception as e:  # noqa: BLE001 — fall back to plain join
                if template_options:
                    raise ValueError(
                        "chat template failed with explicit chat_template_kwargs") from e
                logger.warning(
                    f"apply_chat_template failed ({str(e)[:80]}) — "
                    f"falling back to plain-text prompt")
        elif template_options:
            raise ValueError(
                "chat_template_kwargs requires a tokenizer with a chat template")

        parts = ([system_message] if system_message else []) + texts
        return (conv_id, "\n".join(parts))

    def _generation_kwargs(self, temperature, top_p, max_tokens, batch_size=None):
        gen_kwargs = {
            'max_new_tokens': max_tokens,
            'pad_token_id': self.tokenizer.pad_token_id,
            'return_full_text': False,
        }
        if batch_size is not None:
            gen_kwargs['batch_size'] = batch_size
        if temperature and temperature > 0:
            gen_kwargs['do_sample'] = True
            gen_kwargs['temperature'] = temperature
            gen_kwargs['top_p'] = top_p
        else:
            gen_kwargs['do_sample'] = False
        return gen_kwargs

    def batch_chat_with_logprobs(
        self,
        conversations: List[Tuple[str, List[Tuple[str, Any]]]],
        system_message: Optional[str] = None,
        is_test: bool = False,
        top_logprobs: int = 5,
        **kwargs,
    ) -> List[Tuple[str, str, Optional[dict]]]:
        """Generate one response per prompt with OpenAI-schema token logprobs.

        Accepts the same sampling and template options as ``batch_chat``.
        Probabilities normalize HF's generation scores, including any sampling
        processors, rather than the unprocessed model logits. The first EOS
        token is included; padding after it is not. ``top_logprobs=0`` returns
        chosen-token scores without alternatives. Failures return a mechanism
        error and None for the logprob payload.
        """
        if not isinstance(top_logprobs, int) or top_logprobs < 0:
            raise ValueError("top_logprobs must be a non-negative int")
        batch_size = kwargs.get('batch_size', DEFAULT_LOCAL_BATCH_SIZE)
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive int")
        if self.device == "mps" and batch_size > 1:
            logger.info("MPS device: reducing batch_size to 1 for stability")
            batch_size = 1

        template_options = {
            **self.chat_template_kwargs,
            **self._validate_chat_template_kwargs(kwargs.get("chat_template_kwargs")),
        }
        prepared = [self._render_prompt(c, system_message, template_options)
                    for c in conversations]
        gen_kwargs = self._generation_kwargs(
            kwargs.get('temperature', self.temperature),
            kwargs.get('top_p', self.top_p),
            kwargs.get('max_tokens', self.max_tokens),
        )
        # This option belongs to the pipeline, not model.generate.
        gen_kwargs.pop('return_full_text')
        gen_kwargs.update(
            output_scores=True, return_dict_in_generate=True,
            num_beams=1, num_return_sequences=1,
        )
        eos_ids = self.model_instance.generation_config.eos_token_id
        eos_ids = set(eos_ids if isinstance(eos_ids, (list, tuple)) else [eos_ids])
        results = []
        for start in range(0, len(prepared), batch_size):
            batch = prepared[start:start + batch_size]
            try:
                inputs = self.tokenizer(
                    [prompt for _, prompt in batch], padding=True,
                    return_tensors="pt",
                ).to(self.model_instance.device)
                with self.torch.inference_mode():
                    output = self.model_instance.generate(**inputs, **gen_kwargs)
                # Every sequence starts after the padded prompt width, not
                # after its individual (unpadded) prompt length.
                generated = output.sequences[:, inputs['input_ids'].shape[1]:]
                batch_results = []
                for row, (conv_id, _) in enumerate(batch):
                    token_ids = generated[row].tolist()
                    content = []
                    for step, token_id in enumerate(token_ids):
                        scores = output.scores[step][row].float().log_softmax(dim=-1)
                        values, indices = scores.topk(
                            min(top_logprobs, scores.shape[-1]), sorted=True)
                        content.append({
                            "token": self.tokenizer.decode(
                                [token_id], clean_up_tokenization_spaces=False),
                            "logprob": scores[token_id].item(),
                            "top_logprobs": [
                                {
                                    "token": self.tokenizer.decode(
                                        [alt_id], clean_up_tokenization_spaces=False),
                                    "logprob": value,
                                }
                                for alt_id, value in zip(indices.tolist(), values.tolist())
                            ],
                        })
                        if token_id in eos_ids:
                            break
                    response_text = text_or_empty_output(
                        self.tokenizer.decode(
                            token_ids[:len(content)], skip_special_tokens=True,
                            clean_up_tokenization_spaces=False),
                        None, "", legacy_blank_only=True,
                    )
                    batch_results.append((conv_id, response_text, {"content": content}))
                for row, (_, _, payload) in enumerate(batch_results):
                    self._record_usage(
                        inputs['attention_mask'][row].sum().item(),
                        len(payload['content']), 0.0, is_test,
                    )
                results.extend(batch_results)
            except Exception as exc:
                logger.error(f"Generation with logprobs failed: {exc}")
                for conv_id, _ in batch:
                    self._record_failure(exc, is_test=is_test)
                    results.append((conv_id, make_mechanism_error(str(exc)), None))
        return results

    def batch_chat(
        self,
        conversations: List[Tuple[str, List[Tuple[str, Any]]]],
        system_message: Optional[str] = None,
        is_test: bool = False,
        **kwargs
    ) -> List[Tuple[str, str]]:
        """
        Generate responses for multiple chat conversations using GPU batch inference.

        Note: the local text pipeline does not support images — any image in a
        conversation is skipped (one warning per service instance).

        Args:
            conversations: List of (id, messages) tuples, where messages is
                a list of (prompt, image) tuples or ``OrderedParts``.
            **kwargs: Additional parameters (temperature, max_tokens, top_p,
                batch_size, chat_template_kwargs). Explicit template options
                raise on rendering failure instead of falling back to plain text.

        Returns:
            List of (id, response) tuples. On errors, returns (id, mechanism-error string).
        """
        temperature = kwargs.get('temperature', self.temperature)
        max_tokens = kwargs.get('max_tokens', self.max_tokens)
        top_p = kwargs.get('top_p', self.top_p)
        batch_size = kwargs.get('batch_size', DEFAULT_LOCAL_BATCH_SIZE)

        # Results are kept by id: a repeated id is refused before generating.
        conversations = list(conversations)
        require_unique_ids(conversations)

        # MPS workaround: force batch_size=1 to avoid hanging
        if self.device == "mps" and batch_size > 1:
            logger.info("MPS device: reducing batch_size to 1 for stability")
            batch_size = 1

        template_options = {
            **self.chat_template_kwargs,
            **self._validate_chat_template_kwargs(kwargs.get("chat_template_kwargs")),
        }
        prepared = [self._render_prompt(c, system_message, template_options)
                    for c in conversations]
        conv_ids = [cid for cid, _ in prepared]
        formatted_conversations = [conv for _, conv in prepared]
        total_conversations = len(formatted_conversations)

        # Results collected per id as they complete — the sequential fallback
        # below only re-runs conversations NOT already completed, so nothing
        # is generated or usage-recorded twice.
        done: dict = {}

        pbar = None
        try:
            logger.info(
                f"Running batch inference on {total_conversations} conversations "
                f"(device: {self.device}, batch_size: {batch_size})")

            if TQDM_AVAILABLE and total_conversations:
                pbar = tqdm(
                    total=total_conversations,
                    desc=f"GPU Batch Inference ({self.device})",
                    unit="conv",
                    bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]'
                )

            for i in range(0, total_conversations, batch_size):
                batch_end = min(i + batch_size, total_conversations)
                batch_ids = conv_ids[i:batch_end]
                batch_conversations = formatted_conversations[i:batch_end]

                gen_kwargs = self._generation_kwargs(
                    temperature, top_p, max_tokens, batch_size)
                batch_outputs = self.pipeline(batch_conversations, **gen_kwargs)

                if len(batch_outputs) != len(batch_ids):
                    raise RuntimeError(
                        f"pipeline returned {len(batch_outputs)} outputs for "
                        f"{len(batch_ids)} prompts")

                for conv_id, output, conv_text in zip(
                        batch_ids, batch_outputs, batch_conversations):
                    response_text = text_or_empty_output(
                        output[0]['generated_text'], None, "",
                        legacy_blank_only=True)
                    # Track usage via tokenizer (cost=0 for local)
                    in_tok = len(self.tokenizer.encode(conv_text))
                    out_tok = len(self.tokenizer.encode(response_text))
                    self._record_usage(in_tok, out_tok, 0.0, is_test)
                    done[conv_id] = response_text

                if pbar:
                    pbar.update(len(batch_ids))

            if pbar:
                pbar.close()
            return [(cid, done[cid]) for cid in conv_ids]

        except Exception as e:
            if pbar:
                pbar.close()

            # Fallback: sequential processing of the conversations that did
            # NOT complete in the batch pass (completed ones keep their
            # results — re-running them would double compute AND double the
            # recorded usage).
            remaining = [(cid, conv) for cid, conv in prepared if cid not in done]
            logger.warning(
                f"Batch inference failed: {e}. Falling back to sequential "
                f"processing of {len(remaining)} remaining conversations.")

            iterator = remaining
            if TQDM_AVAILABLE and remaining:
                iterator = tqdm(
                    remaining,
                    desc="Sequential Inference (fallback)",
                    unit="conv"
                )

            for conv_id, formatted_conv in iterator:
                try:
                    gen_kwargs = self._generation_kwargs(
                        temperature, top_p, max_tokens)
                    output = self.pipeline(formatted_conv, **gen_kwargs)
                    response_text = text_or_empty_output(
                        output[0]['generated_text'], None, "",
                        legacy_blank_only=True)
                    # Track usage via tokenizer (cost=0 for local)
                    in_tok = len(self.tokenizer.encode(formatted_conv))
                    out_tok = len(self.tokenizer.encode(response_text))
                    self._record_usage(in_tok, out_tok, 0.0, is_test)
                    done[conv_id] = response_text
                except Exception as e2:
                    # Final outcome (the batch pass already failed): one row.
                    self._record_failure(e2, is_test=is_test)
                    logger.error(
                        f"Generation error for conversation {conv_id}: {str(e2)}")
                    done[conv_id] = make_mechanism_error(str(e2))

            return [(cid, done[cid]) for cid in conv_ids]
