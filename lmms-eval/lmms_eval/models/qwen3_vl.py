import os
import re
import types
from typing import List, Optional, Tuple, Union

import torch
from accelerate import Accelerator, DistributedType
from loguru import logger as eval_logger
from PIL import Image
from tqdm import tqdm
from transformers import (
    AutoProcessor,
    AutoTokenizer,
    Qwen3VLForConditionalGeneration,
    Qwen3VLMoeForConditionalGeneration,
)

from lmms_eval import utils
from lmms_eval.api.instance import Instance
from lmms_eval.api.model import lmms
from lmms_eval.api.registry import register_model

try:
    from qwen_vl_utils import process_vision_info
except ImportError:
    process_vision_info = None
    eval_logger.warning(
        "Failed to import qwen_vl_utils; install it with `pip install qwen-vl-utils`"
    )


@register_model("qwen3_vl")
class Qwen3_VL(lmms):
    """Qwen3-VL evaluator with optional prefill-only GSTEP compression."""

    def __init__(
        self,
        pretrained: str = "Qwen/Qwen3-VL-8B-Instruct",
        device: Optional[str] = "cuda",
        device_map: Optional[str] = "auto",
        batch_size: Optional[Union[int, str]] = 1,
        use_cache: bool = True,
        attn_implementation: Optional[str] = None,
        min_pixels: int = 256 * 28 * 28,
        max_pixels: int = 1605632,
        max_num_frames: int = 32,
        system_prompt: Optional[str] = None,
        interleave_visuals: bool = False,
        reasoning_prompt: Optional[str] = None,
        max_length: int = 2048,
        **kwargs,
    ) -> None:
        super().__init__()
        if kwargs:
            raise ValueError(f"Unexpected model arguments: {kwargs}")
        if process_vision_info is None:
            raise ImportError("qwen-vl-utils is required for Qwen3-VL evaluation")

        valid_attn_implementations = {None, "flash_attention_2", "sdpa", "eager"}
        if attn_implementation not in valid_attn_implementations:
            raise ValueError(
                "attn_implementation must be one of "
                f"{sorted(value for value in valid_attn_implementations if value)}, "
                f"got {attn_implementation!r}"
            )

        accelerator = Accelerator()
        self.accelerator = accelerator
        self.disable_ddp_eval = os.getenv("DISABLE_DDP_EVAL", "1") == "1"
        if accelerator.num_processes > 1:
            self._device = torch.device(f"cuda:{accelerator.local_process_index}")
            self.device_map = f"cuda:{accelerator.local_process_index}"
        else:
            self._device = torch.device(device)
            self.device_map = device_map if device_map else device

        model_kwargs = {
            "dtype": torch.bfloat16,
            "device_map": self.device_map,
        }
        if attn_implementation is not None:
            model_kwargs["attn_implementation"] = attn_implementation

        is_moe = re.search(r"A\d+B", pretrained) is not None
        model_class = (
            Qwen3VLMoeForConditionalGeneration
            if is_moe
            else Qwen3VLForConditionalGeneration
        )
        self._model = model_class.from_pretrained(pretrained, **model_kwargs).eval()

        compressor = os.getenv("COMPRESSOR", "").strip().lower()
        if compressor == "gstep":
            from token_compressor.gstep.models.qwen3_vl import Qwen3VLModel_forward

            self._model.model.forward = types.MethodType(
                Qwen3VLModel_forward, self._model.model
            )
            eval_logger.success(
                "[GSTEP] Integrated with Qwen3-VL "
                f"(R_RATIO={os.getenv('R_RATIO', '0.25')}, "
                "selection=premerger_mean, serving=postmerger, "
                "deepstack=synchronized, "
                f"sigma_t={os.getenv('GSTEP_SIGMA_T', '1.0')}, "
                f"alpha={os.getenv('GSTEP_ALPHA', '0.5')}, "
                f"fps_backend={os.getenv('GSTEP_FPS_BACKEND', 'torch')})."
            )
        elif compressor:
            raise ValueError(
                f"Unsupported compressor {compressor!r}; this release provides only GSTEP"
            )

        self.max_pixels = int(max_pixels)
        self.min_pixels = int(min_pixels)
        self.max_num_frames = int(max_num_frames)
        self.reasoning_prompt = (
            reasoning_prompt.replace("\\n", "\n") if reasoning_prompt else None
        )
        self.processor = AutoProcessor.from_pretrained(
            pretrained,
            max_pixels=self.max_pixels,
            min_pixels=self.min_pixels,
        )
        self._tokenizer = AutoTokenizer.from_pretrained(pretrained)
        self.system_prompt = system_prompt
        self.interleave_visuals = interleave_visuals
        self._config = self.model.config
        self._max_length = int(max_length)
        self.batch_size_per_gpu = int(batch_size)
        self.use_cache = use_cache

        if accelerator.num_processes > 1:
            if accelerator.distributed_type not in {
                DistributedType.FSDP,
                DistributedType.MULTI_GPU,
            }:
                raise RuntimeError(
                    "Only Accelerate MULTI_GPU and FSDP evaluation are supported"
                )
            if self.disable_ddp_eval:
                if accelerator.is_local_main_process:
                    eval_logger.info(
                        f"Using {accelerator.num_processes} devices for independent "
                        "multi-process inference (DDP wrapper disabled)"
                    )
            elif accelerator.distributed_type == DistributedType.FSDP:
                self._model = accelerator.prepare(self.model)
            else:
                self._model = accelerator.prepare_model(
                    self.model, evaluation_mode=True
                )
                if accelerator.is_local_main_process:
                    eval_logger.info(
                        f"Using {accelerator.num_processes} devices with data parallelism"
                    )
            self._rank = accelerator.local_process_index
            self._world_size = accelerator.num_processes
        else:
            self._rank = 0
            self._world_size = 1

    @property
    def config(self):
        return self._config

    @property
    def tokenizer(self):
        return self._tokenizer

    @property
    def model(self):
        if hasattr(self, "accelerator"):
            return self.accelerator.unwrap_model(self._model)
        return self._model

    @property
    def eot_token_id(self):
        return self.tokenizer.eos_token_id

    @property
    def max_length(self):
        return self._max_length

    @property
    def batch_size(self):
        return self.batch_size_per_gpu

    @property
    def device(self):
        return self._device

    @property
    def rank(self):
        return self._rank

    @property
    def world_size(self):
        return self._world_size

    def loglikelihood(self, requests: List[Instance]) -> List[Tuple[float, bool]]:
        raise NotImplementedError("Loglikelihood is not implemented for Qwen3-VL")

    @staticmethod
    def _as_visual_list(visuals):
        if visuals is None:
            return []
        if isinstance(visuals, (list, tuple)):
            return list(visuals)
        return [visuals]

    def _build_messages(self, contexts, visual_list):
        batched_messages = []
        cleaned_contexts = []
        video_extensions = (".mp4", ".avi", ".mov", ".mkv", ".webm")

        for context, visuals in zip(contexts, visual_list):
            context = context.replace("<image>", "")
            if self.reasoning_prompt:
                context = context.strip() + self.reasoning_prompt
            cleaned_contexts.append(context)

            processed_visuals = []
            for visual in self._as_visual_list(visuals):
                if isinstance(visual, str) and visual.lower().endswith(
                    video_extensions
                ):
                    processed_visuals.append(
                        {
                            "type": "video",
                            "video": visual,
                            "max_pixels": self.max_pixels,
                            "min_pixels": self.min_pixels,
                            "max_frames": self.max_num_frames,
                        }
                    )
                elif isinstance(visual, Image.Image):
                    processed_visuals.append(
                        {
                            "type": "image",
                            "image": visual,
                            "max_pixels": self.max_pixels,
                            "min_pixels": self.min_pixels,
                        }
                    )

            message = []
            if self.system_prompt:
                message.append({"role": "system", "content": self.system_prompt})
            if not self.interleave_visuals:
                content = processed_visuals + [{"type": "text", "text": context}]
            else:
                placeholders = re.findall(r"<image \d+>", context)
                text_parts = re.split(r"<image \d+>", context)
                content = []
                if text_parts[0]:
                    content.append({"type": "text", "text": text_parts[0]})
                for index, placeholder in enumerate(placeholders):
                    image_index = (
                        int(re.search(r"<image (\d+)>", placeholder).group(1)) - 1
                    )
                    if processed_visuals:
                        image_index = min(image_index, len(processed_visuals) - 1)
                        content.append(processed_visuals[image_index])
                    if index + 1 < len(text_parts) and text_parts[index + 1]:
                        content.append({"type": "text", "text": text_parts[index + 1]})
            message.append({"role": "user", "content": content})
            batched_messages.append(message)

        return cleaned_contexts, batched_messages

    def generate_until(self, requests: List[Instance]) -> List[str]:
        responses = []

        def _collate(item):
            tokens = self.tokenizer.encode(item[0])
            return -len(tokens), item[0]

        progress = tqdm(
            total=len(requests),
            disable=(self.rank != 0),
            desc="Model Responding",
        )
        reordered = utils.Collator(
            [request.args for request in requests], _collate, grouping=True
        )
        chunks = reordered.get_batched(n=self.batch_size, batch_fn=None)

        for chunk in chunks:
            contexts, all_gen_kwargs, doc_to_visual, doc_ids, tasks, splits = zip(
                *chunk
            )
            visual_list = [
                visual_fn(self.task_dict[task][split][doc_id])
                for visual_fn, doc_id, task, split in zip(
                    doc_to_visual, doc_ids, tasks, splits
                )
            ]
            generation_kwargs = all_gen_kwargs[0]
            until = generation_kwargs.get(
                "until", [self.tokenizer.decode(self.eot_token_id)]
            )
            if isinstance(until, str):
                until = [until]
            elif not isinstance(until, list):
                raise ValueError("gen_kwargs['until'] must be a string or list")
            until = [item for item in until if item != "\n\n"]

            contexts, batched_messages = self._build_messages(
                list(contexts), visual_list
            )
            texts = self.processor.apply_chat_template(
                batched_messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            image_inputs, video_inputs, video_kwargs = process_vision_info(
                batched_messages,
                return_video_kwargs=True,
                image_patch_size=16,
                return_video_metadata=True,
            )

            processor_kwargs = {
                "max_pixels": self.max_pixels,
                "min_pixels": self.min_pixels,
                **(video_kwargs or {}),
            }
            # These options belong to qwen-vl-utils' media loader, not the HF
            # processor. Passing them through produces ignored-argument warnings.
            processor_kwargs.pop("max_frames", None)
            processor_kwargs.pop("nframes", None)

            video_metadata = None
            if video_inputs is not None:
                video_inputs, video_metadata = zip(*video_inputs)
                video_inputs = list(video_inputs)
                video_metadata = list(video_metadata)

            processor_inputs = {
                "text": texts,
                "images": image_inputs,
                "videos": video_inputs,
                "video_metadata": video_metadata,
                "do_resize": False,
                "return_tensors": "pt",
                **processor_kwargs,
            }
            if self.batch_size > 1:
                processor_inputs.update(padding=True, padding_side="left")
            inputs = self.processor(**processor_inputs)
            inputs = inputs.to("cuda" if self.device_map == "auto" else self.device)

            current_gen_kwargs = {
                "max_new_tokens": 128,
                "temperature": 0.0,
                "top_p": None,
                "num_beams": 1,
                **generation_kwargs,
            }
            if current_gen_kwargs["temperature"] > 0:
                current_gen_kwargs["do_sample"] = True
            else:
                current_gen_kwargs["do_sample"] = False
                current_gen_kwargs["temperature"] = None
                current_gen_kwargs["top_p"] = None
                current_gen_kwargs["top_k"] = None

            generated = self.model.generate(
                **inputs,
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.pad_token_id,
                do_sample=current_gen_kwargs["do_sample"],
                temperature=current_gen_kwargs["temperature"],
                top_p=current_gen_kwargs["top_p"],
                top_k=current_gen_kwargs.get("top_k"),
                num_beams=current_gen_kwargs["num_beams"],
                max_new_tokens=current_gen_kwargs["max_new_tokens"],
                use_cache=self.use_cache,
            )
            generated_trimmed = [
                output_ids[len(input_ids) :]
                for input_ids, output_ids in zip(inputs.input_ids, generated)
            ]
            answers = self.processor.batch_decode(
                generated_trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            for index, answer in enumerate(answers):
                for term in until:
                    if term:
                        answer = answer.split(term)[0]
                answers[index] = answer

            for answer, context in zip(answers, contexts):
                responses.append(answer)
                self.cache_hook.add_partial(
                    "generate_until", (context, generation_kwargs), answer
                )
                progress.update(1)

        responses = reordered.get_original(responses)
        progress.close()
        return responses

    def generate_until_multi_round(self, requests) -> List[str]:
        raise NotImplementedError("Multi-round generation is not implemented")
