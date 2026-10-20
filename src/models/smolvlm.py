import hashlib
import json

import mlx.core as mx
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import get_model_path, load_model
from transformers import AutoTokenizer
from transformers.models.idefics3 import Idefics3Processor
from transformers.models.idefics3.image_processing_pil_idefics3 import Idefics3ImageProcessorPil

from src.engine.request import Media
from src.models.base import ModelAdapter, materialize

VLM_NAME = "HuggingFaceTB/SmolVLM-500M-Instruct"


def load_vlm(name=VLM_NAME):
    path = get_model_path(name)
    model = load_model(path)
    processor = Idefics3Processor(
        image_processor=Idefics3ImageProcessorPil.from_pretrained(path),
        tokenizer=AutoTokenizer.from_pretrained(path),
        image_seq_len=json.loads((path / "processor_config.json").read_text())["image_seq_len"],
        chat_template=json.loads((path / "chat_template.json").read_text())["chat_template"],
    )
    return model, processor


class SmolVLMAdapter(ModelAdapter):
    def __init__(self, name=VLM_NAME):
        self.model, self.processor = load_vlm(name)
        materialize(self.model)
        self.tokenizer = self.processor.tokenizer
        self.image_token = self.model.config.image_token_index
        self.global_token = self.tokenizer.convert_tokens_to_ids("<global-img>")
        self.eos_token = self.processor.tokenizer.convert_tokens_to_ids("<end_of_utterance>")

    @property
    def layers(self):
        return self.model.language_model.layers

    def prepare(self, prompt, media=()):
        kinds = {item["type"] for item in media}
        for kind in sorted(kinds - {"image", "frame"}):
            raise NotImplementedError(f"{type(self).__name__} can't take {kind}")
        if kinds == {"image", "frame"}:
            raise NotImplementedError(f"{type(self).__name__} can't mix images and frames in one request")
        images = [item["data"] for item in media]
        text = apply_chat_template(self.processor, self.model.config, prompt, num_images=len(images))
        inputs = self.processor(text=[text], images=[images] if images else None, return_tensors="np",
                                add_special_tokens=False, do_image_splitting="frame" not in kinds)
        ids = inputs["input_ids"][0].tolist()
        return ids, self._split(ids, inputs["pixel_values"][0], images) if images else []

    def layout(self, prompt, keys):
        text = apply_chat_template(self.processor, self.model.config, prompt, num_images=len(keys))
        block = self.processor.replace_image_token({"rows": [[0] * len(keys)], "cols": [[0] * len(keys)]}, 0)
        first, *rest = text.split(self.processor.image_token)
        ids = self.tokenizer(first + "".join(block + part for part in rest), add_special_tokens=False)["input_ids"]
        return ids, [Media(positions=group, key=key, pieces=len(group) // self.processor.image_seq_len)
                     for key, group in zip(keys, self._groups(ids))]

    def _groups(self, ids):
        per_view = self.processor.image_seq_len
        placeholders = [i for i, t in enumerate(ids) if t == self.image_token]
        ends = [i + 1 + per_view for i, t in enumerate(ids) if t == self.global_token]
        groups, start = [], 0
        for end in ends:
            groups.append([p for p in placeholders if start <= p < end])
            start = end
        return groups

    def _split(self, ids, views, images):
        items, first = [], 0
        for image, positions in zip(images, self._groups(ids)):
            count = len(positions) // self.processor.image_seq_len
            items.append(Media(positions=positions, data=views[first:first + count], key=self._key(image)))
            first += count
        return items

    def _key(self, image):
        return hashlib.blake2b(f"{image.mode}{image.size}".encode() + image.tobytes()).hexdigest()

    def encode(self, media, start, end):
        per_piece = len(media.positions) // media.pieces
        placeholders = mx.array([[self.image_token] * ((end - start) * per_piece)])
        return self.model.get_input_embeddings(placeholders, mx.array(media.data[start:end])[None]).inputs_embeds[0]

    def embed_tokens(self, token_ids):
        return self.model.language_model.embed_tokens(mx.array(token_ids))[None]

    def prefill(self, vectors, cache):
        return self.model.language_model(None, inputs_embeds=vectors, cache=cache).logits

    def decode(self, token_ids, cache):
        return self.model.language_model(mx.array(token_ids), cache=cache, mask=cache[0].make_mask(1)).logits
