import re
import threading

import torch
from transformers import BertTokenizerFast, T5ForConditionalGeneration

from . import MODELS


TITLE_MODEL = MODELS / "t5_title"
_TITLE_LOCK = threading.Lock()
_TITLE_BUNDLE = None
BASE_REPOSITORY = "uer/t5-small-chinese-cluecorpussmall"
BASE_REVISION = "17b1480"
SOURCE_LENGTH = 192
INFERENCE_LENGTH = 512
TARGET_LENGTH = 40
PROMPT = "根据论文摘要生成标题："
HAN_SPACE = re.compile(r"(?<=[\u3400-\u9fff])\s+|\s+(?=[\u3400-\u9fff])")
STUDY_LEAD = r"(?:本文|本研究|本试验|本实验)"
STUDY_AIM = re.compile(
    rf"^{STUDY_LEAD}(?:分别|主要|系统|重点)?对"
    r"(?P<subject>[^的，,。！？；：.!?;:\r\n]{6,20})的"
    r"(?P<aim>[^。！？；：.!?;:\r\n]{1,55}?)(?:进行了|开展了|作了)"
    r"(?:研究|分析|探讨|比较|评价)(?=[。！？；.!?;\s]|$)"
)
STUDY_OBJECT = re.compile(
    rf"^{STUDY_LEAD}?以(?P<subject>[^，,。！？；：.!?;:\r\n]{{3,22}}?)(?:为|作为)研究对象"
)
COMPOUND_AIM = re.compile(r"[^，,]{1,9}?(?:及其|以及)")


def _research_prefix(text):
    text = text.lstrip()
    aim = STUDY_AIM.match(text)
    if aim:
        subject = aim["subject"].strip()
        first_part = COMPOUND_AIM.match(aim["aim"])
        if first_part:
            opening = f"{subject}的{first_part[0]}"
            if len(opening) <= TARGET_LENGTH // 2:
                return opening
        return subject
    study_object = STUDY_OBJECT.match(text)
    return study_object["subject"].strip() if study_object else ""


def _decode_titles(input_ids, attention_mask, tokenizer, model, prefix=""):
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False) if prefix else []
    decoder_input = None
    if prefix_ids:
        start = model.config.decoder_start_token_id
        decoder_input = input_ids.new_tensor([[start, *prefix_ids]])
    end_token = model.config.eos_token_id
    with torch.inference_mode():
        generated = model.generate(
            input_ids=input_ids, attention_mask=attention_mask,
            decoder_input_ids=decoder_input,
            max_new_tokens=TARGET_LENGTH - len(prefix_ids), min_new_tokens=4 if prefix else 5,
            num_beams=5, eos_token_id=end_token, early_stopping=True, no_repeat_ngram_size=2,
        )
    continuations = generated[:, 1 + len(prefix_ids):]
    title_ids = [sequence[sequence != end_token].tolist() for sequence in continuations]
    titles = tokenizer.batch_decode(title_ids, skip_special_tokens=True)
    return [HAN_SPACE.sub("", prefix + title).strip() for title in titles]


def generate_titles(texts, tokenizer, model, device, source_length=INFERENCE_LENGTH):
    prompts = [PROMPT + text for text in texts]
    original_ids = tokenizer(prompts, padding=False)["input_ids"]
    encoded = tokenizer(
        prompts, max_length=source_length, truncation=True, padding=True, return_tensors="pt",
    )
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)
    titles = _decode_titles(input_ids, attention_mask, tokenizer, model)
    for index, text in enumerate(texts):
        prefix = _research_prefix(text)
        if prefix and prefix not in titles[index]:
            titles[index] = _decode_titles(
                input_ids[index:index + 1], attention_mask[index:index + 1], tokenizer, model, prefix,
            )[0]
    return [
        {"title": title, "truncated": len(ids) > source_length, "input_limit": source_length}
        for title, ids in zip(titles, original_ids)
    ]


def load_title_model():
    global _TITLE_BUNDLE
    if _TITLE_BUNDLE is not None:
        return _TITLE_BUNDLE
    with _TITLE_LOCK:
        if _TITLE_BUNDLE is not None:
            return _TITLE_BUNDLE
        if not (TITLE_MODEL / "model.safetensors").is_file():
            raise FileNotFoundError("标题模型尚未准备，请运行 python -m scripts.train_title")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tokenizer = BertTokenizerFast.from_pretrained(TITLE_MODEL, local_files_only=True)
        model = T5ForConditionalGeneration.from_pretrained(TITLE_MODEL, local_files_only=True).to(device)
        model.eval()
        _TITLE_BUNDLE = (tokenizer, model, device)
        return _TITLE_BUNDLE
