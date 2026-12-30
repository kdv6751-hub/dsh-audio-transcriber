#!/usr/bin/env python3
"""Audio transcription + speaker diarization worker for dsh-audio-transcriber."""
import argparse
import gc
import json
import os
import platform
import re
import sys
import time
import urllib.request
import wave
from collections import Counter

import numpy as np


def log(msg):
    print("[audio-transcriber] " + str(msg), file=sys.stderr, flush=True)


def parse_bool(value):
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "on", "да", "вкл"):
        return True
    if text in ("0", "false", "no", "off", "нет", "выкл"):
        return False
    raise argparse.ArgumentTypeError("ожидалось true или false, получено: %r" % value)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--result", required=True)
    ap.add_argument("--seg-model", required=True)
    ap.add_argument("--embed-model", required=True)
    ap.add_argument("--model", default="Systran/faster-whisper-large-v3")
    ap.add_argument("--mlx-model", default="mlx-community/whisper-large-v3-mlx")
    ap.add_argument("--backend", default="auto", choices=["auto", "mlx", "faster-whisper"])
    ap.add_argument("--language", default="ru")
    ap.add_argument("--num-speakers", type=int, default=0)
    ap.add_argument("--threshold", type=float, default=0.0)
    ap.add_argument("--compute-type", default="int8")
    ap.add_argument("--cpu-threads", type=int, default=8)
    ap.add_argument("--prompt", default="")
    ap.add_argument("--source-name", default="")
    ap.add_argument("--voice-names", default="")
    ap.add_argument("--template-file", default="")
    ap.add_argument("--summary-mode", default="llm", choices=["llm", "extractive"])
    ap.add_argument("--llm-model", default="qwen3.5:4b-64k")
    ap.add_argument("--llm-url", default="http://127.0.0.1:11434")
    ap.add_argument("--llm-timeout", type=float, default=240.0)
    ap.add_argument("--llm-max-chars", type=int, default=70000)
    ap.add_argument("--include-transcript", type=parse_bool, default=True)
    ap.add_argument("--include-timestamps", type=parse_bool, default=False)
    return ap.parse_args()


def fmt(t):
    t = max(0.0, float(t))
    h = int(t // 3600)
    m = int(t % 3600 // 60)
    s = t % 60
    return "%02d:%02d:%06.3f" % (h, m, s)


def fmt_short(t):
    t = max(0.0, float(t))
    return "%d:%02d" % (int(t // 60), int(t % 60))


def fmt_clock(t):
    t = max(0.0, float(t))
    h = int(t // 3600)
    m = int(t % 3600 // 60)
    s = int(t % 60)
    if h:
        return "%d:%02d:%02d" % (h, m, s)
    return "%d:%02d" % (m, s)


def load_wav16k(path):
    with wave.open(path, "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        width = wf.getsampwidth()
        if sr != 16000 or ch != 1 or width != 2:
            raise RuntimeError("expected 16 kHz mono int16 WAV, got sr=%s ch=%s width=%s" % (sr, ch, width))
        frames = wf.readframes(wf.getnframes())
    return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0


def trim_turns(turns):
    trimmed = []
    for t in sorted(turns, key=lambda x: x["start"]):
        t = dict(t)
        if trimmed and trimmed[-1]["end"] > t["start"]:
            trimmed[-1]["end"] = round(t["start"], 3)
            if trimmed[-1]["end"] - trimmed[-1]["start"] <= 0.05:
                trimmed.pop()
        trimmed.append(t)
    return trimmed


def clean_label(value):
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    return text.replace("|", "/").replace("\n", " ")


def parse_voice_names(raw):
    raw = (raw or "").strip()
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except Exception as e:
        log("invalid voice names JSON: %s" % e)
        return {}
    if isinstance(data, list):
        data = {str(i + 1): v for i, v in enumerate(data)}
    if not isinstance(data, dict):
        return {}
    out = {}
    for k, v in data.items():
        try:
            num = int(str(k).strip())
        except Exception:
            continue
        name = clean_label(v)
        if num > 0 and name:
            out[num] = name
    return out


def transcribe_faster(args, audio, lang, prompt):
    from faster_whisper import WhisperModel

    log("loading whisper model %s (%s, threads=%d)" % (args.model, args.compute_type, args.cpu_threads))
    t0 = time.time()
    model = WhisperModel(args.model, device="cpu", compute_type=args.compute_type, cpu_threads=args.cpu_threads)
    log("whisper model loaded in %.1fs" % (time.time() - t0))
    kwargs = dict(
        language=lang,
        beam_size=5,
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=500, speech_pad_ms=200),
        word_timestamps=True,
        condition_on_previous_text=True,
    )
    if prompt:
        kwargs["initial_prompt"] = prompt
    t0 = time.time()
    segments, info = model.transcribe(audio, **kwargs)
    segs = []
    for seg in segments:
        text = seg.text.strip()
        if not text:
            continue
        segs.append({"start": round(float(seg.start), 3), "end": round(float(seg.end), 3), "text": text})
        log("[%s] %s" % (fmt(seg.start), text[:120]))
    log("transcription finished in %.1fs, segments=%d" % (time.time() - t0, len(segs)))
    detected_lang = getattr(info, "language", None) or args.language or "unknown"
    lang_prob = float(getattr(info, "language_probability", 0.0) or 0.0)
    del model
    gc.collect()
    return segs, detected_lang, lang_prob, "faster-whisper"


def transcribe_mlx(args, audio, lang, prompt):
    import mlx_whisper

    log("loading MLX Whisper model %s (Apple Silicon)" % args.mlx_model)
    t0 = time.time()
    kwargs = dict(
        path_or_hf_repo=args.mlx_model,
        task="transcribe",
        beam_size=None,
        word_timestamps=False,
        condition_on_previous_text=True,
        verbose=None,
    )
    if lang:
        kwargs["language"] = lang
    if prompt:
        kwargs["initial_prompt"] = prompt
    log("mlx_whisper loaded, transcribing...")
    result = mlx_whisper.transcribe(audio, **kwargs)
    segs = []
    for seg in result.get("segments", []):
        text = str(seg.get("text", "")).strip()
        if not text:
            continue
        segs.append({"start": round(float(seg.get("start", 0.0)), 3), "end": round(float(seg.get("end", 0.0)), 3), "text": text})
        log("[%s] %s" % (fmt(seg.get("start", 0.0)), text[:120]))
    log("MLX transcription finished in %.1fs, segments=%d" % (time.time() - t0, len(segs)))
    detected_lang = result.get("language") or lang or "unknown"
    gc.collect()
    return segs, detected_lang, 0.0, "mlx"


def transcribe_audio(args, audio, lang, prompt, warnings):
    want = (args.backend or "auto").strip()
    is_apple_silicon = platform.system() == "Darwin" and platform.machine() in ("arm64", "aarch64")
    if want in ("auto", "mlx") and is_apple_silicon:
        try:
            return transcribe_mlx(args, audio, lang, prompt)
        except Exception as e:
            if want == "mlx":
                raise
            log("MLX backend unavailable, falling back to faster-whisper: %s" % e)
            warnings.append("MLX-бэкенд недоступен (%s); использован faster-whisper на CPU." % str(e)[:240])
    elif want == "mlx":
        raise RuntimeError("MLX-бэкенд доступен только на Apple Silicon (macOS arm64)")
    return transcribe_faster(args, audio, lang, prompt)


ACTION_STEMS = [
    "нужно", "надо", "необходимо", "следует", "сдела", "делаем", "провер", "заказ",
    "отправ", "пошл", "договор", "решил", "решен", "передай", "передать", "позвон",
    "уточн", "согласу", "подготов", "запиш", "куп", "постав", "убр", "вызов", "вызв",
    "напиш", "попроси", "договор", "поруч", "ответствен", "срок", "дедлайн",
    "should", "need to", "must", "agreed", "decide", "deadline", "make sure", "schedule", "fix",
]
DATE_STEMS = [
    "сегодня", "завтра", "послезавтра", "понедельник", "вторник", "среду", "среда", "четверг",
    "пятниц", "суббот", "воскресень", "январ", "феврал", "март", "апрел", "мае", "мая", "июн",
    "июл", "август", "сентябр", "октябр", "ноябр", "декабр", "срок", "до конца", "до начала",
]
CONTACT_STEMS = [
    "телефон", "мобиль", "номер", "почт", "email", "e-mail", "whatsapp", "telegram",
    "телег", "позвон", "адрес", "сайт", "диадок",
]
PHONE_RE = re.compile(r"\+?\d[\d\s\-()]{7,}\d")
EMAIL_RE = re.compile(r"[\w.+-]+@[\w.-]+\.\w+")
STOPWORDS = set("""
это этот эта эти этого этой этом этих как что чтобы если там тут вот так уже еще ещё вообще будет будут
было были есть нет ну они оно она он я мы вы ты вас нас них его ее её их мне меня тебе себе был была
может можно нужно надо когда тогда потом сейчас сегодня завтра вчера потому поэтому просто только также
тоже очень более менее после перед через между какой какая какие который которая которые такой такая
такие свои свой своя все всё всех всю для при без над под про или либо ли же бы ведь даже значит
смотри смотрите хорошо ладно давай давайте понимаешь конечно вообще просто типа короче прямо сейчас
""".split())
WORD_RE = re.compile(r"[A-Za-zА-Яа-яЁё-]{4,}")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+")


def split_sentences(text):
    parts = SENTENCE_SPLIT_RE.split(str(text or "").strip())
    return [p.strip() for p in parts if len(p.strip()) >= 3]


def has_any(text, stems):
    low = text.lower()
    return any(stem in low for stem in stems)


def has_date(text):
    if has_any(text, DATE_STEMS):
        return True
    return bool(re.search(r"\b\d{1,2}[./]\d{1,2}(?:[./]\d{2,4})?\b", text) or re.search(r"\b\d{1,2}:\d{2}\b", text))


def has_contact(text):
    return bool(PHONE_RE.search(text) or EMAIL_RE.search(text) or has_any(text, CONTACT_STEMS))


def bullet_line(s, limit=300):
    body = s["text"]
    if len(body) > limit:
        body = body[: limit - 1].rstrip() + "…"
    return "- **[%s] %s:** %s" % (fmt_clock(s["start"]), s["speaker"], body)


def token_set(text):
    return set(w.lower()[:6] for w in re.findall(r"[A-Za-zА-Яа-яЁё0-9]{3,}", text))


def summarize(segs):
    sentences = []
    for seg in segs:
        for part in split_sentences(seg["text"]):
            sentences.append({"start": seg["start"], "speaker": seg["speaker"], "text": part})

    def pick(pred, limit):
        chosen = [s for i, s in enumerate(sentences) if pred(s, i)]
        if len(chosen) > limit:
            chosen = chosen[:limit]
        return chosen

    # Key points: score sentences by actionable / factual signals, keep diverse top-N.
    scored = []
    for i, s in enumerate(sentences):
        text = s["text"]
        low = text.lower()
        score = 0.0
        action_hits = sum(1 for stem in ACTION_STEMS if stem in low)
        score += min(action_hits, 3) * 1.8
        if has_date(text):
            score += 1.3
        if has_contact(text):
            score += 0.8
        if re.search(r"\d", text):
            score += 0.4
        if 45 <= len(text) <= 260:
            score += 0.9
        if i < 3:
            score += 0.4
        scored.append((score, i, s))
    top = sorted(scored, key=lambda x: (-x[0], x[1]))
    key_points = []
    seen_tokens = []
    for score, i, s in top:
        toks = token_set(s["text"])
        if toks and key_points:
            overlap = max(len(toks & prev) / max(1, len(toks | prev)) for prev in seen_tokens)
            if overlap > 0.65:
                continue
        key_points.append(s)
        seen_tokens.append(toks)
        if len(key_points) >= 8:
            break
    key_points.sort(key=lambda s: s["start"])

    decision_sents = pick(lambda s, i: has_any(s["text"], ACTION_STEMS), 10)
    date_sents = pick(lambda s, i: has_date(s["text"]), 8)
    contact_sents = pick(lambda s, i: has_contact(s["text"]), 6)

    def bullets(items, empty):
        if not items:
            return empty
        return "\n".join(bullet_line(s) for s in items)

    # Explicit phone numbers / e-mails found anywhere in the transcript.
    contacts_out = []
    seen_contacts = set()
    all_text = " ".join(s["text"] for s in sentences)
    for value in EMAIL_RE.findall(all_text):
        if value not in seen_contacts:
            seen_contacts.add(value)
            contacts_out.append("- " + value)
    for value in PHONE_RE.findall(all_text):
        norm = value.strip(" -()")
        if norm not in seen_contacts:
            seen_contacts.add(norm)
            contacts_out.append("- " + norm)
    if contact_sents:
        contacts_out.extend(bullet_line(s) for s in contact_sents)
    contacts_text = "\n".join(contacts_out) if contacts_out else "- —"

    # Mentioned topics: frequent meaningful words (light stemming to first letters).
    form_counts = Counter()
    stem_counts = Counter()
    stem_best = {}
    for s in sentences:
        for w in WORD_RE.findall(s["text"]):
            low = w.lower()
            if low in STOPWORDS or len(low) < 4:
                continue
            stem = low[:6]
            stem_counts[stem] += 1
            form_counts[(stem, low)] += 1
            if stem not in stem_best or form_counts[(stem, low)] > form_counts[(stem, stem_best[stem])]:
                stem_best[stem] = low
    topic_items = []
    for stem, count in stem_counts.most_common(14):
        if count < 2 and len(topic_items) >= 3:
            continue
        word = stem_best[stem]
        if word not in topic_items:
            topic_items.append(word)
        if len(topic_items) >= 8:
            break
    topics_text = "\n".join("- " + w for w in topic_items) if topic_items else "- —"

    return {
        "key_points": bullets(key_points, "- Информативных фраз не найдено."),
        "decisions": bullets(decision_sents, "- Явных решений и поручений не найдено."),
        "dates": bullets(date_sents, "- Явных сроков и дат не найдено."),
        "contacts": contacts_text,
        "topics": topics_text,
        "sentence_count": len(sentences),
    }


SUMMARY_FIELDS = ("key_points", "decisions", "dates", "topics", "contacts")
LLM_SCHEMA = {
    "type": "object",
    "properties": {name: {"type": "array", "items": {"type": "string"}} for name in SUMMARY_FIELDS},
    "required": list(SUMMARY_FIELDS),
    "additionalProperties": False,
}


def format_bullets(items):
    return "\n".join("- " + item for item in items) if items else "- —"


def llm_summarize(segs, args):
    """Build a semantic summary through a local Ollama model (non-thinking mode).

    Raises on any transport, schema or model error so the caller can fall back
    to the extractive summary without losing the transcript.
    """
    if not re.match(r"^https?://", args.llm_url or "", re.I):
        raise RuntimeError("некорректный адрес Ollama: %r" % args.llm_url)
    lines = []
    for s in segs:
        text = re.sub(r"\s+", " ", str(s.get("text") or "")).strip()
        if text:
            lines.append("[%s] %s: %s" % (fmt_clock(s["start"]), s.get("speaker") or "Голос ?", text))
    transcript = "\n".join(lines)
    if not transcript:
        raise RuntimeError("нет текста для выжимки")
    if args.llm_max_chars > 0 and len(transcript) > args.llm_max_chars:
        raise RuntimeError("расшифровка %d символов превышает лимит %d" % (len(transcript), args.llm_max_chars))

    short = len(transcript) < 4000
    kp_range = "3–6" if short else "8–12"
    dec_range = "0–3" if short else "3–10"
    dates_range = "0–5" if short else "3–10"
    topics_range = "3–5" if short else "5–10"
    system = (
        "Ты — редактор протокола встречи. Сделай содержательную выжимку ТОЛЬКО по расшифровке ниже; "
        "язык выжимки — язык расшифровки (по умолчанию русский).\n"
        "Внимательно просмотри всю запись от начала до конца; не ограничивайся первыми минутами. "
        "Перечисли важные вопросы из начала, середины и конца разговора.\n"
        "Не выдумывай факты, имена, организации, номера, сроки или поручения. Если сведений для раздела нет, "
        "верни пустой массив. Сохраняй имена, числа и термины как в расшифровке; сомнительные фразы не превращай в утверждения.\n"
        "Голоса размечены автоматически и могут быть перепутаны. В key_points указывай спикера и время как в расшифровке, "
        "но не делай спикера ответственным за поручение, если это не следует из его слов. В decisions не назначай исполнителем "
        "«Голос N» без явного основания.\n"
        "Верни JSON-объект, где каждое поле — массив строк:\n"
        "- key_points: %s самых важных содержательных пунктов, охватывающих все крупные темы. "
        "Каждый пункт: «[MM:SS] Имя: краткая суть». Используй время и спикера из расшифровки.\n"
        "- decisions: %s принятых решений и поручений; кто что делает и к какому сроку, если это явно сказано.\n"
        "- dates: %s только явно названных дат, сроков и времени событий с контекстом.\n"
        "- topics: %s ключевых тем, коротко (2–5 слов).\n"
        "- contacts: только явно названные телефоны, email, имена или должности контактных лиц.\n"
        "Каждый пункт — отдельная короткая строка без маркера «- »."
    ) % (kp_range, dec_range, dates_range, topics_range)
    context = clean_label(args.prompt)[:1500]
    if context:
        system += "\nПользовательский контекст (только подсказка для имён и терминов; не добавляй из него факты): " + context

    payload = {
        "model": args.llm_model,
        "stream": False,
        "think": False,
        "format": LLM_SCHEMA,
        "options": {"temperature": 0.2, "num_predict": 2200},
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": "Расшифровка:\n" + transcript},
        ],
    }
    req = urllib.request.Request(
        args.llm_url.rstrip("/") + "/api/chat",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=args.llm_timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    try:
        response = json.loads(raw)
    except Exception:
        raise RuntimeError("Ollama вернула некорректный ответ")
    if isinstance(response, dict) and response.get("error"):
        raise RuntimeError(str(response["error"])[:300])
    content = (response.get("message") or {}).get("content", "") if isinstance(response, dict) else ""
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("модель вернула пустой ответ")
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip(), flags=re.I).strip()
    try:
        obj = json.loads(text)
    except Exception:
        raise RuntimeError("модель вернула некорректный JSON")
    if not isinstance(obj, dict):
        raise RuntimeError("модель вернула не JSON-объект")

    items_by_field = {}
    for field in SUMMARY_FIELDS:
        value = obj.get(field, [])
        if isinstance(value, str):
            value = value.splitlines()
        if not isinstance(value, list):
            raise RuntimeError("поле %s имеет неверный тип" % field)
        items = []
        for item in value:
            if isinstance(item, (int, float)):
                item = str(item)
            if not isinstance(item, str):
                continue
            item = re.sub(r"\s+", " ", item).strip()
            item = re.sub(r"^[-*•]\s*", "", item).strip()
            if item and item not in ("—", "-"):
                items.append(item[:500])
        items_by_field[field] = items
    if not any(items_by_field.values()):
        raise RuntimeError("модель вернула пустую выжимку")
    log("smart summary: %d chars, %d segments, fields=%s" % (len(transcript), len(segs), {k: len(v) for k, v in items_by_field.items()}))
    return {k: format_bullets(items_by_field[k]) for k in SUMMARY_FIELDS}


def normalize_groups(state, groups=None):
    """Validate a partition of original voices into user-facing groups.

    Each group has a stable lead id, a display name (optional) and the list of
    original voice ids merged into it. The returned labels are unique.
    """
    voices = state.get("voices") or []
    by_id = {int(v["id"]): v for v in voices}
    all_ids = sorted(by_id)
    base_labels = state.get("baseLabels") or {}
    result = []
    if groups is None:
        for i in all_ids:
            result.append({"id": i, "name": "", "members": [i]})
    else:
        if not isinstance(groups, list):
            raise ValueError("groups должен быть массивом")
        seen = set()
        for raw in groups:
            if not isinstance(raw, dict):
                raise ValueError("элемент groups должен быть объектом")
            try:
                lead = int(raw.get("id"))
            except Exception:
                raise ValueError("некорректный номер голоса в groups")
            if lead not in by_id:
                raise ValueError("неизвестный голос: %s" % lead)
            members_raw = raw.get("members")
            if members_raw is None:
                members_raw = [lead]
            if not isinstance(members_raw, list) or not members_raw:
                raise ValueError("у голоса %s должен быть непустой список members" % lead)
            members = []
            for m in members_raw:
                try:
                    mid = int(m)
                except Exception:
                    raise ValueError("некорректный номер голоса в members")
                if mid not in by_id:
                    raise ValueError("неизвестный голос: %s" % mid)
                if mid in seen or mid in members:
                    raise ValueError("голос %s указан более одного раза" % mid)
                members.append(mid)
            if lead not in members:
                raise ValueError("главный голос %s отсутствует в members" % lead)
            seen.update(members)
            name = clean_label(raw.get("name") or "")[:80]
            result.append({"id": lead, "name": name, "members": sorted(members)})
        if seen != set(all_ids):
            missing = ", ".join(str(i) for i in all_ids if i not in seen)
            raise ValueError("в groups отсутствуют голоса: %s" % missing)
    result.sort(key=lambda g: g["id"])
    used = set()
    for g in result:
        base = clean_label(base_labels.get(str(g["id"])) or ("Голос %d" % g["id"]))[:80]
        label = g["name"] or base
        if label in used:
            label = "%s (%d)" % (label, g["id"])
            k = 2
            while label in used:
                label = "%s (%d-%d)" % (g["name"] or base, g["id"], k)
                k += 1
        used.add(label)
        g["base"] = base
        g["label"] = label
    return result


SUMMARY_TIME_PREFIX_RE = re.compile(
    r"^(\s*(?:[-*]\s*)?)(\*\*)?\[(?:\d{1,2}:)?\d{1,2}:\d{2}(?:[.,]\d+)?\]\s*"
)


def strip_summary_timestamps(text):
    """Remove leading [MM:SS]/[H:MM:SS] markers from summary bullets."""
    out = []
    for line in str(text or "").splitlines():
        match = SUMMARY_TIME_PREFIX_RE.match(line)
        if match:
            line = (match.group(1) or "") + (match.group(2) or "") + line[match.end():]
        out.append(line)
    return "\n".join(out)


def render_document(state, groups=None):
    """Render Markdown and voice summary from the stored edit state."""
    groups = normalize_groups(state, groups)
    include_transcript = state.get("includeTranscript")
    if include_transcript is None:
        include_transcript = True
    include_transcript = bool(include_transcript)
    include_timestamps = state.get("includeTimestamps")
    if include_timestamps is None:
        # Old edit states were always rendered with timestamps.
        include_timestamps = True
    include_timestamps = bool(include_timestamps)
    segments = state.get("segments") or []
    voices = state.get("voices") or []
    dur_by_id = {int(v["id"]): float(v.get("seconds") or 0.0) for v in voices}
    total_speech = sum(dur_by_id.values()) or 1.0
    label_by_voice = {}
    for g in groups:
        for mid in g["members"]:
            label_by_voice[mid] = g["label"]

    base_labels = state.get("baseLabels") or {}
    base_to_final = {}
    for vid in sorted(dur_by_id):
        base = base_labels.get(str(vid)) or ("Голос %d" % vid)
        base_to_final[base] = label_by_voice[vid]
    keys = sorted(base_to_final, key=len, reverse=True)
    try:
        pattern = re.compile("|".join(re.escape(k) for k in keys)) if keys else None
    except re.error:
        pattern = None

    def subst(value):
        text = str(value or "")
        if not pattern:
            return text
        return pattern.sub(lambda m: base_to_final[m.group(0)], text)

    summary_src = state.get("summary") or {}
    summary = {k: subst(v) for k, v in summary_src.items()}
    if not include_timestamps:
        summary = {k: strip_summary_timestamps(v) for k, v in summary.items()}

    participants_lines = []
    voice_table_lines = ["| Голос | Время речи | Доля |", "|---|---|---|"]
    voices_inline_parts = []
    rendered_voices = []
    for g in groups:
        secs = sum(dur_by_id.get(m, 0.0) for m in g["members"])
        share = 100.0 * secs / total_speech
        lab = g["label"]
        participants_lines.append("- %s — %s" % (lab, fmt_short(secs)))
        voice_table_lines.append("| %s | %s | %.0f%% |" % (lab, fmt_short(secs), share))
        voices_inline_parts.append("%s (%s)" % (lab, fmt_short(secs)))
        rendered_voices.append({
            "id": g["id"],
            "label": lab,
            "name": lab,
            "seconds": round(secs, 1),
            "members": g["members"],
        })
    participants_text = "\n".join(participants_lines) or "- —"
    voices_inline = ", ".join(voices_inline_parts) or "—"
    voice_table = "\n".join(voice_table_lines)

    values = {
        "title": state.get("title", ""),
        "source_name": state.get("sourceName", ""),
        "duration": fmt_short(state.get("duration", 0.0)),
        "duration_seconds": str(round(float(state.get("duration", 0.0)), 1)),
        "date": state.get("date", ""),
        "language": state.get("detectedLang", "unknown"),
        "voices": voices_inline,
        "voice_table": voice_table,
        "participants": participants_text,
        "key_points": summary.get("key_points", "- —"),
        "decisions": summary.get("decisions", "- —"),
        "dates": summary.get("dates", "- —"),
        "contacts": summary.get("contacts", "- —"),
        "topics": summary.get("topics", "- —"),
        "summary_notice": state.get("summaryNotice", ""),
        "backend": state.get("backendLabel", ""),
        "model": state.get("modelLabel", ""),
    }
    template_text = state.get("templateText") or ""
    template_rendered = ""
    if template_text.strip():
        template_rendered = template_text
        for k, v in values.items():
            template_rendered = template_rendered.replace("{{" + k + "}}", str(v))
        template_rendered = template_rendered.strip()

    md = []
    md.append("# " + str(state.get("title", "")))
    md.append("")
    lang_prob = float(state.get("langProb") or 0.0)
    md.append("> Длительность: %s. Язык: %s%s." % (
        fmt_short(state.get("duration", 0.0)),
        state.get("detectedLang", "unknown"),
        (" (вероятность %.0f%%)" % (lang_prob * 100)) if lang_prob else "",
    ))
    md.append("> Расшифровка речи — %s (модель %s); разделение по голосам — sherpa-onnx (pyannote-segmentation-3.0 + CAM++)." % (
        state.get("backendLabel", ""), state.get("modelLabel", "")))
    md.append("> Голоса обозначены условно, в порядке первого появления; это не идентификация конкретных людей. На коротких репликах, при перебиваниях и наложении речи говорящий может быть определён неверно. Имена, цифры, телефоны и термины требуют проверки по аудио.")
    notes = []
    for g in groups:
        default_label = "Голос %d" % g["id"]
        if g["label"] != default_label:
            notes.append("%s → %s" % (default_label, g["label"]))
        if len(g["members"]) > 1:
            merged = " + ".join("Голос %d" % m for m in g["members"])
            notes.append("объединены %s → %s" % (merged, g["label"]))
    if notes:
        md.append("> Имена голосов заданы пользователем: " + "; ".join(notes) + ".")
    warnings = state.get("warnings") or []
    if warnings:
        md.append("> Предупреждения: " + " ".join(str(w) for w in warnings))
    md.append("")
    if template_rendered:
        md.append(template_rendered)
    else:
        md.append("<!-- DSH_AUDIO_TRANSCRIBER_SUMMARY: агент заменяет этот комментарий разделом «## Выжимка разговора» с важными моментами, решениями и контактами. -->")
    md.append("")
    if include_transcript:
        md.append("## Голоса")
        md.append("")
        md.append(voice_table)
        md.append("")
        paragraphs = []
        timed_lines = []
        for seg in segments:
            lab = label_by_voice.get(int(seg.get("voiceId", 0)), "Голос ?")
            if paragraphs and paragraphs[-1]["speaker"] == lab:
                paragraphs[-1]["parts"].append(str(seg.get("text") or ""))
            else:
                paragraphs.append({"speaker": lab, "parts": [str(seg.get("text") or "")]})
            timed_lines.append("**[%s] %s:** %s" % (fmt(seg.get("start", 0)), lab, seg.get("text", "")))
        if include_timestamps:
            md.append("## Текст по репликам с таймкодами")
            md.append("")
            for line in timed_lines:
                md.append(line)
                md.append("")
        md.append("## Текст по голосам (без таймкодов)")
        md.append("")
        for p in paragraphs:
            md.append("**%s:** %s" % (p["speaker"], " ".join(p["parts"]).strip()))
            md.append("")
    return "\n".join(md).rstrip() + "\n", rendered_voices


def main():
    args = parse_args()
    t_start = time.time()
    audio = load_wav16k(args.wav)
    duration = len(audio) / 16000.0
    threshold = args.threshold if args.threshold > 0 else (0.9 if duration >= 300 else 0.8)
    log("audio duration %.1fs, cluster threshold %.2f" % (duration, threshold))
    warnings = []

    lang = args.language.strip() if args.language else ""
    if not lang or lang.lower() == "auto":
        lang = None
    prompt = args.prompt.strip() if args.prompt and args.prompt.strip() else None

    segs, detected_lang, lang_prob, backend_used = transcribe_audio(args, audio, lang, prompt, warnings)

    turns = []
    import sherpa_onnx

    log("running speaker diarization (threshold=%.2f, num_speakers=%s)" % (threshold, args.num_speakers))
    t0 = time.time()
    try:
        config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
            segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=args.seg_model),
                num_threads=args.cpu_threads,
            ),
            embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=args.embed_model,
                num_threads=args.cpu_threads,
            ),
            clustering=sherpa_onnx.FastClusteringConfig(
                num_clusters=args.num_speakers if args.num_speakers > 0 else -1,
                threshold=threshold,
            ),
            min_duration_on=0.3,
            min_duration_off=0.5,
        )
        if not config.validate():
            raise RuntimeError("invalid diarization model configuration")
        sd = sherpa_onnx.OfflineSpeakerDiarization(config)
        result = sd.process(audio).sort_by_start_time()
        turns = [{"start": round(float(r.start), 3), "end": round(float(r.end), 3), "speaker": int(r.speaker)} for r in result]
        log("diarization finished in %.1fs, turns=%d speakers=%d" % (time.time() - t0, len(turns), len(set(t["speaker"] for t in turns))))
    except Exception as e:
        warnings.append("Не удалось выполнить разделение по голосам: %s" % e)
        log("diarization failed: %s" % e)

    if not turns:
        turns = [{"start": 0.0, "end": round(duration, 3), "speaker": 0}]
        if not warnings:
            warnings.append("Речь в записи не найдена или диаризация не дала реплик — весь текст отнесён к одному голосу.")

    trimmed = trim_turns(turns)
    first = {}
    for t in trimmed:
        first.setdefault(t["speaker"], t["start"])
    order = sorted(first, key=lambda s: first[s])
    voice_names = parse_voice_names(args.voice_names)
    number_by_speaker = {}
    label_by_number = {}
    used = set()
    for i, spk in enumerate(order):
        number = i + 1
        number_by_speaker[spk] = number
        label = voice_names.get(number) or "Голос %d" % number
        if label in used:
            label = "%s (%d)" % (label, number)
        used.add(label)
        label_by_number[number] = label

    dur = {}
    for t in trimmed:
        spk = t["speaker"]
        dur[spk] = dur.get(spk, 0.0) + max(0.0, t["end"] - t["start"])
    dur_by_number = {number_by_speaker[spk]: float(dur.get(spk, 0.0)) for spk in order}

    for seg in segs:
        ov = {}
        for t in trimmed:
            a = max(seg["start"], t["start"])
            b = min(seg["end"], t["end"])
            if b > a:
                number = number_by_speaker.get(t["speaker"])
                if number is not None:
                    ov[number] = ov.get(number, 0.0) + (b - a)
        if ov:
            number = max(ov.items(), key=lambda kv: kv[1])[0]
        else:
            mid = (seg["start"] + seg["end"]) / 2.0
            best = min(trimmed, key=lambda t: abs((t["start"] + t["end"]) / 2.0 - mid))
            number = number_by_speaker.get(best["speaker"], 1)
        seg["voiceId"] = int(number)
        seg["speaker"] = label_by_number.get(number, "Голос ?")

    source_name = args.source_name or os.path.basename(args.output)
    title = "Транскрибация записи «%s» с разделением по голосам" % source_name
    backend_label = "MLX Whisper" if backend_used == "mlx" else "faster-whisper"
    model_label = args.mlx_model if backend_used == "mlx" else args.model

    template_text = ""
    if args.template_file:
        try:
            with open(args.template_file, "r", encoding="utf-8") as tf:
                template_text = tf.read()
        except Exception as e:
            warnings.append("Не удалось прочитать шаблон выжимки: %s" % e)

    summary = summarize(segs)
    summary_mode_used = "none"
    summary_model_used = ""
    summary_notice = ""
    if template_text.strip():
        if args.summary_mode == "llm":
            log("building smart summary with local model %s at %s ..." % (args.llm_model, args.llm_url))
            t_summary = time.time()
            try:
                summary = llm_summarize(segs, args)
                summary_mode_used = "llm"
                summary_model_used = args.llm_model
                summary_notice = (
                    "> Смысловая выжимка подготовлена локально моделью %s; она может ошибаться в именах, номерах "
                    "и привязке реплик. Проверяйте формулировки по расшифровке." % args.llm_model
                )
                log("smart summary done in %.1fs" % (time.time() - t_summary))
            except Exception as e:
                summary = summarize(segs)
                summary_mode_used = "extractive"
                message = re.sub(r"\s+", " ", str(e)).strip()[:250]
                warnings.append("Умная выжимка недоступна (%s) — использована выжимка по ключевым словам." % message)
                summary_notice = (
                    "> Автоматическая выжимка по ключевым словам (локальная модель недоступна). "
                    "Проверяйте формулировки, имена и цифры по расшифровке."
                )
                log("smart summary failed in %.1fs: %s" % (time.time() - t_summary, message))
        else:
            summary_mode_used = "extractive"
            summary_notice = (
                "> Автоматическая выжимка по ключевым словам (без языковой модели). "
                "Проверяйте формулировки, имена и цифры по расшифровке."
            )

    markdown_path = os.path.abspath(args.output)
    state = {
        "version": 2,
        "markdownPath": markdown_path,
        "title": title,
        "sourceName": source_name,
        "duration": round(duration, 3),
        "detectedLang": detected_lang,
        "langProb": lang_prob or 0.0,
        "backendLabel": backend_label,
        "modelLabel": model_label,
        "date": time.strftime("%Y-%m-%d"),
        "templateText": template_text,
        "summary": summary,
        "summaryMode": summary_mode_used,
        "summaryModel": summary_model_used,
        "summaryNotice": summary_notice,
        "includeTranscript": bool(args.include_transcript),
        "includeTimestamps": bool(args.include_timestamps),
        "warnings": warnings,
        "baseLabels": {str(num): label_by_number[num] for num in sorted(label_by_number)},
        "voices": [
            {"id": int(num), "seconds": round(float(dur_by_number[num]), 1)}
            for num in sorted(dur_by_number)
        ],
        "segments": [
            {
                "start": round(float(seg["start"]), 3),
                "end": round(float(seg["end"]), 3),
                "voiceId": int(seg["voiceId"]),
                "text": str(seg["text"]),
            }
            for seg in segs
        ],
    }
    state["groups"] = normalize_groups(state, None)
    md_text, rendered_voices = render_document(state, state["groups"])

    out_dir = os.path.dirname(markdown_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(markdown_path, "w", encoding="utf-8") as f:
        f.write(md_text)

    result = {
        "markdownPath": markdown_path,
        "title": title,
        "durationSeconds": round(duration, 2),
        "language": detected_lang,
        "backend": backend_used,
        "voices": [{"name": v["label"], "seconds": v["seconds"]} for v in rendered_voices],
        "segments": len(segs),
        "warnings": warnings,
        "voiceNames": voice_names,
        "summaryTemplate": os.path.basename(args.template_file) if args.template_file else "",
        "summaryMode": summary_mode_used,
        "summaryModel": summary_model_used,
        "includeTranscript": bool(args.include_transcript),
        "includeTimestamps": bool(args.include_timestamps),
        "editState": state,
    }
    with open(args.result, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)
    log("DONE in %.1fs -> %s" % (time.time() - t_start, args.output))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log("ERROR: %s" % e)
        raise
