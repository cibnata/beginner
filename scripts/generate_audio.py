#!/usr/bin/env python3
"""Generate and incrementally publish one shared American-English Kokoro voice."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "audio"
MANIFEST = OUT / "manifest.json"
VOICE = "af_heart"
VOICES = (VOICE, "af_bella", "am_michael")
SAMPLE = "Good morning! How are you today? Let's learn some English together. Take your time, and enjoy the lesson."
TOKEN = re.compile(r"[A-Za-z]+(?:['’–-][A-Za-z]+)*")

def read_js(html, name, multiline=False):
    pattern = rf"const {re.escape(name)}=(.*?);\n" if not multiline else rf"const {re.escape(name)}=(.*?\n\]);"
    match = re.search(pattern, html, re.S if multiline else 0)
    if not match:
        raise ValueError(f"Missing {name} in index.html")
    return json.loads(match.group(1))

def read_vocabulary(html):
    match = re.search(r"const vocab=(\{[\s\S]*?\n\});", html)
    if not match:
        raise ValueError("Missing vocabulary")
    vocab = json.loads(re.sub(r"(?m)(^|,)(\d+):", r'\1"\2":', match.group(1)))
    for key, value in re.findall(r"vocab\[(\d+)\]=(\[.*?\]);", html):
        vocab[key] = json.loads(value)
    return vocab

def normalize(text):
    return " ".join(text.split())

def build_queue():
    html = (ROOT / "index.html").read_text(encoding="utf-8")
    raw = read_js(html, "raw", True)
    vocab = read_vocabulary(html)
    business = read_js(html, "businessLessons")
    seeds = read_js(html, "seedNews")
    fallback = read_js(html, "vocabularyExamples")
    phrases = read_js(html, "phraseBank")
    news = json.loads((ROOT / "news-lessons.json").read_text(encoding="utf-8"))
    news_by_id = {row["id"]: row for row in [*seeds, *news]}
    queue = {}
    def add(text):
        if isinstance(text, str) and normalize(text):
            queue.setdefault(normalize(text), None)
    def add_lesson(sentences, words, lesson_phrases):
        # Most important first: whole passage, each shadowing line, vocabulary.
        add(" ".join(sentences))
        for sentence in sentences:
            add(sentence)
        for w in words:
            add(w[0])
            if len(w) >= 6 and w[5]:
                example = w[5]
            else:
                term = re.escape(w[0])
                # Match site example logic, including simple English inflections.
                if term.endswith("e"):
                    term = term[:-1] + "e?"
                rx = re.compile(r"\b" + term + r"(?:s|es|d|ed|ing)?\b", re.I)
                example = next((s for s in sentences if rx.search(s)), None)
                if not example:
                    example = fallback.get(w[0], [None])[0]
            if example:
                add(example)
                for token in TOKEN.findall(example):
                    add(token)
        for p in lesson_phrases:
            add(p[0])
        for sentence in sentences:
            for token in TOKEN.findall(sentence):
                add(token)

    add(SAMPLE)
    rows = sorted(news_by_id.values(), key=lambda x: x["date"], reverse=True)
    for row in rows[:3]:
        add_lesson([p[0] for p in row["pairs"]], row["words"], row["phrases"])
    priority = list(queue)
    for row in rows[3:]:
        add_lesson([p[0] for p in row["pairs"]], row["words"], row["phrases"])
    for i, row in enumerate(raw):
        sentences = [s.strip() for s in re.findall(r'[^.!?]+[.!?]+[”"]?|[^.!?]+$', row[3]) if s.strip()]
        add_lesson(sentences, vocab.get(str(i), []), [])
    for _, _, pairs, words, lesson_phrases in business:
        add_lesson([p[0] for p in pairs], words, lesson_phrases)
    for p in phrases:
        add(p[0])
    add("Good morning! How are you today? Let's learn some English together. Take your time, and enjoy the lesson.")
    return list(queue), priority

def read_manifest():
    if not MANIFEST.exists():
        return {"voice": VOICE, "files": {}}
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if data.get("voice") != VOICE or not isinstance(data.get("files"), dict):
        raise ValueError("Unexpected audio manifest")
    return data

def filename(text, voice):
    return hashlib.sha256((voice + "|" + text).encode()).hexdigest()[:32] + ".mp3"

def write_manifest(data):
    OUT.mkdir(exist_ok=True)
    temp = MANIFEST.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(MANIFEST)

def synthesize(pipeline, text, target, voice):
    import numpy as np
    import soundfile as sf
    segments = []
    for result in pipeline(text, voice=voice, speed=1.0):
        audio = result.audio if hasattr(result, "audio") else result[2]
        if audio is not None:
            if hasattr(audio, "detach"):
                audio = audio.detach().cpu().numpy()
            samples = np.asarray(audio, dtype=np.float32).reshape(-1)
            if samples.size:
                segments.append(samples)
    if not segments:
        raise ValueError("No audio")
    # Small pauses between model-generated long-passage chunks.
    silence = np.zeros(2400, dtype=np.float32)
    joined = np.concatenate([x for i, a in enumerate(segments) for x in ([silence, a] if i else [a])])
    with tempfile.TemporaryDirectory() as temp:
        wav = Path(temp) / "speech.wav"
        mp3 = Path(temp) / "speech.mp3"
        sf.write(wav, joined, 24000)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(wav), "-codec:a", "libmp3lame", "-b:a", "64k", str(mp3)], check=True)
        if mp3.stat().st_size < 100:
            raise RuntimeError("Invalid MP3")
        target.write_bytes(mp3.read_bytes())

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=300)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    queue, priority = build_queue()
    manifest = read_manifest()
    voices = manifest.setdefault("voices", {})
    voices[VOICE] = manifest["files"]
    for voice in VOICES:
        voices.setdefault(voice, {})
    jobs = dict.fromkeys([(text, voice) for text in priority for voice in VOICES] + [(text, VOICE) for text in queue])
    pending = [(text, voice) for text, voice in jobs if text not in voices[voice] or not (OUT / voices[voice][text]).is_file()]
    print(f"Total {len(queue)} unique clips, {len(pending)} pending.", flush=True)
    if args.dry_run:
        print("First pending:", pending[:4])
        if os.environ.get("GITHUB_OUTPUT"):
            with open(os.environ["GITHUB_OUTPUT"], "a") as f:
                f.write(f"pending={len(pending)}\n")
        return
    if not pending:
        return
    import torch
    from kokoro import KPipeline
    torch.set_num_threads(min(4, os.cpu_count() or 2))
    pipeline = KPipeline(lang_code="a")
    OUT.mkdir(exist_ok=True)
    done = 0
    failed = []
    for text, voice in pending[:args.limit]:
        target = OUT / filename(text, voice)
        try:
            if not target.is_file():
                synthesize(pipeline, text, target, voice)
            voices[voice][text] = target.name
            done += 1
            print(f"[{done}/{min(len(pending), args.limit)}] {text[:90]}", flush=True)
            if done % 10 == 0:
                write_manifest(manifest)
        except Exception as e:
            failed.append(text)
            print(f"FAILED {text[:90]}: {e}", flush=True)
    write_manifest(manifest)
    print(f"Created {done}, failed {len(failed)}, remaining {len(pending)-done}", flush=True)
    if done == 0 and failed:
        raise RuntimeError("All attempted speech clips failed")

if __name__ == "__main__":
    main()
