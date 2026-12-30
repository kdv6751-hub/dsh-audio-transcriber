#!/usr/bin/env python3
"""Re-render a transcript after assigning voice names or merging voices."""
import json
import os
import sys
import tempfile

import worker


def main():
    if len(sys.argv) != 4:
        raise SystemExit("usage: postprocess.py STATE REQUEST RESULT")
    state_path, request_path, result_path = sys.argv[1:4]
    with open(state_path, "r", encoding="utf-8") as f:
        state = json.load(f)
    with open(request_path, "r", encoding="utf-8") as f:
        request = json.load(f)
    if not isinstance(request, dict) or not isinstance(request.get("groups"), list):
        raise ValueError("В запросе должен быть массив groups")
    normalized = worker.normalize_groups(state, request["groups"])
    md_text, voices = worker.render_document(state, normalized)
    markdown_path = str(state.get("markdownPath") or "")
    if not markdown_path:
        raise ValueError("В состоянии не указан путь к Markdown")
    out_dir = os.path.dirname(os.path.abspath(markdown_path))
    os.makedirs(out_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix='.transcript-', suffix='.tmp', dir=out_dir)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(md_text)
        os.replace(tmp_path, markdown_path)
    finally:
        try:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
        except OSError:
            pass
    state["groups"] = normalized
    state_fd, state_tmp = tempfile.mkstemp(prefix=".transcript-state-", suffix=".tmp", dir=os.path.dirname(os.path.abspath(state_path)))
    try:
        with os.fdopen(state_fd, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False)
        os.replace(state_tmp, state_path)
    finally:
        try:
            if os.path.exists(state_tmp):
                os.unlink(state_tmp)
        except OSError:
            pass

    result = {
        "markdownPath": markdown_path,
        "title": state.get("title", ""),
        "voices": [
            {"id": v["id"], "name": v["label"], "seconds": v["seconds"], "members": v["members"]}
            for v in voices
        ],
        "groups": normalized,
        "summaryMode": state.get("summaryMode", "none"),
        "summaryModel": state.get("summaryModel", ""),
        "includeTranscript": state.get("includeTranscript") is not False,
        "includeTimestamps": state.get("includeTimestamps") is not False,
    }
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("Ошибка обновления расшифровки: %s" % e, file=sys.stderr)
        raise
