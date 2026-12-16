"""
RUA 版本 — 物理反思经验本 (ReflectionMemory)
============================================
替代旧版 `mearm_learner` 的 TF-IDF 聊天画像:
只沉淀「这台机械臂的物理脾气」——虚位、卡顿、抓取失败模式、参数偏好等,
纯 JSON 持久化, 人类可读可编辑, 每次任务开始时注入 VLM 系统提示.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Optional

from . import config as cfg


class ReflectionMemory:
    def __init__(self, path: Optional[Path] = None, max_items: Optional[int] = None):
        self.path = Path(path) if path is not None else cfg.REFLECTIONS_PATH
        self.max_items = cfg.MAX_REFLECTIONS if max_items is None else int(max_items)
        self._lock = threading.Lock()
        self._lessons: list[dict] = []
        self._load()

    # ── 持久化 ────────────────────────────────────────────────────────
    def _load(self) -> None:
        try:
            if not self.path.is_file():
                return
            data = json.loads(self.path.read_text(encoding="utf-8"))
            raw = data.get("lessons", []) if isinstance(data, dict) else []
            lessons = []
            for i, item in enumerate(raw):
                if isinstance(item, str):
                    item = {"text": item}
                if not isinstance(item, dict):
                    continue
                text = str(item.get("text", "")).strip()
                if not text:
                    continue
                lessons.append({
                    "id": str(item.get("id") or f"L{int(time.time())}-{i}"),
                    "text": text,
                    "created_at": item.get("created_at") or "",
                    "source_task": item.get("source_task") or "",
                })
            self._lessons = lessons[-self.max_items:]
        except Exception:
            self._lessons = []

    def _save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            payload = {"updated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "lessons": self._lessons}
            tmp = self.path.with_suffix(self.path.suffix + ".tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self.path)
        except Exception:
            pass

    # ── 查询 ──────────────────────────────────────────────────────────
    def lessons(self) -> list[dict]:
        with self._lock:
            return [dict(x) for x in self._lessons]

    def count(self) -> int:
        with self._lock:
            return len(self._lessons)

    def format_for_prompt(self, limit: Optional[int] = None) -> str:
        limit = cfg.PROMPT_REFLECTION_LIMIT if limit is None else int(limit)
        with self._lock:
            items = self._lessons[-limit:]
        if not items:
            return "（经验本为空，尚无历史物理教训）"
        return "\n".join(f"- {it['text']}" for it in items)

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "path": str(self.path),
                "count": len(self._lessons),
                "lessons": [dict(x) for x in self._lessons],
            }

    # ── 修改 ──────────────────────────────────────────────────────────
    def add(self, text: str, source_task: str = "") -> Optional[dict]:
        text = " ".join(str(text or "").split())
        if not text:
            return None
        text = text[:240]
        with self._lock:
            # 去重: 文本完全相同则不重复追加
            for it in self._lessons:
                if it["text"] == text:
                    return dict(it)
            item = {
                "id": f"L{int(time.time() * 1000)}",
                "text": text,
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "source_task": (source_task or "")[:80],
            }
            self._lessons.append(item)
            self._lessons = self._lessons[-self.max_items:]
            self._save()
            return dict(item)

    def add_many(self, texts: list[str], source_task: str = "") -> list[dict]:
        added = []
        for t in texts or []:
            item = self.add(t, source_task=source_task)
            if item:
                added.append(item)
        return added

    def update(self, lesson_id: str, text: str) -> bool:
        text = " ".join(str(text or "").split())[:240]
        if not text:
            return False
        with self._lock:
            for it in self._lessons:
                if it["id"] == lesson_id:
                    it["text"] = text
                    self._save()
                    return True
        return False

    def remove(self, lesson_id: str) -> bool:
        with self._lock:
            before = len(self._lessons)
            self._lessons = [it for it in self._lessons if it["id"] != lesson_id]
            if len(self._lessons) != before:
                self._save()
                return True
        return False

    def clear(self) -> None:
        with self._lock:
            self._lessons = []
            self._save()

    def replace_all(self, lessons: list) -> None:
        """整本替换 (供 UI 手动编辑保存)."""
        clean: list[dict] = []
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        raw_items = lessons if isinstance(lessons, list) else []
        existing = {it["id"]: it for it in self._lessons}
        for i, item in enumerate(raw_items):
            if isinstance(item, str):
                item = {"text": item}
            if not isinstance(item, dict):
                continue
            text = " ".join(str(item.get("text", "")).split())[:240]
            if not text:
                continue
            lid = str(item.get("id") or f"L{int(time.time() * 1000)}-{i}")
            old = existing.get(lid, {})
            clean.append({
                "id": lid,
                "text": text,
                "created_at": old.get("created_at") or item.get("created_at") or now,
                "source_task": old.get("source_task") or item.get("source_task") or "",
            })
        with self._lock:
            self._lessons = clean[-self.max_items:]
            self._save()
