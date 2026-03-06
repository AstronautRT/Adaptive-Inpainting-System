from __future__ import annotations
import json, time
from pathlib import Path
from typing import Dict, Any, Optional

class SimpleLogger:
    def __init__(self, out_dir: str | Path):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.out_dir / "log.jsonl"

    def log(self, step: int, metrics: Dict[str, Any]) -> None:
        rec = {"step": step, "time": time.time(), **metrics}
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def info(self, msg: str) -> None:
        print(msg)
