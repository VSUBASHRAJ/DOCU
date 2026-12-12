import json
from pathlib import Path
from datetime import datetime, timezone
from config import EVALUATION_LOG


def save_feedback(question, answer, rating, sources):
    path = Path(EVALUATION_LOG)
    path.parent.mkdir(parents=True, exist_ok=True)

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "question": question,
        "answer": answer,
        "rating": rating,
        "sources": [
            {"source": item.get("source"), "page": item.get("page")}
            for item in sources
        ],
    }

    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")


def get_feedback_statistics():
    path = Path(EVALUATION_LOG)
    if not path.exists():
        return {"total": 0, "positive": 0, "negative": 0}

    records = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

    return {
        "total": len(records),
        "positive": sum(r.get("rating") == "Positive" for r in records),
        "negative": sum(r.get("rating") == "Negative" for r in records),
    }
