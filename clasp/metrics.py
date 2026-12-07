"""VQA scoring matching the archived main-table scorer; no silent exclusions."""
import re

def tokens(text):
    return set(re.findall(r"[a-zA-Z]+|[0-9]+", str(text).lower()))

def evaluate(records):
    opened, closed = [], []
    ids = set()
    for row in records:
        if "error" in row:
            raise ValueError(f"Prediction error for {row.get('id')}: {row['error']}")
        if row['id'] in ids:
            raise ValueError("Duplicate sample ID")
        ids.add(row['id'])
        answer, prediction = str(row['answer']).strip().lower(), str(row['prediction'])
        if answer in ('yes', 'no'):
            match = re.search(r"\b(yes|no)\b", prediction.lower())
            closed.append(float(bool(match) and match.group(1) == answer))
        else:
            gt = tokens(answer)
            if not gt:
                raise ValueError("Open-ended ground truth has no evaluable tokens")
            opened.append(len(gt & tokens(prediction)) / len(gt))
    if not ids:
        raise ValueError("No predictions supplied")
    return {'n':len(ids), 'n_open':len(opened), 'n_closed':len(closed),
            'open_token_recall_pct':100*sum(opened)/len(opened) if opened else None,
            'closed_accuracy_pct':100*sum(closed)/len(closed) if closed else None}
