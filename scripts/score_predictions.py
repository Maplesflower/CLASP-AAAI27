import argparse
import json
from pathlib import Path
from clasp.metrics import evaluate

def main():
    p=argparse.ArgumentParser(description="Score JSONL predictions; errors cause failure.")
    p.add_argument('predictions')
    args=p.parse_args()
    with open(args.predictions) as f:
        rows=[json.loads(line) for line in f if line.strip()]
    meta=Path(str(args.predictions)+'.metadata.json')
    if meta.exists():
        metadata=json.loads(meta.read_text())
        if not metadata.get('complete') or metadata['n'] != len(rows):
            p.error('Incomplete run or sample count mismatch; refusing to score partial results')
    print(json.dumps(evaluate(rows), indent=2))
if __name__ == '__main__':
    main()
