"""Run a fixed JSONL evaluation manifest on LLaVA-Med or Quilt-LLaVA."""
import argparse
import json
import hashlib
import importlib.metadata
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', required=True, help='JSONL: id, image, question, answer')
    p.add_argument('--output', required=True, help='New JSONL file; existing files are never overwritten')
    p.add_argument('--backbone', choices=['llava-med','quilt'], default='llava-med')
    p.add_argument('--model', required=True, help='Model directory or Hugging Face ID')
    p.add_argument('--method', choices=['clasp'], default='clasp')
    p.add_argument('--keep-ratio', type=float, default=.1)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--max-new-tokens', type=int, default=64)
    args=p.parse_args()
    if not 0 < args.keep_ratio <= 1 or args.max_new_tokens < 1:
        p.error('Invalid token budget')
    manifest=Path(args.manifest).resolve()
    rows=[json.loads(x) for x in manifest.read_text().splitlines() if x.strip()]
    if not rows:
        p.error('Manifest must be nonempty')
    for row in rows:
        for key in ('id','image','question','answer'):
            if key not in row:
                p.error(f'Missing field: {key}')
        row['image']=str((manifest.parent / row['image']).resolve())
        if not Path(row['image']).is_file():
            p.error(f"Image not found: {row['image']}")
    if len({r['id'] for r in rows}) != len(rows):
        p.error('Manifest IDs must be unique')
    output=Path(args.output)
    if output.exists() or Path(str(output)+'.metadata.json').exists():
        p.error('Output or metadata already exists; choose a new output path')
    import torch
    if not torch.cuda.is_available():
        p.error('CUDA is required for full-model inference. Use examples/synthetic_demo.py on CPU.')
    from clasp.paths import setup_hf_env
    setup_hf_env()
    if args.backbone == 'llava-med':
        from models.llava_med import LlavaMedInferencer as Inferencer
    else:
        from models.quilt_llava import QuiltLlavaInferencer as Inferencer
    from clasp.clasp import install_clasp, uninstall_clasp
    from clasp.metrics import evaluate
    from PIL import Image
    runner=Inferencer(snapshot=args.model, device=args.device)
    install_clasp(runner.model, keep_ratio=args.keep_ratio)
    output.parent.mkdir(parents=True, exist_ok=True)
    metadata=vars(args).copy()
    metadata.update(torch=torch.__version__, cuda=torch.version.cuda,
                    transformers=importlib.metadata.version("transformers"),
                    manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                    gpu=torch.cuda.get_device_name(args.device), n=len(rows),
                    timing='Synchronized model.generate wall time; NOT TTFT', complete=False)
    meta=Path(str(output)+'.metadata.json')
    meta.write_text(json.dumps(metadata,indent=2))
    predictions=[]
    try:
        with output.open('x') as f:
            for row in rows:
                result=dict(row)
                try:
                    with Image.open(row['image']) as image:
                        pred=runner.infer(image, row['question'], max_new_tokens=args.max_new_tokens)
                    result.update(prediction=pred.pop('answer'), **pred)
                except Exception as exc:
                    result['error']=f'{type(exc).__name__}: {exc}'
                    f.write(json.dumps(result)+'\n'); f.flush()
                    raise
                f.write(json.dumps(result)+'\n'); f.flush()
                predictions.append(result)
        metadata.update(complete=True, scores=evaluate(predictions))
        print(json.dumps(metadata['scores'],indent=2))
    finally:
        meta.write_text(json.dumps(metadata,indent=2))
        uninstall_clasp(runner.model)
if __name__ == '__main__':
    main()
