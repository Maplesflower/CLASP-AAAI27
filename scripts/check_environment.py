import importlib.metadata as md
import json
import platform
import torch
versions={}
for name in ('torch','transformers','accelerate','numpy','Pillow'):
    try: versions[name]=md.version(name)
    except md.PackageNotFoundError: versions[name]=None
print(json.dumps(dict(python=platform.python_version(), platform=platform.platform(),
                     packages=versions,cuda=torch.version.cuda,cuda_available=torch.cuda.is_available()),indent=2))
