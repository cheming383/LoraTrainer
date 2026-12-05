"""Small runtime fingerprint for verifying checkpoint compatibility."""
import importlib.metadata
import json
import sys


def get_runtime_info():
    import torch
    names = ('diffusers', 'transformers', 'accelerate', 'bitsandbytes',
             'optimum-quanto', 'peft', 'numpy', 'safetensors')
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {'python': sys.version.split()[0], 'torch': str(torch.__version__),
            'cuda': str(torch.version.cuda), 'packages': versions}


if __name__ == '__main__':
    print(json.dumps(get_runtime_info(), sort_keys=True))
