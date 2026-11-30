"""Download the pinned public corpus or record and download a model revision."""
import argparse
import json
import ssl
from pathlib import Path
from urllib.request import urlopen

import certifi


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('asset', choices=['data', 'model', 't5'])
    args = parser.parse_args()
    if args.asset == 'data':
        revision = 'feab702ec9fa6cc84e733f10a5f5a97f8bfa5a73'
        root = Path('data/raw/jados')
        root.mkdir(parents=True, exist_ok=True)
        paths = ['data/wikipedia_corpus/wikipedia_v0.1.3.json',
                 'experiment_dataset_splits/wikipedia_split_info.json', 'LICENSE', 'README.md']
        manifest = []
        for name in paths:
            url = f'https://raw.githubusercontent.com/tmu-nlp/JADOS/{revision}/{name}'
            with urlopen(url, timeout=60, context=ssl.create_default_context(cafile=certifi.where())) as response:
                raw = response.read()
            target = root / Path(name).name
            target.write_bytes(raw)
            manifest.append({'url': url, 'file': str(target), 'bytes': len(raw)})
            print(target, len(raw), flush=True)
        matcha_revision = 'aa39ff6ae98f58c4af6cf2ff3cf73dc8307e7581'
        matcha_root = Path('data/discovery/text')
        matcha_root.mkdir(parents=True, exist_ok=True)
        for name in ('matcha.comp', 'matcha.simp', 'matcha.tag', 'README.md'):
            url = f'https://raw.githubusercontent.com/EhimeNLP/matcha/{matcha_revision}/{name}'
            with urlopen(url, timeout=60, context=ssl.create_default_context(cafile=certifi.where())) as response:
                raw = response.read()
            target = matcha_root/f'matcha__{name}'
            target.write_bytes(raw)
            manifest.append({'url': url, 'file': str(target), 'bytes': len(raw)})
            print(target, len(raw), flush=True)
        (root/'download.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    else:
        from huggingface_hub import snapshot_download
        if args.asset == 't5':
            name = 'megagonlabs/t5-base-japanese-web'
            revision = '7a7211aacbdc06c47060793c6e032d22db2661af'
            root = Path('weights/t5-base-japanese-web')
            weight_patterns = ['pytorch_model.bin']
        else:
            name = 'Qwen/Qwen2.5-1.5B-Instruct'
            revision = '989aa7980e4cf806f80c7fef2b1adb7bc71aa306'
            root = Path('weights/Qwen2.5-1.5B-Instruct')
            weight_patterns = ['*.safetensors']
        root.mkdir(parents=True, exist_ok=True)
        print('Downloading', name, revision, flush=True)
        snapshot_download(name, revision=revision, local_dir=str(root), token=False,
                          allow_patterns=['*.json', '*.txt', '*.model',
                                          '*.tiktoken', 'LICENSE', 'README.md', *weight_patterns], max_workers=4)
        (root/'source.json').write_text(json.dumps({'model': name, 'revision': revision}, indent=2), encoding='utf-8')
        print('Model download complete', flush=True)


if __name__ == '__main__':
    main()
