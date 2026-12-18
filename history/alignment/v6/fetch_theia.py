"""Download only public, pinned Theia assets; preserve existing verified files."""
import hashlib
import json
from pathlib import Path
import urllib.request

BASE = Path(__file__).resolve().parent

def get_json(url):
    with urllib.request.urlopen(url, timeout=60) as response:
        return json.load(response)

def main():
    evidence = BASE / 'evidence'
    evidence.mkdir(exist_ok=True)
    repo = 'theaiinstitute/theia-base-patch16-224-cdiv'
    meta = json.loads((evidence / 'theia_model_api.json').read_text())
    revision = meta['sha']
    backbone_repo = 'facebook/deit-base-patch16-224'
    backbone_meta = get_json('https://huggingface.co/api/models/' + backbone_repo)
    (evidence / 'theia_backbone_api.json').write_text(json.dumps(backbone_meta, indent=2))
    files = [(repo, revision, name, BASE / 'assets/theia' / name)
             for name in ['config.json', 'theia_model.py', 'LICENSE', 'model.safetensors']]
    files += [(backbone_repo, backbone_meta['sha'], name, BASE / 'assets/theia_backbone' / name)
              for name in ['config.json', 'preprocessor_config.json']]
    rows = []
    for owner, rev, name, destination in files:
        destination.parent.mkdir(parents=True, exist_ok=True)
        url = f'https://huggingface.co/{owner}/resolve/{rev}/{name}'
        if not destination.exists():
            partial = destination.with_suffix(destination.suffix + '.partial')
            with urllib.request.urlopen(url, timeout=120) as response, partial.open('wb') as stream:
                while chunk := response.read(8 * 1024 * 1024):
                    stream.write(chunk)
            partial.replace(destination)
        digest = hashlib.sha256(destination.read_bytes()).hexdigest()
        rows.append(dict(repo=owner, revision=rev, file=name, local_path=str(destination),
                         bytes=destination.stat().st_size, sha256=digest, url=url))
        print(name, destination.stat().st_size, digest, flush=True)
    (evidence / 'theia_assets.json').write_text(json.dumps(rows, indent=2) + '\n')

if __name__ == '__main__':
    main()
