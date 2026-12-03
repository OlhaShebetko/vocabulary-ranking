"""Export the reviewed Git-visible publication set without staging or Git writes."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
ROOT_FILES = {'.gitignore', 'README.md', 'pyproject.toml'}
ROOTS = {'src', 'scripts', 'tests', 'configs', 'requirements', 'docs', 'data', 'results'}
SECRET = re.compile(r'\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|hf_[A-Za-z0-9]{20,}|(?:AKIA|ASIA)[A-Z0-9]{16}|sk-[A-Za-z0-9_-]{24,})\b|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----')


def publication_files():
    output = subprocess.check_output(
        ['git', 'ls-files', '--cached', '--others', '--exclude-standard', '-z'], cwd=ROOT)
    names = sorted(set(output.decode().split('\0')) - {''})
    files = []
    for name in names:
        path = ROOT / name
        if not path.is_file():
            raise ValueError(f'Missing publication file: {name}')
        if path.is_symlink() or path.resolve().is_relative_to(ROOT / '.git'):
            raise ValueError(f'Unsafe publication path: {name}')
        if name not in ROOT_FILES and Path(name).parts[0] not in ROOTS:
            raise ValueError(f'Unreviewed root file: {name}')
        if path.stat().st_size > 5 * 1024 * 1024:
            raise ValueError(f'Publication file exceeds 5 MiB: {name}')
        if path.suffix.lower() in {'.py', '.md', '.json', '.csv', '.txt', '.toml', '.sha256'}:
            text = path.read_text(encoding='utf-8-sig')
            if SECRET.search(text):
                raise ValueError(f'Potential secret in {name}; values are not printed')
            if any(prefix in text for prefix in ('/' + 'Users/', '/' + 'home/')):
                raise ValueError(f'Absolute home path in {name}')
        files.append((name, path))
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='New/empty directory outside the working tree')
    args = parser.parse_args()
    files = publication_files()
    if args.output:
        destination = args.output.resolve()
        if destination == ROOT or destination.is_relative_to(ROOT):
            parser.error('Export outside the working tree')
        if destination.exists() and any(destination.iterdir()):
            parser.error('Destination must be empty')
        for name, source in files:
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    print(json.dumps({'file_count': len(files), 'total_bytes': sum(p.stat().st_size for _, p in files),
        'files': {n: hashlib.sha256(p.read_bytes()).hexdigest() for n, p in files}}, indent=2))


if __name__ == '__main__':
    main()
