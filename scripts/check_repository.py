"""Check the files a normal git add would include in the GitHub upload."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
MAX_FILE_BYTES = 50 * 1024 * 1024


def main() -> int:
    result = subprocess.run(['git', 'ls-files', '--cached', '--others', '--exclude-standard', '-z'],
                            cwd=ROOT, check=True, capture_output=True)
    names = {name.decode('utf-8') for name in result.stdout.split(b'\0') if name}
    paths = {ROOT / name for name in names if (ROOT / name).is_file()}
    errors = []
    for path in sorted(paths):
        relative = path.relative_to(ROOT).as_posix()
        if path.stat().st_size > MAX_FILE_BYTES:
            errors.append(f'Large upload file (>50 MiB): {relative}')
        if path.is_symlink():
            errors.append(f'Publish a real file rather than a local symlink: {relative}')
        if (relative.startswith(('reference/', '.venv', '.cache/')) or
                path.suffix in ('.whl', '.pyc', '.log', '.keras', '.h5', '.npz') or
                (relative.startswith(('models/', 'results/')) and path.name != '.gitkeep')):
            errors.append(f'Generated/local artifact in upload: {relative}')
        if path.suffix.lower() != '.md':
            continue
        # Inline links and nested image-preview links; omit fenced code examples.
        source = re.sub(r'```.*?```', '', path.read_text(encoding='utf-8'), flags=re.DOTALL)
        for match in re.finditer(r'\]\(([^)]+)\)', source):
            target = match.group(1).strip()
            if target.startswith('<') and '>' in target:
                target = target[1:target.index('>')]
            else:
                target = target.split(' "', 1)[0]
            parts = urlsplit(target)
            if parts.scheme or parts.netloc or not parts.path:
                continue
            linked = (path.parent / unquote(parts.path)).resolve()
            if not linked.exists():
                errors.append(f'Missing link in {relative}: {target}')
            elif linked.is_file() and linked not in paths:
                errors.append(f'Link points to an ignored/unpublished file in {relative}: {target}')
            elif linked.is_dir() and not any(p.is_relative_to(linked) for p in paths):
                errors.append(f'Link points to an unpublished directory in {relative}: {target}')
    manifest = ROOT / 'project_evidence/gallery/selection.json'
    if manifest.exists():
        for item in json.loads(manifest.read_text())['artifacts']:
            path = manifest.parent / item['file']
            if not path.is_file():
                errors.append(f'Missing gallery artifact: {item["file"]}')
                continue
            with path.open('rb') as stream:
                actual = hashlib.file_digest(stream, 'sha256').hexdigest()
            if actual != item['sha256']:
                errors.append(f'Gallery checksum mismatch: {item["file"]}')
            if path not in paths:
                errors.append(f'Gallery artifact excluded from Git: {item["file"]}')
    if errors:
        print('\n'.join(errors), file=sys.stderr)
        return 1
    total = sum(p.stat().st_size for p in paths)
    largest = max(paths, key=lambda p: p.stat().st_size)
    print(f'PASS: {len(paths)} upload files, {total / 1024**2:.2f} MiB; local Markdown links and gallery hashes verified.')
    print(f'Largest file: {largest.relative_to(ROOT)} ({largest.stat().st_size / 1024**2:.2f} MiB)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
