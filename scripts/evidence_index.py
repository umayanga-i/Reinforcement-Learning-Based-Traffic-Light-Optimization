"""Index the committed evidence gallery without publishing ignored raw captures."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'project_evidence'


def main() -> None:
    gallery = EVIDENCE / 'gallery'
    manifest = json.loads((gallery / 'selection.json').read_text())
    lines = [
        '# Selected evidence files', '',
        'Only the reviewed gallery is linked here. Raw captures, logs, caches, model binaries '
        'and full research run directories stay local. See [the gallery explanation](README.md) '
        'and [main README](../README.md) for interpretation and video previews.', '',
        'The demonstrations use a separate 240 s profile with emergency probability 0.12. '
        'They illustrate behavior; they do not establish comparative research performance. '
        'Each retained screenshot/video has a JSON sidecar. Checksums and source filenames '
        'are recorded in [selection.json](gallery/selection.json).', '',
        '| Selected file | Explanation |',
        '|---|---|',
    ]
    for item in manifest['artifacts']:
        relative = 'gallery/' + item['file']
        lines.append(f'| [{item["file"]}]({relative}) | {item["caption"].replace("|", "/")} |')
    (EVIDENCE / 'EVIDENCE_INDEX.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
