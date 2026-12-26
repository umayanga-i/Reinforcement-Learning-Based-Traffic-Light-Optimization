"""Publish complete best and final model bundles after successful training."""
import argparse
import filecmp
import json
from pathlib import Path
import shutil
import tempfile


def export_models(run: Path, output: Path) -> Path:
    """Atomically copy portable bundles and their run configuration; verify retries."""
    if json.loads((run / 'status.json').read_text())['status'] != 'complete':
        raise ValueError('Finish training before exporting model bundles')
    output.parent.mkdir(parents=True, exist_ok=True)
    names = ('best', 'final', 'selection.json', 'configuration.json')
    if output.exists():
        for name in names:
            source = run / name
            files = source.rglob('*') if source.is_dir() else (source,)
            for path in files:
                if path.is_file() and not filecmp.cmp(path, output / path.relative_to(run), shallow=False):
                    raise ValueError(f'Existing export differs from this run: {output}')
        return output
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / 'models'
        stage.mkdir()
        for name in names:
            source = run / name
            if source.is_dir():
                shutil.copytree(source, stage / name)
            else:
                shutil.copyfile(source, stage / name)
        stage.rename(output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(f'Saved model bundles: {export_models(args.run.resolve(), args.output.resolve())}')


if __name__ == '__main__':
    main()
