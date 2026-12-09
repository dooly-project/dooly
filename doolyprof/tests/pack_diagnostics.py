"""Pack diagnostic evidence without following checkpoint links or copying weights."""
import argparse
import json
from pathlib import Path
import re
import zipfile

WEIGHTS={'.safetensors','.bin','.pt','.pth','.onnx','.gguf'}


def pack(root,destination,omit_pickles=False):
    root,destination=Path(root).resolve(),Path(destination).resolve()
    if not root.is_dir():
        raise ValueError('Results directory does not exist: '+str(root))
    if root==destination or root in destination.parents:
        raise ValueError('Archive must be outside the evidence directory')
    references=[]
    with zipfile.ZipFile(destination,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(root.rglob('*')):
            relative=str(path.relative_to(root))
            if path.is_symlink():
                references.append(dict(path=relative,target=str(path.resolve()),kind='symlink'))
            elif path.is_file() and path.suffix in WEIGHTS:
                references.append(dict(path=relative,kind='weight-payload-omitted'))
            elif path.is_file() and omit_pickles and path.suffix=='.pkl':
                references.append(dict(path=relative,kind='model-pickle-omitted'))
            elif path.is_file():archive.write(path,relative)
        archive.writestr('excluded-weight-references.json',json.dumps(references,indent=2))
    return destination


def latest_run(prefix,home=None):
    """Resolve timestamped results from a fresh shell, without saved variables."""
    if not re.fullmatch(r'[A-Za-z0-9_.-]+',prefix):
        raise ValueError('Results prefix must contain only letters, numbers, dots, dashes or underscores')
    home=Path.home() if home is None else Path(home)
    pattern=re.compile(re.escape(prefix)+r'\d{8}-\d{6}')
    runs=[p for p in home.iterdir() if pattern.fullmatch(p.name) and p.is_dir()
          and (p/'report.json').is_file()]
    if not runs:raise ValueError('No result directories with reports found for '+prefix)
    return max(runs,key=lambda p:p.name)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path,nargs='?')
    p.add_argument('--latest-prefix',help='Find latest timestamped results with this prefix in your home directory')
    p.add_argument('--out',type=Path)
    p.add_argument('--omit-pickles',action='store_true',help='Exclude trained-model/IPC pickles; retain CSV predictions and databases')
    a=p.parse_args()
    if (a.root is None)==(a.latest_prefix is None):p.error('Choose a results path or --latest-prefix')
    try:
        root=a.root if a.root is not None else latest_run(a.latest_prefix)
        print('Packing:',root,flush=True)
        if (root/'report.json').is_file():
            report=json.loads((root/'report.json').read_text())
            print('Collection complete:',report.get('collection_complete','not recorded'),flush=True)
        print(pack(root,a.out or root.with_suffix('.zip'),omit_pickles=a.omit_pickles))
    except (ValueError,OSError) as error:p.error(str(error))


if __name__=='__main__':main()
