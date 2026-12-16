"""Install the reviewed PR variant builder in the external campaign worker.

Changes only native()'s config_variant branch, keeps a backup, and rejects
unrecognized code. No existing model, campaign job or database is changed.
"""
import argparse
import ast
from datetime import datetime,timezone
import os
from pathlib import Path


def replacement(source,builder):
    tree=ast.parse(source)
    functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='native']
    if len(functions)!=1:raise ValueError('Need exactly one native worker function')
    candidates=[n for n in functions[0].body if isinstance(n,ast.If)
                and 'config_variant' in ast.get_source_segment(source,n.test)]
    if len(candidates)!=1:raise ValueError('Need exactly one recognized config_variant branch')
    node=candidates[0]
    segment=ast.get_source_segment(source,node)
    if '_dooly_preserved_variant_builder' in segment:
        raise ValueError('Builder already adopted; inspect the existing helper path')
    if 'from config_variants import transform' not in segment or 'variant-model' not in segment or node.orelse:
        raise ValueError('Unrecognized variant-building code; refusing to rewrite it')
    lines=source.splitlines(keepends=True)
    pad=' '*node.col_offset
    body=("if spec.get('config_variant','original')!='original':\n"
          "    import importlib.util as _variant_import\n"
          f"    _variant_spec=_variant_import.spec_from_file_location('_dooly_preserved_variant_builder',{str(Path(builder).resolve())!r})\n"
          "    _variant_module=_variant_import.module_from_spec(_variant_spec)\n"
          "    _variant_spec.loader.exec_module(_variant_module)\n"
          "    local=folder/'variant-model'\n"
          "    _variant_manifest=_variant_module.build_variant(path,local,spec['config_variant'])\n"
          "    write(folder/'config_intervention.json',dict(variant=spec['config_variant'],changes=_variant_manifest['changes']))\n"
          "    path=str(local)\n")
    updated=''.join(lines[:node.lineno-1])+''.join(pad+l+'\n' for l in body.splitlines())+''.join(lines[node.end_lineno:])
    ast.parse(updated)
    return updated


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runner',type=Path,required=True)
    p.add_argument('--apply',action='store_true',help='Apply with backup; otherwise print a diff')
    a=p.parse_args()
    file=a.runner/'worker.py'
    before=file.read_text()
    builder=Path(__file__).with_name('model_variants.py')
    after=replacement(before,builder)
    if not a.apply:
        import difflib
        print(''.join(difflib.unified_diff(before.splitlines(True),after.splitlines(True),
              fromfile=str(file),tofile=str(file)+' (preserved variant builder)')))
        return
    backup=file.with_name('worker.before-variant-builder-'+datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S-%f')+'.py')
    backup.write_text(before)
    temp=file.with_name('worker.py.variant-builder.tmp')
    temp.write_text(after);os.chmod(temp,file.stat().st_mode);temp.replace(file)
    print('Updated:',file,'\nBackup:',backup)


if __name__=='__main__':main()
