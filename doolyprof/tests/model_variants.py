"""Config-only dummy-weight variants built from the source's complete config.

Never use a campaign's summarized model metadata as a replacement config.
Weight payloads are not copied. Safetensors links preserve loader metadata;
these diagnostic variants must only be loaded with load_format='dummy'.
"""
import argparse
import copy
import json
import math
from pathlib import Path
import shutil


def build_variant(source, destination, variant):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination == source or source in destination.parents:
        raise ValueError('Variant destination must be outside the source directory')
    field = {'theta_x2': 'rope_theta', 'table_x2': 'max_position_embeddings'}.get(variant)
    if field is None:
        raise ValueError('Unknown variant: ' + variant)
    original = json.loads((source / 'config.json').read_text())
    config = copy.deepcopy(original)
    changes = []

    def visit(node, path):
        if not isinstance(node, dict):
            return
        if field in node:
            value = node[field]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError('Invalid intervention field: ' + '.'.join(path + [field]))
            node[field] = value * 2
            changes.append(dict(path=path + [field], before=value, after=node[field]))
        # Explicit architecture containers; never traverse quantization metadata.
        for key in ('text_config', 'rope_parameters', 'rope_scaling'):
            child = node.get(key)
            if isinstance(child, dict):
                visit(child, path + [key])
                if key != 'text_config':
                    for name, nested in child.items():
                        if isinstance(nested, dict):
                            visit(nested, path + [key, name])

    visit(config, [])
    if not changes:
        raise ValueError('Intervention field absent from source: ' + field)
    # Preserve every non-weight sidecar, including standalone quantization JSON.
    shutil.copytree(source, destination, symlinks=False, ignore=shutil.ignore_patterns(
        '*.safetensors', '*.bin', '*.pt', '*.pth', '*.onnx', '*.gguf'))
    # AutoGPTQ 0.31 derives quantized layer names from safetensors headers when
    # modules_in_block_to_quantize is absent. Config JSON alone is insufficient.
    # Reference the original files; never fabricate tensor headers or copy GBs.
    references=[]
    for weights in sorted(source.glob('*.safetensors')):
        if not weights.is_file():
            raise ValueError('Missing source safetensors file: '+str(weights))
        target=weights.resolve()
        (destination/weights.name).symlink_to(target)
        references.append(dict(name=weights.name,target=str(target)))
    (destination / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    manifest = dict(source=str(source), destination=str(destination), variant=variant,
                    changes=changes, load_format='dummy',safetensors_references=references)
    (destination / 'dooly_variant.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


def require_same_loaded_quantization(baseline, candidate):
    """Compare actual loaded QKV representation within one vLLM environment."""
    for field in ('version', 'module_path', 'quant_method', 'parameters'):
        if field not in baseline or field not in candidate or not baseline[field] or baseline[field] != candidate[field]:
            raise RuntimeError('Variant changed loaded quantization/representation: ' + field)
    return True


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--variant', choices=['theta_x2', 'table_x2'], required=True)
    args = parser.parse_args()
    print(json.dumps(build_variant(args.source, args.out, args.variant), indent=2))
