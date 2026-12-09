"""Reuse paired profiling only when its source and measurement settings match."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile


def source_digest(files):
    digest=hashlib.sha256()
    for folder in ('doolyprof/','doolysim/'):
        for name in sorted(n for n in files if n.startswith(folder) and n.endswith('.py')):
            digest.update(name.encode());digest.update(files[name])
    return digest.hexdigest()


def profiling_digest(files):
    dependencies={'doolyprof/tests/sim_attention_ab_hooks.py',
                  'doolyprof/tests/sim_attention_ab_common.py',
                  'doolyprof/tests/attention_accuracy_probe.py',
                  'doolyprof/tests/diagnostic_matrix.py'}
    selected={n:v for n,v in files.items() if n.startswith('doolyprof/') and
              ('/tests/' not in n or n in dependencies or '/sim_ab_bootstrap/' in n)}
    return source_digest(selected)


def compatible_profile(old,new):
    keys=('model','backend','gpu','profile_context','profile_num_seqs','trace_num_seqs',
          'token_budget','kv_bytes')
    return all(old.get(k)==new.get(k) for k in keys)


def validated_profiles(repo,root,revision):
    repo,root=Path(repo),Path(root)
    report=json.loads((root/'report.json').read_text())
    archive=subprocess.run(['git','archive',revision,'doolyprof','doolysim'],cwd=repo,
                           capture_output=True,check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        prior={f.name:tar.extractfile(f).read() for f in tar if f.isfile() and f.name.endswith('.py')}
    if source_digest(prior)!=report['source_digest']:
        raise ValueError('Reuse revision does not match the recorded profiling source')
    current={str(p.relative_to(repo)):p.read_bytes() for p in (repo/'doolyprof').rglob('*.py')}
    if profiling_digest(prior)!=profiling_digest(current):
        raise ValueError('Profiling implementation changed; collect fresh measurements')
    profiles=[]
    for task in report['tasks'].values():
        out=Path(task.get('output',''))
        if (out/'database-audit.json').is_file():
            if not (out/'current.db').is_file() or not (out/'profile/attention-pairs.jsonl').is_file():
                raise ValueError('Missing paired profiling artifacts')
            profiles.append(dict(config=task['config'],output=str(out),revision=revision,
                                 source_digest=report['source_digest']))
    if not profiles:raise ValueError('No completed profiling stages available')
    return profiles
