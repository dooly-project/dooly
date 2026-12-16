"""Audits and scoring for an Attention-only DoolySim intervention (stdlib only)."""
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import sqlite3
import statistics

SHAPES=('num_tokens','num_requests','is_context','is_prefill','kv_cache_size','prefill_chunk_size',
        'activated_experts','local_pairs')
LATENCIES=('mean_latency_ms','median_latency_ms','max_latency_ms','min_latency_ms','std_latency_ms')
METRICS=('mean_ttft_ms','mean_tpot_ms','mean_e2e_ms','duration_s','output_tokens_per_s')


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,default=str)+'\n')


def stats(samples):
    samples=list(map(float,samples))
    if not samples or any(not math.isfinite(x) or x<=0 for x in samples):raise ValueError('Invalid samples')
    mean=sum(samples)/len(samples)
    return dict(zip(LATENCIES,(mean,sorted(samples)[len(samples)//2],max(samples),min(samples),
                              (sum((x-mean)**2 for x in samples)/len(samples))**.5)))


def row_key(row):
    return tuple(row.get(k) for k in ('signature_hash',)+SHAPES+('device','engine'))


def pair_key(record):
    w=dict(record['workload'])
    w['is_context']=all(w.get(k) is not None for k in ('is_prefill','kv_cache_size','prefill_chunk_size'))
    return row_key(dict(w,signature_hash=record['signature_hash'],device=record['device'],engine=record['engine']))


def audit_db(path):
    con=sqlite3.connect(path);con.row_factory=sqlite3.Row
    try:
        ops=[dict(r) for r in con.execute('SELECT s.signature_hash,s.operation_name,mo.count '
             'FROM model_operations mo JOIN signatures s USING(operation_id)')]
        if not ops or not any(o['operation_name']=='Attention' for o in ops):raise ValueError('No complete model/Attention inventory')
        if len({o['signature_hash'][:8] for o in ops})!=len({o['signature_hash'] for o in ops}):
            raise ValueError('Simulator short-signature collision')
        for op in ops:
            n=con.execute('SELECT COUNT(*) FROM results WHERE signature_hash=? AND median_latency_ms>0',
                          (op['signature_hash'],)).fetchone()[0]
            if op['count']<=0 or n<5:raise ValueError('Missing profiling/training coverage: '+str(op))
        return dict(operations=len(ops),attention_signatures=sorted({o['signature_hash'] for o in ops if o['operation_name']=='Attention'}))
    finally:con.close()


def make_graph_db(current,graph,pairs):
    current,graph,pairs=Path(current),Path(graph),Path(pairs)
    if graph.exists():raise ValueError('Graph DB already exists; use a new experiment directory')
    source=sqlite3.connect(current);source.row_factory=sqlite3.Row
    target=sqlite3.connect(graph)
    try:
        source.backup(target)
        attention=[dict(r) for r in source.execute('SELECT r.* FROM results r JOIN signatures s USING(signature_hash) WHERE s.operation_name="Attention"')]
        records={}
        total=0
        for line in pairs.read_text().splitlines():
            record=json.loads(line);total+=1
            if record.get('correctness_passed') is not True or record.get('actual_method')!='graph':
                raise ValueError('Unvalidated graph timing')
            records[pair_key(record)]=record  # writer also keeps the last duplicate workload
        if not attention or set(records)!={row_key(r) for r in attention}:raise ValueError('Paired Attention workload coverage differs')
        for row in attention:
            rec=records[row_key(row)]
            baseline=stats(rec['current_samples_ms']);replacement=stats(rec['graph_samples_ms'])
            if any(not math.isclose(row[k],baseline[k],rel_tol=1e-12,abs_tol=1e-12) for k in LATENCIES):
                raise ValueError('Paired current timings do not match the database')
            target.execute('UPDATE results SET '+','.join(k+'=?' for k in LATENCIES)+' WHERE id=?',
                           [replacement[k] for k in LATENCIES]+[row['id']])
        target.commit()
    finally:source.close();target.close()
    return dict(paired_records=total,attention_rows=len(attention),**assert_attention_only(current,graph))


def assert_attention_only(current,graph):
    a,b=sqlite3.connect(current),sqlite3.connect(graph)
    a.row_factory=b.row_factory=sqlite3.Row
    try:
        schema=lambda c:[tuple(r) for r in c.execute('SELECT type,name,sql FROM sqlite_master ORDER BY type,name')]
        if schema(a)!=schema(b):raise ValueError('Database schemas changed')
        attn={r[0] for r in a.execute('SELECT signature_hash FROM signatures WHERE operation_name="Attention"')}
        changed=unchanged=0
        for kind,table,_ in schema(a):
            if kind!='table':continue
            name='"'+table.replace('"','""')+'"'
            left=a.execute('SELECT * FROM '+name+' ORDER BY rowid')
            right=b.execute('SELECT * FROM '+name+' ORDER BY rowid')
            for x,y in itertools.zip_longest(left,right):
                if x is None or y is None:raise ValueError('Database row counts changed: '+table)
                x,y=dict(x),dict(y)
                allow=set(LATENCIES) if table=='results' and x['signature_hash'] in attn else set()
                if any(x[k]!=y[k] for k in x if k not in allow):raise ValueError('Non-Attention field changed: '+table)
                if x!=y:changed+=1
                else:unchanged+=1
        return dict(changed_attention_rows=changed,unchanged_rows=unchanged,attention_only=True)
    finally:a.close();b.close()


def cache_files(root):
    return {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in Path(root).rglob('*') if p.is_file()}


def assert_cache_only(current,graph):
    a,b=cache_files(current),cache_files(graph)
    protected=lambda k:not Path(k).name.startswith('Attention_')
    a={k:v for k,v in a.items() if protected(k)};b={k:v for k,v in b.items() if protected(k)}
    if not a or a!=b:raise ValueError('Non-Attention prediction/model cache changed')
    return dict(identical_non_attention_files=len(a),attention_only=True)


def workloads(requests=16,seed=42):
    """Held-out prompt lengths; exact token IDs shared by real vLLM and both arms."""
    rng=random.Random(seed);result=[]
    for regime,choices in [('prefill',[(768,8)]),('decode',[(192,64)]),('mixed',[(192,48),(384,32),(768,16)])]:
        for rate in (0,20,200):
            rows=[]
            for i in range(requests):
                n,out=choices[i%len(choices)]
                rows.append(dict(request_id=f'{regime}-{rate}-{i}',prompt_token_ids=[rng.randrange(100,1000) for _ in range(n)],
                                 output_len=out,arrival_time=0 if rate==0 else i/rate))
            result.append(dict(name=f'{regime}-{rate}rps',requests=rows))
    return result


def summarize_requests(requests,observed):
    """Times are seconds from workload start; IDs/counts must match exactly."""
    expected={r['request_id']:r for r in requests}
    if set(observed)!=set(expected):raise ValueError('Missing/extra completed requests')
    ttft=[];tpot=[];e2e=[];end=[];tokens=0
    for key,r in expected.items():
        o=observed[key];times=o['token_times_s'];finish=o['finish_time_s']
        if len(times)!=r['output_len'] or len(times)<2:raise ValueError('Output token count differs')
        if (any(not math.isfinite(t) for t in times+[finish]) or times!=sorted(times)
                or times[0]<r['arrival_time'] or finish<times[-1]):raise ValueError('Invalid token timestamps')
        ttft.append((times[0]-r['arrival_time'])*1000)
        tpot.append((times[-1]-times[0])*1000/(len(times)-1))
        e2e.append((finish-r['arrival_time'])*1000);end.append(finish);tokens+=len(times)
    duration=max(end)-min(r['arrival_time'] for r in requests)
    if duration<=0:raise ValueError('Invalid duration')
    return dict(mean_ttft_ms=statistics.mean(ttft),mean_tpot_ms=statistics.mean(tpot),
                mean_e2e_ms=statistics.mean(e2e),duration_s=duration,output_tokens_per_s=tokens/duration,
                completed=len(expected),output_tokens=tokens)


def compare(actual,current,graph):
    result=[]
    if set(actual)!=set(current) or set(graph)!=set(current):raise ValueError('Workload sets differ')
    for name in sorted(current):
        if name not in actual or name not in graph:raise ValueError('Missing workload result')
        reference={m:statistics.median(r['metrics'][m] for r in actual[name]) for m in METRICS}
        row=dict(workload=name,actual_repeats=len(actual[name]),reference=reference,
                 actual_range={m:[min(r['metrics'][m] for r in actual[name]),max(r['metrics'][m] for r in actual[name])] for m in METRICS},arms={})
        for arm,values in [('current',current[name]),('graph',graph[name])]:
            row['arms'][arm]={m:dict(predicted=values['metrics'][m],
                absolute_relative_error=abs(values['metrics'][m]/reference[m]-1) if reference[m]>0 else None,
                signed_error=values['metrics'][m]-reference[m]) for m in METRICS}
        row['closer']={m:('tie' if math.isclose(row['arms']['current'][m]['absolute_relative_error'] or 0,
                                                 row['arms']['graph'][m]['absolute_relative_error'] or 0,abs_tol=1e-8)
                           else min(row['arms'],key=lambda arm:row['arms'][arm][m]['absolute_relative_error']))
                       for m in METRICS if reference[m]>0}
        result.append(row)
    return result


def snapshot_batch(output):
    """Serialize actual scheduled shapes before the scheduler can update them."""
    prefill=[];decode=[]
    for r in output.scheduled_new_reqs:
        n=output.num_scheduled_tokens.get(r.req_id,0)
        if n:prefill.append([n,int(r.num_computed_tokens)])
    cached=output.scheduled_cached_reqs
    for i,rid in enumerate(cached.req_ids):
        n=output.num_scheduled_tokens.get(rid,0)
        if not n:continue
        if cached.num_output_tokens[i]==0:prefill.append([n,int(cached.num_computed_tokens[i])])
        else:
            if n!=1:raise ValueError('Speculative/multitoken decode is outside this comparison')
            decode.append(int(cached.num_computed_tokens[i]))
    total=int(output.total_num_scheduled_tokens)
    if total!=sum(n for n,_ in prefill)+len(decode):raise ValueError('Scheduled batch accounting differs')
    return dict(total_tokens=total,prefill=prefill,decode=decode)


def replay_scheduler_output(record):
    """Rebuild the exact predictor inputs; does not rerun or invent scheduling."""
    from types import SimpleNamespace as N
    new=[N(req_id='p'+str(i),num_computed_tokens=kv) for i,(_,kv) in enumerate(record['prefill'])]
    cached=N(req_ids=['d'+str(i) for i in range(len(record['decode']))],
             num_computed_tokens=record['decode'],num_output_tokens=[1]*len(record['decode']),
             num_reqs=len(record['decode']))
    tokens={r.req_id:record['prefill'][i][0] for i,r in enumerate(new)}
    tokens.update({rid:1 for rid in cached.req_ids})
    if sum(tokens.values())!=record['total_tokens']:raise ValueError('Replay batch total differs')
    return N(scheduled_new_reqs=new,scheduled_cached_reqs=cached,num_scheduled_tokens=tokens,
             total_num_scheduled_tokens=record['total_tokens'])


def compare_practice(actual,current,graph):
    if set(actual)!=set(current) or set(actual)!=set(graph):raise ValueError('Practice run sets differ')
    results=[]
    for name,runs in actual.items():
        indexed={r['repeat']:r for r in runs}
        if not runs or len(indexed)!=len(runs) or any(r['wall_ms']<=0 for r in runs):
            raise ValueError('Invalid/duplicate practice references')
        row=dict(name=name,actual_wall_ms_median=statistics.median(r['wall_ms'] for r in runs),
                 actual_wall_ms_range=[min(r['wall_ms'] for r in runs),max(r['wall_ms'] for r in runs)],arms={})
        for arm,predictions in [('current',current[name]),('graph',graph[name])]:
            if len(predictions)!=len(indexed) or {p['repeat'] for p in predictions}!=set(indexed):
                raise ValueError('Practice repeats differ')
            for p in predictions:
                ref=indexed[p['repeat']]
                if p['steps']!=len(ref['batches']) or p['output_tokens']!=ref['output_tokens']:
                    raise ValueError('Practice workload accounting changed')
            row['arms'][arm]=dict(predicted_ms_median=statistics.median(p['predicted_ms'] for p in predictions),
                median_paired_relative_error=statistics.median(abs(p['predicted_ms']/indexed[p['repeat']]['wall_ms']-1)
                                                               for p in predictions))
        x,y=(row['arms'][a]['median_paired_relative_error'] for a in ('current','graph'))
        row['closer']='tie' if math.isclose(x,y,abs_tol=1e-8) else ('current' if x<y else 'graph')
        results.append(row)
    return results
