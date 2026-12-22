"""Complete relation payloads; transport failures are never semantic unknowns."""
import hashlib,json,re
from pathlib import Path

VERSION=1


class RelationTransportError(ValueError):
    pass


def payload(text):
    text=text.strip()
    blocks=re.findall(r'```(?:json)?\s*([\s\S]*?)```',text,flags=re.I)
    if blocks:
        if len(blocks)!=1:raise RelationTransportError('Expected one JSON payload')
        text=blocks[0].strip()
    starts=[text.find(c) for c in ('[','{') if text.find(c)>=0]
    if not starts:raise RelationTransportError('No JSON payload')
    start=min(starts)
    try:value,end=json.JSONDecoder().raw_decode(text[start:])
    except ValueError as error:raise RelationTransportError('Incomplete or invalid JSON: '+str(error)) from error
    remainder=text[start+end:].strip()
    if remainder and any(c in remainder for c in '{}[]'):raise RelationTransportError('Multiple or trailing JSON payloads')
    if isinstance(value,list):return value
    if isinstance(value,dict) and isinstance(value.get('objects'),list):return value['objects']
    # A bare instance is never mistaken for a full multi-instance response.
    raise RelationTransportError('Expected an array or an objects array')


def validate(rows,expected,key,validator):
    expected=set(expected);occurrences={};issues=[]
    for row in rows:
        identity=row.get(key) if isinstance(row,dict) else None
        if identity not in expected:issues.append(dict(id=identity,reason='unknown_or_missing_id'));continue
        occurrences.setdefault(identity,[]).append(row)
    valid={}
    for identity,values in occurrences.items():
        if len(values)!=1:issues.append(dict(id=identity,reason='duplicate_id'));continue
        error=validator(values[0])
        if error:issues.append(dict(id=identity,reason=error))
        else:valid[identity]=values[0]
    return valid,dict(expected_ids=sorted(expected),received_ids=sorted(occurrences),
                      valid_ids=sorted(valid),missing_ids=sorted(expected-set(valid)),issues=issues,
                      complete=set(valid)==expected and not issues)


def scene_schema(row,known):
    if row.get('kind') not in {'component_of','attached_to','resting_on','standing_on','unknown'}:return 'invalid_relation_kind'
    if row.get('parent') not in set(known)|{'floor','wall','ceiling','unknown'}:return 'invalid_parent_id'
    if row.get('confidence') not in {'observed','plausible','unknown'}:return 'invalid_confidence'
    if not isinstance(row.get('evidence'),str) or not row['evidence'].strip():return 'missing_evidence'
    if row['parent']==row.get('id'):return 'self_parent'
    return None


def support_schema(row,known):
    values=row.get('support_candidates')
    if not isinstance(values,list) or not 1<=len(values)<=3:return 'invalid_support_candidates'
    for value in values:
        if not isinstance(value,dict):return 'invalid_support_candidate'
        if value.get('parent') not in set(known)|{'floor','wall','ceiling','unknown'}:return 'invalid_parent_id'
        if value.get('state') not in {'standing','resting_on','leaning','hanging','attached','unknown'}:return 'invalid_support_state'
        if value.get('confidence') not in {'observed','plausible','unknown'}:return 'invalid_confidence'
        if not isinstance(value.get('evidence'),str) or not value['evidence'].strip():return 'missing_evidence'
    return None


def collect(expected,key,validator,ask,folder,*,cached_raw=None,batch_size=6):
    """Retain valid rows, retry only missing/broken IDs, then split batches.

    `unknown` is a valid model observation with explicit evidence. Invalid or
    truncated transport never creates an unknown placeholder.
    """
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);expected=list(expected);valid={};events=[]
    if cached_raw is not None:
        try:
            rows=payload(cached_raw);values,audit=validate(rows,expected,key,validator)
            valid.update(values);events.append(dict(source='verified_previous_raw',audit=audit))
        except RelationTransportError as error:events.append(dict(source='previous_raw',error=str(error)))
    pending=[k for k in expected if k not in valid];batches=[pending[i:i+batch_size] for i in range(0,len(pending),batch_size)]
    attempts=0
    while batches:
        batch=batches.pop(0)
        for retry in range(2):
            attempts+=1
            raw=ask(batch,attempts);(folder/f'attempt_{attempts:03d}.txt').write_text(raw,encoding='utf-8')
            try:
                rows=payload(raw);values,audit=validate(rows,batch,key,validator)
                valid.update(values);events.append(dict(attempt=attempts,ids=batch,audit=audit))
            except RelationTransportError as error:events.append(dict(attempt=attempts,ids=batch,error=str(error)))
            batch=[k for k in batch if k not in valid]
            if not batch:break
        if batch:
            if len(batch)>1:
                middle=len(batch)//2;batches=[batch[:middle],batch[middle:]]+batches
            else:
                report=dict(version=VERSION,complete=False,expected_ids=expected,valid_ids=sorted(valid),missing_ids=[k for k in expected if k not in valid],events=events)
                (folder/'transport.json').write_text(json.dumps(report,indent=2))
                (folder/'partial_valid_rows.json').write_text(json.dumps(list(valid.values()),indent=2))
                raise RelationTransportError('Relation transport incomplete; missing IDs '+str(report['missing_ids'])+'. See '+str(folder/'transport.json'))
    rows=[valid[k] for k in expected]
    report=dict(version=VERSION,complete=True,expected_ids=expected,received_ids=expected,missing_ids=[],events=events,
                rows_sha256=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest(),unknown_semantics_are_not_transport_errors=True)
    (folder/'transport.json').write_text(json.dumps(report,indent=2));return rows,report


def cache_valid(value,expected,key,validator):
    if not isinstance(value,dict) or not value.get('transport',{}).get('complete'):return False
    rows=value.get('canonical_rows')
    if not isinstance(rows,list):return False
    _,audit=validate(rows,expected,key,validator)
    digest=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()
    return audit['complete'] and value['transport'].get('rows_sha256')==digest
