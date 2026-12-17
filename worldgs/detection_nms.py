import numpy as np

def select_detections(rows,limit=32):
    selected=[]
    for row in sorted(rows,key=lambda r:-r['score']):
        a=np.asarray(row['box']);duplicate=False
        for prior in selected:
            if prior['label'].strip().lower()!=row['label'].strip().lower():continue
            b=np.asarray(prior['box'])
            inter=np.maximum(np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]),0).prod()
            union=np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-inter
            if inter/max(union,1)>.75:duplicate=True;break
        if not duplicate:selected.append(row)
    return selected if limit==0 else selected[:limit]
