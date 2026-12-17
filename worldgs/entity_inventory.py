"""Scene-independent category, part hierarchy and instance deduplication."""
import re,base64
import numpy as np

ALIASES={'table chair':'chair','table plant':'plant','twin bed':'bed','single bed':'bed','queen bed':'bed','bedside table':'nightstand','writing desk':'desk','table lamp':'lamp','desk lamp':'lamp','floor lamp':'lamp','pendant light':'lamp','ceiling light':'lamp','light fixture':'lamp','bookshelf':'bookcase','bookshelves':'bookcase','shelving unit':'bookcase','curtains':'curtain','window curtains':'curtain','roller blinds':'roller blind','blinds':'blind','armchair':'chair','desk chair':'chair','office chair':'chair','ergonomic office chair':'chair','dining chair':'chair','upholstered chair':'chair','books':'book group','book':'book group','stack of books':'book group','potted plant':'plant','wooden cabinet':'cabinet','low cabinet':'cabinet','storage cabinet':'cabinet','dining table':'table','low table':'table','coffee table':'table','tabletop':'table top','zabuton':'floor cushion','zabuton cushion':'floor cushion','zabuton floor cushion':'floor cushion','sliding door frame':'door frame','door jamb':'door frame','electrical outlet':'power outlet'}
SINGULAR={'shelves':'shelf','leaves':'leaf','feet':'foot','batteries':'battery'}
ATTRIBUTES={'volume','surface','texture','color','pattern','design','style','type','size','shape','orientation','position','location','direction','angle','slope','tilt','lean','radius','diameter','circumference','area','perimeter','line','curve','arc','sector','segment','chord'}
PARTS={'leg','seat','back','armrest','top','drawer','shelf','handle','hinge','screw','nail','bolt','rivet','pin','peg','tack','staple','bracket','clip','hook','mount','glass','wood','metal','paint','ink','wire','string','tape','glue','mat','frame','leaf','flower'}

def canonical(label):
 label=' '.join(re.findall(r'[a-z0-9]+',label.lower()))
 if label in ALIASES:return ALIASES[label]
 words=label.split()
 if not words:return label
 word=words[-1]
 if word in SINGULAR:words[-1]=SINGULAR[word]
 elif len(word)>3 and word.endswith('s') and not word.endswith(('ss','us','is')):words[-1]=word[:-1]
 label=' '.join(words)
 return ALIASES.get(label,label)

def classify(label,labels,context=''):
 name=canonical(label);words=name.split()
 if name in {'furniture','object','thing','room','interior','decor'}:return 'unresolved',None,'category_is_not_an_identified_entity'
 if len(words)>1 and words[-1] in ATTRIBUTES:return 'attribute',None,'appearance_or_geometric_attribute'
 if name in {'bedding','pillow','blanket','cushion'}:return 'part',None,'preserve_with_parent_geometry_and_texture'
 if name=='shelf' and labels.intersection({'bookcase','cabinet','sideboard'}):return 'part',None,'shelf_of_existing_storage_furniture'
 floor_material=name in {'tatami mat','tatami','carpet flooring','carpeted floor'} or (name=='carpet' and bool(re.search(r'carpet(?:ed)?.{0,24}floor|floor.{0,24}carpet',context,re.I)))
 if floor_material:return 'architecture','floor','room_surface_not_independent_furniture'
 if name in {'wall','floor','ceiling','window','door','door frame','window frame','glass pane','window sill','wooden floor','baseboard'} or name.endswith((' flooring',' floor')):return 'architecture','floor' if 'floor' in name else name,'architectural_element'
 for parent in sorted(labels,key=len,reverse=True):
  if name.startswith(parent+' '):
   suffix=name[len(parent)+1:]
   if suffix in PARTS or suffix.split()[-1] in PARTS:return 'part',parent,'component_of_parent_entity'
 if name=='plant pot' and 'plant' in labels:return 'part','plant','container_part_of_visible_plant'
 return 'object',None,'independent_object_candidate'

def _mask(row):
 if not row.get('mask_bits'):return None
 return np.unpackbits(np.frombuffer(base64.b64decode(row['mask_bits']),np.uint8)).astype(bool)

def overlap(a,b):
 ma,mb=_mask(a),_mask(b)
 if ma is not None and mb is not None:
  intersection=np.count_nonzero(ma&mb);aa=ma.sum();bb=mb.sum();return intersection/max(1,aa+bb-intersection),intersection/max(1,min(aa,bb)),float(aa),float(bb)
 aa=np.asarray(a['box']);bb=np.asarray(b['box']);inter=np.maximum(np.minimum(aa[2:],bb[2:])-np.maximum(aa[:2],bb[:2]),0).prod();sa=np.prod(aa[2:]-aa[:2]);sb=np.prod(bb[2:]-bb[:2]);return inter/max(1,sa+sb-inter),inter/max(1,min(sa,sb)),float(sa),float(sb)

def merge_detections(rows,min_score=.35):
 selected=[];rejected=[];table_family={'table','desk','nightstand'}
 for row in sorted(rows,key=lambda x:-x['score']):
  if row['score']<min_score:rejected.append(dict(row,reason='low_detector_score_proposal'));continue
  matches=[]
  for index,old in enumerate(selected):
   ca,cb=canonical(row['label']),canonical(old['label'])
   if ca!=cb and not {ca,cb}<=table_family:continue
   iou,contained,_,_=overlap(row,old)
   if iou>.55 or (ca==cb and contained>.85):matches.append(index)
  if not matches:selected.append(row);continue
  if any(overlap(selected[i],selected[j])[0]<.05 for i in matches for j in matches if i!=j):
   rejected.append(dict(row,reason='multi_instance_mask_not_one_entity'));continue
  candidates=[row]+[selected[i] for i in matches]
  best=max(candidates,key=lambda x:overlap(x,x)[2]*x['score'])
  for candidate in candidates:
   if candidate is not best:rejected.append(dict(candidate,reason='duplicate_across_scale_or_alias'))
  selected=[old for i,old in enumerate(selected) if i not in matches]+[best]
 return selected,rejected

def attach_parts(rows):
 independent=[];parts=[]
 for row in rows:
  label=canonical(row['label']);parent=None
  if label in {'pot','book group'}:
   for candidate in rows:
    p=canonical(candidate['label'])
    if (label=='pot' and p=='plant') or (label=='book group' and p=='bookcase'):
     a=np.array(row['box']);b=np.array(candidate['box']);inter=np.maximum(np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]),0).prod()
     ma,mb=_mask(row),_mask(candidate)
     coverage=(np.count_nonzero(ma&mb)/max(1,ma.sum())) if ma is not None and mb is not None else inter/max(1,np.prod(a[2:]-a[:2]))
     if coverage>.8:parent=p;break
  if parent:parts.append(dict(row,parent=parent,role='contents_or_component',policy='preserve in parent mask, mesh and UV appearance'))
  else:independent.append(row)
 return independent,parts
