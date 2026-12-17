"""Default production route: AI appearance proposals -> ONE scene -> observations."""
import copy,subprocess,sys,json
from pathlib import Path

def run(args):
 from .pipeline import run as proposals
 from .observation_integrity import require_shared_observations
 from .train import train
 if args.train_only:
  require_shared_observations(args.output)
  return train(args.output,args.steps,args.resume)
 out=Path(args.output)
 if out.exists() and any(out.iterdir()):
  marker=out/'request.json'
  if not marker.exists() or json.loads(marker.read_text()).get('policy')!='immutable_shared_surface_v1':raise ValueError('Output contains independent-photo results; use a new output directory')
 proposal=copy.copy(args);proposal.output=str(Path(args.output).with_name(Path(args.output).name+'_proposals'));proposal.proposal_only=True;proposal.prepare_only=True
 proposals(proposal)
 if args.prepare_only:return
 cmd=[sys.executable,str(Path(__file__).resolve().parent.parent/'generate_shared_scene.py'),'--proposals',proposal.output,'--output',args.output,'--teachers',str(args.teachers),'--steps',str(args.steps)]
 if args.resume:cmd.append('--resume')
 if args.prepare_only:cmd.append('--prepare-only')
 subprocess.run(cmd,check=True)
 require_shared_observations(args.output)
