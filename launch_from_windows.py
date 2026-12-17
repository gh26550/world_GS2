"""Windows entry point: launch the same frozen pipeline inside WSL Ubuntu."""
import argparse,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def main():
    config=json.loads((ROOT/'local_environment.json').read_text());p=argparse.ArgumentParser(add_help=False)
    p.add_argument('--distro',default=config['wsl_distribution']);p.add_argument('--linux-root',default=config['linux_export_root']);a,extra=p.parse_known_args()
    if sys.platform!='win32':raise RuntimeError('Use python3 run_local.py directly in Ubuntu.')
    return subprocess.call(['wsl.exe','-d',a.distro,'--','python3','-u',a.linux_root.rstrip('/')+'/run_local.py',*extra])
if __name__=='__main__':raise SystemExit(main())
