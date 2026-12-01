"""Fetch the exact upstream source dependencies used by the baseline adapters."""
import json
from pathlib import Path
import subprocess


def main():
    root=Path(__file__).resolve().parents[1]/'external'
    dependencies=json.loads((root/'upstream_repositories.json').read_text())
    for name,item in dependencies.items():
        output=root/'repos'/name
        if not output.exists():
            output.parent.mkdir(parents=True,exist_ok=True)
            subprocess.run(['git','clone','--no-checkout',item['url'],str(output)],check=True)
            subprocess.run(['git','-C',str(output),'checkout','--detach',item['commit']],check=True)
        actual=subprocess.check_output(['git','-C',str(output),'rev-parse','HEAD'],text=True).strip()
        if actual!=item['commit']:
            raise RuntimeError(f'Existing {name} checkout differs from its required source revision')
        if subprocess.check_output(['git','-C',str(output),'status','--porcelain'],text=True):
            raise RuntimeError(f'Existing {name} checkout has local changes')
        print(f'{name}: ready')


if __name__=='__main__':
    main()
