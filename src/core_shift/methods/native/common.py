"""Methods native common for course-quality coreset evaluation."""
from __future__ import annotations
import contextlib
import json
import subprocess
import sys
from pathlib import Path

def git_commit(repo: Path) -> str | None:
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None

def verify_locked_repo(repo: Path) -> str:
    repo = Path(repo).resolve()
    lock_path = repo.parent.parent / 'upstream_repositories.json'
    if not lock_path.exists():
        raise RuntimeError(f'Missing upstream dependency specification: {lock_path}')
    lock = json.loads(lock_path.read_text(encoding='utf-8'))
    entry = lock.get(repo.name)
    if not isinstance(entry, dict) or not entry.get('commit'):
        raise RuntimeError(f'Repo {repo.name} has no full revision in the dependency specification')
    actual = git_commit(repo)
    expected = str(entry['commit'])
    if actual != expected:
        raise RuntimeError(f'Repo {repo.name} is at revision {actual}, requires exactly {expected}')
    return actual

@contextlib.contextmanager
def prepend_sys_path(path: Path):
    old = list(sys.path)
    sys.path.insert(0, str(path))
    try:
        yield
    finally:
        sys.path[:] = old
