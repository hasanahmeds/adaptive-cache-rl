#!/usr/bin/env python3
"""Reattribute the archive's synthetic Git history; only with permission."""
import argparse
import os
import subprocess
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--name', required=True)
parser.add_argument('--email', required=True)
args = parser.parse_args()
if not args.name.strip() or '@' not in args.email or not args.email.strip():
    parser.error('Provide an actual nonempty name and a valid account email.')
repo = Path(__file__).resolve().parents[1]
status = subprocess.check_output(['git', 'status', '--porcelain'], cwd=repo, text=True)
if status.strip():
    raise SystemExit('Working tree must be clean before rewriting commits.')
remotes = subprocess.check_output(['git', 'remote'], cwd=repo, text=True).strip()
if remotes:
    raise SystemExit('This command is intended only before your first push; remove any remote first.')
print('Rewriting all commit identities on main; dates and tree contents remain unchanged.')
env = os.environ.copy()
env.update({'ARCHIVE_NAME': args.name, 'ARCHIVE_EMAIL': args.email, 'FILTER_BRANCH_SQUELCH_WARNING': '1'})
script = ('export GIT_AUTHOR_NAME="$ARCHIVE_NAME"; '
          'export GIT_AUTHOR_EMAIL="$ARCHIVE_EMAIL"; '
          'export GIT_COMMITTER_NAME="$ARCHIVE_NAME"; '
          'export GIT_COMMITTER_EMAIL="$ARCHIVE_EMAIL"')
subprocess.run(['git','filter-branch','-f','--env-filter',script,'--','main'], check=True, env=env, cwd=repo)
# Remove the backup ref created by git-filter-branch without altering the rewritten main branch.
refs = subprocess.check_output(['git','for-each-ref','--format=%(refname)','refs/original'], cwd=repo, text=True)
for ref in refs.splitlines():
    subprocess.run(['git','update-ref','-d',ref], check=True, cwd=repo)
subprocess.run(['git','reflog','expire','--expire=now','--all'], check=True, cwd=repo)
subprocess.run(['git','gc','--prune=now'], check=True, cwd=repo)
print('Done. Inspect with git log --format="%h %ad %an <%ae> %s" --date=short')
