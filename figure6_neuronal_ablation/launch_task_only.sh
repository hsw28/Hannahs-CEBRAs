#!/bin/bash
# Run from the Mac. The remote folder must be new to prevent duplicate submissions.
set -euo pipefail
cd "$(dirname "$0")"
test -s figure6-task-only.tar.gz
ssh -T hsw@orcd-login.mit.edu 'set -e
umask 077
cd "$HOME/Programming"
mkdir figure6_task_only
cd figure6_task_only
tar -xzf -
bash slurm/task_only.sh' < figure6-task-only.tar.gz
