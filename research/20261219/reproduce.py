"""Replay a successful case from its actual snapshot in a new sibling directory."""
from argparse import ArgumentParser
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile

root = Path(__file__).resolve().parent
project = root.parents[2]
parser = ArgumentParser(description=__doc__)
parser.add_argument('case', help='For example release-64-60, full-128, natural-64 or sweep02')
parser.add_argument('--prepare-only', action='store_true')
args = parser.parse_args()
case = root / args.case
assert case.resolve().parent == root and (case/'status').read_text().splitlines()[1].startswith('0 ')
src = case/'source'
subprocess.run(['sha256sum', '--quiet', '--check', str(case/'source.sha256')], cwd=project, check=True)
shell, script, name, *command = shlex.split((case/'command.sh').read_text())
assert shell=='bash' and name==args.case and Path(script).name in (
    'validate_launch.sh','lean_launch.sh','release_launch.sh')
work = Path(tempfile.mkdtemp(prefix='replay-'+name+'-', dir=root.parent))
print(work, flush=True)
launcher = work/Path(script).name
if launcher.name == 'release_launch.sh':
    (work/'stage').mkdir()
    for file in ('tests','river_vllm'):
        shutil.copytree(src/file, work/'stage'/file)
    shutil.copy2(src/'pyproject.toml', work/'stage'/'pyproject.toml')
    for file in ('release.py','speed.py',launcher.name):
        shutil.copy2(src/file, work/file)
else:
    shutil.copytree(src, work, dirs_exist_ok=True)
    text = launcher.read_text()
    for tree in ('river_vllm','tests','tools'):
        text = text.replace('River-vLLM/'+tree, '"$run/'+tree+'"')
    launcher.write_text(text)
# The input archive and environment use paths relative to the workspace root.
new = []
for arg in command:
    if arg.endswith('.py') or arg.endswith('/tests'):
        arg = str(work / ('stage/tests' if arg.endswith('/tests') else Path(arg).name))
        assert Path(arg).exists()
    new.append(arg)
cmd = ['bash',str(launcher),'run',*new]
(work/'replay.sh').write_text('set -eu\ncd '+shlex.quote(str(project))+'\n'+shlex.join(cmd)+'\n')
print(shlex.join(cmd), flush=True)
if not args.prepare_only:
    subprocess.run(cmd, cwd=project, check=True)
