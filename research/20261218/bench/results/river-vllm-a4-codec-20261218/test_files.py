from pathlib import Path
import ast,json,re
root=Path(__file__).resolve().parent
for path in root.glob('*.py'):
    ast.parse(path.read_text())
for file in ['index.html','方法.md','报告.md','HANDOFF.md']:
    links=re.findall('href="([^"]+)"' if file.endswith('html') else r'\]\(([^)]+)\)',(root/file).read_text())
    for link in links:
        assert (root/link.split('#')[0]).exists(),(file,link)
for b in [64,128]:
    log=(root/f'codec-{b}/worker.log').read_text().splitlines()
    assert sum(x.startswith('lossless ') for x in log)==15
    assert all(x.split()[1:3]==[f'{b}-2048-16384',str(7414 if b==64 else 7424)] for x in log if x.startswith('lossless '))
    case=json.loads((root/f'replay01/b{b}.json').read_text())
    assert all(len(r['times']['old'])==5 for r in case['results'])
print('links and cases verified')
