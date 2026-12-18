from pathlib import Path
import json

root=Path(__file__).resolve().parent
data=json.loads((root/'summary.json').read_text())
(root/'index.html').write_text((root/'board.html').read_text().replace('__DATA__',json.dumps(data)))
