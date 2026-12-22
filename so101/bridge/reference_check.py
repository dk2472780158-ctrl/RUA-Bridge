"""Check existing reference captures only. No hardware access."""
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1] / 'field' / 'm1-observations'
groups = []
for axis in range(1,7):
    paths = list(root.glob(f'*-reference-{axis}.json'))
    if len(paths) != 1:
        raise ValueError(f'Expected exactly one capture for axis {axis}')
    data = json.loads(paths[0].read_text(encoding='utf-8-sig'))
    rows = data['samples']
    poses = []
    for start in range(0,len(rows),6):
        batch = rows[start:start+6]
        if [r['ID'] for r in batch] != list(range(1,7)) or any(r['Status'] for r in batch):
            raise ValueError(f'Invalid batch {start} in {paths[0].name}')
        poses.append(tuple(r['Position'] for r in batch))
    if not poses:
        raise ValueError('No samples')
    groups.extend(poses)
    print(paths[0].name, len(poses), 'rounds', len(set(poses)), 'distinct', 'calibrated=',data['calibrated'])
print('Total rounds:',len(groups),'distinct raw poses:',len(set(groups)))
for idx,values in enumerate(zip(*groups),1):
    print('ID',idx,'min',min(values),'max',max(values),'span',max(values)-min(values))
