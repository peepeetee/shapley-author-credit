import re, sys
a = open(sys.argv[1]).read().split('\n')
b = open(sys.argv[2]).read().split('\n')
assert len(a) == len(b), (len(a), len(b))
num = re.compile(r'[-+]?\d+\.\d+')
sec = None
worst = {}
for i, (x, y) in enumerate(zip(a, b), 1):
    if x.startswith('==='):
        sec = x.split(':')[0].strip('= ')
    if x == y:
        continue
    nx, ny = num.findall(x), num.findall(y)
    key = x.strip().split('  ')[0][:44]
    if len(nx) != len(ny):
        print(f'{i:4d} [{sec}] {key!r}: different number of decimals ({len(nx)} / {len(ny)})')
        print('      old:', x.strip()[:150]); print('      new:', y.strip()[:150])
        continue
    d = [abs(float(p) - float(q)) for p, q in zip(nx, ny)]
    m = max(d) if d else 0.0
    kind = 'credit' if (x.startswith('  ') and len(nx) >= 11 and '+' in x) else ('shares' if 'shares:' in x else 'row')
    worst.setdefault((sec, kind), []).append((m, i, key))
    if kind != 'credit':
        print(f'{i:4d} [{sec}] {kind:6s} max move {m:.3f}  {key!r}')
print()
for k, v in worst.items():
    v.sort(reverse=True)
    print(k, 'largest:', ['%.3f line %d %s' % t for t in v[:3]])
