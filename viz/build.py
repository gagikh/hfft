"""Builds viz/radix16_explorer.html from template.html and the model / measurement files:
py/radix16_model.json, py/dataflow_model.json, py/dataflow16k.json, data/cufft_baseline_h100.csv
(the cuFFT baseline from tst/benchmark.cpp; a fresh data/h100/baseline/cufft_baseline.csv is used
and copied there when it exists)"""
import csv, json, os, shutil
here = os.path.dirname(os.path.abspath(__file__))
root = os.path.join(here, '..')
data = json.load(open(os.path.join(root, 'py', 'radix16_model.json')))
flow = json.load(open(os.path.join(root, 'py', 'dataflow_model.json')))
flow16 = json.load(open(os.path.join(root, 'py', 'dataflow16k.json')))
fresh = os.path.join(root, 'data', 'h100', 'baseline', 'cufft_baseline.csv')
kept = os.path.join(root, 'data', 'cufft_baseline_h100.csv')
if os.path.exists(fresh):
    shutil.copyfile(fresh, kept)
keys, lines = {}, []
for line in open(kept):
    if line.startswith('# '):
        k, _, v = line[2:].partition(': ')
        keys[k.strip()] = v.strip()
    elif line.strip():
        lines.append(line)
base = dict(keys=keys, rows=list(csv.DictReader(lines)))
copy = next(float(r['copy_gbps']) for r in base['rows'] if r['type'] == 'c16f')
html = open(os.path.join(here, 'template.html')).read()
for k, v in {'__DATA__': data, '__FLOW16__': flow16, '__FLOW__': flow, '__BASE__': base}.items():
    html = html.replace(k, json.dumps(v, separators=(',', ':')))
html = (html.replace('__COPY__', f'{copy:,.0f}').replace('__PEAK__', f"{float(keys.get('peak_dram_gbps', 0)):,.0f}")
        .replace('__RUN__', keys.get('run', '')[:10]).replace('__DEV__', keys.get('device', 'H100')))
open(os.path.join(here, 'radix16_explorer.html'), 'w').write(html)
print('written', len(html), 'bytes')
