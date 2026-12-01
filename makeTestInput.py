#
# create a test input json from a "complete" truth json:
#   p and f per lepton bin, Npp, Npf, Nfp, Nff per category
#
#   python3 makeTestInput.py -i test/truth.json -o test_Npp_t.json
#   python3 makeTestInput.py -i test/truth.json -o test_Npp.json -f Npp -s 42
#   python3 makeTestInput.py -i test/truth.json -o asimov.json -a          # data = expected, no fluctuation
#   python3 makeTestInput.py -i test/truth.json -o data_like.json -n       # without "truth"
#
# truth json:
#   {
#    "p": {"e_cat0": 0.75, ...},
#    "f": {"e_cat0": 0.08, ...},
#    "categories": [
#     {"name": "emu_0_0", "leptons": ["e_cat0", "mu_cat0"], "Npp": 93.7, "Npf": 270.3, "Nfp": 115.4, "Nff": 10.9},
#     ...
#    ]
#   }
#
# data: Nt_xy = Poisson(mu_xy), mu_xy = Npp q(x,p_a) q(y,p_b) + Npf q(x,p_a) q(y,f_b) + Nfp q(x,f_a) q(y,p_b) + Nff q(x,f_a) q(y,f_b)
# q(1,r) = r, q(0,r) = 1 - r
#

import json
import argparse
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('-i', '--input', required=True, help='truth json')
parser.add_argument('-o', '--output', required=True, help='output test json')
parser.add_argument('-f', '--format', default='Npp_t', choices=['Npp_t', 'Npp'], help='prompt-prompt part: per tight pattern (Npp_t) or Npp + prompt_ratio')
parser.add_argument('-s', '--seed', type=int, default=1, help='random seed')
parser.add_argument('-a', '--asimov', action='store_true', help='data = expected yields (not rounded, no fluctuation)')
parser.add_argument('-n', '--noTruth', action='store_true', help='do not write the "truth" block (as for real data)')
args = parser.parse_args()

def q(t, r):
  return r if t == 1 else 1. - r

js = json.load(open(args.input))
p = js['p']
f = js['f']
rnd = np.random.default_rng(args.seed)

out = {}
if args.format == 'Npp':
  out['prompt_ratio'] = p
cats = []
for c in js['categories']:
  la, lb = c['leptons']
  for l in [la, lb]:
    if l not in p or l not in f:
      print ("ERROR: lepton ", l, " of category ", c['name'], " not in p or f")
      exit(1)
  cc = {'name': c['name'], 'leptons': c['leptons']}
  data = {}
  for x in [0, 1]:
    for y in [0, 1]:
      cell = '%d%d' % (x, y)
      npp = c['Npp'] * q(x, p[la]) * q(y, p[lb])
      mu = npp + c['Npf'] * q(x, p[la]) * q(y, f[lb]) + c['Nfp'] * q(x, f[la]) * q(y, p[lb]) + c['Nff'] * q(x, f[la]) * q(y, f[lb])
      data['Nt' + cell] = mu if args.asimov else int(rnd.poisson(mu))
      if args.format == 'Npp_t':
        cc['Npp_t' + cell] = npp
  if args.format == 'Npp':
    cc['Npp'] = c['Npp']
  cc['data'] = data
  if not args.noTruth:
    cc['truth'] = {k: c[k] for k in ['Npp', 'Npf', 'Nfp', 'Nff']}
  cats.append(cc)
out['categories'] = cats
if not args.noTruth:
  out['truth'] = {'f': f, 'p': p}

json.dump(out, open(args.output, 'w'), indent=1)
print ("written ", args.output, " (", len(cats), " categories, format ", args.format, ", asimov" if args.asimov else ", seed " + str(args.seed), ")")
