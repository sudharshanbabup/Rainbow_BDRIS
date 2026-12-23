"""Design grid of 161 angles with a 5 % margin (and 81 angles with 10 %).
usage: fine_v9.py test   -> baselines on the test drops (seeds 8000, 8001), appended to results/v9_grid.json
       fine_v9.py fresh  -> confirmation on drops that no other study uses (seeds 8010, 8011), results/v9_fresh.json"""
import sys, os, json
WHICH = sys.argv[1]
import torch
import dense_v5 as d
f = 'v9_grid' if WHICH == 'test' else 'v9_fresh'
d.OUT = os.path.join(d.RES, f + '.json'); d.DES = os.path.join(d.RES, f.replace('grid', 'designs') + ('.pt' if WHICH == 'test' else '_designs.pt'))
d.res = json.load(open(d.OUT)) if os.path.exists(d.OUT) else {}
d.designs = torch.load(d.DES) if os.path.exists(d.DES) else {}
if WHICH == 'fresh':
    old = d.channels
    d.channels = lambda cfg, bi: old(cfg, bi + 10)
    todo = [('prop', 161, .95), ('flat', 161, .95), ('prop', 81, .90)]
else:
    todo = [('flat', 161, .95), ('unaware', 161, .95)]
for sch, Q, mg in todo:
    d.Q_OPT, d.MARGIN = Q, mg
    d.run('%s_Q%d_m%.2f' % (sch, Q, mg), 32, sch, 0.5, save_design=(sch != 'unaware'))
