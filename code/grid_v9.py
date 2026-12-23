"""How the dense-grid feasibility depends on the design grid and on the design margin.
Same protocol as dense_v5.py (80 drops, seeds 8000 and 8001, validation on 241 angles, 2 % tolerance).
Results: results/v9_grid.json, designs: results/v9_designs.pt"""
import os, json, torch
import dense_v5 as d
d.OUT = os.path.join(d.RES, 'v9_grid.json'); d.DES = os.path.join(d.RES, 'v9_designs.pt')
d.res = json.load(open(d.OUT)) if os.path.exists(d.OUT) else {}
d.designs = torch.load(d.DES) if os.path.exists(d.DES) else {}
if __name__ == '__main__':
    for tag, sch, Q, mg in (('prop_Q81_m0.90', 'prop', 81, 0.90), ('flat_Q81_m0.90', 'flat', 81, 0.90),
                            ('prop_Q41_m0.95', 'prop', 41, 0.95), ('prop_Q21_m0.95', 'prop', 21, 0.95),
                            ('prop_Q161_m0.95', 'prop', 161, 0.95)):
        d.Q_OPT, d.MARGIN = Q, mg
        d.run(tag, 32, sch, 0.5, save_design=True)
