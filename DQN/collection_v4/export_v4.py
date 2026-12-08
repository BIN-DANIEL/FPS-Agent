import argparse,json
from pathlib import Path
import numpy as np
import torch
from train_v4 import make_model
p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
a=p.parse_args()
c=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
w=c['model_state_dict'];config=c['config']
output_dim=len(config['actions'])
assert set(config['actions']) == {str(i) for i in range(output_dim)}
assert config['architecture'][-1] == output_dim
weights={}
for name,idx in [('1','0'),('2','2'),('3','4')]:
 weights['w'+name]=np.ascontiguousarray(w[idx+'.weight'].numpy().T)
 weights['b'+name]=w[idx+'.bias'].numpy()
names=sorted(config['map_id_to_index'],key=config['map_id_to_index'].get)
weights['xyz_min']=np.array([config['normalization'][m]['min'] for m in names],dtype=np.float32)
weights['xyz_max']=np.array([config['normalization'][m]['max'] for m in names],dtype=np.float32)
weights['yaw_rates']=np.array([config['actions'][str(i)]['yaw_rate'] for i in range(output_dim)],dtype=np.float32)
weights['planned_observations']=np.array([config['actions'][str(i)]['observations'] for i in range(output_dim)],dtype=np.int64)
a.out.parent.mkdir(parents=True,exist_ok=True)
np.savez_compressed(a.out,**weights)
input_dim=config['architecture'][0]
model=make_model(input_dim,output_dim);model.load_state_dict(w);model.eval();torch.set_num_threads(1)
rng=np.random.default_rng(41)
x=rng.uniform(-1,1,(10000,input_dim)).astype(np.float32)
with torch.no_grad():expected=model(torch.from_numpy(x)).numpy()
h=np.maximum(x@weights['w1']+weights['b1'],0);h=np.maximum(h@weights['w2']+weights['b2'],0)
actual=h@weights['w3']+weights['b3']
np.testing.assert_allclose(actual,expected,rtol=3e-5,atol=3e-4)
assert np.array_equal(actual.argmax(1),expected.argmax(1))
report=dict(states=10000,max_error=float(np.abs(actual-expected).max()),argmax_mismatches=0,
 new_input_max_weight=float(np.abs(weights['w1'][13:]).max()),source=str(a.checkpoint))
(a.out.parent/'export_validation.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report))
