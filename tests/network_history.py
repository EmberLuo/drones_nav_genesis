import sys
import torch
from point_rl import PPO, PPOConfig
from envs.scenario.observations import ObsSpec, ActionSpec

torch.manual_seed(13)
spec = ObsSpec(3)
net = PPO(PPOConfig(), spec, ActionSpec(3)).eval()
if len(sys.argv)>1:
    net.load_state_dict(torch.load(sys.argv[1],map_location='cpu',weights_only=True)['policy_state_dict'])
obs = spec.zero()['observation']
x, l, h = obs['state'], obs['lidar'], obs['history']
h.normal_()
h[..., -1] = 1
h[:,0,-1] = 0

def predict(hist):
    f = net._encode_actor(x,l,hist,False)
    a,b = net.actor_head(f)
    return a/(a+b)

changed = h.clone()
changed[:,0,:-1] = 90
assert torch.equal(predict(h),predict(changed))
reversed_valid = h[:,[0,4,3,2,1]]
delta = (predict(h)-predict(reversed_valid)).abs().max().item()
assert delta > 1e-7
for encoder in [net._encode_actor,net._encode_critic]:
    hist = h.clone().requires_grad_()
    encoder(x,l,hist,False)[:,0].sum().backward()
    assert hist.grad[:,0].abs().sum()==0
    for part in (hist.grad[:,1:,:17],hist.grad[:,1:,17:-1]):
        assert (part.abs().sum(-1)>0).all()
print('Mask, ordering and gradient checks passed',delta, sum(p.numel() for p in net.parameters()))
