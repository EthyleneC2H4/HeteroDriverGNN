import torch
from torch_geometric.nn import GCNConv
from copy import deepcopy
import train

def test_sparse_matches_forward_and_gradients_when_edges_change():
    torch.manual_seed(4)
    ref=GCNConv(6,8)
    alt=deepcopy(ref)
    train.sparse_gcn(alt)
    e=torch.tensor([[0,1,1,2,3,3,1,2],[1,2,3,1,0,1,1,2]])
    for adj in (e,e[:,:3],e):
        ref.zero_grad(); alt.zero_grad()
        x=torch.randn(5,6,requires_grad=True); z=x.detach().clone().requires_grad_()
        a=ref(x,adj); b=alt(z,adj)
        torch.testing.assert_close(a,b)
        a.square().sum().backward();b.square().sum().backward()
        torch.testing.assert_close(x.grad,z.grad)
        for p,q in zip(ref.parameters(),alt.parameters()):
            torch.testing.assert_close(p.grad,q.grad)

def test_mask_token_expansion_matches_broadcast():
    token=torch.randn(1,64,requires_grad=True)
    indices=torch.arange(9)
    left=torch.randn(30,64)
    right=left.clone()
    left[indices]=token
    right[indices]=token.expand(len(indices),-1).contiguous()
    torch.testing.assert_close(left,right)
    torch.testing.assert_close(torch.autograd.grad(left.square().sum(),token)[0],
                               torch.autograd.grad(right.square().sum(),token)[0])
