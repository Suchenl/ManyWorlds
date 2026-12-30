import torch

from manyworlds.rendering.toy_fk import PlanarRevoluteChain


def test_planar_fk_backprop_cpu():
    fk=PlanarRevoluteChain([1.0,0.7],base_xyz=(0.0,0.0,3.0))
    q=torch.tensor([[0.2,-0.4]],dtype=torch.float64,requires_grad=True)
    T=fk(q)
    loss=T[:,:,:3,3].square().sum()+T[:,:,:3,:3].square().sum()
    loss.backward()
    assert q.grad is not None
    assert torch.isfinite(q.grad).all()
    assert q.grad.abs().sum()>0


def test_tip_changes_with_q():
    fk=PlanarRevoluteChain([1.0,0.5])
    qa=torch.tensor([[0.0,0.0]])
    qb=torch.tensor([[0.2,0.0]])
    assert not torch.allclose(fk.joint_positions(qa),fk.joint_positions(qb))
