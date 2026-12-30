from __future__ import annotations

from dataclasses import dataclass
import torch

from .camera import world_to_clip
from .mesh import PackedRobotMesh


@dataclass
class RenderOutput:
    rgb: torch.Tensor        # (B,H,W,3), top-left image convention
    alpha: torch.Tensor      # (B,H,W,1)
    depth: torch.Tensor      # (B,H,W,1), camera +Z meters, zero on background
    world_xyz: torch.Tensor  # (B,H,W,3), zero on background


class DifferentiableRobotRenderer:
    """Minimal robot-only renderer built from nvdiffrast primitives.

    The renderer intentionally contains no learned component, no physics engine,
    no skinning, and no neural material model. Its backward path to q is:

        image loss -> antialias/interpolate/rasterize -> vertices -> rigid link
        transforms -> differentiable FK -> q.
    """

    def __init__(self, *, height:int=256, width:int=256, near:float=0.05, far:float=20.0,
                 background_rgb=(0.0,0.0,0.0), antialias:bool=True, pos_gradient_boost:float=1.0)->None:
        self.height=int(height); self.width=int(width); self.near=float(near); self.far=float(far)
        self.background_rgb=tuple(float(x) for x in background_rgb)
        self.antialias=bool(antialias); self.pos_gradient_boost=float(pos_gradient_boost)
        self._ctx_by_device:dict[str,object]={}

    @staticmethod
    def _dr():
        try:
            import nvdiffrast.torch as dr
        except Exception as exc:
            raise RuntimeError(
                "nvdiffrast is required for GPU rendering. Install with:\n"
                "  pip install setuptools wheel ninja\n"
                "  pip install git+https://github.com/NVlabs/nvdiffrast.git --no-build-isolation"
            ) from exc
        return dr

    def _ctx(self,device:torch.device):
        if device.type!="cuda": raise RuntimeError("nvdiffrast canary requires a CUDA device")
        key=str(device)
        if key not in self._ctx_by_device:
            self._ctx_by_device[key]=self._dr().RasterizeCudaContext(device=device)
        return self._ctx_by_device[key]

    @staticmethod
    def transform_link_meshes(link_T_W:torch.Tensor,mesh:PackedRobotMesh)->torch.Tensor:
        if link_T_W.ndim!=4 or link_T_W.shape[-2:]!=(4,4): raise ValueError("link_T_W must be (B,L,4,4)")
        _,L=link_T_W.shape[:2]
        if mesh.vertex_link.min().item()<0 or mesh.vertex_link.max().item()>=L:
            raise ValueError("mesh.vertex_link references a missing link transform")
        V=mesh.vertices_local.shape[0]
        ones=torch.ones((V,1),device=link_T_W.device,dtype=link_T_W.dtype)
        local_h=torch.cat([mesh.vertices_local.to(link_T_W),ones],dim=-1)
        T=link_T_W[:,mesh.vertex_link.to(link_T_W.device)]
        world_h=torch.einsum("bvij,vj->bvi",T,local_h)
        return world_h[...,:3]

    def render(self,link_T_W:torch.Tensor,mesh:PackedRobotMesh,K:torch.Tensor,T_C_W:torch.Tensor,
               *,require_in_front:bool=True)->RenderOutput:
        if link_T_W.dtype!=torch.float32: link_T_W=link_T_W.float()
        device=link_T_W.device
        mesh=mesh.to(device=device,dtype=link_T_W.dtype)
        vertices_world=self.transform_link_meshes(link_T_W,mesh)
        clip,vertices_camera=world_to_clip(vertices_world,K.to(device=device,dtype=link_T_W.dtype),
            T_C_W.to(device=device,dtype=link_T_W.dtype),height=self.height,width=self.width,near=self.near,far=self.far)
        if require_in_front and torch.any(vertices_camera[...,2]<=self.near*0.5):
            raise ValueError("geometry crosses/approaches camera near plane; canary expects all vertices in front")
        dr=self._dr(); ctx=self._ctx(device); faces=mesh.faces.contiguous()
        rast,_=dr.rasterize(ctx,clip.contiguous(),faces,resolution=[self.height,self.width],grad_db=True)
        B=link_T_W.shape[0]
        colors=mesh.vertex_color.unsqueeze(0).expand(B,-1,-1).contiguous()
        rgb,_=dr.interpolate(colors,rast,faces)
        hard_alpha=(rast[...,3:4]>0).to(rgb.dtype)
        if self.antialias:
            rgb=dr.antialias(rgb,rast,clip,faces,pos_gradient_boost=self.pos_gradient_boost)
            alpha=dr.antialias(hard_alpha,rast,clip,faces,pos_gradient_boost=self.pos_gradient_boost)
        else:
            alpha=hard_alpha
        bg=torch.tensor(self.background_rgb,device=device,dtype=rgb.dtype).view(1,1,1,3)
        rgb=rgb+(1.0-alpha)*bg
        depth_attr=vertices_camera[...,2:3].contiguous(); depth,_=dr.interpolate(depth_attr,rast,faces)
        world_xyz,_=dr.interpolate(vertices_world.contiguous(),rast,faces)
        depth=depth*hard_alpha; world_xyz=world_xyz*hard_alpha
        rgb=torch.flip(rgb,dims=[1]); alpha=torch.flip(alpha,dims=[1]); depth=torch.flip(depth,dims=[1]); world_xyz=torch.flip(world_xyz,dims=[1])
        return RenderOutput(rgb=rgb,alpha=alpha,depth=depth,world_xyz=world_xyz)
