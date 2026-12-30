from __future__ import annotations

from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class PackedRobotMesh:
    """Link-local triangle mesh packed across links.

    vertices_local: (V,3), each vertex expressed in its owning link frame.
    faces:          (F,3), indices into the packed vertex array.
    vertex_link:    (V,), owning link index for each vertex.
    vertex_color:   (V,3), canonical RGB in [0,1].
    """

    vertices_local: torch.Tensor
    faces: torch.Tensor
    vertex_link: torch.Tensor
    vertex_color: torch.Tensor

    def to(self, device: torch.device | str, dtype: torch.dtype = torch.float32) -> "PackedRobotMesh":
        return PackedRobotMesh(
            vertices_local=self.vertices_local.to(device=device, dtype=dtype),
            faces=self.faces.to(device=device, dtype=torch.int32),
            vertex_link=self.vertex_link.to(device=device, dtype=torch.long),
            vertex_color=self.vertex_color.to(device=device, dtype=dtype),
        )


def _box_along_x(length: float, width: float, thickness: float) -> tuple[torch.Tensor, torch.Tensor]:
    y0, y1 = -width / 2.0, width / 2.0
    z0, z1 = -thickness / 2.0, thickness / 2.0
    v = torch.tensor([
        [0.0,y0,z0],[0.0,y1,z0],[0.0,y1,z1],[0.0,y0,z1],
        [length,y0,z0],[length,y1,z0],[length,y1,z1],[length,y0,z1],
    ],dtype=torch.float32)
    f = torch.tensor([
        [0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],
        [3,7,6],[3,6,2],[0,4,7],[0,7,3],[1,2,6],[1,6,5],
    ],dtype=torch.int32)
    return v,f


def _canonical_colors(vertices: torch.Tensor, link_index: int, length: float, width: float, thickness: float) -> torch.Tensor:
    x=(vertices[:,0]/max(length,1e-6)).clamp(0,1)
    y=(vertices[:,1]/max(width,1e-6)+0.5).clamp(0,1)
    z=(vertices[:,2]/max(thickness,1e-6)+0.5).clamp(0,1)
    phase=float((link_index*0.173)%1.0)
    c0=0.15+0.75*x
    c1=0.10+0.65*(0.65*y+0.35*phase)
    c2=0.15+0.70*(0.65*z+0.35*(1.0-phase))
    return torch.stack([c0,c1,c2],dim=-1).clamp(0,1)


def make_planar_link_asset(link_lengths:list[float],*,width:float=0.16,thickness:float=0.10)->PackedRobotMesh:
    vertices,faces,links,colors=[],[],[],[]
    offset=0
    for link_idx,length in enumerate(link_lengths):
        v,f=_box_along_x(float(length),width,thickness)
        vertices.append(v); faces.append(f+offset)
        links.append(torch.full((v.shape[0],),link_idx,dtype=torch.long))
        colors.append(_canonical_colors(v,link_idx,float(length),width,thickness))
        offset+=v.shape[0]
    return PackedRobotMesh(torch.cat(vertices),torch.cat(faces).to(torch.int32),torch.cat(links),torch.cat(colors))
