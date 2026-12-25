"""Display every resident SPH particle, colored by vertical displacement."""

import bpy
import numpy as np
from field import COUNT, DX, PITCH
from parts import obj


def create_cloud(surf):
    # Use the original XYZ data for all twelve layers. Per-particle colors encode vertical displacement.
    mat = bpy.data.materials.new("CRM vertical displacement")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    def add(kind):
        return nt.nodes.new("ShaderNode" + kind)

    def link(source, target):
        nt.links.new(source, target)

    att = add("Attribute")
    att.attribute_name = "dz"
    scale = add("MapRange")
    scale.inputs[1].default_value = -0.012
    scale.inputs[2].default_value = 0.012
    scale.clamp = True
    link(att.outputs["Fac"], scale.inputs[0])
    ramp = add("ValToRGB")
    elements = ramp.color_ramp.elements
    elements.remove(elements[1])
    for j, color in enumerate(
        [
            (0.008, 0.07, 0.43),
            (0.015, 0.37, 0.91),
            (0.31, 0.74, 1),
            (0.39, 0.4, 0.41),
            (1, 0.63, 0.21),
            (0.97, 0.27, 0.025),
            (0.65, 0.038, 0.003),
        ]
    ):
        e = elements.new(j / 6) if j else elements[0]
        e.color = (*color, 1)
    link(scale.outputs[0], ramp.inputs[0])
    diff = add("BsdfDiffuse")
    diff.inputs["Roughness"].default_value = 0.74
    link(ramp.outputs[0], diff.inputs["Color"])
    emit = add("Emission")
    link(ramp.outputs[0], emit.inputs[0])
    emit.inputs[1].default_value = 0.065
    both = add("AddShader")
    link(diff.outputs[0], both.inputs[0])
    link(emit.outputs[0], both.inputs[1])
    link(both.outputs[0], add("OutputMaterial").inputs[0])
    g = bpy.data.node_groups.new("Particles", "GeometryNodeTree")
    if bpy.app.version[0] >= 4:
        for which in ["INPUT", "OUTPUT"]:
            g.interface.new_socket(name="Geometry", in_out=which, socket_type="NodeSocketGeometry")
    else:
        g.inputs.new("NodeSocketGeometry", "Geometry")
        g.outputs.new("NodeSocketGeometry", "Geometry")
    convert = g.nodes.new("GeometryNodeMeshToPoints")
    convert.mode = "VERTICES"
    convert.inputs["Radius"].default_value = DX * 0.475
    sm = g.nodes.new("GeometryNodeSetMaterial")
    sm.inputs["Material"].default_value = mat
    g.links.new(g.nodes.new("NodeGroupInput").outputs[0], convert.inputs[0])
    g.links.new(convert.outputs[0], sm.inputs[0])
    g.links.new(sm.outputs[0], g.nodes.new("NodeGroupOutput").inputs[0])
    m = bpy.data.meshes.new("Raw particles")
    m.vertices.add(COUNT)
    dz = m.attributes.new(name="dz", type="FLOAT", domain="POINT")
    cloud = obj("Solver particles", m)
    cloud.modifiers.new("Point radius", "NODES").node_group = g

    def show_particles(row, xyz):
        cloud.location = (PITCH * int(row["cx"]), PITCH * int(row["cy"]), 0)
        m.vertices.foreach_set("co", xyz.ravel())
        dz.data.foreach_set("value", np.ascontiguousarray(xyz[:, 2] - surf.zref(), "f").ravel())
        m.update()

    return show_particles
