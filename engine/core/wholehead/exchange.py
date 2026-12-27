"""Write quad-dominant OBJ, FBX and USDZ files with their texture maps."""

import shutil
import struct
import zlib
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile, ZipInfo
import numpy as np
from glb import VERSION
from core.dermis.synthesis import load
from .polygon import PARTS, build
from .strands_exchange import read as read_strands, srgb

CREDIT = "ICT FaceKit Light, USC Institute for Creative Technologies. See ICT-LICENSE."
# The outer surface and sockets share vertices and stay welded.
OBJECTS = (("Head", (0, 1, 2)), ("Gums", (3,)), ("Teeth", (4,)), ("Eyes", (5,)))
DETAIL = ("Skin", "Scalp")
ROUGH = 0.88
SKIN_ROUGH = 0.72
EYE_ROUGH = 0.16


def average(name):
    """Average roughness of a material, for formats without a roughness map."""
    return SKIN_ROUGH if name in DETAIL else EYE_ROUGH if name == "Eyes" else ROUGH


def subset(mesh, parts):
    pick = np.isin(mesh["part"], parts)
    f, ft = mesh["f"][pick], mesh["ft"][pick]
    solid = f >= 0

    def compact(index, *tables):
        ids = np.unique(index[solid])
        local = np.where(solid, np.searchsorted(ids, index), -1)
        return local, [t[ids] for t in tables]

    f, (v, n) = compact(f, mesh["v"], mesh["n"])
    ft, (uv,) = compact(ft, mesh["uv"])
    return dict(v=v, n=n, uv=uv, f=f, ft=ft, part=mesh["part"][pick])


def textures(skin, out, stem, kind, groom=None):
    keys = ["base", "normal", "roughness"]
    # Heads built before 0.2.1 have no occlusion map.
    if kind == "usdz" and (skin / "occlusion.png").is_file():
        keys.append("occlusion")
    names = {k: f"{stem}_{k}.png" for k in keys}
    for key, name in names.items():
        source = groom / "base.png" if key == "base" and groom is not None else skin / (key + ".png")
        shutil.copyfile(source, out / name)
    return names


def obj(mesh, out, stem, maps, strands=()):
    lines = [f"# SnapHead {VERSION}", "# " + CREDIT, "# Units: meters, Y up", f"mtllib {stem}.mtl"]
    base = np.zeros(2, int)
    for name, parts in OBJECTS:
        m = subset(mesh, parts)
        lines.append("o " + name)
        lines += ["v %.7f %.7f %.7f" % tuple(p) for p in m["v"] * 0.001]
        lines += ["vt %.7f %.7f" % tuple(p) for p in m["uv"]]
        lines += ["vn %.5f %.5f %.5f" % tuple(p) for p in m["n"]]
        lines.append("s 1")
        for part in parts:
            lines.append("usemtl " + PARTS[part])
            pick = m["part"] == part
            for f, t in zip((m["f"][pick] + 1).tolist(), (m["ft"][pick] + 1).tolist()):
                lines.append(
                    "f " + " ".join(
                        f"{i + base[0]}/{j + base[1]}/{i + base[0]}" for i, j in zip(f, t) if i
                    )
                )
        base += len(m["v"]), len(m["uv"])
    # OBJ's widely supported RGB vertex extension retains the actual strand color.
    for m in strands:
        lines += ["o " + m["name"].replace(" ", "_"), "usemtl FacialStrands"]
        lines += ["v %.9g %.9g %.9g %.8f %.8f %.8f" % tuple(np.r_[v, c])
                  for v, c in zip(m["v"], srgb(m["c"]))]
        lines += ["vn %.8f %.8f %.8f" % tuple(n) for n in m["n"]]
        lines += ["f " + " ".join(f"{i + 1 + base[0]}//{i + 1 + base[0]}" for i in f)
                  for f in m["f"]]
        base[0] += len(m["v"])
    (out / (stem + ".obj")).write_text("\n".join(lines) + "\n", encoding="utf-8")
    lines = [f"# SnapHead {VERSION}"]
    for name in PARTS:
        lines += ["", "newmtl " + name, "Kd 1 1 1", "Ks 0.25 0.25 0.25", "illum 2", f"map_Kd {maps['base']}"]
        # Blender reads map_Pr and map_Bump as sRGB color, which corrupts both data maps.
        # Use an average roughness and the norm key, which importers either support or skip.
        lines.append(f"Pr {average(name)}")
        if name in DETAIL:
            lines.append(f"norm {maps['normal']}")
    if strands:
        lines += ["", "newmtl FacialStrands", "Kd 1 1 1", "Ks 0.04 0.04 0.04", "illum 2", "Pr 0.62"]
    (out / (stem + ".mtl")).write_text("\n".join(lines) + "\n", encoding="utf-8")


class Long(int):
    """An FBX 64-bit identifier."""


def pack(value):
    if isinstance(value, np.ndarray):
        kind, dtype = ("d", "<f8") if value.dtype.kind == "f" else ("i", "<i4")
        data = zlib.compress(np.ascontiguousarray(value, dtype).tobytes(), 6)
        return kind.encode() + struct.pack("<III", value.size, 1, len(data)) + data
    if isinstance(value, Long):
        return b"L" + struct.pack("<q", value)
    if isinstance(value, int):
        return b"I" + struct.pack("<i", value)
    if isinstance(value, float):
        return b"D" + struct.pack("<d", value)
    data = value if isinstance(value, bytes) else value.encode()
    return (b"R" if isinstance(value, bytes) else b"S") + struct.pack("<I", len(data)) + data


def node(name, *values, children=None):
    return (name.encode(), values, children)


def encode(item, offset):
    name, values, children = item
    props = b"".join(map(pack, values))
    body = bytearray(props)
    start = offset + 13 + len(name)
    if children is not None:
        for child in children:
            body += encode(child, start + len(body))
        body += bytes(13)
    head = struct.pack("<IIIB", start + len(body), len(values), len(props), len(name))
    return head + name + bytes(body)


def settings(*rows):
    kinds = dict(
        int=("int", "Integer", ""),
        enum=("enum", "", ""),
        double=("double", "Number", ""),
        color=("Color", "", "A"),
        string=("KString", "", ""),
        vector=("Vector3D", "Vector", ""),
        time=("KTime", "Time", ""),
    )
    return node(
        "Properties70",
        children=[node("P", name, *kinds[kind], *values) for name, kind, *values in rows],
    )


def fbx(mesh, out, stem, maps, strands=()):
    objects, links = [], []
    ids = iter(range(1000000, 2000000))
    new = lambda: Long(next(ids))

    def named(name, kind):
        return name + "\x00\x01" + kind

    def link(kind, child, parent, *prop):
        links.append(node("C", kind, child, parent, *prop))

    images = {}
    for key in ("base", "normal"):
        clip, tex = new(), new()
        images[key] = tex
        files = [node(k, maps[key]) for k in ("Filename", "RelativeFilename")]
        objects.append(
            node("Video", clip, named(key, "Video"), "Clip",
                 children=[node("Type", "Clip"), settings(("Path", "string", maps[key])), node("UseMipMap", 0), *files])
        )
        objects.append(
            node("Texture", tex, named(key, "Texture"), "", children=[
                node("Type", "TextureVideoClip"),
                node("Version", 202),
                node("TextureName", named(key, "Texture")),
                settings(("UseMaterial", "int", 1)),
                node("Media", named(key, "Video")),
                node("FileName", maps[key]),
                node("RelativeFilename", maps[key]),
                node("ModelUVTranslation", 0.0, 0.0),
                node("ModelUVScaling", 1.0, 1.0),
                node("Texture_Alpha_Source", "None"),
            ])
        )
        link("OO", clip, tex)
    materials = []
    for name in PARTS:
        key = new()
        materials.append(key)
        # The specular product is the usual 4% reflectance of skin. Splitting it keeps
        # importers that read only one of the two values close to the GLB.
        # The exponent matches the average roughness. FBX has no portable roughness slot.
        shine = 100 * (1 - average(name)) ** 2
        objects.append(
            node("Material", key, named(name, "Material"), "", children=[
                node("Version", 102),
                node("ShadingModel", "phong"),
                node("MultiLayer", 0),
                settings(
                    ("DiffuseColor", "color", 1.0, 1.0, 1.0),
                    ("DiffuseFactor", "double", 1.0),
                    ("SpecularColor", "color", 0.16, 0.16, 0.16),
                    ("SpecularFactor", "double", 0.25),
                    ("Shininess", "double", shine),
                    ("ShininessExponent", "double", shine),
                ),
            ])
        )
        link("OP", images["base"], key, "DiffuseColor")
        if name in DETAIL:
            link("OP", images["normal"], key, "NormalMap")
    for name, parts in OBJECTS:
        m = subset(mesh, parts)
        solid = m["f"] >= 0
        last = solid.sum(1) - 1
        loop = m["f"].copy()
        row = np.arange(len(loop))
        loop[row, last] = ~loop[row, last]
        slot = np.searchsorted(parts, m["part"])

        def layer(kind, version, mapping, reference, *data):
            return node(kind, 0, children=[
                node("Version", version),
                node("Name", ""),
                node("MappingInformationType", mapping),
                node("ReferenceInformationType", reference),
                *data,
            ])

        geometry, model = new(), new()
        layers = [
            layer("LayerElementNormal", 101, "ByPolygonVertex", "Direct",
                  node("Normals", m["n"][m["f"][solid]].ravel())),
            layer("LayerElementUV", 101, "ByPolygonVertex", "IndexToDirect",
                  node("UV", m["uv"].ravel()), node("UVIndex", m["ft"][solid])),
            layer("LayerElementSmoothing", 102, "ByPolygon", "Direct",
                  node("Smoothing", np.ones(len(loop), int))),
            layer("LayerElementMaterial", 101, "ByPolygon", "IndexToDirect", node("Materials", slot)),
        ]
        objects.append(
            node("Geometry", geometry, named(name, "Geometry"), "Mesh", children=[
                node("Vertices", (m["v"] * 0.1).ravel()),
                node("PolygonVertexIndex", loop[solid]),
                node("GeometryVersion", 124),
                *layers,
                node("Layer", 0, children=[
                    node("Version", 100),
                    *[
                        node("LayerElement", children=[
                            node("Type", item[0].decode()), node("TypedIndex", 0)
                        ])
                        for item in layers
                    ],
                ]),
            ])
        )
        objects.append(
            node("Model", model, named(name, "Model"), "Mesh", children=[
                node("Version", 232),
                settings(("InheritType", "enum", 1), ("DefaultAttributeIndex", "int", 0)),
                node("Culling", "CullingOff"),
            ])
        )
        link("OO", model, Long(0))
        link("OO", geometry, model)
        for part in parts:
            link("OO", materials[part], model)

    if strands:
        material = new()
        objects.append(node("Material", material, named("FacialStrands", "Material"), "", children=[
            node("Version", 102), node("ShadingModel", "phong"),
            settings(("DiffuseColor", "color", 1.0, 1.0, 1.0), ("DiffuseFactor", "double", 1.0),
                     ("SpecularColor", "color", 0.04, 0.04, 0.04), ("Shininess", "double", 14.44))]))
        for m in strands:
            geometry, model = new(), new()
            loop = m["f"].copy()
            loop[:, -1] = ~loop[:, -1]
            layers = [
                layer("LayerElementNormal", 101, "ByPolygonVertex", "Direct",
                      node("Normals", m["n"][m["f"]].ravel())),
                layer("LayerElementColor", 101, "ByPolygonVertex", "Direct",
                      node("Colors", np.concatenate([m["c"][m["f"]], np.ones((*m["f"].shape, 1))], axis=2).ravel())),
                layer("LayerElementMaterial", 101, "AllSame", "IndexToDirect", node("Materials", np.array([0]))),
            ]
            objects.append(node("Geometry", geometry, named(m["name"], "Geometry"), "Mesh", children=[
                node("Vertices", (m["v"] * 100).ravel()), node("PolygonVertexIndex", loop.ravel()),
                node("GeometryVersion", 124), *layers,
                node("Layer", 0, children=[node("Version", 100), *[
                    node("LayerElement", children=[node("Type", item[0].decode()), node("TypedIndex", 0)])
                    for item in layers]])]))
            objects.append(node("Model", model, named(m["name"], "Model"), "Mesh", children=[
                node("Version", 232), settings(("InheritType", "enum", 1), ("DefaultAttributeIndex", "int", 0)),
                node("Culling", "CullingOff")]))
            link("OO", model, Long(0))
            link("OO", geometry, model)
            link("OO", material, model)

    counts = {}
    for name, *_ in objects:
        counts[name.decode()] = counts.get(name.decode(), 0) + 1
    stamp = "1970-01-01 10:00:00:000"
    about = [node(k, v) for k, v in [
        ("Title", stem), ("Subject", ""), ("Author", ""), ("Keywords", ""), ("Revision", ""), ("Comment", CREDIT)
    ]]
    top = [
        node("FBXHeaderExtension", children=[
            node("FBXHeaderVersion", 1003),
            node("FBXVersion", 7400),
            node("EncryptionType", 0),
            node("Creator", "SnapHead " + VERSION),
            node("SceneInfo", named("GlobalInfo", "SceneInfo"), "UserData", children=[
                node("Type", "UserData"),
                node("Version", 100),
                node("MetaData", children=[node("Version", 100), *about]),
                settings(("DocumentUrl", "string", ""), ("SrcDocumentUrl", "string", "")),
            ]),
        ]),
        node("FileId", bytes.fromhex("28b32aebb624ccc2bfc8b02aa92bfcf1")),
        node("CreationTime", stamp),
        node("Creator", "SnapHead " + VERSION),
        node("GlobalSettings", children=[
            node("Version", 1000),
            settings(
                ("UpAxis", "int", 1), ("UpAxisSign", "int", 1),
                ("FrontAxis", "int", 2), ("FrontAxisSign", "int", 1),
                ("CoordAxis", "int", 0), ("CoordAxisSign", "int", 1),
                ("OriginalUpAxis", "int", 1), ("OriginalUpAxisSign", "int", 1),
                ("UnitScaleFactor", "double", 1.0), ("OriginalUnitScaleFactor", "double", 1.0),
                ("TimeMode", "enum", 0),
                ("TimeSpanStart", "time", Long(0)), ("TimeSpanStop", "time", Long(46186158000)),
            ),
        ]),
        node("Documents", children=[
            node("Count", 1),
            node("Document", new(), "Scene", "Scene", children=[node("RootNode", Long(0))]),
        ]),
        node("References", children=[]),
        node("Definitions", children=[
            node("Version", 100),
            node("Count", sum(counts.values()) + 1),
            node("ObjectType", "GlobalSettings", children=[node("Count", 1)]),
            *[node("ObjectType", k, children=[node("Count", n)]) for k, n in counts.items()],
        ]),
        node("Objects", children=objects),
        node("Connections", children=links),
    ]
    data = bytearray(b"Kaydara FBX Binary  \x00\x1a\x00" + struct.pack("<I", 7400))
    for item in top:
        data += encode(item, len(data))
    data += bytes(13)
    data += bytes.fromhex("fabcab09d0c8d466b176fb831cf7267e") + bytes(4)
    data += bytes(-len(data) % 16 or 16)
    data += struct.pack("<I", 7400) + bytes(120)
    data += bytes.fromhex("f85a8c6adef5d97eece90ce3758f290b")
    (out / (stem + ".fbx")).write_bytes(data)


def listed(values, form):
    if values.ndim == 1:
        return "[" + ", ".join(map(str, values.tolist())) + "]"
    return "[" + ", ".join(form % tuple(row) for row in values) + "]"


def shader(name, maps):
    path = f"/SnapHead/Materials/{name}"
    detail = name in DETAIL

    def texture(key, output, space, extra=""):
        return f"""
            def Shader "{key}"
            {{
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @{maps[key]}@
                token inputs:sourceColorSpace = "{space}"
                float2 inputs:st.connect = <{path}/st.outputs:result>
                token inputs:wrapS = "clamp"
                token inputs:wrapT = "clamp"{extra}
                {output}
            }}"""

    surface = f"color3f inputs:diffuseColor.connect = <{path}/base.outputs:rgb>"
    nodes = texture("base", "float3 outputs:rgb", "sRGB")
    if detail:
        surface += f"""
                normal3f inputs:normal.connect = <{path}/normal.outputs:rgb>
                float inputs:roughness.connect = <{path}/roughness.outputs:r>"""
        if "occlusion" in maps:
            surface += f"""
                float inputs:occlusion.connect = <{path}/occlusion.outputs:r>"""
        scale = """
                float4 inputs:scale = (2, 2, 2, 1)
                float4 inputs:bias = (-1, -1, -1, 0)"""
        nodes += texture("normal", "float3 outputs:rgb", "raw", scale)
        nodes += texture("roughness", "float outputs:r", "raw")
        if "occlusion" in maps:
            nodes += texture("occlusion", "float outputs:r", "raw")
    else:
        surface += f"""
                float inputs:roughness = {average(name)}"""
    return f"""
        def Material "{name}"
        {{
            token outputs:surface.connect = <{path}/surface.outputs:surface>

            def Shader "surface"
            {{
                uniform token info:id = "UsdPreviewSurface"
                {surface}
                float inputs:metallic = 0
                token outputs:surface
            }}

            def Shader "st"
            {{
                uniform token info:id = "UsdPrimvarReader_float2"
                string inputs:varname = "st"
                float2 outputs:result
            }}{nodes}
        }}"""


def usdz(mesh, out, stem, maps, strands=()):
    api = 'prepend apiSchemas = ["MaterialBindingAPI"]'
    prims = []
    for name, parts in OBJECTS:
        m = subset(mesh, parts)
        solid = m["f"] >= 0
        points = m["v"] * 0.001
        bounds = np.array([points.min(0), points.max(0)])
        binding, groups = f"rel material:binding = </SnapHead/Materials/{PARTS[parts[0]]}>", ""
        if len(parts) > 1:
            binding = 'uniform token subsetFamily:materialBind:familyType = "partition"'
            for part in parts:
                groups += f"""

            def GeomSubset "{PARTS[part]}" (
                {api}
            )
            {{
                uniform token elementType = "face"
                uniform token familyName = "materialBind"
                int[] indices = {listed(np.flatnonzero(m["part"] == part), "")}
                rel material:binding = </SnapHead/Materials/{PARTS[part]}>
            }}"""
        prims.append(f"""
        def Mesh "{name}" (
            {api}
        )
        {{
            uniform bool doubleSided = 1
            uniform token subdivisionScheme = "none"
            float3[] extent = {listed(bounds, "(%.7f, %.7f, %.7f)")}
            int[] faceVertexCounts = {listed(solid.sum(1), "")}
            int[] faceVertexIndices = {listed(m["f"][solid], "")}
            point3f[] points = {listed(points, "(%.7f, %.7f, %.7f)")}
            normal3f[] normals = {listed(m["n"][m["f"][solid]], "(%.5f, %.5f, %.5f)")} (
                interpolation = "faceVarying"
            )
            texCoord2f[] primvars:st = {listed(m["uv"], "(%.7f, %.7f)")} (
                interpolation = "faceVarying"
            )
            int[] primvars:st:indices = {listed(m["ft"][solid], "")}
            {binding}{groups}
        }}""")
    for m in strands:
        name = m["name"].replace(" ", "_")
        bounds = np.array([m["v"].min(0), m["v"].max(0)])
        prims.append(f'''
        def Mesh "{name}" ({api})
        {{
            uniform bool doubleSided = 1
            uniform token subdivisionScheme = "none"
            float3[] extent = {listed(bounds, "(%.9g, %.9g, %.9g)")}
            int[] faceVertexCounts = {listed(np.full(len(m["f"]), 3), "")}
            int[] faceVertexIndices = {listed(m["f"].ravel(), "")}
            point3f[] points = {listed(m["v"], "(%.9g, %.9g, %.9g)")}
            normal3f[] normals = {listed(m["n"], "(%.8f, %.8f, %.8f)")} (interpolation = "vertex")
            color3f[] primvars:displayColor = {listed(m["c"], "(%.8f, %.8f, %.8f)")} (interpolation = "vertex")
            rel material:binding = </SnapHead/Materials/FacialStrands>
        }}''')
    strand_material = "" if not strands else '''
        def Material "FacialStrands"
        {
            token outputs:surface.connect = </SnapHead/Materials/FacialStrands/surface.outputs:surface>
            def Shader "surface"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor.connect = </SnapHead/Materials/FacialStrands/color.outputs:result>
                float inputs:roughness = 0.62
                float inputs:metallic = 0
                token outputs:surface
            }
            def Shader "color"
            {
                uniform token info:id = "UsdPrimvarReader_float3"
                string inputs:varname = "displayColor"
                float3 outputs:result
            }
        }'''
    scene = f"""#usda 1.0
(
    defaultPrim = "SnapHead"
    doc = "SnapHead {VERSION}. {CREDIT}"
    metersPerUnit = 1
    upAxis = "Y"
)

def Xform "SnapHead" (
    kind = "component"
)
{{
    def Scope "Geometry"
    {{{"".join(prims)}
    }}

    def Scope "Materials"
    {{{"".join(shader(name, maps) for name in PARTS)}{strand_material}
    }}
}}
"""
    files = [(stem + ".usda", scene.encode())]
    files += [(name, (out / name).read_bytes()) for name in maps.values()]
    with ZipFile(out / (stem + ".usdz"), "w", ZIP_STORED) as arc:
        for name, data in files:
            info = ZipInfo(name)
            # File data must start at a multiple of 64 bytes. An empty extra field pads the header.
            start = arc.fp.tell() + 30 + len(name.encode()) + 4
            info.extra = struct.pack("<HH", 0x1986, -start % 64) + bytes(-start % 64)
            arc.writestr(info, data)
    for name in maps.values():
        (out / name).unlink()


WRITERS = dict(obj=obj, fbx=fbx, usdz=usdz)


def write(rev, out, stem, kind):
    rev, out = Path(rev), Path(out)
    mesh = build(*load(rev / "head"))
    strands = read_strands(rev / "groom" / "face.glb")
    groom = rev / "groom" if (rev / "groom" / "face.glb").is_file() else None
    maps = textures(rev / "skin", out, stem, kind, groom)
    WRITERS[kind](mesh, out, stem, maps, strands)
    quads = int((mesh["f"][:, 3] >= 0).sum())
    return dict(
        vertices=int(len(np.unique(mesh["f"][mesh["f"] >= 0]))) + sum(len(m["v"]) for m in strands),
        quads=quads,
        triangles=len(mesh["f"]) - quads + sum(len(m["f"]) for m in strands),
    )
