"""CPU previews of the delivered facial-fiber geometry, with surface occlusion."""
import io
import json
import struct
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from core.wholehead import show
from core.wholehead.atlas import draw, head, look


def _srgb(x):
    x = np.maximum(x, 0)
    return np.where(x <= .0031308, 12.92*x, 1.055*x**(1/2.4)-.055)


class Geometry:
    def __init__(self, path):
        raw = Path(path).read_bytes()
        count = struct.unpack_from('<I', raw, 12)[0]
        self.meta = j = json.loads(raw[20:20+count])
        self.buffer = raw[28+count:]
        self.images = {}
        self.parts = []
        for mesh in j['meshes']:
            for primitive in mesh['primitives']:
                a = primitive['attributes']
                mat = j['materials'][primitive['material']].get('pbrMetallicRoughness', {})
                v = self.array(a['POSITION']).astype(float)*1000
                f = self.array(primitive['indices']).reshape(-1, 3).astype(int)
                normal = self.array(a['NORMAL']).astype(float)
                uv = self.array(a['TEXCOORD_0']) if 'TEXCOORD_0' in a else None
                col = self.array(a['COLOR_0'])[:, :3] if 'COLOR_0' in a else np.ones((len(v), 3))
                col = _srgb(col*np.asarray(mat.get('baseColorFactor', [1,1,1,1]))[:3])*255
                image = None
                if 'baseColorTexture' in mat:
                    k = j['textures'][mat['baseColorTexture']['index']]['source']
                    if k not in self.images:
                        b = j['bufferViews'][j['images'][k]['bufferView']]
                        self.images[k] = np.asarray(Image.open(io.BytesIO(self.buffer[b.get('byteOffset',0):b.get('byteOffset',0)+b['byteLength']])).convert('RGB'))
                    image = self.images[k]
                self.parts.append(dict(name=mesh['name'], v=v, f=f, n=normal, uv=uv, col=col, image=image))
        self.fibers = [p for p in self.parts if p['name'].startswith(('Eyebrow','Eyelashes','Beard'))]

    def array(self, k):
        a = self.meta['accessors'][k]
        b = self.meta['bufferViews'][a['bufferView']]
        dtype = {5126:'<f4',5125:'<u4',5123:'<u2',5121:'u1'}[a['componentType']]
        width = {'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4}[a['type']]
        offset = b.get('byteOffset',0)+a.get('byteOffset',0)
        stride = b.get('byteStride', np.dtype(dtype).itemsize*width)
        out = np.ndarray((a['count'],width),dtype=dtype,buffer=self.buffer,offset=offset,strides=(stride,np.dtype(dtype).itemsize)).copy()
        if a.get('normalized') and a['componentType'] != 5126:
            out = out.astype(float)/np.iinfo(np.dtype(dtype)).max
        return out

    def layer(self, part, project, rotate, size, clay=False):
        v, f = part['v'], part['f']
        p = project(v)
        n = part['n'] @ rotate
        # Tube normals vary around each fiber; a broad light keeps the narrow
        # silhouette readable without turning its back side into black ribbons.
        attrs = np.c_[n, part['col'], part['uv'] if part['uv'] is not None else np.zeros((len(v),2))]
        data, depth = draw.raster(p, f, size, attrs, both=True)
        normal = head.norm(data[:,:,:3])
        light = .56 + .44*np.abs(normal @ head.norm(np.array([-.53,.64,.85])))
        if part['image'] is not None:
            uv = data[:,:,6:8].copy()
            rgb = draw.remap(part['image'], uv*part['image'].shape[1::-1]-.5)
            if clay:
                rgb = np.broadcast_to([222.,218.,210.],rgb.shape)
            light = .51 + .49*(.24+.69*look.unit(normal @ head.norm(np.array([-.53,.64,.85])))+.16*look.unit(normal @ head.norm(np.array([.66,.05,.5]))))
        else:
            rgb = data[:,:,3:6]
        return rgb*light[:,:,None], depth

    def render(self, project, rotate, size, parts=None, clay=False):
        out = np.full((*size,3), [30.,35.,43.])
        depth = np.full(size, -1.e20)
        for part in self.parts if parts is None else parts:
            rgb, z = self.layer(part, project, rotate, size, clay)
            take = (z > -9e5) & (z > depth)
            out[take], depth[take] = rgb[take], z[take]
        return Image.fromarray(look.byte(out)), depth

    def view(self, yaw=0, span=283, center=(0,18,22), size=(764,714), pitch=0, clay=False):
        _, r = look.posed(np.zeros((1,3)), yaw, size, span, center)
        if pitch:
            a=np.radians(pitch)
            r=r @ np.array([[1,0,0],[0,np.cos(a),-np.sin(a)],[0,np.sin(a),np.cos(a)]])
        def project(v):
            return (v-center) @ r * [1,-1,1]*size[0]/span+[size[1]/2,size[0]/2,0]
        return self.render(project,r,size,clay=clay)[0]


def update(rev, folder):
    """Replace previews only when this revision has a final facial-fiber GLB."""
    rev, folder = Path(rev), Path(folder)
    source = rev/'groom/face.glb'
    if not source.is_file():
        return
    geometry = Geometry(source)
    if not geometry.parts:
        return
    for name,yaw in [('front',0),('turn',-52),('profile',90),('back',160)]:
        geometry.view(yaw=yaw,size=(1528,1428)).resize((714,764),Image.Resampling.LANCZOS).save(folder/(name+'.png'))
    first = rev.parent/'v001'
    photo = Image.open(first/'crop/source.png').convert('RGB')
    photo.thumbnail((714,764))
    board = Image.new('RGB',(2142,764),(25,30,35))
    board.paste(photo,((714-photo.width)//2,(764-photo.height)//2))
    for i,name in enumerate(('front','turn'),1):
        board.paste(Image.open(folder/(name+'.png')),(714*i,0))
    board.save(folder/'review.jpg',quality=94)
    _comparisons(rev,folder,geometry)


def _comparisons(rev, folder, geometry):
    from core.dermis.synthesis import load
    from core.sliders import picture
    from core.sliders.camera import Photo
    from scipy.spatial.transform import Rotation
    original_view, original_shade, original_photo = show.draw_view, show.shade, picture.Photo
    v,f,_,tc = load(rev/'head')
    texture = np.asarray(Image.open(rev/'groom/base.png' if (rev/'groom/base.png').is_file() else rev/'skin/base.png').convert('RGB'))
    active = [None]
    # Facial fibers inherit the expression of their closest head point, for
    # the diagnostic photo-pose view only; exported and standard views stay neutral.
    nearest = cKDTree(v)
    binding = {id(p):nearest.query(p['v'])[1] for p in geometry.fibers}
    class FiberPhoto(Photo):
        def screen(self, points):
            active[0] = self
            return super().screen(points)
    def dressed(p,nn,faces,coords,image,size):
        output_size = size
        scale = 2 if size[0] < 1000 else 1
        size = tuple(k*scale for k in size)
        p = p*scale
        base = np.asarray(original_shade(p,nn,faces,coords,image,size)).astype(float)
        _,depth = draw.raster(p,faces,size,np.zeros((len(p),1)))
        camera = active[0]
        if camera is None:
            return Image.fromarray(look.byte(base))
        rotate = camera.lens.axes @ Rotation.from_rotvec(camera.lens.q[:3]).as_matrix()
        rotate = rotate*[1,-1,1]
        for part in geometry.fibers:
            ids = binding[id(part)]
            def project(points):
                return camera.pixels(points+camera.expression[ids])*scale
            rgb,z = geometry.layer(part,project,rotate,size)
            take = (z > -9e5)&(z > depth)
            base[take],depth[take] = rgb[take],z[take]
        return Image.fromarray(look.byte(base)).resize(output_size[::-1],Image.Resampling.LANCZOS)
    def view(points,faces,coords,image,yaw=0,span=283,center=(0,18,22),size=(764,714),pitch=0):
        return geometry.view(yaw,span,center,tuple(k*2 for k in size),pitch,clay=image is None).resize(size[::-1],Image.Resampling.LANCZOS)
    try:
        picture.Photo,show.shade,show.draw_view = FiberPhoto,dressed,view
        camera=json.loads((folder/'camera.json').read_text())
        # Compare the actual current deliverable; historical parents can retain
        # another groom, so they must not be dressed in this revision's fibers.
        picture.compare(rev.parent/'v001',camera,{rev.name:v},tc,texture,folder)
    finally:
        picture.Photo,show.shade,show.draw_view = original_photo,original_shade,original_view
