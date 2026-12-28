# Model notes

SnapHead estimates a neutral face and fits it to an ICT FaceKit Light mesh. Exports contain base color, normal and roughness maps. GLB and USDZ also contain ambient occlusion. The program estimates missing skin from visible areas, sometimes using the opposite side of the face.

| What you see | What to check |
| --- | --- |
| A visible scalp | The estimate uses the outline above the ears and a [head shape prior](notices/HUTUBS.md). Hair obscures the scalp. Use a side view to assess head depth. |
| A convincing front view | Rotate the model. With one photo, the jaw depth, ears and back of the head are estimates. |
| A head from several photos | Compare it with each photo in the `photo_review` image. The shape follows the photos. The ears, crown and back of the head remain estimates. |
| A heavy or slim person | The width of the jaw, throat and neck follows the photo. Clothes, hair or a beard over them make it less certain. |
| Dark lines or uneven skin | Compare the textured and untextured views. Lighting and expression can leave marks in the texture. |
| Thin or uneven facial hair | Check the front and side previews. Brow and beard coverage are estimates. Lash curves follow the eyelids. Hidden sides and individual follicles cannot be measured from one view. |
| Eye color that differs from the photo | The iris color comes from the photo. When the eyes are hidden or closed, a default brown is used. |
| A strong smile or partially hidden eyes | Check the eyelids, brows, lips and teeth. Some expression may remain, and inner surfaces can overlap. |

The result cannot establish identity, anatomical measurements or a medical diagnosis.

Automatic beard fitting combines local strand and skin estimates with image and text features. A shadow, microphone or occlusion can change the selected style. Check the subject and crop before editing. A requested beard shape is a design choice. Coverage measures occupied root cells and cannot establish hair density from a photograph.

[Model sources and licenses](THIRD_PARTY.md) · [Editing a head](GUIDE.md#editing-a-head)
