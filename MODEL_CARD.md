# Model notes

SnapHead estimates a neutral face and fits it to an ICT FaceKit Light mesh. The GLB contains base color, normal and roughness maps. The program estimates missing skin from visible areas, sometimes using the opposite side of the face.

| What you see | What to check |
| --- | --- |
| A convincing front view | Rotate the model. The jaw depth, ears and back of the head are estimates. |
| Dark lines or uneven skin | Compare the textured and untextured views. Lighting and expression can leave marks in the texture. |
| A strong smile or partially hidden eyes | Check the eyelids, brows, lips and teeth. Some expression may remain, and inner surfaces can overlap. |

The result cannot establish identity, anatomical measurements or a medical diagnosis.

[Model sources and licenses](THIRD_PARTY.md) · [Editing a head](GUIDE.md#regional-edits)
