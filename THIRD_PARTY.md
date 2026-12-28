# Credits and licenses

SnapHead's original code and documentation use [Apache-2.0](LICENSE). Each component below retains its own terms.

## Included materials

| Component | Credit and terms |
| --- | --- |
| [Converted head templates](notices/TEMPLATES.md) | USC Institute for Creative Technologies, ICT FaceKit Light ([MIT](notices/ICT-LICENSE)). Google GNM Head v4 ([Apache-2.0](notices/GNM-LICENSE)). Keep the ICT notice with exports that include substantial template material. |
| [Regional shape parameters](notices/REGRESSORS.md) | SnapHead contributors, fitted using Ava-256 by Julieta Martinez et al., Meta Reality Labs ([CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)). |
| Face cropping | Adapted from [3DDFA-V2](https://github.com/cleardusk/3DDFA_V2/blob/1b6c67601abffc1e9f248b291708aef0e43b55ae/utils/functions.py) by Jianzhu Guo et al. ([MIT](notices/3DDFA-V2-LICENSE)). |
| [Head shape basis](notices/HUTUBS.md) | Derived from [HUTUBS](https://doi.org/10.14279/depositonce-8487) by Fabian Brinkmann et al. ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). |
| [Native libraries](notices/NATIVE.md) | SnapHead contributors ([Apache-2.0](LICENSE)). |

## Downloads during installation

Use these materials only as permitted by their publishers. The software license does not authorize redistribution of the download cache.

- [CLIP ViT-B/16](https://huggingface.co/openai/clip-vit-base-patch16) by OpenAI, [quantized ONNX conversion by Xenova](https://huggingface.co/Xenova/clip-vit-base-patch16/tree/342fdf2f67aded64d138ff074745fb4a5d2bba5f). The installer computes a small text feature table locally. Automatic beard fitting uses the vision encoder. See the [upstream license](https://github.com/openai/CLIP/blob/main/LICENSE) and [model card](https://github.com/openai/CLIP/blob/main/model-card.md).
- Google [GNM](https://github.com/google/GNM/tree/b59175f5fb5bac72da2c0a030c780913c1c433f1), [GNM Head](https://huggingface.co/google/gnm-v4), [GMR](https://huggingface.co/google/gmr-v4) and [GLR Large](https://huggingface.co/google/glr-v4) use [Apache-2.0](notices/GNM-LICENSE).
- Google MediaPipe supplies [Face Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker) and [Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker). See the Apache-2.0 model cards for [Face Mesh](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20MediaPipe%20Face%20Mesh%20V2.pdf), [Blendshapes](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20Blendshape%20V2.pdf) and [Hair Segmentation](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20-%20Hair%20Segmentation.pdf).
- [OpenCV Zoo SFace](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_recognition_sface) uses [Apache-2.0](notices/SFace-LICENSE).
- [Face parsing](https://github.com/yakhyo/face-parsing) provides ResNet18 and SegFormer B0 models trained on CelebAMask-HQ. Check the weight and dataset terms separately from the code license.
- [3DDFA-V2](https://github.com/cleardusk/3DDFA_V2/tree/1b6c67601abffc1e9f248b291708aef0e43b55ae) provides MobileNet weights trained on 300W-LP and normalization constants. The installer converts them locally. Do not assume the code license permits redistribution of converted weights.

See the [dependency licenses](DEPENDENCIES.md) for the Python runtimes and libraries, including Clarabel.
