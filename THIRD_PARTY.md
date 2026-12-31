# Third-party components

- `data/ict_face.npz` is derived from [ICT-FaceKit](https://github.com/USC-ICT/ICT-FaceKit) (MIT, below).
- `data/face_landmarker.task` is Google's [MediaPipe](https://github.com/google-ai-edge/mediapipe) face landmarker (Apache-2.0).
- `headmorph/web/vendor` is [three.js](https://threejs.org) (MIT, licence alongside).
- The Windows download also contains [Python](https://www.python.org) (PSF licence, `LICENSE.txt`) and the packages in
  `uv.lock`. Each package's licence is in its `.dist-info` folder under `Lib/site-packages`. OpenCV includes FFmpeg, and
  pi-heif includes libheif and libde265; these are LGPL.
- `data/bases.npz` holds 478 measured face points for each stock HL2 head, so the app needn't work them out on first run,
  `data/hair.npz` holds the outline of each stock hairstyle, and `data/bias.npy` an average correction for the face fit.
  All three are measurements made by the scripts in `tools/`, not copies of the models.
- Valve's models and textures are read from your own Steam install and are not included here. The pictures in `docs/` show
  them on screen. Half-Life 2 and Garry's Mod belong to Valve and Facepunch Studios.

```
MIT License

Copyright (c) 2020 USC Institute for Creative Technologies

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
