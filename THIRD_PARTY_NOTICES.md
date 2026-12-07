# Third-party notices

The SAKI project license is in `LICENSE`. The vendored backbone and training
utilities retain their source copyright notices. Their files have been adapted
for SAKI packaging, portable checkpoint loading, and the training interface.

- `src/open_clip/` contains adapted OpenCLIP and EVA-CLIP components distributed
  under the MIT license. Files derived from OpenAI CLIP retain the OpenAI
  copyright notice. The MIT license text is in `licenses/CLIP-MIT.txt`.
- `src/segment_anything/` contains Meta's Segment Anything model construction
  and modeling components, distributed under Apache License 2.0. These files
  retain their original copyright headers.
- The adapted data and training utilities include Apache License 2.0 components;
  `src/training/dist_utils.py` retains its Facebook copyright notice.
- `src/evaluation/` includes adapted MMSegmentation dataset interfaces and the
  OpenAI ImageNet prompt ensemble for zero-shot semantic segmentation. Evaluation
  uses separately installed OpenMMLab packages under their respective licenses.

The Apache License 2.0 text is included in `licenses/Apache-2.0.txt`. Downloaded
pretrained weights and datasets are supplied separately under their own terms.
