# BS H3 Image Reference

Declares one reference picture for H3-Image and what it brings, with every setting as a widget. Chain several, one per picture.
H3 Image MultiReference does the same on one node; use this one for the rare case its text does not cover. The chain goes to H3 Image Edit Brief and H3 Image Encode.

## How to use
1. Connect the picture to **image** and choose its **role**. The first in the chain is the edit base, the picture being edited.
2. Write the **description**: which element it is, e.g. "the woman with short silver hair". Empty = everything in the picture.
3. For the next picture add another H3 Image Reference and connect this node's **refs** to its **refs** input.
4. Connect the last **refs** to H3 Image Edit Brief and H3 Image Encode.
5. Read the label map on the node: the labels to use in the prompt.

## Settings that matter
- **role**: edit base, character, object, garment, environment, text / logo, or only a property: style, palette, lighting, pose, layout, material.
- **relation**: auto follows the role. Or fully preserved, partially preserved, attribute transfer, weak reference.
- **keeps** / **changes**: what stays and what changes, e.g. "identity, face, hair and clothing". For attribute transfer, keeps names the property that moves.
- **applies_to**: attribute transfer and weak reference only: what receives it, e.g. <Subject 1> or "the sofa".
- **detail** (advanced): light shrinks the picture to the model's minimum size, a quarter of the tokens. For secondary references.
- **same_picture_as_previous** (advanced): on declares a second Subject inside the previous picture, e.g. the dog next to the woman. Leave image unconnected and write the description.

## Outputs
- **refs**: the chain so far, for the next Reference, Edit Brief or Encode.
- **label_map**: each picture with its slot and its <Picture> and <Subject> labels.

## Tips
- A batch on image adds one <Picture> per image, all with the same role.
- The order of the chain is the order of the labels: the first picture is <Picture 1>.
