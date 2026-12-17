# BS H3 Image MultiReference

Every reference picture of an H3-Image edit on one node. picture_1 is <Picture 1>, the picture being edited; picture_2 is <Picture 2>; picture_3 is <Picture 3>, and so on.
Connect the pictures in the order the prompt names them. Its refs go to H3 Image Encode and H3 Image Edit Brief.

## How to use
1. Connect the picture to edit, usually from H3 Image Prepare, to **picture_1**. A new socket appears each time you connect one.
2. Connect the other pictures to **picture_2**, **picture_3** and on, in the order of the prompt.
3. Using H3 Image Task Prompt? Its box "references of this task" says which picture goes in which socket, before you run anything.
4. Optionally write one line per picture in **describe**.
5. Connect **refs** to H3 Image Encode, and to H3 Image Edit Brief if you use it.
6. Read the label map on the node.

## Settings that matter
- **describe**: optional, one line per picture, e.g. "picture 2: garment, the camel wool coat" or "picture 3: lighting | to: the whole scene".
- Roles: edit base, character, object, garment, environment, text / logo, style, palette, lighting, pose, layout, material.
- Add "light" to send a picture at its smallest size. After "|" you can add "keeps: ...", "changes: ..." and "to: ...".
- A second line for the same picture adds one more Subject from it: "picture 1: object, the dog next to her".

## Outputs
- **refs**: the pictures and what each is, for H3 Image Encode and H3 Image Edit Brief.
- **label_map**: one line per picture: its socket, its <Picture> and <Subject> labels, role and relation.

## Tips
- For a plain edit of picture_1 nothing needs to be written.
- A picture after the first with no line gets a <Picture> label but no Subject: describe it to use it in an edit brief.
- Leave no empty socket between pictures, and connect one image per socket: labels count the pictures connected, so a gap or a batch shifts the numbers. The label map shows the real ones.
- Reference pictures: 1024 px on the short edge is the floor, 2048 px when identity matters.
