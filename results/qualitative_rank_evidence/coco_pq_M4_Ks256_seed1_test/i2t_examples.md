# Image-to-Text Qualitative Rank Evidence

- task: `coco`
- split: `test`
- backbone: `PQ`
- setting: `M=4, Ks=256, seed=1`
- baseline I2T R@1/R@5/R@10: 25.24 / 53.18 / 67.12
- calibrated I2T R@1/R@5/R@10: 30.52 / 61.58 / 74.06

| Ex. | Query image path | PQ rank of a matched caption | TGRC-PQ rank of a matched caption | Representative ground-truth caption |
|---:|---|---:|---:|---|
| 1 | `/home/ubuntu/WorkAI/Datasets/LocalizedNarratives/images/coco-images/563175.jpg` | 56 | 1 | In this image I can see the leg of a person and a cloth on it. I can see this image is in white colour. Here I can see something is written. |
| 2 | `/home/ubuntu/WorkAI/Datasets/LocalizedNarratives/images/coco-images/49688.jpg` | 29 | 1 | This image is taken outdoors. In the background there is the sea. On the left side of the image a man is surfing in the sea with a surfing board. At the left bottom of the image there is a text. |
| 3 | `/home/ubuntu/WorkAI/Datasets/LocalizedNarratives/images/coco-images/52155.jpg` | 25 | 1 | In this image we can see two giraffes standing on the surface of the grass. In the background there is a sky. |
| 4 | `/home/ubuntu/WorkAI/Datasets/LocalizedNarratives/images/coco-images/514468.jpg` | 23 | 1 | Here a man is swimming on the surfboard. He wears a blue color t-shirt, black color short and this is water. |
| 5 | `/home/ubuntu/WorkAI/Datasets/LocalizedNarratives/images/coco-images/126958.jpg` | 21 | 1 | In this image I can see a blue color wall and I can see a clock and mirror attached to the wall and I can see a door visible in the middle. |
| 6 | `/home/ubuntu/WorkAI/Datasets/LocalizedNarratives/images/coco-images/541664.jpg` | 17 | 1 | This image consists of miniature and some dolls. In the middle there is a small laptop, on which a doll is kept. All these are kept on a floor. The laptop is black in color. The dolls are in blue and black color. |
| 7 | `/home/ubuntu/WorkAI/Datasets/LocalizedNarratives/images/coco-images/97754.jpg` | 16 | 1 | In the foreground an airplane is flying in the air is visible. In the background sky visible of blue in color. This image is taken during a day. |
| 8 | `/home/ubuntu/WorkAI/Datasets/LocalizedNarratives/images/coco-images/307873.jpg` | 16 | 1 | In this picture there is a person wearing a red color T shirt standing on the skating board. There is a floor here. In the background there are some trees and a sky here. |

## Retrieved Caption Panel

### Example 1

![](images/i2t_ex01_query.jpg)

- PQ top-1 caption: In the center of the image there is a toilet. In the background there is a wall.
- TGRC-PQ top-1 caption: In this image I can see the leg of a person and a cloth on it. I can see this image is in white colour. Here I can see something is written.
- PQ rank of a matched caption: 56
- TGRC-PQ rank of a matched caption: 1

### Example 2

![](images/i2t_ex02_query.jpg)

- PQ top-1 caption: There is a person in black color t-shirt on the surfboard which is moving on the tide of the sea. In the background, there is a sand.
- TGRC-PQ top-1 caption: This image is taken outdoors. In the background there is the sea. On the left side of the image a man is surfing in the sea with a surfing board. At the left bottom of the image there is a text.
- PQ rank of a matched caption: 29
- TGRC-PQ rank of a matched caption: 1

### Example 3

![](images/i2t_ex03_query.jpg)

- PQ top-1 caption: In this image I can see three giraffes standing on the grass. And these are having the brown and black color spots. In the back ground I can see many trees and also the sky.
- TGRC-PQ top-1 caption: In this image we can see two giraffes standing on the surface of the grass. In the background there is a sky.
- PQ rank of a matched caption: 25
- TGRC-PQ rank of a matched caption: 1

### Example 4

![](images/i2t_ex04_query.jpg)

- PQ top-1 caption: This picture is taken at seashore, there is water which is in blue color, there is a person standing on the white color object.
- TGRC-PQ top-1 caption: Here a man is swimming on the surfboard. He wears a blue color t-shirt, black color short and this is water.
- PQ rank of a matched caption: 23
- TGRC-PQ rank of a matched caption: 1

### Example 5

![](images/i2t_ex05_query.jpg)

- PQ top-1 caption: In the picture we can see a room, in the room we can see a cupboard with a mirror, and just beside it we can see a curtain which it is a polythene, and to the ceiling we can see a yellow color wall.
- TGRC-PQ top-1 caption: In this image I can see a blue color wall and I can see a clock and mirror attached to the wall and I can see a door visible in the middle.
- PQ rank of a matched caption: 21
- TGRC-PQ rank of a matched caption: 1

### Example 6

![](images/i2t_ex06_query.jpg)

- PQ top-1 caption: This is the picture of a table on which there are the parts of the remote, a rubber thing which has some buttons on it and a battery.
- TGRC-PQ top-1 caption: This image consists of miniature and some dolls. In the middle there is a small laptop, on which a doll is kept. All these are kept on a floor. The laptop is black in color. The dolls are in blue and black color.
- PQ rank of a matched caption: 17
- TGRC-PQ rank of a matched caption: 1

### Example 7

![](images/i2t_ex07_query.jpg)

- PQ top-1 caption: An aeroplane is flying in the sky towards the left, which is white and red in color.
- TGRC-PQ top-1 caption: In the foreground an airplane is flying in the air is visible. In the background sky visible of blue in color. This image is taken during a day.
- PQ rank of a matched caption: 16
- TGRC-PQ rank of a matched caption: 1

### Example 8

![](images/i2t_ex08_query.jpg)

- PQ top-1 caption: In this picture there is a man standing on a skateboard. Few trees are seen to the right side. Sky is blue in color.
- TGRC-PQ top-1 caption: In this picture there is a person wearing a red color T shirt standing on the skating board. There is a floor here. In the background there are some trees and a sky here.
- PQ rank of a matched caption: 16
- TGRC-PQ rank of a matched caption: 1

Suggested figure-caption wording:

For each image query, we report the rank of the first matched caption under the Faiss-PQ baseline and under TGRC-PQ. A caption is treated as matched when it shares the same image identifier as the query image.
