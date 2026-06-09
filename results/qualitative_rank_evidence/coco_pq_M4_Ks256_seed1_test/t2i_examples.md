# Qualitative Rank Evidence

- task: `coco`
- split: `test`
- backbone: `PQ`
- setting: `M=4, Ks=256, seed=1`
- baseline T2I R@1/R@5/R@10: 26.38 / 55.71 / 70.43
- calibrated T2I R@1/R@5/R@10: 31.36 / 63.04 / 76.62

| Ex. | Query caption | PQ rank of matched image | TGRC-PQ rank of matched image | Ground-truth image path |
|---:|---|---:|---:|---|
| 1 | In this image i can see a few people are in the stadium. In front i can see one person holding a bat and a two persons are wearing helmet. There is ball and net. | 48 | 1 | `/home/ubuntu/WorkAI/Datasets/LocalizedNarratives/images/coco-images/429913.jpg` |
| 2 | Sky is cloudy. These two persons are riding a skateboard on this road. | 32 | 1 | `/home/ubuntu/WorkAI/Datasets/LocalizedNarratives/images/coco-images/93156.jpg` |
| 3 | This image consists of an elephant. There are three rods in this image. Elephant has ears, eyes, trunk, teeth, mouth, legs. | 31 | 1 | `/home/ubuntu/WorkAI/Datasets/LocalizedNarratives/images/coco-images/533979.jpg` |
| 4 | In the picture we can see a woman in the water with a surfboard, which is yellow in color, in the background we can see a water which is blue in color. | 30 | 1 | `/home/ubuntu/WorkAI/Datasets/LocalizedNarratives/images/coco-images/70426.jpg` |
| 5 | This picture is taken in a bathroom. There is a toilet seat in the center and there is flush tank above it. In the left there is a hand flushing the button. | 25 | 1 | `/home/ubuntu/WorkAI/Datasets/LocalizedNarratives/images/coco-images/484415.jpg` |
| 6 | In this picture there is a signal light in the center with a board. Beside the pole there is a man wearing a white t shirt and cream shorts. In the background there are trees and plants. | 23 | 1 | `/home/ubuntu/WorkAI/Datasets/LocalizedNarratives/images/coco-images/17905.jpg` |
| 7 | In this image there is a cat who is near to the table. On the top we can see a person who is wearing suit and watch. Here we can see a wine glass on the table. | 22 | 1 | `/home/ubuntu/WorkAI/Datasets/LocalizedNarratives/images/coco-images/237764.jpg` |
| 8 | In this picture we can see some chairs and a table, there are some wooden spoons, forks present on this table, on the right side there are some shelves, we can see books in those shelves, at the left top there is a wall. | 21 | 1 | `/home/ubuntu/WorkAI/Datasets/LocalizedNarratives/images/coco-images/223648.jpg` |

## Figure Panel Draft

| Ex. | PQ top-1 | Matched image | TGRC-PQ top-1 |
|---:|---|---|---|
| 1 | ![](images/ex01_baseline_top1.jpg) | ![](images/ex01_ground_truth.jpg) | ![](images/ex01_calibrated_top1.jpg) |
| 2 | ![](images/ex02_baseline_top1.jpg) | ![](images/ex02_ground_truth.jpg) | ![](images/ex02_calibrated_top1.jpg) |
| 3 | ![](images/ex03_baseline_top1.jpg) | ![](images/ex03_ground_truth.jpg) | ![](images/ex03_calibrated_top1.jpg) |
| 4 | ![](images/ex04_baseline_top1.jpg) | ![](images/ex04_ground_truth.jpg) | ![](images/ex04_calibrated_top1.jpg) |
| 5 | ![](images/ex05_baseline_top1.jpg) | ![](images/ex05_ground_truth.jpg) | ![](images/ex05_calibrated_top1.jpg) |
| 6 | ![](images/ex06_baseline_top1.jpg) | ![](images/ex06_ground_truth.jpg) | ![](images/ex06_calibrated_top1.jpg) |
| 7 | ![](images/ex07_baseline_top1.jpg) | ![](images/ex07_ground_truth.jpg) | ![](images/ex07_calibrated_top1.jpg) |
| 8 | ![](images/ex08_baseline_top1.jpg) | ![](images/ex08_ground_truth.jpg) | ![](images/ex08_calibrated_top1.jpg) |

Suggested figure-caption wording:

For each text query, we report the rank of the matched image under the Faiss-PQ baseline and under TGRC-PQ. The examples are selected by a deterministic rule: TGRC-PQ retrieves the matched image within top-5, while the Faiss-PQ baseline ranks it outside top-10.
