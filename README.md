# DFOD – Phase 1 Reading Topics

**Theme:** Foundations for Phase 1 (Baseline & Backbone Setup)  
**Estimated total time:** 4 hours

This reading list is designed to help new DFOD developers build the background knowledge required to begin Phase 1.  
By the end of this week, you should understand the fundamentals of object detection, frozen backbones, and few-shot learning.

---

## 1. Object Detection 101 – Core Concepts

**Goal:** Understand how object detectors locate and classify objects.  
**Key Topics:** Bounding boxes, anchors vs. anchor-free methods, non-max suppression (NMS).

**Resources:**
- [Ultralytics YOLOv8 Overview](https://docs.ultralytics.com/models/yolov8/)
- [DETR Explained Visually – Facebook AI](https://youtu.be/T35ba_VXkMY)
- [Roboflow: What Is Object Detection?](https://blog.roboflow.com/what-is-object-detection/)

---

## 2. Frozen Backbones and Feature Embeddings

**Goal:** Learn what a “backbone” is and why DFOD freezes it.  
**Key Topics:** Feature hierarchies, transfer learning, CNN layers as feature extractors.

**Resources:**
- [What Is a Backbone in Object Detection?](https://towardsdatascience.com/what-is-a-backbone-network-in-deep-learning-6a3f8bca8a3f)
- [Visualizing Feature Maps in CNNs (YouTube)](https://youtu.be/AgkfIQ4IGaM)
- [Extracting Feature Maps in PyTorch – Medium Tutorial](https://medium.com/analytics-vidhya/extracting-feature-maps-from-pretrained-models-using-pytorch-f26d76b64943)

---

## 3. Few-Shot Learning and Prototype Networks

**Goal:** Understand how models learn from very few examples.  
**Key Topics:** Support set, query set, prototype vectors, distance-based classification.

**Resources:**
- [Prototypical Networks for Few-Shot Learning – Paper Summary](https://lilianweng.github.io/posts/2018-11-30-meta-learning/#prototypical-networks)
- [Few-Shot Learning Explained Simply (YouTube)](https://youtu.be/RIuDj5Ke6PY)
- [Roboflow: Intro to Few-Shot Object Detection](https://blog.roboflow.com/few-shot-object-detection/)

---

## 4. Metric Learning and Cosine Similarity

**Goal:** Learn how to measure similarity between feature vectors.  
**Key Topics:** Embedding space, contrastive loss, cosine vs. Euclidean distance.

**Resources:**
- [Metric Learning Basics – Towards Data Science](https://towardsdatascience.com/metric-learning-intro-66c5e2e0f2d8)
- [Cosine Similarity vs Euclidean Distance – Visual Guide](https://towardsdatascience.com/cosine-similarity-vs-euclidean-distance-fba3396d1334)

---

## 5. PyTorch Basics for Feature Extraction

**Goal:** Gain practical experience loading pretrained models and extracting features.  
**Key Topics:** TorchVision models, forward hooks, intermediate feature extraction.

**Resources:**
- [Intro to TorchVision Models – PyTorch Docs](https://pytorch.org/vision/stable/models.html)
- [Extract Features from ResNet in PyTorch – Debugger Cafe](https://debuggercafe.com/extracting-features-from-pretrained-models-in-pytorch/)

---

## Expected Outcomes by the End of Week 1

- Understand the difference between classification and detection.  
- Explain what a backbone is and why DFOD freezes it.  
- Understand the intuition behind prototype-based learning.  
- Be able to load a pretrained CNN in PyTorch and extract feature maps.

---

