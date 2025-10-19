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
- [Ultralytics YOLOv8 Overview]
- [DETR Explained Visually – Facebook AI]
- [Roboflow: What Is Object Detection?]

---

## 2. Frozen Backbones and Feature Embeddings

**Goal:** Learn what a “backbone” is and why DFOD freezes it.  
**Key Topics:** Feature hierarchies, transfer learning, CNN layers as feature extractors.

**Resources:**
- [What Is a Backbone in Object Detection?]
- [Visualizing Feature Maps in CNNs (YouTube)]
- [Extracting Feature Maps in PyTorch – Medium Tutorial]

---

## 3. Few-Shot Learning and Prototype Networks

**Goal:** Understand how models learn from very few examples.  
**Key Topics:** Support set, query set, prototype vectors, distance-based classification.

**Resources:**
- [A bit chellenging, but rewarding if you get it!: Prototypical Networks for Few-Shot Learning – Paper Summary](https://lilianweng.github.io/posts/2018-11-30-meta-learning/#prototypical-networks)
- [Few-Shot Learning Explained Simply (YouTube, gonna try looking for some videos)]
- [Understanding: Intro to Few-Shot Object Detection](https://arxiv.org/html/2404.04799v1)

---

## 4. Metric Learning and Cosine Similarity

**Goal:** Learn how to measure similarity between feature vectors.  
**Key Topics:** Embedding space, contrastive loss, cosine vs. Euclidean distance.

**Resources:**
- [Metric Learning Basics – Towards Data Science]
- [Cosine Similarity vs Euclidean Distance – Understand Visual and conceptual difference]

---

## 5. PyTorch Basics for Feature Extraction

**Goal:** Gain practical experience loading pretrained models and extracting features.  
**Key Topics:** TorchVision models, forward hooks, intermediate feature extraction.

**Resources:**
- [Intro to TorchVision Models – PyTorch Docs]
- [Extract Features from ResNet in PyTorch – Debugger Cafe, (Understand what a ResNet is first!]

---

## Expected Outcomes by the End of Week 1

- Understand the difference between classification and detection.  
- Explain what a backbone is and why DFOD freezes it.  
- Understand the intuition behind prototype-based learning.  
- Be able to load a pretrained CNN in PyTorch and extract feature maps.
- Ready for Phase 1: Baseline Testing!

---

