# Question 1: Vision Transformer (ViT) Implementation for CIFAR-10

A comprehensive implementation of Vision Transformer (ViT) architecture trained from scratch on CIFAR-10 dataset, optimized for high accuracy with various training techniques and architectural improvements. The ipynb file contains only the final architecture I found the most accurate.

##  Best Model Configuration

The optimal configuration achieves **84.82% test accuracy** on CIFAR-10:

```python
best_config = {
    'img_size': 32,          # CIFAR-10 image size
    'patch_size': 4,         # 4x4 patches (64 patches total)
    'embed_dim': 192,        # Embedding dimension
    'depth': 12,             # 12 transformer layers
    'n_heads': 8,            # 8 attention heads
    'mlp_ratio': 4.0,        # MLP expansion ratio
    'dropout': 0.1,          # Dropout rate
    'stochastic_depth_rate': 0.1,  # Stochastic depth
    'batch_size': 128,       # Training batch size
    'learning_rate': 1e-3,   # Peak learning rate
    'weight_decay': 0.05,    # AdamW weight decay
    'epochs': 150,           # Training epochs
    'label_smoothing': 0.1,  # Label smoothing factor
}
```

### Key Architecture Details
- **Patch Embedding**: ConvNet-style patch projection (4x4 → 192-dim)
- **Positional Embeddings**: Learnable 2D positional encodings
- **CLS Token**: Classification token for global representation
- **Pre-LayerNorm**: More stable training than post-norm
- **GELU Activation**: In MLP blocks
- **Residual Connections**: Skip connections in each transformer block

### Training Optimizations
- **AdamW Optimizer**: β₁=0.9, β₂=0.999, eps=1e-8
- **Cosine Annealing with Warmup**: 10% warmup, cosine decay
- **Gradient Clipping**: Max norm = 1.0
- **Data Augmentation**: RandAugment + RandomErasing
- **Label Smoothing**: α = 0.1
- **Weight Initialization**: Truncated normal (std=0.02)

## Analysis & Design Choices (Taken after experimenting with different choices)

### Patch Size Analysis
- **4×4 patches**: Optimal balance between spatial granularity and computational efficiency
- **2×2 patches**: Higher accuracy ceiling but significantly more computational cost (256 vs 64 patches)
- **8×8 patches**: Too coarse for 32×32 images, loses important spatial details

### Architecture Trade-offs
- **Depth vs Width**: 12 layers with 192 dimensions outperform 6 layers with 384 dimensions
- **Attention Heads**: 8 heads provide good balance; more heads don't significantly improve performance
- **MLP Ratio**: Standard 4× expansion works well; higher ratios lead to overfitting

### Data Augmentation Effects
- **Basic augmentation**: +3-5% accuracy improvement
- **RandAugment**: Additional +2-3% improvement
- **RandomErasing**: +1-2% improvement, better generalization
- **MixUp/CutMix**: +1-3% improvement but requires longer training

### Optimizer & Schedule Variants
- **AdamW vs Adam**: AdamW shows better generalization (-2-3% overfitting)
- **Cosine vs Linear decay**: Cosine provides smoother convergence
- **Warmup importance**: Critical for stable training; 10% warmup optimal
- **Learning rate**: 1e-3 works best; higher LR causes instability

### Small Dataset Challenges & Solutions
1. **Limited data**: Aggressive augmentation + longer training (150+ epochs)
2. **Inductive bias**: Smaller patches help capture local patterns
3. **Overfitting**: Dropout, stochastic depth, weight decay, label smoothing
4. **Convergence**: Proper initialization, warmup, gradient clipping

### Overlapping vs Non-overlapping Patches
- **Non-overlapping** (used): More efficient, standard approach
- **Overlapping**: Could improve local feature capture but increases computational cost significantly
- **Recommendation**: Non-overlapping with smaller patch size (4×4) for CIFAR-10

##  Key Insights

1. **Patch size is crucial**: 4×4 patches provide optimal trade-off for 32×32 images
2. **Training length matters**: ViTs need more epochs than CNNs (150+ vs 100)
3. **Augmentation is essential**: Can improve accuracy by 5-8% on small datasets
4. **Proper regularization**: Combination of dropout, weight decay, and label smoothing prevents overfitting
5. **Architecture scaling**: Going deeper (12 layers) better than going wider for CIFAR-10

## Customization Options


## ViT Training Progress
![image.png](attachment:image.png)

##  References & Resources

- [Original ViT Paper](https://arxiv.org/abs/2010.11929)
- [CIFAR-10 Dataset](https://www.cs.toronto.edu/~kriz/cifar.html)
- [Timm Library Documentation](https://github.com/huggingface/pytorch-image-models)
- [Vision Transformer Training Tips](https://arxiv.org/abs/2106.10270)
---

# Question 2: SAM 2 Text-Prompted Segmentation

A comprehensive implementation of text-prompted object segmentation using Meta's SAM 2 (Segment Anything Model 2) combined with CLIPSeg for text-to-region conversion. This project demonstrates both single image segmentation and video object tracking with temporal propagation. (The Video segmentation section has some issues, nonetheless I have provided the code for it that I attempted to run.)

##  Features

- **Text-Prompted Image Segmentation**: Input natural language descriptions to segment objects
- **Video Object Segmentation**: Track and segment objects across video frames (10-30s clips)
- **Multiple Text-to-Region Models**: CLIPSeg integration for robust text understanding
- **Interactive Visualization**: Real-time mask overlays and analysis
- **Batch Processing**: Process multiple images with different prompts
- **Performance Analysis**: Benchmarking and quality metrics

## Pipeline Overview

### Single Image Segmentation Pipeline

1. **Load Image** → Accept user image input
2. **Text Prompt** → Process natural language description (e.g., "red car", "person sitting")
3. **Text-to-Region Conversion** → CLIPSeg converts text to spatial regions
4. **Prompt Generation** → Create bounding boxes or point prompts from regions
5. **SAM 2 Segmentation** → Generate precise segmentation masks
6. **Visualization** → Display final mask overlay with confidence scores

### Video Segmentation Pipeline

1. **Load Video** → Extract frames from input video clip
2. **Text Prompt** → Describe target object for tracking
3. **First Frame Analysis** → Apply text-to-region conversion on initial frame
4. **SAM 2 Video Predictor** → Initialize tracking with detected regions
5. **Temporal Propagation** → Track object across all video frames
6. **Output Generation** → Create segmented video with mask overlays




## Usage Examples

### Single Image Segmentation
```python
# Load image and run segmentation
text_prompt = "dog sitting on grass"
results = segmentation_pipeline.segment_image(
    image=demo_image,
    text_prompt=text_prompt,
    use_bbox=True,
    threshold=0.3
)

# Visualize results
segmentation_pipeline.visualize_results(demo_image, results, text_prompt)
```

### Video Object Segmentation
```python
# Track object across video frames
video_results = video_segmentation_pipeline.segment_video(
    video_path="demo_video.mp4",
    text_prompt="person walking",
    output_path="segmented_video.mp4"
)
```

### Batch Processing
```python
# Process multiple images with different prompts
batch_urls = [url1, url2, url3]
batch_prompts = ["car", "tree", "building"]
results = batch_segment_images(batch_urls, batch_prompts)
```

##  Technical Components

### Text-to-Region Conversion (CLIPSeg)
- **Model**: CIDAS/clipseg-rd64-refined
- **Function**: Converts natural language to spatial attention maps
- **Output**: Binary masks and confidence scores
- **Advantages**: Zero-shot capability, handles complex descriptions

### SAM 2 Integration
- **Model Variants**: Tiny (fastest) → Large (most accurate)
- **Prompt Types**: Bounding boxes, point prompts, mask prompts
- **Video Capability**: Temporal consistency with memory mechanism
- **Performance**: 6x faster than original SAM, improved accuracy

### Visualization Pipeline
- **Multi-panel Display**: Original, text regions, SAM masks, overlays
- **Quality Metrics**: Coverage ratio, compactness, confidence scores
- **Export Options**: PNG masks, JSON metadata, overlay videos

## Configuration Options

### Model Selection
```python
# Choose SAM 2 model size (speed vs accuracy tradeoff)
sam2_checkpoint = "checkpoints/sam2.1_hiera_tiny.pt"     # Fastest
sam2_checkpoint = "checkpoints/sam2.1_hiera_base_plus.pt" # Balanced (default)
sam2_checkpoint = "checkpoints/sam2.1_hiera_large.pt"    # Most accurate
```

### Segmentation Parameters
```python
# Adjust sensitivity and prompt type
results = segmentation_pipeline.segment_image(
    image=image,
    text_prompt="object description",
    use_bbox=True,        # True: bbox prompt, False: point prompt
    threshold=0.3         # CLIPSeg sensitivity (0.2-0.5)
)
```

### Video Processing
```python
# Control processing parameters
video_results = video_segmentation_pipeline.segment_video(
    video_path="input.mp4",
    text_prompt="target object",
    frame_stride=1,       # Process every N frames
    output_path="output.mp4"
)
```

##  Performance Analysis

### Benchmarking Results
- **Image Segmentation**: 2-5 seconds per image (T4 GPU)
- **Memory Usage**: 4-8GB GPU memory (depends on model size)
- **Accuracy**: Competitive with supervised methods for common objects

### Quality Metrics
The pipeline includes automatic quality assessment:
- **Coverage Ratio**: Percentage of image segmented
- **Compactness**: Shape regularity measure
- **Confidence Score**: SAM 2 prediction confidence
- **Bbox Fill Ratio**: Efficiency of region detection

##  Limitations

### Text-to-Region Conversion
- **Complex Scenes**: May struggle with cluttered backgrounds
- **Abstract Concepts**: Works best with concrete object descriptions
- **Spatial Relationships**: Limited understanding of positional queries ("left dog")
- **Fine Details**: Better suited for prominent objects than small details

### SAM 2 Constraints
- **Video Length**: Optimal for 10-30 second clips
- **Object Consistency**: May lose tracking after long occlusions
- **Scene Changes**: Struggles with shot transitions or dramatic lighting changes
- **Multiple Objects**: Processes objects independently without interaction modeling

### Custom Model Integration
The pipeline supports easy swapping of text-to-region models:
- GroundingDINO for more accurate detection
- GLIP for enhanced text understanding
- Custom fine-tuned models for domain-specific tasks

##  References

- [SAM 2 Paper](https://ai.meta.com/research/publications/sam-2-segment-anything-in-images-and-videos/)
- [CLIPSeg: Image Segmentation Using Text and Image Prompts](https://arxiv.org/abs/2112.10003)
- [Grounded SAM 2 Implementation](https://github.com/IDEA-Research/Grounded-SAM-2)
- [Segment Anything Model](https://segment-anything.com/)

---