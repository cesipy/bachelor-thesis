# VILbert understanding

(Vision-and-language bert) learning a representation for image and natural language. So mutlimodal representation is learned. two-streak architecture: two encoders for the single modalities, result in seperate latent space. afterwards those are linked using co-attention layer. Still two representations, but have been informed of each other. 

SOTA (in 2019) would separately train vision and then nlp model - problem of connecting them. 

proxy tasks: generate supervised tasks automatically from the date. eg masked reconstruction, coloring, fix rotation, etc
there are two steams- first embed each modality then using coattention to bring them together. Resulss in seperate representations that are learned.
=> useful for my thesis: i can then measure the different results. 
newer models like (FLAVA, UNITER)

´
## ViLBERT architecture

ViLBERT consists of two main architectual sections: the vision stream and the text stream. 

**vision stream**:
- faster R-CNN with ResNet101 backbone

### faster R-CNN
region-based cnn: gives more meaningful features for different regions in the image, therefore the image can be better tokenized for the ViLBERT task. 
- r-cnns propose good regions of interest for feature detection
- uses ROI-pooling for better feature extraction (what exactly is this?)
- cnn runs only once on the whole image
- faster r-cnn uses *region proposal network*, a cnn that predicts object bounds and objectness scores at each position, can be trained end-to-end. 
- useses attention mechanisms

evolution: cnn -> r-cnn -> fast r-cnn -> faster r-cnn (used in ViLBERT)

![](../markdown_res/2025-05-21-10-39-03.png)

three steps: 
1) use ResNet 101 to get feature map
2) region proposal network: using feature map get region anchors 
3) ROI pooling - get fixed size feature maps (used for "tokenization" for inputing in the transformer)
4) fc for classification

in vilbert step 4 is ommitted, they use the ROI pooling feature map as input for the transformer. 
$\Rightarrow$ acts like tokenization. for each fixed size region in the image, we get feature vector describing the region. 




**in comparision to ViT**: 
- vit only splits the image in fixed-size patches (eg. 16x16), applies positional encoding and then uses the transformer. 
- much simpler architecture, less inductive bias

#### details faster r-cnn
Loss - for RPN (region proposal networ) simply binary classification for being object or not

additionally: bounding box regression of the anchors: how good are they for Intersection-over-Union?

=> get three classes, computed based on thresholds. 
- negative
- positive
- neutral

This is regression, NOT classification!

so loss is combined and normalized. For classification log loss (binary cross entropy??) and for regression smooth L1 loss. 

combined loss: 

$L(\{p_i\}, \{t_i\}) = \frac{1}{N_{cls}} \sum_i L_{cls}(p_i, p_i^*)
+\lambda \frac{1}{N_{reg}} \sum_i p_i^* L_{reg}(t_i, t_i^*).$

this is normalized cross entropy loss + normalized smooth l1 loss

Note: l1 loss does not necessarily converge to the mean of the dataset. this also imposes an inductive bias on the architecture. 



### BERT 

for the natural language embedding the BERT architecture is used. 
this architecutre is a follow up from the attention is all you need paper. 

BERT has two tasks: 
1) masked LM: predict masked words. Kind of similar to autoencoders, but does not learn to reconstruct it. (so not generative, does not learn the distribution?)

this is a classification problem. based on this [link](https://huggingface.co/transformers/v3.2.0/model_doc/bert.html#bertconfig) the original vocab size is 30522.

2) predicting next sentence: BERT gets two sentences separated by a "[SEP]" token. 
=> " A [SEP] B". 

task: is B following by A?
This is a binary classification task. 


**loss**: 
the loss is basically the sum of the cross entropy model and binary cross entropy loss


## cross-attention

the paper suggests a new cross-attention to calculate attention between the two streams. 

Here as input the new input is learned to a new representation to have $Q, K, V$. for the co-attention layer. The keys and values are swapped with the other modality. So the new representation is learned and also the transformation for the new representation. 



## end-to-end training objectives for ViLBERT


simliar to the two tasks in BERT paper:
1) multi modal masked - prediction (classification) ,
2) multi modal alignment prediction (binary classification)

both use the cross entropy loss and the combined loss is a sum of both tasks. both task losses are weighted equally. 






## current trends - 2022 survey
tasks for Vision + language transformers: 
- visual question answering: fragen zu bildern. 
    - trainings-datenset: $(I, Q, A)$, prediction $\hat y: \mathbb I \times \mathbb Q \rightarrow \mathbb A$
    - funktion $f$ erlernt um fürs trainingsset zu generalisieren$

- image-caption generation
    - prediction für $c_i \in (I, C)$“

- visual commonsense reasoning: reasoning von visual input
- Natural Language for Visual Reasoning: VCR mit nur binären output (wahr/falsch)

- visual generation: wie diffusion modelle, basierend auf textinput sollen neue daten generiert werden

- visual captioning: same as above, but for video and audio

*visual question answering and visual capturing* sind stand 2022 die größten forschungsgebiete für dieses thema. 



### more recent trends

https://huggingface.co/blog/gigant/vlm-design

no faster r-cnns anymore, transformer and ViT


CLIP: contrastive image pretraining: uses InfoNCE loss to encourage embeddings of two modalities be close to each other. 
- is weakly-supervised: needs images + captions, good and bad example to learn from
![](../markdown_res/2025-05-21-17-31-55.png)


### q

