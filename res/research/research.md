# Research

This document is my brainstorming place for research ideas and projects. It also includes individual papers with their own sections.



## Multimodal Alignment and Fusion: A Survey, songtao li (26 Nov 2024)

abundance of data=> use multiple modalities to complement each other, profit from abundance of data. Eg. better understanding of emotions/sentiment in social media analysis. two challenges: 
- alignment: how to align semantic relationships accross different modalities
- fusion: how to fuse together modalities to a unified representation


#### mm alignment
imlicit and explicit alignment methods. alignment in nns (and transformers) is implicit; trained on a proxy taskt to implicitly learn it. 
- explicit alignment: using similarity matrices to measure similarities. eg: canonical correlation analysis
- implicit: neural networks/deep learning style - learn some primary task that achieves implicit alignment
- "Rather than directly aligning data from different modalities, these methods improve the performance of the primary task by learning a shared latent space."

semi-supervised manifold alignment (diffusion transport alignment) 




#### mm fusion
**what exactly is difference of alignment and fusion**: 
- fusion: fuse two modalities together to get a unified representation
- alignment: align to modalities
=> often alignment is implicit through fusion

- architecture like CLIP/ViLBERT: dual encoder framework, fusion was only a minor part of the architecture, the encoding of vision and text was bottleneck

"If robust performance could be achieved simply by independently training specialized encoders for each modality followed by superficial integration [4], [151], the need for deep multimodal learning would be questionable. How- ever, empirical evidence suggests that for tasks requiring nuanced understanding—such as visual question answering and visual reasoning—a more complex and deeper fusion of both modalities is essential to adequately capture the interrelationships between visual perception and linguistic processing"

difference between late-, midde- and early-fusion converged, there are many middle grounds in current architectures



#### Problems
Still problem with alignment, current approach only heuristics. too many simplifying assumptions such as shared embedding spaces

still problems with misalignment (wrong alignment), noisy data and others


## Learning Transferable Visual Models From Natural Language Supervision (CLIP, 2021)

clip has two streams: encoder for each modality. 
embeddings are normalized, then multiplied together (similar to cosine similarity. )

```python
def clip_loss(image_embeddings, text_embeddings, temperature=0.07):

    batch_size = image_embeddings.shape[0]
    
    image_embeddings = F.normalize(image_embeddings, p=2, dim=1)
    text_embeddings = F.normalize(text_embeddings, p=2, dim=1)
    
    # compute similarity matrix using cosine similarity
    # $\cos(\theta) = I_E \cdot T_E / (|I_E||T_E|)
    logits = torch.matmul(image_embeddings, text_embeddings.T) / temperature
    
    labels = torch.arange(batch_size, device=logits.device)
    
    loss_i2t = F.cross_entropy(logits, labels)  # 
    loss_t2i = F.cross_entropy(logits.T, labels)  # 
    total_loss = (loss_i2t + loss_t2i) / 2
    
    return total_loss
```

| Aspect | CLIP | ViLBERT |
|--------|------|---------|
| **Interaction** | None during encoding | Co-attention layers throughout |
| **Fusion** | Simple dot product | Complex cross-modal attention |
| **When they interact** | Only at final similarity computation | At multiple layers during encoding |
| **Alignment** | Learned through contrastive loss | Learned through co-attention + tasks |


## What Does BERT Look At? An Analysis of BERT’s Attention (clark, et al, 2022)

its not known where bert learns the structure of language, the semantics, syntax, etc. 

there are 144 attention heads in BERT, they study the attention map

attentions in the same head tend to focus on the same information (like one head only for seperation tokens)

#### short excursion - batch normalization, layer normalization
normalize preactivations, for a smooth optimization landscape, faster convergene
- computes normalization for one batch
- effect is reliant on batchsize, small batch size => bad convergence

layer normalization: 
- computes normalization for one data point
- not reliant on batch size


## ideas from different papers
multiple kernel learning (MKL) - feature selection using temporal cnns (before the era of ViT). features are organized in groups, each group has a kernel function. 


