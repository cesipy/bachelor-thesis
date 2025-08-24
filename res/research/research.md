# Research - Probing Layer-wise Alignment Depth in Multimodal Transformers

This document is my brainstorming place for research ideas and projects. It also includes individual papers with their own sections.


## current understandings of the project

### 24.07.25
- find the best configuration for alignment, perform tests on the different cross-attention placements in vilbert

- analysis of alignment
    - quantify alignment in transformers
    - visualization for cross-modal attention (https://github.com/jessevig/bertviz)
    - why a specific configuration works for the problem

- maybe compare alignment metrics with CLIP


- measurement of alignment using:
    - wasserstein distance: distribution proximity
    - cka/cca: structural similarities

    - cka from Similarity of Neural Network Representations Revisited paper
    - t-SNE/PCA: qualitative cluster separation.
- use t-SNE for visualization of the embeddings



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


## SIMILARITY OF NEURAL NETWORK MODELS: A SURVEY OF FUNCTIONAL AND REPRESENTATIONAL MEASURES
[link](https://arxiv.org/abs/2405.07987)


Survey about comparing neural networks; especially interesting: how to compare two representations?
- they focus on representational & functional similarity
- cka seems to be a good fit for various tasks like: accuracy, discriminatory tasks, etc.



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

there are 144 attention heads in BERT, they study the attention map. (12 layers a 12 heads)

attentions in the same layer tend to focus on the same information (like one head only for seperation tokens)

typical tasks in bert:
- masked language modelling task: predicts token for masked words
- next sentence prediction: does the second sentence follow from the first?

relative positions in dataset.
- only few directly attend to the same token
- some layers heavily attend to next or previous token
- 1/2 of layers 6-10 focus on [SEP]
- sep used as no-op -> command that does nothing. when a specific head is not applicable, sep is chosen.
    - eg: head for only nouns -> verbs, verbs attend to sep, as no-op, as they are no nouns

using clustering, they measured similarities of heads
- heads in the same layer have similar attention distributions

## Vista: enhancing vision-text alignment in mllms cia cross-modal mutal information maximization
problem: vision alignment degrades as text seeqs get longer; bias toward text

-> introduce explicit alignment objective function to maximize cross-modal mutual information, preventing deg. of visual alignment

loss = L_VISTA = (1/m) * Σ(t=1 to m) [f(t) * ||x_t - S_n^I||²]

## How Does BERT Answer Questions? - A Layer-Wise Analysis of Transformer Representations
seems like a really interesting, relevant paper for my thesis

instead of analyzing attentions for different inputs, the hidden states between layers is investigated. (hidden representations between layers)

they follow one token through the network. after each layer, they remove padding and compare the representations. #

approach:
- similarity measurements
- t-sne
- k means

beim beantworten von fragen geht modell spezifische phasen durch, im paper wurden 4 phasen extrahiert
- ähnlich für thesis: für jeden text token, welches patch hat höchstes alignment measure? => quantitative aufnehmen
```python
alignment_avgs = []
patches = ... # patches von bild, encoded
for layer in layers:
    layer_total_alignment = 0
    for token in text_tokens:
        patch = get_aligned_patch(token)
        alignment_measure = get_alignment_measure(patch, token)
        layer_total_alignment += alignment_measure

    avg_alignment = layer_total_alignment / len(text_tokens)
    alignment_avgs.append(avg_alignment)
```


## Vision-and-Language or Vision-for-Language? - On Cross-Modal Influence in Multimodal Transformers
until now the most relevant paper for my thesis!
introduces an ablation study mechanism, without training additional classifiers/models, but utilizes systematic input manipulation to measure the influence of each modality on the other. Eg. mask image, mask text and mask both

they find that modality representations are not symmetrical. alignment is happening more in the language-for-vision predition not vice versa.
- meaning that language is more important for vision than the other way around.

the paper showed it in a comparision by masking different parts (same for vision and language):
- none: nothing is masked
- object: the important object is masked
- all: all input is masked


paper focusses on different bert V&L architectures:
- single stream: UNITER, VL-BERT, visualbert
- dual stream: ViLBERT, LXMBERT

all have similar problems, but in vision-for-language VL-BERT performs the worst, while in Language-for-vision VisualBERT performs the worst.

VILBERT is in both the second worst, authors guess its because of lack of further processing in ViLBERTs Vision stream. This is now no longer valid, as im using ViT instead of the simple faster RCNN.

<figure>
    <img src="./research-res/vision-for-language_or_language-for-vision.png" width=400>
</figure>



## AttentionViz: A Global View of Transformer Attention
Framework to visualize queries and keys for unimodal transformers


## Seeing past words: Testing the cross-modal capabilities of pretrained V&L models on counting tasks
direct comparision of ViLBERT and LXMERT


## Decoupling the Role of Data, Attention, and Losses in Multimodal Transformers
focusses on data quality, attention and losses in multimodal transformers.



## understanding alignment in mm llms: comprehensive study (apple, Jean-Philippe Fauconnier, 2024)

Still todo


## ViLBERT paper
 pretrain-then-transfer was defacto standard for cv tasks, now also in nlp

vilbert learns joint visual-linguistic representations, implicitly learned using two proxy tasks:
- semantics of masked words and image regions, given unmasked inputs; not regression, but classification, minimizes kl divergence, so crossentropy; with predetected labels from pretrained model in same region
- prediction image-sentence correspondence
- similar to bert
- this is PRETRAINING. finetuning specific for each task

naive approach for extending bert to represent image and text:
- discretize vision to same repr dimensionality as  Text  => problems with generalization over two different modalities is unlikely, looses information in discretization process.


novelity in paper: coattention layer. keys, values are exchanged
- eg. language queries vision's keys and values

experimental settings
- 3.1 million image-caption pairs, scraped from alt-texts
- linguistic branch: bert-base with 12 layers of 12- headed transformer block (144 attention heads in total), hidden dim 762
- bs 512, 10 epochs


## Multimodal Representation Alignment for Cross-modal Information Retrieval
use simple alignment metrics like cosine similarity, wasserstein similarity, manhatten and euclidian distance

+ use embedding analysis using t-sne

but only small and simple alignment measurements, could benefit from more sophisticated ones like canoncial correlation analysis

- cosine similiarty is most robust metric for cross-modal matching
- Canonical Correlation Analysis (CCA) is a Strong Baseline for Measuring Alignment, good complement to cosine similarity


## Understanding the Emergence of Multimodal Representation Alignment
use CKA alignment measuring, some sort of canonical correlation analysis (cca), called cka from Similarity of Neural Network Representations Revisited paper


## Mutual Information Analysis in Multimodal Learning Systems
high mutual information != better performance

i could show in my thesis by achieving higher alignment, performance drops. there is some tradeoff between alignment and performance.
"Our experiments on this system suggest that a lower MI between modalities is beneficial for detection accuracy. This new insight may facilitate improvements in the development of future multimodal learning systems."
- propose infoMeter, to estimate mutual information between high-dimensional vectors.

- over-alignment can collapse useful distinctions



## short excursion - batch normalization, layer normalization
normalize preactivations, for a smooth optimization landscape, faster convergene
- computes normalization for one batch
- effect is reliant on batchsize, small batch size => bad convergence

layer normalization:
- computes normalization for one data point
- not reliant on batch size


## mmml course lp morency
playlist for mmml by lp morency [link](https://www.youtube.com/watch?v=DPkwjgaRvyI&list=PL-Fhd_vrvisMYs8A5j7sj8YW1wHhoJSmW)

representation learning:
- fundamentally three different methods:
    - fusion; fuse to one representation, using a neural network to fuse to one, using additive or multiplicative fusion, etc
    - coordination: learn to representations, coordinate both of them; inform each other with own information
    - fission: results in more representations than modalities=> extract information from modalities and construct new representations

- ad coordination learning: using a coordination function (like infoNCE) the coordination is optimized as a term in the objective function.
    - simply calculated by condiditonal entropy and then the entropy of mutual information
    - conditional entropy \[
    H(Y|X) = -\mathbb E_{X,Y}[\log p(y|x)] = -\mathbb E_{X,Y}[\log \frac{p(x,y)}{p(x)}]
\]
    - mutual information
\[
        I(X;Y) = H(X) - H(X|Y) = \mathbb E_{X,Y}[\log \frac{1}{p_X(x)} + \log \frac{P_{XY}(x,y)}{p_Y(y)}]
\]
\[
        = \mathbb E_{X,Y}[\log \frac {p_{XY}(x,y)}{P_X(x)P_Y(y)}]
\]
    - this can be optimized using KL-divergence!
\[
    I(X;Y) = D_{KL} = (P_{XY}(x, y) || P_X(x)P_Y(y))
\]

alignment:
- three subproblems in alignment:
    - discrete alignment: discertized data (eg pixels, words in speech, etc)
    - continuous alignment: continuous data
    - contextualized representations: alignment + representation. current transformers are doing that

- for discrete alignment: local vs global alignment:
    - local only attends to local parts of the other modality. in vilbert, both streams are at first embeddings. then the crossattention learns to attend to local parts of the embedding; clip: both streams encode, then they get a contrastive loss term (should be really similar).
    - global alignment: align globally representations - how to do it? assignment problem, big reasearch question

- transformer are contextualized representation learners - learn a representation + alginment automatically using self-attention (can be parallelized!)
    - simply learns weights for three different projections: k,v, q. using scaled dot product attention, we want to construct a context for the task at hand
    - only parameters are querys, key, values!




## ideas from different papers
- multiple kernel learning (MKL) - feature selection using temporal cnns (before the era of ViT). features are organized in groups, each group has a kernel function.


- modernBERT / RoBERTa instead of BERT encoder [link](https://huggingface.co/blog/modernbert)
    - BERT is encoder only, each token can look forwards and backwards
    - decoder-only: look only backwards, not ahead in training; decoder-only is able to generate new data.
    - encoder-only produces a new representation, this representation/ embedding can be used for a downstream task
- vilbert is a coordination model, not a fusion model. Alignment is happening implicitly through cross-attention modules

- i need more like ablation studies, and systematic way of comparing. where is really alignment happening? what attention is happening in what layer? how to visualize the attention there?
    - something like [How Does BERT Answer Questions? A Layer-Wise Analysis of Transformer Representations](https://dl.acm.org/doi/pdf/10.1145/3357384.3358028)
    - so have clustering maybe
    - probe specific layers alone, "Probing = Systematic analysis of what information is captured at each layer"
    - clustering in the attention weights - how is it done? conceptually i have no clue....

- use for visualization: https://github.com/jessevig/bertviz
- t-SNE
- sparse ae - overcomplete AE, then t-sne, pca on the latent space

- alignment measurement methods:
    - cosine similarity
    - wasserstein distance


from Mutual Information Analysis in Multimodal Learning Systems:
- maximizing mutual information is not the best objective, we want to have diverse information in each modality => leads to new information in different modalities of same object.


different alignment measuring: global and local, like in Probing Multimodal Large Language Models for Global and Local Semantic Representations.

