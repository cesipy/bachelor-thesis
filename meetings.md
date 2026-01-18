<div align="center">

# Meetings
</div>

## jan 7
- did you have a look at chapter 4? is the scope okay, conclusion okay?
- is the size of the figures okay? unfortunately some are bold, hard to switch
- best practises for proof reading? tools?
- presentation

print it out. to proofreads
spilt experiments

current methodology section => background
experimental setup => methodology.
experiments => result.


methodology should have:
- datasets, algorithms, methods,
- configurations
- linear probing

discussions:
- maybe completely remove it, all in results; not a separate section
- keep limitations in conclusions; but cover it more in the disussion section
- dont bash own work.
- reconsider rqs in discussion section


optuna optimization => different name; more simple.
- remove the figure, change title like "architectural search"
- reduce.

explored pbut not persued:
- change title.- pretraining approaches,
- shorten it, eg. rm first two paragraphs.
- contrastive learning: simplify and make it clearer.


in general: add new descriptions in the appendix-detailed results.
appendix b: figure b.1 explain more

b1: move bigger and maybe remove the titels, they are way too redundant.
- eg text and vision layer
- cross







## nov 25

late fusion worked best for all three tasks

full coattention revealed two peaks => hybrid pretraining. did not result in better results! between middle fusion and late fusion.

inter- and intra-modality analysis:
intra: compared cka($R_i$, $R_{i+1}$)
- selfattn: smooth (cka > 0.8), crossattn: jumpy (cka < 0.5)
- indicates restructuring
- further test on "entropy"/ effective dimensionality of modalities
    - indicated dimensionality reduction for cross attention layers in early, middle and late fusion
    - baselines: noisy.
    - hypothesis: vision is fragile and more dependent on text to develop.


- found papers about different fusion depths. one paper used a dynamic approach for vilbert to select fusion depth per sample. showed that different tasks require different fusion depths.
- showed that embeddings are especially important. They "debunked" UNITERs claims that their new pretraining method is superior to be likely cause of better embeddings.
- ViT as embeddings is different than Faster Rcnn.
qs:
- other papers with ViT backbone?
- is scope enough?
- are my passages fine?
- remove optuna?

why using transformer; what happens inside transformer block
- what happens inside it.


## Nov 11
are my correlation studies sound?
- saw a paper where they correlated representational alignment metrics with performance. Only trained models with different seeds. This correlation then is only limited to one architecture
- i use vilbert, but different coattention placements. seems to be a more broader computation.

novelty:
- RAMs (CKA, SVCCA, OP) used for distinct models, like emerging alignment.
- internal crossmodal alignment: didnt find any research.
- there is correlation analysis, but either limited as above, or only for distinct models. no analysis for our approach.


linear probing:
- I conducted linear probing on the finetuned models. fitted linear layers on top of frozen pretrain+finetuned models.
- with 3 epochs
- analysed performance metrics + alignment metrics
- should i put them all next to each other? seem to be small


cka optimization
- really high cka only in last layer, not in intermediate layers
- higher alignment !=> better performance






hybrid run with early and late cross attention
- what are really the problems i want to solve? what are my points?
a conclusion: two stream models are still relevant as they convey lots of flexibility








## oktober 28
- finetunes done: 6 pretrains, 3 datasets, 3 seeds each => 9 runs
    - late fusion is best across all tasks

- correlation of parameters with optuna run:
    - hm is parameter insensitive
    - mm-imdb prefers t_center in later layers.


- upmc food accuracy, hm auc, f1 macro (used in the origirnal papers from javier); i should not use acc alone for the tables
- comparision of untrained and trained metrics-  show that there is also a higher similarity metric for init-only models
- correlation of alignment and fusion methods for performance.
- train a model with alignment loss, see how it performs

**answers to qs**:
- I, We and passive voice is fine.
- baseline makes no real sense, as it has not pretrained encoders; also not possible to use alignment metrics here.




**qs**:
- we instead of I? I seems odd
- all hyperparameters in thesis in a table
- how should early concat baseline look like? it has no pretrained encoders (bert, vit)?














## september 16

progress last 2 weeks:
- problems with seeding (especially data aug), now working
- tracker for everything
- optuna optimization for hyperparam and configs
- mm_imdb, easy -vqa implementation
- baseline implementation: finetune ViT + BERT with the heads
    - on hm alone, baseline is the same performance wise

- problems with vilbert architecture.


**experiments:**
i) optimize coattention depth for downstream tasks using optuna: neural architecture search for good coattention configuration.
- multi-objective: performance, alignment => pareto front
- compare performance to alignment, any correlation? pearson correlation calculation
- still unclear: what optimization objective? va_loss + weighting of alignment measures ( ckA, SVCCA, mutual KNN, ...);
- for depth 8: 2^8 possible configurations - like 100-150 runs, so 2-3 sdays running

ii) for best configs: pretraining for 5. one pretraining run is 12hrs; so again 2-3 days
- maybe 2-3 good options, also one bad + baseline (hadamard(vit, bert)), and standard vilbert configuration
- then finetune for each of the three datasets several times and collect metrics
- performance vs alignment?
- qualitatively with visualizations.
- performance differences in the two streams.






## september 2

focus on experiments now - until end of next session (16. sept) experiments should be running
no fancy data augments needed, normal torchvision should suffice

really use javiers datasets

new structure, no need of really deep dive on all metrics

keep contrastive loss as baseline, as it is widely used. maybe even add contrastive method to my code in order to also target modern multi-modal research

abot 50 pages in total




### current progress
training with augmented hateful memes
- what augmentations? experimented with:
    ```python
    transform_hm = transforms.Compose([
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.15),
        transforms.RandomResizedCrop(size=224, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
        transforms.RandomAffine(
            degrees=10,
            translate=(0.05, 0.05),
            scale=(0.95, 1.05),
            shear=2
        ),
        transforms.RandomApply([
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 0.5))
        ], p=0.2),
        transforms.RandomGrayscale(p=0.1),
        transforms.RandomHorizontalFlip(p=0.2),
        # Randomly selects a rectangle region in a torch.Tensor image and erases its pixels. https://docs.pytorch.org/vision/main/generated/torchvision.transforms.RandomErasing.html
        transforms.RandomErasing(),
    ])
    ```
- what other augmentations?

implemented mm-imdb dataset yesterda

lots of writing on background and alignment measurements
- current structure:
    - background        - 5 pages total
        - multimodal learning
        - different architectures
            - multi stream
            - contrastive (clip)
        - cross-attention

    - alignmernt - methods
        - representational alignment
            - alignment measures
                - cka, cosine sim, svcca, mutual knn
            - layervise probing - still unsure
            - functional similarity measures

    - experiments

contrastive loss between cls tokens - for benchmark/ baseline
- is my implementation of contrastive loss even working?

no related works?

how many pages in total?


## august 19
max token length=> no spikes in gpu memory.
mutlimodal imdb dataset
ubmc food.

- 12-in-1 vilbert dataset

finegraded tasks:
hateful memes datset with data augmentation. should get better results

not maximaze performance on pretrain, then try to achieve better post-training performce.
=> simply train from scratch on the augmented hateful memes.


what to do next:
- write introduction and related works
- use different seeds -
- visualization
- include dataset, make all runnable


### current progress
- switched from ViT `transformer` lib to `timm-torch` ViT
    - downloaded and preprocessed the dataset again

- adapt current code to university gpus
    - problems with multithreading in my original code
    - cpu resources are limited/ slower than on my machine -> adjust
    - problems with cuda memory

- implemented masked image modelling using contrastive approach:
    - data augmentation: unmasked only weak data aug, masked gets strong data aug.
    - mask image
    - encode both images
    - compute infonce loss between encodings of masked and unmasked

- implemented dualAttention:
    - use either cross attention or self attention; dual attention is just self attention on each modality.

- started with alignment measures:
    - cosine similarity: still testing how to do exactly. only cls, avg pooling or on all seqs?
        - not getting any useful values here: no real difference between
    - cka: found implementation online, but was problematic; will implement it by myself


- next steps:
    - implement pipeline: pretraining, finetune; on evaluation collect alignment metrics
    - visualization: simple attention heat maps. etc

    - other datasets for training?
    - given cosine similarity is really weak, what to do?
        - bigger training run and see something changes?


## August 5

mim - predict latents for masked patches.  (masked image modeling: a survey)
- predict latent patches.

- visualizations are good, start with eas implementations.


zotero- keep track of bibliography.


faster rcnn - extracted features for cc. download should be in the vilbert repo. (maybe)

no freezing of encoders in the beginning, also they can learn.
- dont freeze bert, dont freeze ViT
-

introduction + related literature.


one pretraining, then finetuning on the task of the proper alignment deopt of the transformer.

forget conceptual c.
- maybe pretraining is not even helpful, do finegraned tasks. and evaluate here.
- ap alone was pretty nice, but then doing mlm just was important for a few points


remember: I don t want to create a new SOTA model, only experiment with alignment and performance + visualization in it

analysis:
- quantitatively
- qualitatively




### current progress

what did i do?
- cc download
- research on the problem, different architectures. etc
- implement vilbert
- 2 pretraining tasks for vilbert:
    - masked language modeling
    - masked region modeling

points to address:
- currently implemented ViLBERT architecture from scratch, using the transformer lib. maybe changing to other ViT implementations, saw problems with transformer one, also too much overhead

- do i have to pretrain on CC with 3million points? takes long to train. currently on my hardware 200k images 30 min per epoch
    - can i have access to university gpu? keep running overnight, etc
    - i have a download script for CC, but only about 60-70% of links are valid

- next step: measuring alignment measurements
    - CKA (centered kernel alignment), CCA, cosine sim. for representational alignment
    - inference time alignment test, proposed in a paper. Masking a part of image (with importance) and then measuring the difference in performance

- visualizations:
    - t-SNE/PCA: qualitative cluster separation.
    - use t-SNE for visualization of the embeddings
    - maybe some kind of sparse ae, like anthropic does for their interpretability


## July 8
**main focus this month: research!**

review of alignment in mm. why important, sota, etc; what is done, what are current architectures?
+ one modality video/audio - general approach and then further adapt

implement vilbert from scratch, adapt using other embeddings. instead of faster-rcnns, vit

really use two stream architecture, or something else like concatenation? review

- early test with datasets. hateful dataset
tokenize text, images, what normalization, preprocessing everything

make the full pipeline running, dataloader, datasets custom, how to preprocessing

neural architectural search, similar to optuna. (plausible option).

write abstract

mip.overleaf