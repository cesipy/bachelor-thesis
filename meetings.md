# Meetings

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